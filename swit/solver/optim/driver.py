"""Optimization engine.

The internal driver behind :func:`swit.solver.optim.minimize`: a method-agnostic
loop that consumes ``optimizer.iterations(objective, x0)`` and owns the concerns
an optimizer should not — objective-scale calibration, history and stopping
bookkeeping, user callbacks, reporting, and distributed logging guards.

Recording and stopping semantics:

* a converged iterate stops the run and is *not* appended to ``J_history`` — the
  history ends at the previous accepted iterate;
* the iterate that reaches the iteration cap *is* appended, so ``J_history`` has
  ``niter + 1`` entries;
* on a line-search failure or a non-finite stop, the reported model is the last
  accepted iterate, never a rejected trial point.
"""
from __future__ import annotations

import enum
from typing import Any, Callable

import torch

from swit.core import distributed, runtime
from swit.solver.optim.anderson import anderson_kwargs
from swit.solver.optim.base import (
    Identity,
    IterState,
    LineSearchFailure,
    get_optimizer_cls,
)
from swit.solver.optim.linesearch import BoxProjection, WolfeLineSearch
from swit.solver.optim.objective import NanCost, NonFiniteGrad, ScaledObjective
from swit.solver.optim.reporting import Reporter, build_reporters

__all__ = ["StopReason", "_run"]


class StopReason(str, enum.Enum):
    """Why an optimization stopped.

    A ``str`` enum, so ``str(reason)`` and equality against the bare strings both
    work (e.g. ``reason == "converged"``).
    """

    CONVERGED = "converged"
    MAX_ITER = "max_iter"
    LINE_SEARCH_FAILED = "linesearch_failed"
    NAN_COST = "nan_cost"
    NONFINITE_GRAD = "nonfinite_grad"
    INTERRUPTED = "interrupted"

    def __str__(self) -> str:
        return self.value


#: Methods that use a preconditioner (the problem's, unless one is passed
#: explicitly). The ``p``-prefixed names select the preconditioned variant of a
#: base method and resolve to the same optimizer class.
_PRECONDITIONED = {"sd", "nlcg", "plbfgs", "ptrn", "paa", "paap"}
_ALIASES = {"plbfgs": "lbfgs", "ptrn": "trn", "paa": "aa", "paap": "aap"}


# --------------------------------------------------------------------------- #
#  Calibration
# --------------------------------------------------------------------------- #
def _reg_owner(problem: Any) -> Any | None:
    """The problem when its ``reg_weight`` scales a regularizer, else None.

    A ``JointProblem`` exposes one ``reg_weight`` that rescales every
    regularized component together, so the calibration sees the full
    weighted sum.
    """
    if getattr(problem, "regularizer", None) is None:
        return None
    return problem if hasattr(problem, "reg_weight") else None


def calibrate_scale(
    problem: Any, m: torch.Tensor, grad_scale: float, preconditioned: bool = True,
    *, precond: Callable | None = None,
) -> float:
    """Objective-scale factor ``grad_scale / max|g_data(m0)|`` (data term only).

    Measured on the gradient the optimizer will actually step along —
    ``P g`` for the preconditioned methods, the raw ``g`` for the others
    — so that "iteration 1 moves the model by at most ``grad_scale``"
    holds for every method and the line search accepts its unit trial
    step instead of bracketing. An explicit ``precond`` overrides the
    problem's transform, just as it does in the optimization loop.
    """
    _, g = problem.value_and_grad(
        m, include_reg=False, preconditioned=preconditioned and precond is None
    )
    if precond is not None:
        with torch.no_grad():
            g = precond(g)
    max_g = float(g.abs().max())
    if max_g == 0.0:
        runtime.logger.warning("initial data gradient is zero — objective scale factor = 1.0")
        return 1.0
    return grad_scale / max_g


def calibrate_reg_weight(problem, m, target_ratio, grad_scale, scale_factor) -> None:
    """Set ``problem.reg_weight`` so ``max|g_reg| ~= target_ratio * grad_scale`` after scaling."""
    saved = problem.reg_weight
    problem.reg_weight = 1.0
    try:
        leaf = m.detach().clone().requires_grad_(True)
        with torch.enable_grad():
            J_r = problem._reg_term(leaf)
        J_r.backward()
        g_r = leaf.grad
        max_g = 0.0 if g_r is None else float(g_r.abs().max())
    finally:
        problem.reg_weight = saved
    if max_g == 0.0:
        runtime.logger.warning("regularizer gradient is zero at m0 — weight kept")
        return
    problem.reg_weight = (target_ratio * grad_scale) / max_g / scale_factor


# --------------------------------------------------------------------------- #
#  Construction helpers
# --------------------------------------------------------------------------- #
class ProblemPreconditioner:
    """Adapt ``problem.precondition`` to a flat-vector preconditioner ``g -> P g``."""

    is_identity = False

    def __init__(self, problem, shape):
        self.problem = problem
        self.shape = shape

    def __call__(self, g_flat: torch.Tensor) -> torch.Tensor:
        return self.problem.precondition(g_flat.reshape(self.shape)).reshape(-1)


class CallablePreconditioner:
    """Adapt a model-shaped callable ``P(m) -> m`` to a flat preconditioner ``g -> P g``."""

    is_identity = False

    def __init__(self, fn, shape):
        self.fn = fn
        self.shape = shape

    def __call__(self, g_flat: torch.Tensor) -> torch.Tensor:
        return self.fn(g_flat.reshape(self.shape)).reshape(-1)


def _build_optimizer(method, precond, project, line_search, niter_max, memory, beta_method, opts=None):
    cls = get_optimizer_cls(_ALIASES.get(method, method))
    kw: dict[str, Any] = dict(
        line_search=line_search, precond=precond, project=project, max_iter=niter_max
    )
    if cls.name == "lbfgs":
        kw["memory"] = memory
    if cls.name == "nlcg":
        kw["beta_method"] = beta_method
    if cls.name in ("aa", "aap"):
        kw.update(anderson_kwargs(cls.name, opts or {}))
    return cls(**kw)


def _resolve_precond(problem, method, shape, precond):
    """Choose the preconditioner: an explicit one wins, else the problem's for the
    preconditioned methods, else the identity."""
    if precond is not None:
        return CallablePreconditioner(precond, shape)
    if method in _PRECONDITIONED:
        return ProblemPreconditioner(problem, shape)
    if getattr(problem, "preconditioner", None) is not None:
        runtime.logger.warning(
            "the problem has a preconditioner but method %r does not apply it "
            "— use the preconditioned variant (e.g. 'plbfgs') or pass precond= "
            "explicitly",
            method,
        )
    return Identity()


# --------------------------------------------------------------------------- #
#  Driver
# --------------------------------------------------------------------------- #
def _run(
    problem: Any,
    m0: torch.Tensor,
    *,
    method: str = "lbfgs",
    optimizer_options: dict[str, Any] | None = None,
    calibrate: bool = True,
    reg_target_ratio: float | None = None,
    precond: Callable | None = None,
    callback: Callable[[dict[str, Any]], None] | None = None,
    verbose: bool = True,
    reporters: list[Reporter] | None = None,
) -> dict[str, Any]:
    """Run the optimization and return a result dict.

    Parameters
    ----------
    problem : object
        Provides ``value_and_grad(m, include_reg=, preconditioned=)``,
        ``precondition(g)`` (preconditioned methods), and ``hvp(m, v)`` (Newton).
    m0 : torch.Tensor
        Starting model (structured shape).
    method : str
        One of ``sd``, ``nlcg``, ``lbfgs``, ``plbfgs``, ``trn``, ``ptrn``.
    optimizer_options : dict, optional
        ``niter_max`` (20), ``conv`` (1e-8), ``grad_scale`` (10.0),
        ``lbfgs_memory`` (5), ``nls_max`` (6), ``beta_method`` (``dai_yuan``),
        ``bound`` / ``lb`` / ``ub``, ``debug``.
    calibrate : bool
        Apply the objective-scale calibration.
    reg_target_ratio : float, optional
        Calibrate ``problem.reg_weight`` for the stage; the entry value is
        restored on exit.
    precond : callable, optional
        Explicit preconditioner ``P(m) -> m``; overrides the problem's and
        applies to any method.
    callback : callable, optional
        Called after each accepted iteration with ``{niter, m, J, g_norm}``.
    verbose : bool
        Print the progress table (default True).
    reporters : list, optional
        Extra :class:`~swit.solver.optim.reporting.Reporter` sinks.

    Returns
    -------
    dict
        ``m``, ``success``, ``niter``, ``J_history``, ``stop_reason``,
        ``n_grad_evals``, ``scale_factor``, ``history`` (per-iteration records).
    """
    opts = dict(optimizer_options or {})
    method = method.lower()
    shape = m0.shape
    device, dtype = m0.device, m0.dtype

    niter_max = int(opts.get("niter_max", 20))
    conv = float(opts.get("conv", 1e-8))
    grad_scale = float(opts.get("grad_scale", 10.0))
    nls_max = int(opts.get("nls_max", 6))
    memory = int(opts.get("lbfgs_memory", 5))
    beta_method = str(opts.get("beta_method", "dai_yuan"))
    debug = bool(opts.get("debug", False))
    bound = bool(opts.get("bound", False))
    lb, ub = opts.get("lb"), opts.get("ub")

    reg_owner = _reg_owner(problem)
    entry_reg_weight = None if reg_owner is None else reg_owner.reg_weight

    reps = build_reporters(verbose=verbose, extra=reporters)

    scale = 1.0
    n_calib = 0
    history: list[float] = []
    last: IterState | None = None
    reason: StopReason | None = None
    f0s: float | None = None
    x0 = m0.detach().reshape(-1).clone()

    try:
        P = _resolve_precond(problem, method, shape, precond)
        project = None
        if bound:
            lb = torch.as_tensor(lb, dtype=dtype, device=device)
            ub = torch.as_tensor(ub, dtype=dtype, device=device)
            project = BoxProjection(lb, ub)
        line_search = WolfeLineSearch(max_trials=nls_max, debug=debug)
        opt = _build_optimizer(method, P, project, line_search, niter_max, memory, beta_method, opts)

        if calibrate:
            scale = calibrate_scale(
                problem, m0, grad_scale, preconditioned=False,
                precond=lambda g: P(g.reshape(-1)).reshape(shape),
            )
            n_calib = 1
        if reg_target_ratio is not None:
            if reg_owner is None:
                runtime.logger.warning("reg_target_ratio given but no regularizer — skipped")
            else:
                calibrate_reg_weight(reg_owner, m0, reg_target_ratio, grad_scale, scale)
        objective = ScaledObjective(problem, scale, shape, device, dtype)
        gen = opt.iterations(objective, x0)

        reps.on_start(method=method, niter_max=niter_max, conv=conv, scale=scale)

        try:
            for state in gen:
                k = state.n_iter
                Ju = state.f / scale
                if k == 0:
                    f0s = state.f
                    history.append(Ju)
                    last = state
                    reps.on_iteration(_record(state, scale, f0s, objective))
                    if float(state.g.norm()) == 0.0:
                        runtime.logger.info("initial gradient is exactly zero — stationary")
                        reason = StopReason.CONVERGED
                        break
                    continue

                # Every rank recomputed this iterate from all-reduced
                # (J, g); abort loudly if they have drifted apart.
                distributed.assert_in_sync(state.x, "model")

                # Convergence stops without recording this iterate.
                if (state.f / f0s) < conv:
                    reason = StopReason.CONVERGED
                    last = state
                    reps.on_iteration(_record(state, scale, f0s, objective))
                    break

                history.append(Ju)
                rec = _record(state, scale, f0s, objective)
                reps.on_iteration(rec)
                if callback is not None:
                    callback({"niter": k, "m": state.x.reshape(shape), "J": Ju, "g_norm": rec["g_norm"]})
                last = state
                if k >= niter_max:
                    reason = StopReason.MAX_ITER
                    break

        except LineSearchFailure as e:
            last = e.last
            reason = StopReason.LINE_SEARCH_FAILED
            runtime.logger.error("line search failed at iteration %d", e.last.n_iter)
        except NanCost:
            reason = StopReason.NAN_COST
            if last is None:
                last = IterState(x0.clone(), float("nan"), torch.zeros_like(x0), 0)
                history.append(float("nan"))
        except NonFiniteGrad:
            reason = StopReason.NONFINITE_GRAD
        except KeyboardInterrupt:
            reason = StopReason.INTERRUPTED
            runtime.logger.warning("interrupted — returning the last accepted model")

        if reason is None:
            reason = StopReason.MAX_ITER
        if last is None:
            last = IterState(x0.clone(), float("nan"), torch.zeros_like(x0), 0)

        result = {
            "m": last.x.reshape(shape).to(device=device, dtype=dtype),
            "success": reason is StopReason.CONVERGED,
            "niter": int(last.n_iter),
            "J_history": [float(v) for v in history],
            "stop_reason": str(reason),
            "n_grad_evals": n_calib + objective.n_eval,
            "scale_factor": scale,
            "history": reps.records,
        }
        reps.on_finish(result)
        return result
    finally:
        if reg_owner is not None:
            reg_owner.reg_weight = entry_reg_weight


def _record(state: IterState, scale: float, f0s: float, objective) -> dict[str, Any]:
    """Build a per-iteration metric record (physical units) for reporters/history."""
    return {
        "niter": int(state.n_iter),
        "cost": state.f / scale,
        "rel_cost": float(state.f / f0s) if f0s else float("nan"),
        "g_norm": float(state.g.norm()) / scale,
        "g_max": float(state.g.abs().max()) / scale,
        "alpha": float(state.alpha),
        "n_ls": int(state.n_ls),
        "n_grad_evals": int(objective.n_eval),
        "n_hvp": int(getattr(objective, "n_hvp", 0)),
    }
