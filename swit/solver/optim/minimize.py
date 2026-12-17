"""SciPy-style entry point for deterministic optimization.

One :func:`minimize` call assembles the objective, optimizer, line search, and
reporters, runs the optimization, and returns an :class:`InversionResult`.
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch

from swit.solver.optim.anderson import AA_OPTION_KEYS
from swit.solver.optim.driver import _run
from swit.solver.optim.reporting import FileReporter, Reporter

__all__ = ["InversionResult", "minimize"]

_METHODS = ("sd", "nlcg", "lbfgs", "plbfgs", "trn", "ptrn", "aa", "paa", "aap", "paap")
_OPTIMIZER_KEYS = {
    "niter_max", "conv", "grad_scale", "lbfgs_memory", "nls_max", "beta_method", "debug",
} | AA_OPTION_KEYS


@dataclass
class InversionResult:
    """Outcome of :func:`minimize`.

    Attributes
    ----------
    m : torch.Tensor
        Final model. On a line-search or non-finite stop this is the last
        *accepted* iterate, never a rejected trial point.
    success : bool
        True only when the run stopped on the convergence criterion.
    niter : int
        Number of accepted iterations.
    J_history : list of float
        Objective per accepted iteration (physical units), starting at ``m0``.
    stop_reason : str
        ``converged``, ``max_iter``, ``linesearch_failed``, ``nan_cost``,
        ``nonfinite_grad``, or ``interrupted``.
    n_grad_evals : int
        Number of value-and-gradient evaluations (calibration and line searches
        included).
    history : list of dict
        Per-iteration metric records (``cost``, ``rel_cost``, ``g_norm``,
        ``g_max``, ``alpha``, ``n_ls``, cumulative eval counts), one per accepted
        iteration including the starting point.
    meta : dict
        Method, options, objective-scale factor, and whether bounds were used.
    """

    m: torch.Tensor
    success: bool
    niter: int
    J_history: list[float]
    stop_reason: str
    n_grad_evals: int
    history: list[dict[str, Any]] = field(default_factory=list)
    meta: dict[str, Any] = field(default_factory=dict)

    def __repr__(self) -> str:
        J = self.J_history
        drop = f"{J[0]:.3e} -> {J[-1]:.3e}" if J else "n/a"
        return (
            f"InversionResult(success={self.success}, niter={self.niter}, "
            f"J: {drop}, stop={self.stop_reason!r})"
        )


def minimize(
    problem: Any,
    m0: torch.Tensor | None = None,
    *,
    method: str = "lbfgs",
    bounds: tuple[torch.Tensor | float, torch.Tensor | float] | None = None,
    precond: Callable | None = None,
    callback: Callable[[dict[str, Any]], None] | None = None,
    calibrate: bool = True,
    reg_target_ratio: float | None = None,
    verbose: bool = True,
    log_file: str | Path | None = None,
    reporters: list[Reporter] | None = None,
    **options: Any,
) -> InversionResult:
    """Minimize a problem's objective.

    Parameters
    ----------
    problem : Problem or JointProblem
        The assembled inverse problem.
    m0 : torch.Tensor, optional
        Starting model; defaults to ``problem.m0``.
    method : {"sd", "nlcg", "lbfgs", "plbfgs", "trn", "ptrn", "aa", "aap"}
        Optimization method. The ``p``-prefixed names (``plbfgs``, ``ptrn``,
        ``paa``, ``paap``) are the preconditioned variants (steepest descent
        and NLCG are always preconditioned by the problem's preconditioner,
        the identity by default). ``aa`` is safeguarded Anderson acceleration
        and ``aap`` the Alternating Anderson-Picard method — see
        :mod:`swit.solver.optim.anderson`.
    bounds : (lb, ub), optional
        Box bounds — scalars or tensors broadcast to the model shape.
    precond : callable, optional
        Explicit preconditioner ``P(m) -> m`` applied to the gradient; overrides
        the problem's and enables preconditioning for any method.
    callback : callable, optional
        Called after each accepted iteration with ``{niter, m, J, g_norm}``.
    calibrate : bool
        Apply the objective-scale calibration (default True).
    reg_target_ratio : float, optional
        Calibrate the problem's regularization weight for the call; the entry
        value is restored on exit.
    verbose : bool
        Print the progress table (default True).
    log_file : path-like, optional
        Also write the progress table (without color) to this file.
    reporters : list of Reporter, optional
        Extra reporting sinks (e.g. a custom metrics writer) invoked each
        iteration, in addition to the console and any ``log_file``.
    **options
        Optimizer options: ``niter_max`` (20), ``conv`` (1e-8), ``grad_scale``
        (10.0), ``lbfgs_memory`` (5), ``nls_max`` (6), ``beta_method``
        (``dai_yuan``; NLCG only), ``debug``; Anderson methods also accept
        ``aa_memory`` (5), ``aa_reg`` (1e-8), ``aa_damping`` (1.0),
        ``aap_picard`` (5), ``aap_step`` (1.0), ``aap_guard`` (True).

    Returns
    -------
    InversionResult
    """
    method = method.lower()
    if method not in _METHODS:
        raise ValueError(f"method must be one of {_METHODS}, got {method!r}")
    unknown = set(options) - _OPTIMIZER_KEYS
    if unknown:
        raise TypeError(
            f"unknown minimize() options {sorted(unknown)}; valid extras: {sorted(_OPTIMIZER_KEYS)}"
        )

    if m0 is None:
        m0 = getattr(problem, "m0", None)
        if m0 is None:
            raise ValueError("no starting model: pass m0= or build the problem with one")

    opt_options: dict[str, Any] = dict(options)
    if bounds is not None:
        lb, ub = bounds
        lb = torch.as_tensor(lb, dtype=m0.dtype).broadcast_to(m0.shape)
        ub = torch.as_tensor(ub, dtype=m0.dtype).broadcast_to(m0.shape)
        opt_options.update(
            bound=True,
            lb=lb.reshape(-1).clone().to(m0.device),
            ub=ub.reshape(-1).clone().to(m0.device),
        )

    extra_reporters = list(reporters) if reporters else []
    if log_file is not None:
        extra_reporters.append(FileReporter(log_file))

    out = _run(
        problem,
        m0,
        method=method,
        optimizer_options=opt_options,
        calibrate=calibrate,
        reg_target_ratio=reg_target_ratio,
        precond=precond,
        callback=callback,
        verbose=verbose,
        reporters=extra_reporters or None,
    )

    return InversionResult(
        m=out["m"],
        success=out["success"],
        niter=out["niter"],
        J_history=out["J_history"],
        stop_reason=out["stop_reason"],
        n_grad_evals=out["n_grad_evals"],
        history=out["history"],
        meta={
            "method": method,
            "options": dict(options),
            "scale_factor": out["scale_factor"],
            "bounds": bounds is not None,
        },
    )
