"""Anderson acceleration — all Anderson-related code lives in this module.

Two classes, four method names:

* ``aa`` / ``paa`` (:class:`AndersonAcceleration`) — safeguarded Anderson
  acceleration of the gradient map ``G(x) = x - P g(x)``, written as a
  direction method: the AA mixed point over the last ``memory + 1`` accepted
  iterates gives the search direction ``d = x_mix - x``, globalized by the
  shared Wolfe line search, with a fallback to ``-P g`` (plus a history
  restart) whenever ``d`` is not a descent direction.

* ``aap`` / ``paap`` (:class:`AlternatingAndersonPicard`) — the AAP(m) method
  of Feng, Laiu & Strohmer (2024), arXiv:2407.10472, Algorithm 2.1: per global
  iteration, ``m`` Picard steps of ``G``, one Anderson mixing step over the
  ``m + 1`` cycle points, restart. No line search.

Both share one mixing step (:func:`_mixed_step`). With history differences
``S = [x^{l+1} - x^l]``, ``Y = [f^{l+1} - f^l]`` and an anchor point ``a``::

    x_new = x^a + beta f^a + (S + beta Y) w,   w = argmin || f^a + Y w ||

which equals the paper's constrained form ``min ||sum_l a^l f^l|| s.t.
sum_l a^l = 1`` mixed with damping ``beta`` (eqs. (2.1)-(2.6)). The
constrained solution is anchor-independent; the paper anchors at the cycle
start (AAP convention), classical AA at the latest iterate.
"""
from __future__ import annotations

from typing import Any

import torch

from swit.solver.optim.base import IterState, LineSearchFailure, Optimizer, register
from swit.solver.optim.objective import NanCost

__all__ = [
    "AndersonAcceleration",
    "AlternatingAndersonPicard",
    "AA_OPTION_KEYS",
    "anderson_kwargs",
]

#: minimize()/driver options consumed by this module (all optional).
AA_OPTION_KEYS = frozenset(
    {"aa_memory", "aa_reg", "aa_damping", "aap_picard", "aap_step", "aap_guard"}
)


def anderson_kwargs(name: str, opts: dict[str, Any]) -> dict[str, Any]:
    """Constructor kwargs for the class registered under ``name`` ("aa"/"aap")."""
    kw: dict[str, Any] = dict(
        reg=float(opts.get("aa_reg", 1e-8)),
        damping=float(opts.get("aa_damping", 1.0)),
    )
    if name == "aa":
        kw["memory"] = int(opts.get("aa_memory", 5))
    else:  # aap
        kw["picard"] = int(opts.get("aap_picard", 5))
        kw["step"] = float(opts.get("aap_step", 1.0))
        kw["guard"] = bool(opts.get("aap_guard", True))
    return kw


# --------------------------------------------------------------------------- #
#  The Anderson mixing step
# --------------------------------------------------------------------------- #
def _mixed_step(
    xs: list[torch.Tensor],
    fs: list[torch.Tensor],
    *,
    anchor: int,
    damping: float,
    reg: float,
) -> tuple[torch.Tensor, bool]:
    """Anderson update relative to the anchor: ``x_new = xs[anchor] + step``.

    Solves ``w = argmin || f^a + Y w ||`` via the Tikhonov-regularized normal
    equations ``(Y^T Y + reg * max diag(Y^T Y) * I) w = -Y^T f^a`` (in float64
    — the system is tiny) and returns ``(beta f^a + (S + beta Y) w, ok)``;
    ``ok`` is False when the solve failed and the caller should fall back.
    A degenerate history (``Y = 0``) yields the plain damped residual.
    """
    S = torch.stack([xs[i + 1] - xs[i] for i in range(len(xs) - 1)], dim=1)
    Y = torch.stack([fs[i + 1] - fs[i] for i in range(len(fs) - 1)], dim=1)
    f_a = fs[anchor]

    A = (Y.T @ Y).double()
    diag_max = float(A.diagonal().abs().max())
    if not diag_max > 0.0:  # zero (or non-finite) differences: no mixing to do
        return f_a.mul(damping), bool(torch.isfinite(f_a).all())
    A = A + (reg * diag_max) * torch.eye(A.shape[0], device=A.device, dtype=A.dtype)
    try:
        w = torch.linalg.solve(A, (Y.T @ f_a).double()).neg().to(dtype=Y.dtype)
    except RuntimeError:
        return f_a.mul(damping), False
    if not bool(torch.isfinite(w).all()):
        return f_a.mul(damping), False
    step = damping * f_a + (S + damping * Y) @ w
    return step, bool(torch.isfinite(step).all())


# --------------------------------------------------------------------------- #
#  aa / paa — safeguarded Anderson acceleration as a direction method
# --------------------------------------------------------------------------- #
@register("aa")
class AndersonAcceleration(Optimizer):
    """Safeguarded Anderson acceleration (methods ``aa`` / ``paa``).

    Mixes the last ``memory + 1`` accepted iterates (anchored at the latest,
    the classical AA convention); the history restarts whenever the mixed
    direction fails the descent check.

    Parameters
    ----------
    memory : int
        Difference pairs retained (mixes ``memory + 1`` iterates).
    reg : float
        Relative Tikhonov regularization of the mixing solve.
    damping : float
        Mixing damping ``beta``.
    """

    def __init__(
        self, *, memory: int = 5, reg: float = 1e-8, damping: float = 1.0, **kw
    ) -> None:
        super().__init__(**kw)
        if memory < 1:
            raise ValueError(f"aa_memory must be >= 1, got {memory}")
        self.memory = memory
        self.reg = reg
        self.damping = damping
        self._xs: list[torch.Tensor] = []
        self._fs: list[torch.Tensor] = []

    def _residual(self, g: torch.Tensor) -> torch.Tensor:
        """Fixed-point residual of the gradient map: ``f = -P g``."""
        return self.precond(g).mul(-1.0)

    def _init_direction(self, objective, x, g):
        r = self._residual(g)
        self._xs = [x.clone()]
        self._fs = [r.clone()]
        return r

    def _advance_direction(self, objective, x, g):
        r = self._residual(g)
        self._xs.append(x.clone())
        self._fs.append(r.clone())
        if len(self._xs) > self.memory + 1:
            self._xs.pop(0)
            self._fs.pop(0)
        d, ok = _mixed_step(
            self._xs, self._fs, anchor=-1, damping=self.damping, reg=self.reg
        )
        if not ok or float(torch.dot(d, g)) >= 0.0:
            # Not a descent direction: restart the history, take the residual.
            self._xs = [x.clone()]
            self._fs = [r.clone()]
            d = r.clone()
        return d


# --------------------------------------------------------------------------- #
#  aap / paap — Alternating Anderson-Picard (Algorithm 2.1 of the paper)
# --------------------------------------------------------------------------- #
@register("aap")
class AlternatingAndersonPicard(Optimizer):
    """Alternating Anderson-Picard, AAP(m) (methods ``aap`` / ``paap``).

    Algorithm 2.1 of arXiv:2407.10472 applied to the Picard map
    ``G(x) = x - step * P g(x)``: ``m`` Picard iterations (projected when
    bounds are active), one Anderson step anchored at the cycle start with
    damping ``beta`` (eqs. (2.2)/(2.5)), then restart. Costs ``m + 1``
    evaluations per global iteration (reported in the ``ls`` column).

    Safeguards beyond the paper (``guard=True``): a NaN Picard step truncates
    the cycle; the better of {mixed point, best Picard point} is accepted; a
    cycle with no decrease stops the run cleanly on the last accepted iterate
    (reported as ``linesearch_failed``). The driver's calibration makes one
    unit Picard step move the model by at most ``grad_scale`` — if AAP stops
    immediately, lower ``step`` or ``grad_scale`` so the Picard map is closer
    to contractive.

    Parameters
    ----------
    picard : int
        ``m``, Picard iterations per global iteration.
    step : float
        Picard step length (in calibrated objective units).
    guard : bool
        Enable the safeguards above.
    reg : float
        Relative Tikhonov regularization of the mixing solve.
    damping : float
        AA damping ``beta_t``; ``1.0`` is undamped.
    """

    def __init__(
        self,
        *,
        picard: int = 5,
        step: float = 1.0,
        guard: bool = True,
        reg: float = 1e-8,
        damping: float = 1.0,
        **kw,
    ) -> None:
        super().__init__(**kw)
        if picard < 1:
            raise ValueError(f"aap_picard must be >= 1, got {picard}")
        self.picard = picard
        self.step = step
        self.guard = guard
        self.reg = reg
        self.damping = damping

    def _residual(self, g: torch.Tensor) -> torch.Tensor:
        return self.precond(g).mul(-self.step)

    def _project(self, x: torch.Tensor) -> torch.Tensor:
        return x if self.project is None else self.project(x)

    def iterations(self, objective, x0: torch.Tensor):
        """Yield one :class:`IterState` per accepted *global* AAP iteration."""
        x = self._project(x0.detach().reshape(-1).clone())
        f, g = objective(x)
        yield IterState(x.clone(), f, g.clone(), 0)

        for t in range(1, self.max_iter + 1):
            # -- step 1: m Picard iterations ---------------------------------
            xs = [x.clone()]
            vals = [f]
            grads = [g.clone()]
            fs = [self._residual(g)]
            n_evals = 0
            for _ in range(self.picard):
                x_new = self._project(xs[-1] + fs[-1])
                try:
                    f_new, g_new = objective(x_new)
                except NanCost:
                    if not self.guard:
                        raise
                    break  # truncate the cycle at the points collected
                n_evals += 1
                xs.append(x_new)
                vals.append(f_new)
                grads.append(g_new)
                fs.append(self._residual(g_new))

            # -- step 2: one Anderson mixing step, anchored at x^0 -----------
            accepted = None
            if len(xs) >= 2:
                step, ok = _mixed_step(
                    xs, fs, anchor=0, damping=self.damping, reg=self.reg
                )
                if ok:
                    x_mix = self._project(xs[0] + step)
                    try:
                        f_mix, g_mix = objective(x_mix)
                        n_evals += 1
                        accepted = (x_mix, f_mix, g_mix)
                    except NanCost:
                        if not self.guard:
                            raise
            if self.guard:
                # Take the better of {mixed point, best Picard point}; stop
                # cleanly when the whole cycle failed to decrease the objective.
                best = min(range(1, len(xs)), default=None, key=vals.__getitem__)
                if best is not None and (accepted is None or vals[best] < accepted[1]):
                    accepted = (xs[best], vals[best], grads[best])
                if accepted is None or accepted[1] >= vals[0]:
                    raise LineSearchFailure(
                        IterState(x.clone(), f, g.clone(), t - 1, self.damping, n_evals)
                    )
            elif accepted is None:  # guard off and the mixing solve failed
                raise LineSearchFailure(
                    IterState(x.clone(), f, g.clone(), t - 1, self.damping, n_evals)
                )

            # -- step 3: yield iterate t; history restarts implicitly --------
            x, f, g = accepted
            yield IterState(x.clone(), f, g.clone(), t, self.damping, n_evals)

    # Never reached (iterations() is overridden); provided so the class is
    # concrete.
    def _init_direction(self, objective, x, g):  # pragma: no cover
        return self._residual(g)

    def _advance_direction(self, objective, x, g):  # pragma: no cover
        return self._residual(g)
