"""Line search and box projection.

A stateless Wolfe-condition bracketing line search and a box projection with
cubic-smoothstep tapering, both plain callables the optimizers compose. The
previous step length is passed in as ``alpha_init`` and returned as
``result.alpha`` rather than stored on the optimizer, so the line search holds
no per-run state.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch

from swit.core import runtime
from swit.solver.optim.objective import NanCost

__all__ = ["LineSearchResult", "WolfeLineSearch", "BoxProjection"]


@dataclass
class LineSearchResult:
    """Outcome of one line search.

    Attributes
    ----------
    x, f, g : torch.Tensor, float, torch.Tensor
        The accepted point and its value/gradient (on failure, the point passed
        in unchanged).
    alpha : float
        Step length in effect (reused to seed the next search).
    n_evals : int
        Objective evaluations spent.
    success : bool
        True on acceptance, False if no acceptable step was found within the
        trial budget.
    """

    x: torch.Tensor
    f: float
    g: torch.Tensor
    alpha: float
    n_evals: int
    success: bool


class WolfeLineSearch:
    """Bracketing line search enforcing the (weak) Wolfe conditions.

    Starting from ``x`` along a descent direction ``d``, trial steps are
    generated as ``x + alpha * d``. A step is accepted when it satisfies both the
    sufficient-decrease (Armijo) condition ``f(x + alpha d) <= f(x) + m1 alpha
    g.d`` and the curvature condition ``g(x + alpha d).d >= m2 g.d``. When only
    sufficient decrease fails, the step is contracted by bisection against the
    current bracket; when only curvature fails, the step is expanded by
    ``mult_factor`` (or bisected once a right bracket exists). If the trial
    budget ``max_trials`` is exhausted, the last trial is accepted when it still
    decreased the objective, otherwise the search reports failure.

    Parameters
    ----------
    m1, m2 : float
        Sufficient-decrease and curvature constants (``1e-4`` and ``0.9``).
    mult_factor : float
        Bracket-expansion factor used when no right bracket exists yet.
    max_trials : int
        Maximum number of step-length updates before reporting failure.
    debug : bool
        Emit per-branch diagnostics through the swit logger.
    """

    def __init__(
        self,
        m1: float = 1e-4,
        m2: float = 0.9,
        mult_factor: float = 2.0,
        max_trials: int = 6,
        debug: bool = False,
    ) -> None:
        self.m1 = m1
        self.m2 = m2
        self.mult_factor = mult_factor
        self.max_trials = max_trials
        self.debug = debug

    def __call__(
        self,
        objective,
        xk: torch.Tensor,
        fk: float,
        gk: torch.Tensor,
        descent: torch.Tensor,
        alpha_init: float,
        project=None,
    ) -> LineSearchResult:
        """Search along ``descent`` from ``xk``.

        Parameters
        ----------
        objective : callable
            ``objective(x) -> (f, g)`` evaluating the objective at a trial point.
        xk, fk, gk : torch.Tensor, float, torch.Tensor
            Current point and its value/gradient.
        descent : torch.Tensor
            Search direction (expected to be a descent direction).
        alpha_init : float
            Initial trial step (typically the previously accepted step length).
        project : callable, optional
            Maps each trial point onto the feasible box, or None.
        """
        q0 = float(torch.dot(gk, descent))
        if q0 >= 0.0:
            runtime.logger.warning(
                "line search started with a non-descent direction "
                "(q0=%.3e >= 0) — expect a line-search failure",
                q0,
            )

        alpha = float(alpha_init)
        alpha_L = 0.0
        alpha_R = 0.0
        cpt = 0

        def trial(a: float) -> torch.Tensor:
            x = xk.clone()
            x.add_(descent, alpha=a)
            return project(x) if project is not None else x

        def evaluate(x: torch.Tensor):
            # A NaN cost at a trial point means the step overshot (unstable
            # propagation): treat it as insufficient decrease and contract.
            try:
                return objective(x)
            except NanCost:
                return math.inf, torch.zeros_like(gk)

        x = trial(alpha)
        f, g = evaluate(x)
        n = 1

        while True:
            if cpt >= self.max_trials and f < fk:
                # Trial budget exhausted but the point still decreased the
                # objective — accept it.
                x = trial(alpha)
                return LineSearchResult(x, f, g, alpha, n, True)
            if cpt >= self.max_trials:
                return LineSearchResult(xk, fk, gk, alpha, n, False)

            q = float(torch.dot(g, descent))
            armijo = fk + self.m1 * alpha * q0
            if (f <= armijo) and (q >= self.m2 * q0):
                x = trial(alpha)
                return LineSearchResult(x, f, g, alpha, n, True)
            elif f > armijo:
                # Insufficient decrease: contract against a right bracket.
                alpha_R = alpha
                alpha = (alpha_L + alpha_R) / 2.0
                cpt += 1
            else:
                # Decrease OK, curvature fails: expand (or bisect a bracket).
                alpha_L = alpha
                if alpha_R != 0.0:
                    alpha = (alpha_L + alpha_R) / 2.0
                else:
                    alpha = self.mult_factor * alpha
                cpt += 1

            x = trial(alpha)
            f, g = evaluate(x)
            n += 1


class BoxProjection:
    """Project onto ``[lb, ub]`` with cubic-smoothstep tapering near the bounds.

    For strictly positive bounds, values within a taper band of width
    ``threshold * bound.min()`` are eased toward the bound with a cubic
    smoothstep before a final hard clamp; if either bound has a non-positive
    entry the band degenerates and the projection is a plain clamp. Every output
    entry lies in ``[lb, ub]``.

    Parameters
    ----------
    lb, ub : torch.Tensor
        Lower and upper bounds; flattened on construction.
    threshold : float
        Relative taper-band width.
    """

    def __init__(self, lb: torch.Tensor, ub: torch.Tensor, threshold: float = 0.005) -> None:
        self.lb = torch.as_tensor(lb).reshape(-1)
        self.ub = torch.as_tensor(ub).reshape(-1)
        self.threshold = threshold
        if torch.any(self.lb > self.ub):
            raise ValueError("lb must be <= ub")

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        lb, ub, threshold = self.lb, self.ub, self.threshold
        if lb.device != x.device:
            self.lb = lb = lb.to(x.device)
        if ub.device != x.device:
            self.ub = ub = ub.to(x.device)

        if lb.min() <= 0 or ub.min() <= 0:
            x.clamp_(min=lb, max=ub)
            return x

        threshold_lb = lb.min() * threshold
        mask_lower = (x >= lb) & (x < (lb + threshold_lb))
        if torch.any(mask_lower):
            t = (x[mask_lower] - lb[mask_lower]) / threshold_lb
            taper = 3 * t**2 - 2 * t**3
            x[mask_lower] = lb[mask_lower] + taper * threshold_lb

        mask_hard_lower = x < lb
        if torch.any(mask_hard_lower):
            x[mask_hard_lower] = lb[mask_hard_lower]

        threshold_up = ub.min() * threshold
        mask_upper = (x > (ub - threshold_up)) & (x <= ub)
        if torch.any(mask_upper):
            t = (x[mask_upper] - (ub[mask_upper] - threshold_up)) / threshold_up
            taper = 3 * t**2 - 2 * t**3
            x[mask_upper] = (ub[mask_upper] - threshold_up) + taper * threshold_up

        mask_hard_upper = x > ub
        if torch.any(mask_hard_upper):
            x[mask_hard_upper] = ub[mask_hard_upper]

        x.clamp_(min=lb, max=ub)
        return x
