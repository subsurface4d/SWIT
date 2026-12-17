"""Gradient-based optimizers.

Four classes, each covering an unpreconditioned and a preconditioned variant
through the ``precond`` argument:

* :class:`SteepestDescent`  — steepest descent, ``d = -P g``.
* :class:`NonlinearCG`      — nonlinear conjugate gradient (Dai-Yuan or
  Polak-Ribiere update).
* :class:`LBFGS`            — limited-memory BFGS.
* :class:`TruncatedNewton`  — matrix-free (truncated) Newton with an inner CG.

Each class supplies only :meth:`_init_direction` (the first search direction)
and :meth:`_advance_direction` (fold the accepted iterate, return the next
direction); the shared iteration loop lives in :class:`~swit.solver.optim.base.Optimizer`.
"""
from __future__ import annotations

import math

import torch

from swit.solver.optim.base import Optimizer, register
from swit.solver.optim.history import LBFGSHistory

__all__ = ["SteepestDescent", "NonlinearCG", "LBFGS", "TruncatedNewton"]

#: Golden-ratio exponent in the Eisenstat-Walker forcing-term safeguard.
_GOLDEN = (1.0 + math.sqrt(5.0)) / 2.0


@register("sd")
class SteepestDescent(Optimizer):
    """Steepest descent, ``d = -P g`` (stateless)."""

    def _init_direction(self, objective, x, g):
        return self.precond(g).mul(-1.0)

    def _advance_direction(self, objective, x, g):
        return self.precond(g).mul(-1.0)


@register("nlcg")
class NonlinearCG(Optimizer):
    r"""Nonlinear conjugate gradient, ``d_k = -P g_k + beta_k d_{k-1}``.

    The conjugacy coefficient ``beta`` is either the Dai-Yuan formula
    ``<g_k, P g_k> / <y_k, d_{k-1}>`` (reset to 0 when ``|beta| >= 1e5``) or the
    Polak-Ribiere+ formula ``max(0, <P g_k, y_k> / <P g_{k-1}, g_{k-1}>)``, where
    ``y_k = g_k - g_{k-1}``. Both reduce to their classical unpreconditioned
    forms when ``P = I``.

    Parameters
    ----------
    beta_method : {"dai_yuan", "polak_ribiere"}
        Conjugacy update (default ``"dai_yuan"``).
    """

    def __init__(self, *, beta_method: str = "dai_yuan", **kw) -> None:
        super().__init__(**kw)
        self.beta_method = str(beta_method).lower()
        if self.beta_method not in ("dai_yuan", "polak_ribiere"):
            raise ValueError(
                f"beta_method must be 'dai_yuan' or 'polak_ribiere', got {beta_method!r}"
            )
        self._grad_prev: torch.Tensor | None = None
        self._grad_preco_prev: torch.Tensor | None = None
        self._descent: torch.Tensor | None = None

    def _init_direction(self, objective, x, g):
        gp = self.precond(g)
        self._descent = gp.mul(-1.0)
        self._grad_prev = g.clone()
        self._grad_preco_prev = gp.clone()
        return self._descent

    def _advance_direction(self, objective, x, g):
        gp = self.precond(g)
        descent_prev = self._descent
        y = g - self._grad_prev
        if self.beta_method == "polak_ribiere":
            den = torch.dot(self._grad_preco_prev, self._grad_prev)
            beta = (torch.dot(gp, y) / den) if float(den) != 0.0 else 0.0
            if float(beta) < 0.0:
                beta = 0.0
        else:  # dai_yuan
            den = torch.dot(y, descent_prev)
            beta = (torch.dot(g, gp) / den) if float(den) != 0.0 else 0.0
            if abs(float(beta)) >= 1e5:
                beta = 0.0
        self._descent = gp.mul(-1.0) + beta * descent_prev
        self._grad_prev = g.clone()
        self._grad_preco_prev = gp.clone()
        return self._descent


@register("lbfgs")
class LBFGS(Optimizer):
    """Limited-memory BFGS; a non-identity ``precond`` gives preconditioned L-BFGS.

    Parameters
    ----------
    memory : int
        Number of curvature pairs retained by the two-loop recursion.
    """

    def __init__(self, *, memory: int = 5, **kw) -> None:
        super().__init__(**kw)
        self.memory = memory
        self._history: LBFGSHistory | None = None

    def _init_direction(self, objective, x, g):
        self._history = LBFGSHistory(x.numel(), self.memory, x.device, x.dtype)
        self._history.record_initial(x, g)
        return self.precond(g).mul(-1.0)

    def _advance_direction(self, objective, x, g):
        return self._history.update_and_direction(x, g, self.precond)


@register("trn")
class TruncatedNewton(Optimizer):
    r"""Matrix-free (truncated) Newton; a non-identity ``precond`` preconditions it.

    Each outer step solves the Newton system ``H p = -g`` approximately with an
    inner (preconditioned) conjugate-gradient loop that obtains Hessian-vector
    products from ``objective.hvp``. The inner loop stops on negative curvature,
    when ``||r|| <= eta ||g||``, or after ``max_cg`` iterations; the forcing term
    ``eta`` follows the Eisenstat-Walker rule.

    Parameters
    ----------
    max_cg : int
        Maximum inner conjugate-gradient iterations per outer step.
    """

    def __init__(self, *, max_cg: int = 5, **kw) -> None:
        super().__init__(**kw)
        self.max_cg = max_cg
        self._eta: float = 0.9
        self._norm_grad: torch.Tensor | None = None
        self._residual: torch.Tensor | None = None

    def _init_direction(self, objective, x, g):
        self._eta = 0.9
        self._norm_grad = torch.linalg.vector_norm(g)
        descent, self._residual = self._inner_cg(objective, x, g, self._eta, self._norm_grad)
        return descent

    def _advance_direction(self, objective, x, g):
        norm_grad_m1 = self._norm_grad
        self._norm_grad = torch.linalg.vector_norm(g)
        self._eta = self._forcing_term(self._eta, g, self._residual, norm_grad_m1)
        descent, self._residual = self._inner_cg(objective, x, g, self._eta, self._norm_grad)
        return descent

    # -- inner solve ---------------------------------------------------------
    def _rTr(self, residual, residual_preco):
        """The CG inner product ``<r, P r>`` (``||r||^2`` when unpreconditioned)."""
        if self.identity_precond:
            nr = torch.linalg.vector_norm(residual)
            return nr * nr
        return torch.dot(residual, residual_preco)

    def _inner_cg(self, objective, x, grad, eta, norm_grad):
        """Solve ``H p = -g`` approximately; return ``(descent, final_residual)``."""
        residual = grad.clone()
        residual_preco = self.precond(residual)
        d = residual_preco.mul(-1.0)
        descent = torch.zeros_like(grad)
        cpt = 0
        while True:
            Hd = objective.hvp(x, d)
            dHd = torch.dot(d, Hd)
            if float(dHd) <= 0.0:
                # Negative (or zero) curvature: take the current direction on the
                # very first inner iteration, otherwise keep the accumulated step.
                if cpt == 0:
                    descent = d.clone()
                break
            rTr = self._rTr(residual, residual_preco)
            alpha = rTr / dHd
            descent = descent + alpha * d
            residual = residual + alpha * Hd
            residual_preco = self.precond(residual)
            beta = self._rTr(residual, residual_preco) / rTr
            d = beta * d - residual_preco
            cpt += 1
            norm_residual = torch.linalg.vector_norm(residual)
            if bool(norm_residual <= eta * norm_grad) or (cpt >= self.max_cg):
                break
        return descent, residual

    def _forcing_term(self, eta: float, grad, residual, norm_grad_m1) -> float:
        """Eisenstat-Walker forcing term ``eta`` for the next inner solve."""
        eta_save = float(eta)
        eisenvect = grad - residual
        eta = float(torch.linalg.vector_norm(eisenvect) / norm_grad_m1)
        eta_save_power = eta_save ** _GOLDEN
        if eta_save_power > 0.1:
            eta = max(eta, eta_save_power)
        if eta > 1.0:
            eta = 0.9
        return eta

