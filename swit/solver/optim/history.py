"""L-BFGS limited-memory history.

Owns the ``(s, y)`` memory and the two-loop recursion. The two-loop recursion applies a
preconditioner to the intermediate vector between its loops, so the same code
serves both unpreconditioned L-BFGS (``P = I``) and preconditioned L-BFGS.

Storage layout: columns ``0 .. active-1`` of ``sk``/``yk`` hold difference
pairs; the most recently written column holds a raw ``(x, g)`` anchor that is
differenced into a pair on the next accepted step.
"""
from __future__ import annotations

import torch

from swit.core import runtime

__all__ = ["LBFGSHistory"]

#: Relative curvature floor for accepting an ``(s, y)`` pair. A pair is stored
#: only when ``<s, y> > _CURV_EPS * ||s|| * ||y||``; smaller (or non-positive)
#: curvature would make ``rho`` blow up or turn the recursion into an ascent
#: direction, so such a pair is discarded.
_CURV_EPS = 1e-10


class LBFGSHistory:
    """Limited-memory ``(s, y)`` history and two-loop recursion.

    Parameters
    ----------
    n : int
        Model dimension.
    memory : int
        Number of curvature pairs to retain.
    device, dtype :
        Device and dtype for the history buffers.
    """

    def __init__(self, n: int, memory: int, device, dtype) -> None:
        self.l = memory
        self.sk = torch.zeros((n, memory), device=device, dtype=dtype)
        self.yk = torch.zeros((n, memory), device=device, dtype=dtype)
        self.cpt = 1  # number of stored anchors/pairs (1-based)

    # -- public API ----------------------------------------------------------
    def record_initial(self, x: torch.Tensor, g: torch.Tensor) -> None:
        """Store the initial ``(x0, g0)`` anchor (call once, before iterating)."""
        self._save(x, g)

    def update_and_direction(self, x: torch.Tensor, g: torch.Tensor, precond) -> torch.Tensor:
        """Fold the accepted ``(x, g)`` into the memory and return the new descent.

        A pair failing the curvature floor is discarded (its anchor is rebased)
        and the recursion runs over one pair fewer.
        """
        if self._pair_ok(x, g):
            self._update(x, g)
            d = self._two_loop(g, precond, npairs=None)
            self._save(x, g)
        else:
            self._skip(x, g)
            d = self._two_loop(g, precond, npairs=min(self.cpt, self.l) - 1)
        return d

    # -- internals -----------------------------------------------------------
    def _pair_ok(self, x: torch.Tensor, g: torch.Tensor) -> bool:
        """True when the prospective ``(s, y)`` pair has sufficient curvature."""
        ii = min(self.cpt, self.l) - 1
        s = x - self.sk[:, ii]
        y = g - self.yk[:, ii]
        sy = float(torch.dot(s, y))
        return sy > float(_CURV_EPS * torch.linalg.vector_norm(s) * torch.linalg.vector_norm(y))

    def _skip(self, x: torch.Tensor, g: torch.Tensor) -> None:
        """Discard a low-curvature pair by rebasing the anchor to ``(x, g)``."""
        runtime.logger.warning(
            "l-BFGS pair skipped: insufficient curvature <s, y> "
            "(line search accepted a non-Wolfe step)"
        )
        ii = min(self.cpt, self.l) - 1
        self.sk[:, ii].copy_(x)
        self.yk[:, ii].copy_(g)

    def _save(self, x: torch.Tensor, g: torch.Tensor) -> None:
        """Store ``(x, g)`` as the newest anchor, shifting the memory if full."""
        if self.cpt <= self.l:
            self.sk[:, self.cpt - 1].copy_(x)
            self.yk[:, self.cpt - 1].copy_(g)
        else:
            for j in range(self.l - 1):
                self.sk[:, j].copy_(self.sk[:, j + 1])
                self.yk[:, j].copy_(self.yk[:, j + 1])
            self.sk[:, self.l - 1].copy_(x)
            self.yk[:, self.l - 1].copy_(g)

    def _update(self, x: torch.Tensor, g: torch.Tensor) -> None:
        """Difference the newest anchor into an ``(s, y) = (x - x_anchor, g - g_anchor)`` pair."""
        if self.cpt <= self.l:
            ii = self.cpt - 1
            self.sk[:, ii].neg_().add_(x)
            self.yk[:, ii].neg_().add_(g)
            self.cpt += 1
        else:
            self.sk[:, self.l - 1].neg_().add_(x)
            self.yk[:, self.l - 1].neg_().add_(g)

    def _two_loop(self, grad: torch.Tensor, precond, npairs: int | None) -> torch.Tensor:
        """Two-loop recursion returning the descent ``-H grad``.

        ``precond`` is the initial inverse-Hessian map ``H0`` applied to the
        intermediate vector between the two loops; with ``P = I`` this is the
        classic recursion, otherwise the preconditioned form. Falls back to
        preconditioned steepest descent when there are no usable pairs or the
        newest pair is degenerate.
        """
        borne = (self.cpt - 1) if npairs is None else npairs
        q = grad.clone()
        if borne <= 0:
            return precond(q).mul(-1.0)

        if float(torch.linalg.vector_norm(self.sk[:, borne - 1])) == 0.0 or float(torch.linalg.vector_norm(self.yk[:, borne - 1])) == 0.0:
            return precond(grad).mul(-1.0)

        alpha = torch.zeros(self.cpt, device=grad.device, dtype=grad.dtype)
        rho = torch.zeros(self.cpt, device=grad.device, dtype=grad.dtype)
        for i in range(borne):
            ii = borne - i - 1
            rho[ii] = 1.0 / torch.dot(self.yk[:, ii], self.sk[:, ii])
            alpha[ii] = rho[ii] * torch.dot(self.sk[:, ii], q)
            q.add_(self.yk[:, ii], alpha=-alpha[ii])

        q = precond(q)  # H0 (= gamma * P below) applied between the loops

        gamma_num = torch.dot(self.sk[:, borne - 1], self.yk[:, borne - 1])
        gamma_den = torch.linalg.vector_norm(self.yk[:, borne - 1])
        gamma = gamma_num / (gamma_den * gamma_den)
        descent = q.mul(gamma)

        for i in range(borne):
            beta = rho[i] * torch.dot(self.yk[:, i], descent)
            descent.add_(self.sk[:, i], alpha=(alpha[i] - beta))
        descent.mul_(-1.0)
        return descent
