r"""Batched mode extraction: bracket, bisect, then differentiate implicitly.

Two ideas replace the sequential root *tracking* of surf96/disba.

**Find every mode at once.** The dispersion function is evaluated on a dense
phase-velocity grid for all periods (and all models in a batch) in a single
vectorised call.  Sign changes are counted with a ``cumsum``, and because that
count is non-decreasing the k-th mode is a ``searchsorted`` rather than a
continuation from the previous period.  Nothing is data-dependent, nothing is
sequential across periods, and a missing higher mode is a boolean in a mask
instead of an exception — which is what makes the whole solve one static graph
that ``torch.compile`` and a GPU can chew on.  Mode ordering is a physical fact,
not a heuristic: at fixed frequency the k-th sign change in ascending ``c`` *is*
mode k, for both Rayleigh and Love.

**Never differentiate the solver.** Bisection runs under ``no_grad``; the
converged root is re-attached to the tape by a value/gradient split,

.. math::  c = \underbrace{(c^\ast - \Delta)}_{\text{value}}
              \;-\;
              \underbrace{\frac{F - F.\mathrm{detach}()}{\partial_c F}}
              _{\text{gradient}},

where :math:`\Delta` is a Newton polish capped at the bisection bracket.  The
second term contributes nothing to the value and exactly the implicit-function
derivative :math:`\partial c/\partial\theta = -\partial_\theta F/\partial_c F`
to the tape, in which the arbitrary positive scaling of ``F`` cancels
identically.  One extra kernel evaluation buys exact gradients with respect to
*every* model parameter — thickness included — replacing the
``2 * nlayer * len(grad_fields)`` forward solves of the finite-difference
Jacobian it supersedes, and costing the same whether one parameter or ten
thousand are free.

Capping the polish is not cosmetic: near a double root — two modes osculating,
which is exactly what a low-velocity zone produces — :math:`\partial_c F` is
small and an uncapped Newton step throws the answer clean out of the bracket
that bisection had already proved contains it.

References
----------
Krantz, S. G., & Parks, H. R. (2013). The Implicit Function Theorem. Birkhauser.
Amos, B., & Kolter, J. Z. (2017). OptNet: differentiable optimization as a
layer in neural networks. ICML.
"""

from __future__ import annotations

from collections.abc import Callable

import torch

__all__ = ["bracket_modes", "implicit_refine", "partials"]


def bracket_modes(
    fn: Callable[[torch.Tensor], torch.Tensor],
    c_lo: torch.Tensor,
    c_hi: torch.Tensor,
    modes: torch.Tensor,
    *,
    nc: int,
    iters: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Locate and bisect the requested modes on a dense phase-velocity grid.

    Parameters
    ----------
    fn : callable
        ``fn(c) -> F`` with ``c`` of shape ``(*S, n)`` and ``F`` the same shape;
        ``*S`` carries the batch and period axes.
    c_lo, c_hi : torch.Tensor
        Inclusive search bounds of shape ``(*S, 1)``.
    modes : torch.Tensor
        1-D int64 tensor of mode indices (0 = fundamental).
    nc : int
        Number of grid points.  The spacing sets the smallest resolvable mode
        separation.
    iters : int
        Bisection steps; the bracket shrinks by ``2 ** -iters``.

    Returns
    -------
    tuple of torch.Tensor
        ``(c, valid, bracket)`` of shape ``(*S, nmode)``: the bisected roots, a
        mask that is ``False`` where the mode does not exist in the interval,
        and the final bracket width (the natural cap for a Newton polish).
    """
    dtype, device = c_lo.dtype, c_lo.device
    t = torch.linspace(0.0, 1.0, nc, dtype=dtype, device=device)
    # Geometric, not uniform: the interval spans a decade and a half for
    # realistic models (soft marine mud under fast basement), and a uniform grid
    # then resolves the slow end -- where the fundamental lives and where modes
    # crowd -- far worse than the fast end.  Constant dc/c spends points where
    # they matter.
    grid = c_lo * torch.exp(torch.log(c_hi / c_lo) * t)  # (*S, nc)

    with torch.no_grad():
        f = fn(grid)
        change = (f[..., :-1] * f[..., 1:]) < 0.0  # (*S, nc-1)
        rank = torch.cumsum(change.to(torch.int64), dim=-1)  # non-decreasing
        want = (modes + 1).expand(*rank.shape[:-1], modes.numel())
        idx = torch.searchsorted(rank.contiguous(), want.contiguous())
        valid = idx < (nc - 1)
        idx = idx.clamp(max=nc - 2)

        gather = lambda src, i: torch.gather(  # noqa: E731
            src.unsqueeze(-2).expand(*idx.shape, src.shape[-1]), -1, i.unsqueeze(-1)
        )[..., 0]
        a, b = gather(grid, idx), gather(grid, idx + 1)
        fa = gather(f, idx)
        for _ in range(iters):
            mid = 0.5 * (a + b)
            fm = fn(mid)
            same = (fm * fa) > 0.0
            a = torch.where(same, mid, a)
            fa = torch.where(same, fm, fa)
            b = torch.where(same, b, mid)
    return 0.5 * (a + b), valid, (b - a).abs()


def _nonzero(x: torch.Tensor) -> torch.Tensor:
    """Replace exact zeros by the smallest normal of the dtype, keeping sign."""
    tiny = torch.finfo(x.dtype).tiny
    return torch.where(x.abs() > tiny, x, torch.full_like(x, tiny))


def implicit_refine(
    fn: Callable[[torch.Tensor], torch.Tensor],
    c_star: torch.Tensor,
    cap: torch.Tensor,
) -> torch.Tensor:
    """Re-attach a converged root to the autograd tape, exactly.

    Parameters
    ----------
    fn : callable
        ``fn(c) -> F``, differentiable in the model parameters.
    c_star : torch.Tensor
        Converged root; detached internally.
    cap : torch.Tensor
        Maximum length of the Newton polish, normally the bisection bracket.

    Returns
    -------
    torch.Tensor
        Same shape as ``c_star``, differentiable in whatever ``fn`` closes over.
    """
    grad_on = torch.is_grad_enabled()
    with torch.enable_grad():
        c_var = c_star.detach().requires_grad_(True)
        f = fn(c_var)
        (dfdc,) = torch.autograd.grad(
            f, c_var, torch.ones_like(f), create_graph=False, retain_graph=True
        )
        slope = _nonzero(dfdc.detach())
        step = torch.clamp(f.detach() / slope, min=-cap, max=cap)
        # First term carries the value, second the gradient; dc/dc_var is
        # identically zero, so c_var contributes no spurious path.
        out = (c_var - step) - (f - f.detach()) / slope
    return out if grad_on else out.detach()


def partials(
    fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    c: torch.Tensor,
    period: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    r"""Elementwise :math:`(\partial_c F, \partial_T F)` at ``(c, T)``.

    Taken with ``create_graph`` whenever the inputs require grad, so the group
    velocity built from their ratio stays differentiable in the model: the
    common (detached) scaling of ``F`` cancels in :math:`-F_{,T}/F_{,c}` and in
    every derivative of that ratio, making the result exact rather than a finite
    difference of two nearby phase-velocity solves.

    Parameters
    ----------
    fn : callable
        ``fn(c, period) -> F``, elementwise in its two arguments.
    c, period : torch.Tensor
        Broadcast-compatible tensors of the same shape.

    Returns
    -------
    tuple of torch.Tensor
        ``(dF/dc, dF/dT)``, both shaped like ``c``.
    """
    create = bool(c.requires_grad or period.requires_grad)
    with torch.enable_grad():
        dc = torch.zeros_like(c, requires_grad=True)
        dt = torch.zeros_like(period, requires_grad=True)
        f = fn(c + dc, period + dt)
        f_c, f_t = torch.autograd.grad(
            f, (dc, dt), torch.ones_like(f), create_graph=create, retain_graph=True
        )
    return f_c, f_t
