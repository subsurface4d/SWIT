r"""Eikonal kernels: factored Godunov relaxation and its implicit adjoint.

Everything here is a plain function on plain tensors. One implementation serves
2-D and 3-D — the dimension is read off the tensor rank, never branched on —
and every kernel is batched over sources on a leading axis. The propagator in
:mod:`~swit.physics.eikonal.propagator` owns the spaces, geometry, and options;
this module owns the numerics.

The scheme
----------
The first-arrival field solves $|\nabla T| = s$ with $T(x_{\mathrm{src}}) = 0$,
discretized with the first-order Godunov (Rouy-Tourin) upwind stencil

$$\sum_{k} \max\!\left(D_k^- T,\; -D_k^+ T,\; 0\right)^2 = s^2 .$$

Node-wise this is a scalar quadratic over a subset $A$ of the axes; the value is
the smallest root that does not undercut the upwind values it was built from,
minimized over every non-empty $A$ (3 subsets in 2-D, 7 in 3-D). One
:func:`local_update` call evaluates that cascade for every node of every shot at
once.

Two things make the result accurate rather than merely convergent.

**Analytic seeding.** A ball of radius ``seed_radius`` around the source is
initialized with the exact homogeneous solution $T_0 = s_0\,r$ from the
*fractional* source position and held as Dirichlet data. This removes the
$O(h)$ source-position quantization that nearest-node seeding (e.g.
``scikit-fmm``'s $\pm 1$ level-set trick) cannot avoid, and confines the $1/r$
gradient singularity to the seeded ball.

**Multiplicative factorization.** With ``factored=True`` the scheme writes
$T = T_0\,\tau$ and differences only the smooth factor $\tau$, taking
$\nabla T_0 = s_0 \hat r$ analytically:

$$\partial_k T \;\approx\; \tau\, g_k \;+\; T_0\,\sigma_k\,
  \frac{\tau - \tau_k^{\mathrm{up}}}{h_k},
  \qquad g_k = s_0\,\hat r_k ,$$

with $\sigma_k = \pm 1$ marking which side the upwind neighbour came from.
Substituting into the stencil leaves *the same* scalar quadratic — every term
is $(\alpha_k u + \beta_k)^2$ — so one solver serves both modes and only the
coefficient recipe differs (:func:`_coefficients_plain` versus
:func:`_coefficients_factored`). The payoff is that $\tau \equiv 1$ satisfies
the discrete equations **exactly** in a homogeneous medium at any grid spacing:
measured max relative error drops from 7.4e-2 (2-D) and 1.2e-1 (3-D) to 2.0e-14
and 1.8e-14 for an on-node source, and in general the error tracks the
*variation* of slowness rather than slowness itself. An off-node source leaves
a small near-source residual (4.1e-3 at ``seed_cells=2``, decaying with distance
and shrinking with a larger ball) along the ridge where one axis has no upwind
neighbour.

Traversal is Jacobi (one whole-grid pass per iteration — the fast-iterative
family): $O(1)$ kernel launches per pass, batched over shots, and friendly to
``torch.compile``. Information travels one cell per pass, so the pass count
scales with the grid diameter. Ordered (diagonal Gauss-Seidel) sweeping
converges in $2^{d}$ sweeps instead — measured at 2 sweeps for smooth models
and 8 for rough ones, against 39-69 Jacobi passes on a 41x41 grid, producing a
bitwise-equal field — but it needs $O(\sum_k n_k)$ *sequential* steps per sweep,
which trades whole-grid launches for thousands of thin ones.
:func:`relax_step` is the extension point: an ordered driver replaces that one
function and nothing else.

Gradients
---------
The forward runs under ``no_grad``; nothing is taped across iterations. Because
the converged field satisfies the fixed-point equation $T = G(T, s)$ with $G$ =
:func:`residual_step`, the implicit function theorem gives

$$\frac{dL}{ds} = \frac{\partial L}{\partial T}
  \left(I - \frac{\partial G}{\partial T}\right)^{-1}\frac{\partial G}{\partial s},$$

and $\lambda$ solving $\lambda = (\partial G/\partial T)^{\!\top}\lambda +
\partial L/\partial T$ is obtained by iterating that VJP. **Both VJPs come from
autograd** applied to :func:`residual_step` — no adjoint stencil is derived by
hand, so the gradient cannot drift out of step with the forward when the scheme
changes. $\partial G/\partial T$ is triangular in traveltime order, hence
nilpotent, so the series terminates exactly: there is no tolerance to tune, only
a cap.

``grad_mode="tape"`` computes the identical series by unrolling ``unroll``
differentiable :func:`residual_step` passes from the converged field under the
tape. It is mathematically equivalent (and cross-checked against ``"implicit"``
in the tests), simpler, and the required form for second derivatives
(Newton optimization and Laplace inference). The implicit backward rejects
``create_graph=True`` rather than silently returning incomplete Hessians.
The tape mode stores ``unroll`` fields per shot, so ``"implicit"`` remains
the default for first derivatives.

References
----------
Rouy & Tourin (1992), SIAM J. Numer. Anal. 29, 867 — Godunov upwind scheme.
Zhao (2005), Math. Comp. 74, 603 — fast sweeping method.
Fomel, Luo & Zhao (2009), J. Comput. Phys. 228, 6440 — factored eikonal.
Detrixhe, Gibou & Min (2013), J. Comput. Phys. 237, 46 — parallel sweeping.
Leung & Qian (2006), Commun. Math. Sci. 4, 249 — adjoint-state traveltime
tomography (the continuum limit of the adjoint computed here).
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Callable, Sequence
from typing import Any, NamedTuple

import torch

from swit.core import runtime

__all__ = [
    "GRAD_MODES",
    "SolverConfig",
    "SourceTerms",
    "default_max_iter",
    "local_update",
    "relax_step",
    "residual_step",
    "resolve_tolerance",
    "seed_radius_for",
    "solve_traveltime",
    "source_terms",
    "traveltime_field",
    "upper_bound",
]

#: Accepted ``grad_mode`` values (see the module docstring).
GRAD_MODES: tuple[str, ...] = ("implicit", "tape")

#: Guard for divisions whose result is masked out anyway.
_TINY = 1.0e-30

#: Convergence floor, in units of the dtype epsilon. The relaxation cannot
#: resolve a change smaller than round-off on the traveltime scale, so a
#: tolerance below this would spin to ``max_iter`` and warn — most visibly in
#: float32, where the float64 default of 1e-8 is simply unreachable.
_TOL_EPS_FLOOR = 32.0

#: Axis subsets of the Godunov cascade, largest first, cached per dimension.
_SUBSETS: dict[int, tuple[tuple[int, ...], ...]] = {
    dim: tuple(
        A for r in range(dim, 0, -1) for A in itertools.combinations(range(dim), r)
    )
    for dim in (1, 2, 3)
}


class SolverConfig(NamedTuple):
    """Everything the kernels need besides ``(T, s)``.

    Attributes
    ----------
    h : tuple of float
        Grid spacing per spatial axis, in meters.
    n : tuple of int
        Grid points per spatial axis. Its length is the dimensionality.
    src_pos : torch.Tensor
        Source positions ``(nsrc_sel, dim)`` in meters *relative to the grid
        origin*, so node ``i`` along axis ``k`` sits at ``i * h[k]``.
    src_idx, src_w : torch.Tensor
        Multilinear gather stencil for the source slowness ``s0``: flat node
        indices and weights, both ``(nsrc_sel, 2**dim)``. Sampling ``s`` through
        this stencil is what makes ``s0`` — and hence the seeded field ``T0`` —
        differentiable in the model, so the Dirichlet ball contributes to the
        gradient with no special-casing in the adjoint.
    seed_radius : float
        Dirichlet-ball radius in meters.
    factored : bool
        Use the multiplicative factorization (recommended; see the module
        docstring).
    big : float
        Rigorous upper bound on any traveltime in the domain, used both to
        initialize the unreached region and to pad out-of-domain neighbours. A
        finite sentinel rather than ``inf`` keeps every intermediate free of
        ``nan`` without a validity mask, and was verified to give
        bitwise-identical fields to the ``inf`` formulation. Quantized to a
        power of two by :func:`upper_bound` — see the note there.
    tol : float
        Convergence threshold on ``max|dT|``, relative to ``big``.
    max_iter : int
        Cap on relaxation passes.
    check_every : int
        Passes between convergence tests, in the forward relaxation and in the
        adjoint iteration alike. Each test costs one device-host sync, so this
        trades a few extra passes for far fewer stalls on an accelerator.
    max_adjoint_iter : int
        Cap on adjoint (Neumann) iterations.
    grad_mode : str
        One of :data:`GRAD_MODES`.
    unroll : int
        Differentiable passes for ``grad_mode="tape"``.
    """

    h: tuple[float, ...]
    n: tuple[int, ...]
    src_pos: torch.Tensor
    src_idx: torch.Tensor
    src_w: torch.Tensor
    seed_radius: float
    factored: bool
    big: float
    tol: float
    max_iter: int
    check_every: int
    max_adjoint_iter: int
    grad_mode: str
    unroll: int

    @property
    def dim(self) -> int:
        """Spatial dimensionality (2 or 3)."""
        return len(self.n)

    @property
    def tol_abs(self) -> float:
        """Absolute convergence threshold on ``max|dT|``, in seconds."""
        return self.tol * self.big


class SourceTerms(NamedTuple):
    r"""Source-derived fields shared by every relaxation pass.

    ``t0`` is the analytic homogeneous traveltime $s_0 r$, ``s0`` the
    multilinearly sampled (differentiable) slowness at the source, ``fixed`` the
    Dirichlet ball, and ``grad_t0`` the analytic $\nabla T_0$ per axis.

    ``grad_t0`` entries are kept in their *broadcast* shape — one axis is the
    grid, the rest are singletons — rather than expanded to full fields. They
    are only ever consumed by broadcasting arithmetic, so this costs nothing and
    saves ``dim`` full volumes per shot: in 3-D the difference between 2 and 5
    resident volumes per shot.
    """

    t0: torch.Tensor
    s0: torch.Tensor
    fixed: torch.Tensor
    grad_t0: tuple[torch.Tensor, ...]


# ---------------------------------------------------------------------------
# broadcasting / neighbour helpers
# ---------------------------------------------------------------------------
def _axis_view(vec: torch.Tensor, axis: int, dim: int) -> torch.Tensor:
    """Reshape a per-axis vector to broadcast over ``(batch, *grid)``."""
    shape = [1] * (dim + 1)
    shape[axis + 1] = vec.numel()
    return vec.view(shape)


def _batch_view(col: torch.Tensor, dim: int) -> torch.Tensor:
    """Reshape a per-source column to broadcast over ``(batch, *grid)``."""
    return col.view([-1] + [1] * dim)


def _shifted(t: torch.Tensor, axis: int, offset: int, fill: float) -> torch.Tensor:
    """``t[..., i + offset, ...]`` along spatial ``axis``, padded with ``fill``.

    ``t`` is ``(batch, *grid)``, so spatial axis ``k`` is tensor dim ``k + 1``.
    Padding with the finite ``big`` bound makes an out-of-domain neighbour lose
    its ``min`` unaided, which is why no validity mask appears downstream.
    """
    d = axis + 1
    n = t.shape[d]
    pad = torch.full_like(t.narrow(d, 0, 1), fill)
    if offset < 0:
        return torch.cat((pad, t.narrow(d, 0, n - 1)), dim=d)
    return torch.cat((t.narrow(d, 1, n - 1), pad), dim=d)


def _upwind(
    t: torch.Tensor, axis: int, big: float
) -> tuple[torch.Tensor, torch.Tensor]:
    """Upwind neighbour along ``axis`` and a mask of which side it came from.

    Returns ``(a_k, take_lo)``: the smaller of the two neighbours, and ``True``
    where that was the ``i-1`` side (so ``dT/dx_k > 0`` there).
    """
    lo = _shifted(t, axis, -1, big)
    hi = _shifted(t, axis, +1, big)
    take_lo = lo <= hi
    return torch.where(take_lo, lo, hi), take_lo


# ---------------------------------------------------------------------------
# stencil coefficients
# ---------------------------------------------------------------------------
class _Coefficients(NamedTuple):
    r"""Per-axis $(\alpha_k, \beta_k)$, the upwind values, and the rescaling.

    Both modes reduce the stencil to
    $\sum_{k \in A} (\alpha_k u + \beta_k)^2 = s^2$ with
    $T = \mathrm{scale} \cdot u$ (``scale = None`` meaning unity), which is why
    :func:`local_update` needs only one quadratic solver.
    """

    alpha: list[torch.Tensor]
    beta: list[torch.Tensor]
    upwind: list[torch.Tensor]
    scale: torch.Tensor | None


def _coefficients_plain(T: torch.Tensor, cfg: SolverConfig) -> _Coefficients:
    r"""Plain upwind coefficients: $\alpha_k = 1/h_k$, $\beta_k = -a_k/h_k$.

    The upwind side $\sigma_k$ cancels here ($\sigma_k^2 = 1$), so it is never
    formed and $\alpha_k$ stays a scalar.
    """
    alpha, beta, upwind = [], [], []
    for k in range(cfg.dim):
        a_k, _ = _upwind(T, k, cfg.big)
        inv_h = torch.full((), 1.0 / cfg.h[k], dtype=T.dtype, device=T.device)
        alpha.append(inv_h)
        beta.append(-a_k * inv_h)
        upwind.append(a_k)
    return _Coefficients(alpha, beta, upwind, None)


def _coefficients_factored(
    T: torch.Tensor, cfg: SolverConfig, src: SourceTerms
) -> _Coefficients:
    r"""Factored coefficients, differencing $\tau = T/T_0$ only.

    $\alpha_k = g_k + \sigma_k T_0/h_k$ and
    $\beta_k = -\sigma_k (T_0/h_k)\,\tau_k^{\mathrm{up}}$, with $g_k$ the
    analytic $\partial_k T_0$. The signed $\sigma_k T_0/h_k$ is formed directly
    rather than materializing a field of $\pm 1$ and multiplying.
    """
    alpha, beta, upwind = [], [], []
    t0 = src.t0
    for k in range(cfg.dim):
        a_k, take_lo = _upwind(T, k, cfg.big)
        t0_up = torch.where(
            take_lo,
            _shifted(t0, k, -1, cfg.big),
            _shifted(t0, k, +1, cfg.big),
        )
        tau_up = a_k / t0_up.clamp_min(_TINY)
        b_k = t0 * (1.0 / cfg.h[k])
        signed_b = torch.where(take_lo, b_k, -b_k)  # sigma_k * T0 / h_k
        alpha.append(src.grad_t0[k] + signed_b)
        beta.append(-signed_b * tau_up)
        upwind.append(a_k)
    return _Coefficients(alpha, beta, upwind, t0)


# ---------------------------------------------------------------------------
# the local Godunov solve
# ---------------------------------------------------------------------------
def local_update(
    T: torch.Tensor,
    s: torch.Tensor,
    cfg: SolverConfig,
    src: SourceTerms | None = None,
) -> torch.Tensor:
    r"""Godunov candidate for every node of every shot.

    Parameters
    ----------
    T : torch.Tensor
        Current traveltime field, ``(nsrc_sel, *n)``.
    s : torch.Tensor
        Slowness in s/m, ``(1, *n)`` (broadcast over shots) or
        ``(nsrc_sel, *n)``.
    cfg : SolverConfig
        Solver configuration.
    src : SourceTerms, optional
        Required when ``cfg.factored``; unused otherwise.

    Returns
    -------
    torch.Tensor
        Candidate field shaped like ``T``. Nodes for which no axis subset is
        admissible keep ``cfg.big``, so the caller's ``minimum`` leaves them
        alone.

    Notes
    -----
    For each subset $A$ the root of $\sum_A (\alpha_k u + \beta_k)^2 = s^2$ is

    $$u = \frac{-P + \sqrt{P^2 - WQ}}{W}, \quad
      W = \sum_A \alpha_k^2,\;
      P = \sum_A \alpha_k\beta_k,\;
      Q = \sum_A \beta_k^2 - s^2,$$

    accepted when the discriminant is non-negative *and* the resulting
    traveltime does not undercut any upwind value it used — the causality
    condition that makes the scheme upwind. The smallest accepted candidate
    wins.
    """
    if cfg.factored:
        if src is None:
            raise ValueError("local_update: factored mode requires SourceTerms")
        coef = _coefficients_factored(T, cfg, src)
    else:
        coef = _coefficients_plain(T, cfg)

    alpha, beta, upwind, scale = coef
    s_sq = s * s
    best = torch.full_like(T, cfg.big)

    for A in _SUBSETS[cfg.dim]:
        k0 = A[0]
        W = alpha[k0] * alpha[k0]
        P = alpha[k0] * beta[k0]
        Q = beta[k0] * beta[k0]
        for k in A[1:]:
            W = W + alpha[k] * alpha[k]
            P = P + alpha[k] * beta[k]
            Q = Q + beta[k] * beta[k]
        Q = Q - s_sq
        disc = P * P - W * Q
        # NaN-safe sqrt: at a degenerate/grazing subset ``disc`` can be exactly
        # zero (it is, identically, at the source node), where sqrt has an
        # infinite derivative. That subset is then either rejected by ``ok`` or
        # masked out by the Dirichlet ``where`` in :func:`residual_step`, so the
        # inf is multiplied by zero -> NaN leaks into the adjoint. Feed sqrt a
        # strictly positive argument where ``disc <= 0`` and select 0 there, so
        # the value is unchanged (sqrt(0) = 0) but the gradient stays finite.
        positive = disc > 0.0
        disc_safe = torch.where(positive, disc, torch.ones_like(disc))
        sqrt_disc = torch.where(positive, torch.sqrt(disc_safe), torch.zeros_like(disc))
        u = (-P + sqrt_disc) / W.clamp_min(_TINY)
        cand = u if scale is None else scale * u

        ok = (disc >= 0.0) & (W > _TINY)
        for k in A:
            ok = ok & (cand >= upwind[k])
        best = torch.where(ok, torch.minimum(best, cand), best)

    return best


# ---------------------------------------------------------------------------
# source terms
# ---------------------------------------------------------------------------
def source_terms(s: torch.Tensor, cfg: SolverConfig) -> SourceTerms:
    r"""Analytic seeding fields for every source in the batch.

    Cheap enough to rebuild inside :func:`residual_step` — which is what lets
    autograd see the ``s0`` dependence of the Dirichlet ball — and hoisted out
    of the relaxation loop by :func:`solve_traveltime`.

    $\partial_k T_0 = s_0 \hat r_k = s_0^2 (x_k - x_k^{\mathrm{src}}) / T_0$ is
    returned in broadcast shape; see :class:`SourceTerms`.
    """
    dim = cfg.dim
    device, dtype = s.device, s.dtype

    coords = [
        torch.arange(cfg.n[k], device=device, dtype=dtype) * cfg.h[k]
        for k in range(dim)
    ]
    offsets = [
        _axis_view(coords[k], k, dim) - _batch_view(cfg.src_pos[:, k], dim)
        for k in range(dim)
    ]
    r_sq = offsets[0] * offsets[0]
    for d_k in offsets[1:]:
        r_sq = r_sq + d_k * d_k
    r = torch.sqrt(r_sq)

    w = cfg.src_w.to(dtype)
    if s.shape[0] == 1:
        s0 = (s.reshape(-1)[cfg.src_idx] * w).sum(-1)
    else:
        s0 = (torch.gather(s.reshape(s.shape[0], -1), 1, cfg.src_idx) * w).sum(-1)
    s0 = _batch_view(s0, dim)

    t0 = s0 * r
    t0_safe = t0.clamp_min(_TINY)
    s0_sq = s0 * s0
    return SourceTerms(
        t0=t0,
        s0=s0,
        fixed=r <= cfg.seed_radius,
        grad_t0=tuple(s0_sq * d_k / t0_safe for d_k in offsets),
    )


# ---------------------------------------------------------------------------
# the two steps
# ---------------------------------------------------------------------------
def relax_step(
    T: torch.Tensor,
    s: torch.Tensor,
    cfg: SolverConfig,
    src: SourceTerms,
) -> torch.Tensor:
    """One monotone relaxation pass — the forward driver's inner loop.

    ``min(T, candidate)`` makes the iteration decrease monotonically from the
    ``big`` upper bound, which is what guarantees convergence to the viscosity
    solution. Never used under the tape: at the fixed point the ``minimum`` ties
    exactly, where torch would split the gradient between both branches;
    :func:`residual_step` is the differentiable form.

    This is the one function a different traversal (ordered/diagonal
    Gauss-Seidel, block sweeping) needs to replace, and the unit wrapped by
    ``torch.compile``.
    """
    cand = torch.minimum(T, local_update(T, s, cfg, src))
    return torch.where(src.fixed, src.t0, cand)


def residual_step(
    T: torch.Tensor,
    s: torch.Tensor,
    cfg: SolverConfig,
    src: SourceTerms | None = None,
) -> torch.Tensor:
    r"""The fixed-point map $G$: differentiable, and exact at convergence.

    Identical to :func:`relax_step` at the fixed point — where the Godunov
    equation holds with equality at every non-seeded node, verified to
    round-off in the reference checks — but without the ``minimum``, so its
    Jacobian is the clean $\partial\,\mathrm{cand}/\partial T$ the implicit
    differentiation needs.

    ``src`` is rebuilt from ``s`` when not supplied, so that autograd picks up
    the ``s0`` dependence of the seeded ball; pass it explicitly to share one
    set of source terms across repeated applications.
    """
    if src is None:
        src = source_terms(s, cfg)
    return torch.where(src.fixed, src.t0, local_update(T, s, cfg, src))


# ---------------------------------------------------------------------------
# forward driver
# ---------------------------------------------------------------------------
def solve_traveltime(
    s: torch.Tensor,
    cfg: SolverConfig,
    *,
    step: Callable[..., torch.Tensor] | None = None,
) -> tuple[torch.Tensor, int, float]:
    """Relax to the converged first-arrival field (no autograd tape).

    Parameters
    ----------
    s : torch.Tensor
        Slowness, ``(1, *n)`` or ``(nsrc_sel, *n)``.
    cfg : SolverConfig
        Solver configuration.
    step : callable, optional
        Replacement for :func:`relax_step` — where a ``torch.compile``d pass is
        injected.

    Returns
    -------
    T : torch.Tensor
        Converged field ``(nsrc_sel, *n)``.
    iters : int
        Passes performed.
    change : float
        Final ``max|dT|``, for the caller's non-convergence report.
    """
    step_fn = relax_step if step is None else step
    with torch.no_grad():
        src = source_terms(s, cfg)
        T = torch.where(src.fixed, src.t0, torch.full_like(src.t0, cfg.big))
        change = float("inf")
        iters = 0
        for it in range(1, cfg.max_iter + 1):
            T_new = step_fn(T, s, cfg, src)
            iters = it
            do_check = it % cfg.check_every == 0 or it == cfg.max_iter
            if do_check:
                change = float((T_new - T).abs().amax())
            T = T_new
            if do_check and change <= cfg.tol_abs:
                break
    return T, iters, change


def _warn_unconverged(cfg: SolverConfig, change: float) -> None:
    if change > cfg.tol_abs:
        runtime.logger.warning(
            "eikonal: relaxation stopped at max_iter=%d with max|dT|=%.3e > "
            "tolerance %.3e. Traveltimes may be inaccurate; raise "
            "options['max_iter'].",
            cfg.max_iter,
            change,
            cfg.tol_abs,
        )


# ---------------------------------------------------------------------------
# autograd
# ---------------------------------------------------------------------------
class _ImplicitEikonal(torch.autograd.Function):
    """Converged field with an implicitly differentiated backward.

    Forward: relax under ``no_grad``, keeping only the converged field.
    Backward: build the graph of *one* :func:`residual_step` at the fixed point
    and iterate its VJP. Memory is independent of the pass count, and both
    Jacobians come from autograd rather than a hand-written stencil.
    """

    @staticmethod
    def forward(  # type: ignore[override]
        ctx: Any,
        s: torch.Tensor,
        cfg: SolverConfig,
        step: Callable[..., torch.Tensor] | None,
    ) -> torch.Tensor:
        T, _, change = solve_traveltime(s, cfg, step=step)
        _warn_unconverged(cfg, change)
        ctx.save_for_backward(s, T)
        ctx.cfg = cfg
        return T

    @staticmethod
    def backward(ctx: Any, grad_T: torch.Tensor):  # type: ignore[override]
        if not ctx.needs_input_grad[0]:
            return None, None, None
        if torch.is_grad_enabled():
            raise NotImplementedError(
                "eikonal grad_mode='implicit' supports first derivatives only; "
                "use grad_mode='tape' for Hessian-vector products, Newton "
                "optimization, or Laplace inference"
            )
        s, T = ctx.saved_tensors
        cfg: SolverConfig = ctx.cfg

        # One graph, reused by every Neumann iteration.
        with torch.enable_grad():
            s_ = s.detach().requires_grad_(True)
            T_ = T.detach().requires_grad_(True)
            G = residual_step(T_, s_, cfg)

        # lambda_0 = dL/dT;  lambda_{k+1} = (dG/dT)^T lambda_k + dL/dT.
        # The series terminates exactly (dG/dT is nilpotent), so the loop only
        # needs to notice that it has stopped moving — checked on the same
        # cadence as the forward, since each check costs a device sync.
        lam = grad_T
        tol = 1.0e-10 * float(grad_T.abs().amax().clamp_min(_TINY))
        n_iter = max(cfg.max_adjoint_iter, 1)
        for k in range(1, n_iter + 1):
            (vjp,) = torch.autograd.grad(
                G, T_, lam, retain_graph=True, allow_unused=True
            )
            if vjp is None:  # pragma: no cover - defensive
                break
            new = vjp + grad_T
            if k % cfg.check_every == 0 or k == n_iter:
                converged = float((new - lam).abs().amax()) <= tol
                lam = new
                if converged:
                    break
            else:
                lam = new

        (grad_s,) = torch.autograd.grad(
            G, s_, lam, retain_graph=False, allow_unused=True
        )
        return grad_s, None, None


def traveltime_field(
    s: torch.Tensor,
    cfg: SolverConfig,
    *,
    step: Callable[..., torch.Tensor] | None = None,
) -> torch.Tensor:
    """Differentiable first-arrival field ``(nsrc_sel, *n)``.

    Dispatches on ``cfg.grad_mode``: ``"implicit"`` wraps the custom
    :class:`~torch.autograd.Function`; ``"tape"`` relaxes without a tape and
    then unrolls ``cfg.unroll`` differentiable :func:`residual_step` passes from
    the converged field, accumulating the same Neumann series on the tape. Both
    are exact once the pass count reaches the longest causal chain.
    """
    if not s.requires_grad:
        T, _, change = solve_traveltime(s, cfg, step=step)
        _warn_unconverged(cfg, change)
        return T
    if cfg.grad_mode == "implicit":
        return _ImplicitEikonal.apply(s, cfg, step)

    T, _, change = solve_traveltime(s, cfg, step=step)
    _warn_unconverged(cfg, change)
    T = T.detach()
    src = source_terms(s, cfg)  # one shared node in the taped graph
    for _ in range(max(cfg.unroll, 1)):
        T = residual_step(T, s, cfg, src)
    return T


# ---------------------------------------------------------------------------
# defaults resolved by the propagator
# ---------------------------------------------------------------------------
def default_max_iter(n: Sequence[int]) -> int:
    """Pass cap: twice the L1 grid diameter plus slack.

    Jacobi relaxation moves information one cell per pass, so ``sum(n)`` is the
    honest worst case; heterogeneity adds turning, hence the factor.
    """
    return int(2 * sum(int(v) for v in n) + 64)


def upper_bound(s_max: float, h: Sequence[float], n: Sequence[int]) -> float:
    """A rigorous upper bound on any traveltime in the domain.

    ``s_max`` times the L1 diameter bounds the axis-aligned staircase path
    between any two nodes, which bounds the first arrival; the result is doubled
    for headroom and then **rounded up to a power of two**.

    That last step is not cosmetic. ``big`` is baked into the relaxation pass as
    a Python constant (it is the padding value and the initial field), so
    ``torch.compile`` guards on it. Derived straight from ``max(s)`` it would
    drift on every model update and force a re-trace on every call of an
    inversion; quantized, it is the same number for the whole run. Rounding
    *up* keeps it a valid bound.
    """
    l1 = sum(float(hk) * (int(nk) - 1) for hk, nk in zip(h, n, strict=True))
    raw = 2.0 * float(s_max) * max(l1, max(float(v) for v in h))
    if not raw > 0.0 or not math.isfinite(raw):
        raise ValueError(
            f"cannot bound traveltimes: max slowness {s_max!r} on grid {tuple(n)} "
            "gives a non-positive or non-finite bound"
        )
    # ``floor(log2)+1`` rather than ``ceil(log2)`` so that a ``raw`` landing
    # exactly on a power of two rounds strictly up (e.g. raw=1.0 -> 2.0 instead
    # of staying 1.0). ``ceil`` leaves such a value equal to ``raw``, one step
    # below its neighbours, so ``big`` would flip across that boundary during an
    # inversion and force a torch.compile re-trace — the very churn the
    # quantization exists to prevent. The result is still a strict upper bound.
    return math.ldexp(1.0, math.floor(math.log2(raw)) + 1)


def seed_radius_for(seed_cells: float, h: Sequence[float], dim: int) -> float:
    """Dirichlet-ball radius in meters, from a radius in cells.

    Floored at just over a half cell-diagonal so the ball always contains the
    corner nodes of the source cell: the factored coefficients need the source
    node itself seeded, since its ``T0`` vanishes and its ``tau`` is undefined.
    """
    hmax = max(float(v) for v in h)
    return max(float(seed_cells) * hmax, 0.51 * math.sqrt(dim) * hmax)


def resolve_tolerance(tol: float, dtype: torch.dtype) -> float:
    """Clamp ``tol`` to what the working precision can actually resolve.

    The relaxation stops when ``max|dT| <= tol * big``, and round-off on the
    traveltime scale is itself ~``eps * big``. A tolerance below a small
    multiple of that can never be met, so the solve would silently run to
    ``max_iter`` and warn on every call — which is exactly what the float64
    default of 1e-8 does in float32.
    """
    floor = _TOL_EPS_FLOOR * float(torch.finfo(dtype).eps)
    if tol < floor:
        runtime.logger.debug(
            "eikonal: tol=%.1e is below the %s resolution floor %.1e; using the floor",
            tol,
            dtype,
            floor,
        )
        return floor
    return tol
