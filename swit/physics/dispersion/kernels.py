r"""Differentiable surface-wave dispersion kernels.

Pure PyTorch, no ``swit`` imports and no operator machinery, so the numerics
unit-test in isolation (the same contract as :mod:`~swit.physics.deepsem.element`).
Every function is batched over arbitrary leading dimensions, smooth in all of
its arguments, and safe to ``torch.compile``.

The layered problem
-------------------
For a plane wave $\propto e^{i(kx-\omega t)}$ in an isotropic layer, the P-SV
motion-stress vector is written in the *real* form

.. math::  y = [\,U,\; iW,\; i\sigma_{zz},\; \sigma_{xz}\,]^{T},

with $u_x = U(z)e^{i(kx-\omega t)}$ and $u_z = W(z)e^{i(kx-\omega t)}$, so that
$y' = Ay$ with the real matrix

.. math::

   A = \begin{pmatrix}
        0     & -k            & 0                & 1/\mu \\
        k g   & 0             & 1/(\lambda+2\mu) & 0     \\
        0     & -\rho\omega^2 & 0                & k     \\
        D     & 0             & -k g             & 0
       \end{pmatrix},

.. math::

   g = \frac{\lambda}{\lambda+2\mu} = 1 - 2\frac{v_s^2}{v_p^2},\qquad
   D = \frac{4\rho v_s^2 (v_p^2-v_s^2) k^2}{v_p^2} - \rho\omega^2 .

Love waves use the same construction on the 2x2 SH system
$y = [V, \sigma_{yz}]$.

Three properties of $A$ do all the work
---------------------------------------
**1. Its spectrum is two-fold and never degenerate.** The eigenvalues are
$\pm r_\alpha, \pm r_\beta$ with $q_\alpha = r_\alpha^2 = k^2-\omega^2/v_p^2$ and
$q_\beta = r_\beta^2 = k^2-\omega^2/v_s^2$, and

.. math:: q_\alpha - q_\beta = \omega^2 (v_p^2-v_s^2)/(v_p v_s)^2

is *independent of* $c$ and non-zero whenever $v_p > v_s$.  Lagrange-Sylvester
interpolation of $\exp$ on that spectrum therefore always exists and gives the
propagator as a **cubic polynomial in** $A$:

.. math::

   e^{Ah} = \frac{(S_\alpha-S_\beta)A^3 + (C_\alpha-C_\beta)A^2
                  + (S_\beta q_\alpha - S_\alpha q_\beta)A
                  + (C_\beta q_\alpha - C_\alpha q_\beta)I}
                 {q_\alpha - q_\beta},

with $C(q) = \cosh(\sqrt q\,h)$ and $S(q) = \sinh(\sqrt q\,h)/\sqrt q$.  Both are
*entire* functions of $q$ (power series in $qh^2$), so one expression covers
$c<v_s$, $c=v_s$ and $c>v_s$ with no branch, no complex arithmetic and no
removable singularity at $c=v_s$ or $c=v_p$ — the case split that dominates the
line count of surf96-style implementations simply does not arise.

**2. Its second compound turns the boundary-value problem into a matrix-vector
recursion.** Dunkin's method propagates the traction-free 2-plane at the
surface as a Pluecker 6-vector (index order 12, 13, 14, 23, 24, 34) and pairs it
with the 2-plane of decaying half-space solutions.  The compound is applied
*generically*, via $C_2(AB) = C_2(A)C_2(B)$ and the 2x2 minors of $P$, so none
of the hand-expanded delta-matrix algebra appears; see
:func:`compound2_matvec` for the fused form actually evaluated.

**3. It is badly scaled in SI units, and that is fixable.** Displacements and
stresses differ by ~16 orders of magnitude, and the spread lands directly in the
compound, consuming the float64 mantissa before the physical exponentials spend
any of it.  A similarity transform $D = \mathrm{diag}(1,1,1/s,1/s)$ with
$s \approx \mu k$ makes every entry $O(k)$ and buys those digits back.  Applied
consistently to the propagated vector and to the half-space boundary vectors, it
leaves the dispersion function unchanged in exact arithmetic.

Conditioning
------------
Overflow — the reason delta matrices were invented — is handled analytically:
each layer factors out $e^{m}$, $m = \max(r_\alpha h, r_\beta h, 0)$, *before*
any product is formed.  The running state vector is then rescaled by a
**detached** positive factor.  Detaching matters: the scale cancels exactly in
the implicit-function ratio $-F_{,\theta}/F_{,c}$ used for gradients, so keeping
it off the tape makes the derivative both exact and well conditioned (a live
``amax`` collapses near a root and destroys the ratio numerically).

References
----------
Dunkin, J. W. (1965). Computation of modal solutions in layered elastic media
at high frequencies. BSSA, 55(2), 335-358.
Haskell, N. A. (1953). The dispersion of surface waves on multilayered media.
BSSA, 43(1), 17-34.
Gantmacher, F. R. (1959). The Theory of Matrices, vol. 1, chap. 5
(Lagrange-Sylvester interpolation).
Herrmann, R. B. (2013). Computer Programs in Seismology. SRL, 84(6), 1081-1088.
"""

from __future__ import annotations

from functools import cache

import torch

__all__ = [
    "PAIRS",
    "compound2_matvec",
    "cosh_sinhc",
    "love_secular",
    "psv_matrix",
    "psv_propagator",
    "rayleigh_ellipticity",
    "rayleigh_secular",
    "sh_matrix",
    "sh_propagator",
]

#: Pluecker index pairs (0-based) in canonical order.
PAIRS: tuple[tuple[int, int], ...] = ((0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3))

# Laplace expansion of det[u1 u2 v1 v2] along its first two columns:
#   det = sum_p SIGN[p] * wedge(u)[p] * wedge(v)[COMPL[p]]
# with SIGN[p] = (-1)^(i+j+1+2) for the 1-based pair (i, j).
_WEDGE_SIGN: tuple[float, ...] = (1.0, -1.0, 1.0, 1.0, -1.0, 1.0)
_COMPL: tuple[int, ...] = (5, 4, 3, 2, 1, 0)

# Rows kept when striking row i from a 4x3 matrix, and the cofactor signs.
_MINOR_ROWS: tuple[tuple[int, ...], ...] = ((1, 2, 3), (0, 2, 3), (0, 1, 3), (0, 1, 2))
_MINOR_SIGN: tuple[float, ...] = (1.0, -1.0, 1.0, -1.0)

# |q h^2| below this switches to the (exact, entire) Taylor branch.  The
# two-term series is then accurate to ~1e-19.
_SMALL_U = 1.0e-6


@cache
def _index(device: torch.device, dtype: torch.dtype):
    """Constant index/sign tensors, built once per (device, dtype)."""
    i = torch.tensor([p[0] for p in PAIRS], device=device)
    j = torch.tensor([p[1] for p in PAIRS], device=device)
    return {
        "i": i,
        "j": j,
        "compl": torch.tensor(_COMPL, device=device),
        "sign": torch.tensor(_WEDGE_SIGN, device=device, dtype=dtype),
        "minor_rows": torch.tensor(_MINOR_ROWS, device=device),
        "minor_sign": torch.tensor(_MINOR_SIGN, device=device, dtype=dtype),
    }


# ---------------------------------------------------------------------------
# scalar building blocks
# ---------------------------------------------------------------------------
def _safe_sqrt(x: torch.Tensor) -> torch.Tensor:
    """``sqrt(max(x, 0))`` with a *finite* derivative for ``x <= 0``.

    ``clamp_min(0).sqrt()`` looks equivalent but is not: below the clamp the
    chain rule multiplies a zero (clamp) by an infinity (sqrt at 0) and yields
    NaN, which then poisons the whole model gradient.  The double ``where``
    keeps the singular value out of the *untaken* branch as well.
    """
    pos = x > 0.0
    return torch.where(
        pos, torch.where(pos, x, torch.ones_like(x)).sqrt(), torch.zeros_like(x)
    )


def cosh_sinhc(
    q: torch.Tensor, h: torch.Tensor, m: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    r"""Scaled pair :math:`e^{-m}\,(\cosh\sqrt q h,\; \sinh(\sqrt q h)/\sqrt q)`.

    Real and smooth for ``q`` of either sign — ``q < 0`` gives the trigonometric
    branch — and exact at ``q = 0`` via the truncated entire series.  ``m``
    factors the growing exponential out *before* it is formed, so nothing here
    can overflow however thick the layer or however high the frequency.

    Parameters
    ----------
    q : torch.Tensor
        Squared vertical wavenumber :math:`k^2 - \omega^2/v^2`, any sign.
    h : torch.Tensor
        Layer thickness, broadcastable against ``q``.
    m : torch.Tensor
        Non-negative exponent to factor out; must satisfy ``m >= sqrt(q) h``
        wherever ``q > 0``.  Pass zeros for the unscaled functions.

    Returns
    -------
    tuple of torch.Tensor
        ``(C, S)``, broadcast to the common shape of ``q``, ``h`` and ``m``.
    """
    u = q * h * h
    small = u.abs() < _SMALL_U
    # Sanitise q *before* the sqrt: torch.where propagates NaN gradients from
    # the branch it discards.  _SMALL_U/h^2 keeps the discarded exponent O(1)
    # as well, which a naive `ones_like(q)` would not for a thick layer.
    q_safe = torch.where(small, _SMALL_U / (h * h), q)
    r = q_safe.abs().sqrt()
    x = r * h
    e_m = torch.exp(-m)

    # `m` bounds the exponent only on the growing branch.  On the oscillatory
    # branch x is unbounded and m may be zero, so exp(x) would overflow in the
    # discarded half of the where -- harmless for the value, fatal for the
    # gradient, which multiplies that infinity by a zero.
    pos = q >= 0.0
    x_pos = torch.where(pos, x, torch.zeros_like(x))
    e_hi, e_lo = torch.exp(x_pos - m), torch.exp(-x_pos - m)

    c_big = torch.where(pos, 0.5 * (e_hi + e_lo), torch.cos(x) * e_m)
    s_big = torch.where(pos, 0.5 * (e_hi - e_lo) / r, torch.sin(x) / r * e_m)
    c_small = (1.0 + u * (0.5 + u / 24.0)) * e_m
    s_small = h * (1.0 + u * (1.0 / 6.0 + u / 120.0)) * e_m
    return torch.where(small, c_small, c_big), torch.where(small, s_small, s_big)


def _rescale(v: torch.Tensor, dims: tuple[int, ...] = (-1,)) -> torch.Tensor:
    """Divide by a detached positive scale; keeps magnitudes O(1), tape clean."""
    s = v.detach().abs().amax(dim=dims, keepdim=True)
    return v / torch.where(s > 0.0, s, torch.ones_like(s))


def _march(step, state: torch.Tensor, nlayer: int) -> torch.Tensor:
    """Propagate ``state`` down ``nlayer`` layers, rescaling after each.

    The layer loop is deliberately *not* batched over layers: doing so would
    materialise ``nlayer`` propagators for every point of the phase-velocity
    scan at once, which is the one allocation in this module large enough to
    matter.  Sequential over depth, vectorised over everything else.
    """
    for j in range(nlayer):
        state = _rescale(step(j, state))
    return state


def _stack_last(*components: torch.Tensor) -> torch.Tensor:
    """Broadcast components to a common shape and stack them on a new last axis."""
    return torch.stack(torch.broadcast_tensors(*components), dim=-1)


# ---------------------------------------------------------------------------
# layer propagators
# ---------------------------------------------------------------------------
def psv_matrix(
    k: torch.Tensor,
    omega: torch.Tensor,
    vp: torch.Tensor,
    vs: torch.Tensor,
    rho: torch.Tensor,
    scale: torch.Tensor,
) -> torch.Tensor:
    """The real 4x4 P-SV system matrix ``A`` (see the module docstring).

    Parameters
    ----------
    k, omega : torch.Tensor
        Horizontal wavenumber and angular frequency, shape ``(*S,)``.
    vp, vs, rho : torch.Tensor
        Layer properties in SI units, broadcastable to ``(*S,)``.
    scale : torch.Tensor
        Stress scale ``s`` of the similarity transform ``diag(1, 1, 1/s, 1/s)``.

    Returns
    -------
    torch.Tensor
        Shape ``(*S, 4, 4)``.
    """
    vp2, vs2 = vp * vp, vs * vs
    g = 1.0 - 2.0 * vs2 / vp2
    d = 4.0 * rho * vs2 * (vp2 - vs2) * k * k / vp2 - rho * omega * omega
    zero = torch.zeros_like(d + scale)
    return torch.stack(
        [
            _stack_last(zero, -k + zero, zero, scale / (rho * vs2)),
            _stack_last(k * g, zero, scale / (rho * vp2), zero),
            _stack_last(zero, -rho * omega * omega / scale, zero, k + zero),
            _stack_last(d / scale, zero, -k * g, zero),
        ],
        dim=-2,
    )


def sh_matrix(
    k: torch.Tensor,
    omega: torch.Tensor,
    vs: torch.Tensor,
    rho: torch.Tensor,
    scale: torch.Tensor,
) -> torch.Tensor:
    """The real 2x2 SH (Love) system matrix, shape ``(*S, 2, 2)``."""
    mu = rho * vs * vs
    zero = torch.zeros_like(k + scale)
    return torch.stack(
        [
            _stack_last(zero, scale / mu + zero),
            _stack_last((mu * k * k - rho * omega * omega) / scale, zero),
        ],
        dim=-2,
    )


def _propagator(
    a: torch.Tensor, qa: torch.Tensor, qb: torch.Tensor, h: torch.Tensor
) -> torch.Tensor:
    r"""Lagrange-Sylvester form of :math:`e^{-m}e^{Ah}` for a two-fold spectrum.

    ``a`` must satisfy its own quadratic in the sense that ``A^2`` has exactly
    the eigenvalues ``qa`` and ``qb``; the propagator is then the cubic
    polynomial in ``A`` given in the module docstring.  Two matrix products and
    four scaled adds, with no projector matrices to materialise.
    """
    m = torch.maximum(_safe_sqrt(qa) * h, _safe_sqrt(qb) * h)
    ca, sa = cosh_sinhc(qa, h, m)
    cb, sb = cosh_sinhc(qb, h, m)
    inv = 1.0 / (qa - qb)
    a2 = a @ a
    eye = torch.eye(a.shape[-1], dtype=a.dtype, device=a.device)
    return (
        ((sa - sb) * inv)[..., None, None] * (a2 @ a)
        + ((ca - cb) * inv)[..., None, None] * a2
        + ((sb * qa - sa * qb) * inv)[..., None, None] * a
        + ((cb * qa - ca * qb) * inv)[..., None, None] * eye
    )


def psv_propagator(
    k: torch.Tensor,
    omega: torch.Tensor,
    vp: torch.Tensor,
    vs: torch.Tensor,
    rho: torch.Tensor,
    h: torch.Tensor,
    scale: torch.Tensor,
) -> torch.Tensor:
    r"""P-SV layer propagator :math:`e^{-m}e^{Ah}`, shape ``(*S, 4, 4)``.

    The positive factor :math:`e^{m}` is divided out; it is common to every
    column and therefore changes neither the roots nor the sign pattern of the
    dispersion function.
    """
    w2 = omega * omega
    return _propagator(
        psv_matrix(k, omega, vp, vs, rho, scale),
        k * k - w2 / (vp * vp),
        k * k - w2 / (vs * vs),
        h,
    )


def sh_propagator(
    k: torch.Tensor,
    omega: torch.Tensor,
    vs: torch.Tensor,
    rho: torch.Tensor,
    h: torch.Tensor,
    scale: torch.Tensor,
) -> torch.Tensor:
    r"""SH layer propagator :math:`e^{-m}e^{Ah}`, shape ``(*S, 2, 2)``.

    For a 2x2 system the Lagrange-Sylvester polynomial is linear, ``C I + S A``,
    with the single ``q = k^2 - omega^2/vs^2``.
    """
    q = k * k - omega * omega / (vs * vs)
    c, s = cosh_sinhc(q, h, _safe_sqrt(q) * h)
    a = sh_matrix(k, omega, vs, rho, scale)
    eye = torch.eye(2, dtype=a.dtype, device=a.device)
    return c[..., None, None] * eye + s[..., None, None] * a


# ---------------------------------------------------------------------------
# compound algebra
# ---------------------------------------------------------------------------
def compound2_matvec(p: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    r"""Apply the second compound of a 4x4 to a Pluecker 6-vector.

    The compound has entries ``C[(ij),(kl)] = P[i,k]P[j,l] - P[i,l]P[j,k]``, so

    .. math::
        (Cw)_{(ij)} = \sum_b P_{i k_b} P_{j l_b} w_b - P_{i l_b} P_{j k_b} w_b
                    = G_{ij} - G_{ji},\qquad
        G = \big(P_{:,K}\,\mathrm{diag}(w)\big)\,P_{:,L}^{T},

    i.e. the answer is twice the *antisymmetric part* of one 4x4 matrix, read
    off at the six index pairs.  Materialising the 6x6 compound instead would
    cost four 6x6 temporaries per layer per grid point, which for a dense
    phase-velocity scan is the largest allocation in the solve.

    Parameters
    ----------
    p : torch.Tensor
        Shape ``(*S, 4, 4)``.
    w : torch.Tensor
        Shape ``(*S, 6)``.

    Returns
    -------
    torch.Tensor
        Shape ``(*S, 6)``.
    """
    idx = _index(p.device, p.dtype)
    i, j = idx["i"], idx["j"]
    x = p[..., :, i]  # (*S, 4, 6) columns K
    y = p[..., :, j]  # (*S, 4, 6) columns L
    g = (x * w[..., None, :]) @ y.transpose(-1, -2)  # (*S, 4, 4)
    return g[..., i, j] - g[..., j, i]


def _wedge(u: torch.Tensor) -> torch.Tensor:
    """Pluecker 6-vector of a batch of 4x2 matrices, shape ``(*S, 6)``."""
    idx = _index(u.device, u.dtype)
    i, j = idx["i"], idx["j"]
    return u[..., i, 0] * u[..., j, 1] - u[..., j, 0] * u[..., i, 1]


def _cofactors3(x: torch.Tensor, e1: torch.Tensor, e2: torch.Tensor) -> torch.Tensor:
    """Cofactor 4-vector of ``[x, e1, e2]``; zero iff ``x`` lies in ``span(e1, e2)``."""
    idx = _index(x.device, x.dtype)
    m = torch.stack([x, e1, e2], dim=-1)  # (*S, 4, 3)
    s = m[..., idx["minor_rows"], :]  # (*S, 4, 3, 3)
    det = (
        s[..., 0, 0] * (s[..., 1, 1] * s[..., 2, 2] - s[..., 1, 2] * s[..., 2, 1])
        - s[..., 0, 1] * (s[..., 1, 0] * s[..., 2, 2] - s[..., 1, 2] * s[..., 2, 0])
        + s[..., 0, 2] * (s[..., 1, 0] * s[..., 2, 1] - s[..., 1, 1] * s[..., 2, 0])
    )
    return idx["minor_sign"] * det


# ---------------------------------------------------------------------------
# boundary conditions
# ---------------------------------------------------------------------------
def _stress_scale(
    k: torch.Tensor, vs_hs: torch.Tensor, rho_hs: torch.Tensor
) -> torch.Tensor:
    """Similarity-transform scale ``s ~ mu k`` taken from the half-space."""
    return rho_hs * vs_hs * vs_hs * k


def _halfspace_vectors(
    k: torch.Tensor,
    omega: torch.Tensor,
    vp: torch.Tensor,
    vs: torch.Tensor,
    rho: torch.Tensor,
    scale: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    r"""The two decaying half-space state vectors (evanescent P and SV).

    Derived from the potentials :math:`\phi = e^{-r_\alpha z}` and
    :math:`\psi = e^{-r_\beta z}`; in the real state vector both come out real,
    and with :math:`\chi = 2\mu k^2 - \rho\omega^2`,

    .. math::
        y_P = [k,\,-r_\alpha,\,\chi,\,-2\mu k r_\alpha],\qquad
        y_S = [r_\beta,\,-k,\,2\mu k r_\beta,\,-\chi],

    with the last two entries divided by the stress scale.
    """
    w2 = omega * omega
    ra = _safe_sqrt(k * k - w2 / (vp * vp))
    rb = _safe_sqrt(k * k - w2 / (vs * vs))
    mu = rho * vs * vs
    chi = (2.0 * mu * k * k - rho * w2) / scale
    y_p = _stack_last(k, -ra, chi, -2.0 * mu * k * ra / scale)
    y_s = _stack_last(rb, -k, 2.0 * mu * k * rb / scale, -chi)
    return y_p, y_s


# ---------------------------------------------------------------------------
# dispersion functions
# ---------------------------------------------------------------------------
def rayleigh_secular(
    c: torch.Tensor,
    omega: torch.Tensor,
    thickness: torch.Tensor,
    vp: torch.Tensor,
    vs: torch.Tensor,
    rho: torch.Tensor,
) -> torch.Tensor:
    r"""Rayleigh dispersion function; its roots in ``c`` are the modes.

    Parameters
    ----------
    c, omega : torch.Tensor
        Trial phase velocity (m/s) and angular frequency (rad/s), shape ``(*S,)``.
    thickness, vp, vs, rho : torch.Tensor
        Layer stack in SI units, shape ``(*B, nlayer)`` broadcastable to
        ``(*S, nlayer)``.  The last entry is the half-space; its thickness is
        ignored.

    Returns
    -------
    torch.Tensor
        Shape ``(*S,)``.  Sign changes bracket the modes.  The value carries an
        arbitrary positive factor, which leaves roots, sign pattern and the
        implicit-function derivative ratio unchanged.
    """
    k = omega / c
    scale = _stress_scale(k, vs[..., -1], rho[..., -1])
    idx = _index(c.device, c.dtype)

    # Half-space: the Pluecker vector of the decaying (P, SV) 2-plane.
    v = _wedge(
        torch.stack(
            _halfspace_vectors(k, omega, vp[..., -1], vs[..., -1], rho[..., -1], scale),
            dim=-1,
        )
    )

    # Surface: the wedge of the traction-free 2-plane span{e1, e2} is e_(12).
    w0 = (torch.arange(6, device=c.device) == 0).to(c.dtype).expand(*k.shape, 6)

    def step(j, w):
        p = psv_propagator(
            k, omega, vp[..., j], vs[..., j], rho[..., j], thickness[..., j], scale
        )
        return compound2_matvec(p, w)

    w = _march(step, w0, vs.shape[-1] - 1)
    return (idx["sign"] * w * v[..., idx["compl"]]).sum(dim=-1)


def love_secular(
    c: torch.Tensor,
    omega: torch.Tensor,
    thickness: torch.Tensor,
    vs: torch.Tensor,
    rho: torch.Tensor,
) -> torch.Tensor:
    """Love dispersion function; its roots in ``c`` are the modes.

    Same contract as :func:`rayleigh_secular` on the 2x2 SH system, where no
    compound is needed: the traction-free vector ``[1, 0]`` is propagated and
    paired with the decaying half-space vector ``[1, -mu r_beta / s]``.
    """
    k = omega / c
    scale = _stress_scale(k, vs[..., -1], rho[..., -1])
    y0 = (torch.arange(2, device=c.device) == 0).to(c.dtype).expand(*k.shape, 2)

    def step(j, y):
        p = sh_propagator(k, omega, vs[..., j], rho[..., j], thickness[..., j], scale)
        return (p @ y[..., None])[..., 0]

    y = _march(step, y0, vs.shape[-1] - 1)
    mu_hs = rho[..., -1] * vs[..., -1] ** 2
    rb = _safe_sqrt(k * k - omega * omega / (vs[..., -1] * vs[..., -1]))
    return mu_hs * rb / scale * y[..., 0] + y[..., 1]


def rayleigh_ellipticity(
    c: torch.Tensor,
    omega: torch.Tensor,
    thickness: torch.Tensor,
    vp: torch.Tensor,
    vs: torch.Tensor,
    rho: torch.Tensor,
) -> torch.Tensor:
    r"""Surface ellipticity of a Rayleigh mode at its phase velocity ``c``.

    The full 4x4 propagator is formed (rescaled by a detached factor per layer)
    and the free-surface amplitudes ``(a, b)`` are the null direction of
    ``[P e_1, P e_2, y_P, y_S]``.  It is obtained division-free as
    ``a = -<u, v>``, ``b = <u, u>`` with ``u``, ``v`` the cofactor vectors of
    ``[P e_i, y_P, y_S]``, which stays stable where one cofactor vanishes.

    Sign convention: the returned value is :math:`U(0)/(iW(0))`, which is real.
    It is *positive* for retrograde particle motion — the sense of the
    fundamental Rayleigh mode — and negative where the mode runs prograde.  Its
    magnitude is the H/V amplitude ratio, which for a homogeneous half-space
    reduces to the classical closed form (0.6812 for a Poisson solid).
    """
    k = omega / c
    scale = _stress_scale(k, vs[..., -1], rho[..., -1])
    eye = torch.eye(4, dtype=c.dtype, device=c.device).expand(*k.shape, 4, 4)

    def step(j, p):
        layer = psv_propagator(
            k, omega, vp[..., j], vs[..., j], rho[..., j], thickness[..., j], scale
        )
        return layer @ p

    p = eye
    for j in range(vs.shape[-1] - 1):
        p = _rescale(step(j, p), dims=(-2, -1))

    y_p, y_s = _halfspace_vectors(
        k, omega, vp[..., -1], vs[..., -1], rho[..., -1], scale
    )
    u = _cofactors3(p[..., :, 0], y_p, y_s)
    v = _cofactors3(p[..., :, 1], y_p, y_s)
    return -(u * v).sum(dim=-1) / (u * u).sum(dim=-1)
