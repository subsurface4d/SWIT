r"""Closed-form frequency-domain reference solutions for a homogeneous full space.

A coherent family of analytical responses used to validate the numerical
propagators, all synthesized in the frequency domain from the free-space
Green's function and shared so every benchmark imports them rather than
redefining them:

- :func:`greens` — the outgoing free-space Green's function (2-D / 3-D);
- :func:`scalar_response` / :func:`acoustic_force_response` — acoustic pressure
  of a scalar point source and a point force;
- :func:`elastic_response` — isotropic elastic point-force velocity field (the
  base case the viscoelastic and anisotropic responses generalize);
- :func:`viscoelastic_response` — the elastic response with complex,
  frequency-dependent velocities from :func:`complex_velocity`;
- :func:`christoffel` — exact plane-wave phase speeds and polarizations of a
  homogeneous anisotropic medium (real or complex stiffness), with the 2-D VTI
  helpers :func:`thomsen_to_cij`, :func:`phase_velocities`, :func:`group_curve`;
- :func:`anisotropic_response` / :func:`visco_anisotropic_response` — plane-wave
  arrivals along a direction from the Christoffel solution.

The :func:`moment_tensor_zyx` packer builds source moment tensors in the
framework's ``(z, y, x)`` order for the elastic comparisons.

The design is deliberately layered: the velocity/stiffness arguments accept a
constant *or* a callable/array over frequency, so the viscoelastic and
visco-anisotropic responses are literally the elastic and anisotropic ones with
the moduli made complex — the elastic limit (``Q -> inf``) is exact by
construction rather than by a separate implementation that happens to agree.

Conventions. Time is synthesized with the ``e^{+i w t}`` convention, so an
outgoing wave carries ``e^{-i k r}`` and attenuation corresponds to
``Im(k) < 0``. The isotropic point-source responses use ray directions in the
framework's ``(z, [y,] x)`` order (force along ``z`` = index 0). The Christoffel
routines use a stiffness in Voigt form with axes ``(x, y, z)`` — a ``3x3`` Voigt
``[xx, zz, xz]`` with an ``(x, z)`` direction in 2-D, or a ``6x6`` Voigt
``[xx, yy, zz, yz, xz, xy]`` with an ``(x, y, z)`` direction in 3-D.

Pure NumPy/SciPy; no framework or torch dependency.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from scipy.special import hankel2

__all__ = [
    "acoustic_force_response",
    "anisotropic_response",
    "christoffel",
    "complex_velocity",
    "elastic_response",
    "greens",
    "group_curve",
    "moment_tensor_zyx",
    "phase_velocities",
    "scalar_response",
    "spectrum",
    "thomsen_to_cij",
    "visco_anisotropic_response",
    "viscoelastic_response",
]


# ---------------------------------------------------------------------------
# Source construction
# ---------------------------------------------------------------------------
def moment_tensor_zyx(mxx, myy, mzz, mxy, mxz, myz):
    """Symmetric 3x3 moment tensor in the framework's ``(z, y, x)`` index order."""
    return np.array([[mzz, myz, mxz], [myz, myy, mxy], [mxz, mxy, mxx]])


# ---------------------------------------------------------------------------
# Green's function and wavelet spectrum
# ---------------------------------------------------------------------------
def greens(r, k, dim):
    r"""Outgoing free-space Green's function ``g, g', g''`` of
    ``(lap + k^2) g = -delta`` (``e^{+i w t}`` synthesis; 2-D:
    ``-(i/4) H0^(2)(k r)``, 3-D: ``e^{-i k r} / (4 pi r)``). ``k`` may be complex
    (viscoelastic), giving dispersion and attenuation."""
    if dim == 2:
        g = -0.25j * hankel2(0, k * r)
        g1 = 0.25j * k * hankel2(1, k * r)
        g2 = 0.25j * k**2 * (hankel2(0, k * r) - hankel2(1, k * r) / (k * r))
    else:
        g = np.exp(-1j * k * r) / (4 * np.pi * r)
        g1 = g * (-1j * k - 1 / r)
        g2 = g * (-(k**2) + 2j * k / r + 2 / r**2)
    return g, g1, g2


def spectrum(wavelet, dt):
    """Real FFT of ``wavelet``: returns ``(W, omega, positive_mask, nfft)``."""
    nfft = 1
    while nfft < 2 * len(wavelet):
        nfft <<= 1
    W = np.fft.rfft(wavelet, n=nfft)
    om = 2.0 * np.pi * np.fft.rfftfreq(nfft, dt)
    return W, om, om > 0, nfft


# ---------------------------------------------------------------------------
# Frequency-dependent velocity (viscoelastic rheologies)
# ---------------------------------------------------------------------------
def complex_velocity(
    c0: float,
    omega: np.ndarray,
    Q: float | None = None,
    *,
    omega_ref: float = 1.0,
    rheology: str = "constant_q",
    modulus: Callable[[np.ndarray], np.ndarray] | None = None,
) -> np.ndarray:
    r"""Complex, frequency-dependent velocity for a viscoelastic medium.

    The elastic wavenumber ``omega / c0`` becomes ``omega / c(omega)`` with a
    complex ``c`` that encodes dispersion (frequency-dependent phase speed) and
    attenuation (``Im(k) < 0``). Two ways to specify the rheology:

    - ``modulus``: a callable ``M(omega) -> M/M_R`` (dimensionless complex
      modulus, normalized to 1 at the reference frequency). Use this to feed the
      *exact* modulus your propagator implements (e.g. a fitted generalized
      Zener / standard-linear-solid model); then ``c = c0 sqrt(M/M_R)``. This is
      the recommended path — the analytic reference then matches the code's own
      rheology, not an idealized one.
    - ``rheology="constant_q"`` with ``Q`` and ``omega_ref``: the Kjartansson
      constant-Q model, ``c(omega) = c0 (omega/omega_ref)^gamma
      e^{i pi gamma/2}`` with ``gamma = atan(1/Q)/pi``; the effective quality
      factor is exactly ``Q`` at every frequency.

    ``omega`` is expected to be positive (the positive-frequency half); ``c0`` is
    the reference phase velocity at ``omega_ref``.
    """
    omega = np.asarray(omega, dtype=float)
    if modulus is not None:
        return c0 * np.sqrt(np.asarray(modulus(omega), dtype=complex))
    if Q is None:
        raise ValueError("provide either a modulus callable or a Q")
    if rheology == "constant_q":
        gamma = np.arctan(1.0 / Q) / np.pi
        ratio = np.maximum(omega, 1e-30) / float(omega_ref)
        return c0 * ratio**gamma * np.exp(0.5j * np.pi * gamma)
    raise ValueError(f"unknown rheology {rheology!r} (use 'constant_q' or a modulus)")


def _velocity_values(v, omega):
    """Evaluate a velocity that is a scalar, an array, or a callable of omega."""
    if callable(v):
        return np.asarray(v(omega))
    return v


# ---------------------------------------------------------------------------
# Isotropic source responses (point-source Green's functions)
# ---------------------------------------------------------------------------
def scalar_response(offsets, c, wavelet, dt, dim):
    r"""Pressure response of ``(1/c^2) p_tt - lap p = w(t) delta(x)``.

    ``c`` is the acoustic speed: a real constant for the elastic case, or a
    callable/array over positive frequency (e.g. from :func:`complex_velocity`)
    for the viscoacoustic case.
    """
    W, om, pos, nfft = spectrum(wavelet, dt)
    nt = len(wavelet)
    cvals = _velocity_values(c, om[pos])
    out = np.zeros((len(offsets), nt))
    for i, r in enumerate(offsets):
        P = np.zeros_like(om, dtype=complex)
        P[pos] = W[pos] * greens(r, om[pos] / cvals, dim)[0]
        out[i] = np.fft.irfft(P, n=nfft)[:nt]
    return out


def acoustic_force_response(offsets, gz, c, wavelet, dt, dim):
    r"""Pressure from a vertical point force ``w(t)`` in a fluid (dipole field):
    ``p = -w gz g'(r)`` with ``gz`` the z-component of the unit ray. ``c`` may be
    a constant or a callable/array over frequency (viscoacoustic)."""
    W, om, pos, nfft = spectrum(wavelet, dt)
    nt = len(wavelet)
    cvals = _velocity_values(c, om[pos])
    out = np.zeros((len(offsets), nt))
    for i, r in enumerate(offsets):
        P = np.zeros_like(om, dtype=complex)
        P[pos] = -W[pos] * gz * greens(r, om[pos] / cvals, dim)[1]
        out[i] = np.fft.irfft(P, n=nfft)[:nt]
    return out


def elastic_response(offsets, n_, comps, vp, vs, rho, wavelet, dt, dim):
    r"""Velocity response to a point force ``w(t)`` along ``z`` (near +
    intermediate + far field) in a homogeneous isotropic medium.

    ``n_`` is the unit ray direction in ``(z, [y,] x)`` order (force along ``z``,
    index 0). ``vp`` / ``vs`` are constants for the elastic case, or
    callables/arrays over positive frequency for the viscoelastic case. This is
    the base case :func:`viscoelastic_response` builds on.
    """
    W, om, pos, nfft = spectrum(wavelet, dt)
    nt = len(wavelet)
    vp_v = _velocity_values(vp, om[pos])
    vs_v = _velocity_values(vs, om[pos])
    cidx = {"vz": 0, "vy": 1, "vx": dim - 1}
    out = np.zeros((len(comps), len(offsets), nt))
    for jr, r in enumerate(offsets):
        _gp, gp1, gp2 = greens(r, om[pos] / vp_v, dim)
        gs, gs1, gs2 = greens(r, om[pos] / vs_v, dim)
        for jc, comp in enumerate(comps):
            i = cidx[comp]
            gij = n_[i] * n_[0]  # force along z (index 0)
            dij = 1.0 if i == 0 else 0.0
            dd = (gs2 - gp2) * gij + (gs1 - gp1) / r * (dij - gij)
            U = dd / (rho * om[pos] ** 2) + dij * gs / (rho * vs_v**2)
            V = np.zeros_like(om, dtype=complex)
            V[pos] = 1j * om[pos] * W[pos] * U
            out[jc, jr] = np.fft.irfft(V, n=nfft)[:nt]
    return out


def viscoelastic_response(
    offsets,
    n_,
    comps,
    vp0,
    vs0,
    rho,
    wavelet,
    dt,
    dim,
    *,
    Qp: float | None = None,
    Qs: float | None = None,
    omega_ref: float = 1.0,
    rheology: str = "constant_q",
    modulus_p: Callable | None = None,
    modulus_s: Callable | None = None,
):
    r"""Isotropic viscoelastic point-force response.

    The elastic response with ``vp``/``vs`` replaced by complex, frequency-
    dependent velocities from :func:`complex_velocity` (per the ``Qp``/``Qs`` and
    ``rheology``, or explicit ``modulus_p``/``modulus_s`` callables). As
    ``Qp, Qs -> inf`` the velocities go real and this reduces *exactly* to
    :func:`elastic_response`.
    """

    def vp(om):
        return complex_velocity(
            vp0, om, Qp, omega_ref=omega_ref, rheology=rheology, modulus=modulus_p
        )

    def vs(om):
        return complex_velocity(
            vs0, om, Qs, omega_ref=omega_ref, rheology=rheology, modulus=modulus_s
        )

    return elastic_response(offsets, n_, comps, vp, vs, rho, wavelet, dt, dim)


# ---------------------------------------------------------------------------
# Anisotropic plane waves (Christoffel)
# ---------------------------------------------------------------------------
# Voigt index of an (i, j) axis pair for the 3-D (6x6) convention (x, y, z).
_VOIGT3 = {
    (0, 0): 0,
    (1, 1): 1,
    (2, 2): 2,
    (1, 2): 3,
    (2, 1): 3,
    (0, 2): 4,
    (2, 0): 4,
    (0, 1): 5,
    (1, 0): 5,
}


def _christoffel_matrix(C, n):
    """Christoffel matrix ``Gamma_ik = C_ijkl n_j n_l`` from a Voigt stiffness."""
    C = np.asarray(C)
    n = np.asarray(n, dtype=float)
    n = n / np.linalg.norm(n)
    if C.shape == (3, 3):  # 2-D Voigt [xx, zz, xz]
        c11, c13, c15 = C[0, 0], C[0, 1], C[0, 2]
        c33, c35, c55 = C[1, 1], C[1, 2], C[2, 2]
        nx, nz = n
        g11 = c11 * nx * nx + c55 * nz * nz + 2.0 * c15 * nx * nz
        g33 = c55 * nx * nx + c33 * nz * nz + 2.0 * c35 * nx * nz
        g13 = c15 * nx * nx + (c13 + c55) * nx * nz + c35 * nz * nz
        return np.array([[g11, g13], [g13, g33]])
    if C.shape == (6, 6):  # 3-D Voigt
        G = np.zeros((3, 3), dtype=C.dtype)
        for i in range(3):
            for k in range(3):
                s = 0.0
                for j in range(3):
                    for l in range(3):
                        s = s + C[_VOIGT3[(i, j)], _VOIGT3[(k, l)]] * n[j] * n[l]
                G[i, k] = s
        return G
    raise ValueError("C must be a 3x3 (2-D) or 6x6 (3-D) Voigt matrix")


def christoffel(C, rho, n):
    r"""Exact plane-wave phase speeds and polarizations along direction ``n``.

    Solves ``det(Gamma - rho v^2 I) = 0`` with ``Gamma_ik = C_ijkl n_j n_l`` for
    the homogeneous anisotropic medium with Voigt stiffness ``C`` (``3x3`` in
    2-D, ``6x6`` in 3-D; real or complex for the visco-anisotropic case).

    Returns ``(speeds, polarizations)`` sorted by descending phase speed
    (qP first, then qS): ``speeds`` shape ``(ndim,)`` and ``polarizations`` shape
    ``(ndim, ndim)`` with ``polarizations[m]`` the unit polarization of mode
    ``m``. Speeds are complex when ``C`` is.
    """
    G = _christoffel_matrix(C, n)
    if np.iscomplexobj(G):
        evals, evecs = np.linalg.eig(G)
    else:
        evals, evecs = np.linalg.eigh(G)
    order = np.argsort(-evals.real)
    evals = evals[order]
    evecs = evecs[:, order]
    speeds = np.sqrt(evals / rho)
    return speeds, evecs.T


def thomsen_to_cij(vp, vs, rho, eps=0.0, delta=0.0, theta=0.0):
    """Thomsen parameters -> 2-D VTI Voigt ``(C11, C13, C15, C33, C35, C55)``.

    The ``(x, z)`` P-SV convention of ``SEMAnisotropicElasticPropagator2D``:
    ``vp``/``vs`` are the vertical-axis speeds and ``theta`` (rad) tilts the
    symmetry axis from vertical toward ``+x`` (TTI). Feed the tuple to
    :func:`phase_velocities`.
    """
    c33 = rho * vp**2
    c55 = rho * vs**2
    c11 = (1.0 + 2.0 * eps) * c33
    gap = c33 - c55
    c13 = np.sqrt(max(2.0 * delta * c33 * gap + gap * gap, 0.0)) - c55
    c15 = c35 = 0.0
    if theta:
        cv = np.array([[c11, c13, 0.0], [c13, c33, 0.0], [0.0, 0.0, c55]])
        pair = {(0, 0): 0, (1, 1): 1, (0, 1): 2, (1, 0): 2}
        tens = np.zeros((2, 2, 2, 2))
        for i in range(2):
            for j in range(2):
                for k in range(2):
                    for q in range(2):
                        tens[i, j, k, q] = cv[pair[(i, j)], pair[(k, q)]]
        c, s = np.cos(theta), np.sin(theta)
        rot = np.array([[c, -s], [s, c]])
        r = np.einsum("ia,jb,kc,ld,abcd->ijkl", rot, rot, rot, rot, tens)
        c11, c13, c15 = r[0, 0, 0, 0], r[0, 0, 1, 1], r[0, 0, 0, 1]
        c33, c35, c55 = r[1, 1, 1, 1], r[1, 1, 0, 1], r[0, 1, 0, 1]
    return c11, c13, c15, c33, c35, c55


def phase_velocities(cij, rho, phi_from_vertical):
    """Exact qP, qSV *phase* speeds at angle ``phi_from_vertical`` (rad from +z).

    The 2-D closed form of :func:`christoffel` for the VTI/TTI Voigt tuple from
    :func:`thomsen_to_cij` (``cij = (C11, C13, C15, C33, C35, C55)``).
    """
    c11, c13, c15, c33, c35, c55 = cij
    nx, nz = np.sin(phi_from_vertical), np.cos(phi_from_vertical)
    g11 = c11 * nx * nx + c55 * nz * nz + 2.0 * c15 * nx * nz
    g33 = c55 * nx * nx + c33 * nz * nz + 2.0 * c35 * nx * nz
    g13 = c15 * nx * nx + (c13 + c55) * nx * nz + c35 * nz * nz
    ev = np.linalg.eigvalsh(np.array([[g11, g13], [g13, g33]]))
    return np.sqrt(ev[1] / rho), np.sqrt(ev[0] / rho)


def group_curve(cij, rho, phis):
    """qP phase -> group: for each phase angle ``phi`` (from vertical) return
    ``(ray angle, |Vg|)`` via the Christoffel phase velocities."""
    dphi = 1e-5
    psis, vgs = [], []
    for phi in phis:
        v = phase_velocities(cij, rho, phi)[0]
        dv = (
            phase_velocities(cij, rho, phi + dphi)[0]
            - phase_velocities(cij, rho, phi - dphi)[0]
        ) / (2 * dphi)
        vgs.append(np.hypot(v, dv))
        psis.append(phi + np.arctan2(dv, v))
    return np.array(psis), np.array(vgs)


def anisotropic_response(offset, direction, C, rho, wavelet, dt):
    r"""Plane-wave arrivals along ``direction`` in a homogeneous anisotropic
    medium.

    Each mode ``m`` from :func:`christoffel` (qP, qS...) propagates at its phase
    speed ``v_m``, so at distance ``offset`` it is the wavelet delayed by
    ``offset / v_m``. Returns ``(speeds, polarizations, traces)`` with ``traces``
    shape ``(ndim, nt)`` — the delayed wavelet for each mode. Combine them with a
    source's modal excitation and the polarizations to form a displacement.
    """
    speeds, pols = christoffel(C, rho, direction)
    return speeds, pols, _plane_wave_traces(offset, speeds, wavelet, dt)


def visco_anisotropic_response(
    offset,
    direction,
    C,
    rho,
    wavelet,
    dt,
    *,
    Q: float | None = None,
    omega_ref: float = 1.0,
    rheology: str = "constant_q",
    modulus: Callable | None = None,
    stiffness: Callable | None = None,
):
    r"""Visco-anisotropic plane-wave arrivals along ``direction``.

    With a proportional quality factor (a single ``Q`` or ``modulus`` acting on
    the whole stiffness), each real modal speed ``v_m0`` is scaled by the complex
    dispersion factor ``complex_velocity(1, omega, Q)`` — giving per-mode
    dispersion and attenuation while reusing the real Christoffel solution once.
    For a general frequency-dependent stiffness pass ``stiffness(omega) -> C``
    and the Christoffel problem is solved per frequency instead.

    Returns ``(speeds_ref, polarizations, traces)`` where ``speeds_ref`` are the
    speeds at ``omega_ref``. As ``Q -> inf`` this reduces to
    :func:`anisotropic_response`.
    """
    W, om, pos, nfft = spectrum(wavelet, dt)
    nt = len(wavelet)

    if stiffness is not None:  # general per-frequency C
        speeds_ref, pols = christoffel(stiffness(float(omega_ref)), rho, direction)
        ndim = speeds_ref.size
        vmw = np.zeros((ndim, pos.sum()), dtype=complex)
        for a, w in enumerate(om[pos]):
            sp, _ = christoffel(stiffness(w), rho, direction)
            vmw[:, a] = sp
    else:  # proportional Q (fast path)
        speeds_ref, pols = christoffel(C, rho, direction)
        ndim = speeds_ref.size
        factor = complex_velocity(
            1.0, om[pos], Q, omega_ref=omega_ref, rheology=rheology, modulus=modulus
        )
        vmw = speeds_ref[:, None] * factor[None, :]

    traces = np.zeros((ndim, nt))
    for m in range(ndim):
        T = np.zeros_like(om, dtype=complex)
        T[pos] = W[pos] * np.exp(-1j * om[pos] * offset / vmw[m])
        traces[m] = np.fft.irfft(T, n=nfft)[:nt]
    return speeds_ref, pols, traces


def _plane_wave_traces(offset, speeds, wavelet, dt):
    """Delayed-wavelet trace for each (possibly complex) modal speed."""
    W, om, pos, nfft = spectrum(wavelet, dt)
    nt = len(wavelet)
    speeds = np.atleast_1d(speeds)
    traces = np.zeros((speeds.size, nt))
    for m, v in enumerate(speeds):
        T = np.zeros_like(om, dtype=complex)
        T[pos] = W[pos] * np.exp(-1j * om[pos] * offset / v)
        traces[m] = np.fft.irfft(T, n=nfft)[:nt]
    return traces
