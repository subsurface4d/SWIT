"""Verification for the viscoelastic SEM propagators (2-D and 3-D).

Run in the ``swit`` environment (needs torch):

    pytest tests/physics/deepsem/test_viscoelastic.py -v

Covers:

- **Elastic limit** — with only ``(vp, vs, ro)`` (no attenuation field) the
  viscoelastic propagator reproduces the verified ``SEMElasticPropagator{2,3}D``
  forward and gradient to float64 round-off (different material float path, so
  ``allclose``, not bitwise).
- **Constant-Q recovery** — a homogeneous ``qp = qs = Q0`` model attenuates the
  direct arrival; a two-receiver spectral-ratio estimate recovers ``Q0`` within
  tolerance, and lower ``Q0`` attenuates strictly more.
- **Differentiability in Q** — the autograd gradient of a data misfit w.r.t.
  ``qs`` matches a central finite-difference gradient (viscoelastic FWI ready).
- **Checkpointing equivalence** — ``checkpoint_segments`` leaves the forward and
  gradient unchanged to round-off.
"""

import numpy as np
import pytest
import torch

from swit.core import runtime
from swit.core.acquisition import Acquisition
from swit.core.spaces import ModelSpace
from swit.physics.deepsem import SEMElasticPropagator2D, SEMElasticPropagator3D
from swit.physics.deepsem.viscoelastic import (
    SEMViscoElasticPropagator2D,
    SEMViscoElasticPropagator3D,
    gsls_unit_coefficients,
)
from swit.signals.wavelets import ricker

runtime.set_device("cpu")
runtime.set_dtype(torch.float64)

NZ, NX, D = 24, 24, 10.0
NT, DT, F0 = 300, 1.0e-3, 12.0
VP, VS, RO = 2000.0, 1155.0, 2000.0
OPTS = {"degree": 3}
VISCO_OPTS = {"degree": 3, "f_ref": F0, "n_sls": 3}


def _full(nz, nx, v):
    return torch.full((nz, nx), float(v), dtype=torch.float64)


def _perturb(m, pct=0.02, seed=3):
    gen = torch.Generator().manual_seed(seed)
    return m * (1.0 + pct * torch.randn(m.shape, generator=gen, dtype=m.dtype))


def _acq_2d():
    src = np.array([[NZ // 2 * D, 3 * D]])
    rec_z = np.linspace(3 * D, (NZ - 3) * D, 10)
    rec = np.stack([rec_z, np.full_like(rec_z, (NX - 3) * D)], axis=1)
    return Acquisition(
        src,
        rec,
        NT,
        DT,
        wavelet=ricker(F0, NT, DT, amp0=1e9),
        src_comp="fz",
        rec_comp=("vz", "vx"),
    )


# ---------------------------------------------------------------------------
# 1. Pure relaxation-fit check (constant Q from the full complex modulus)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("Q0", [50.0, 200.0])
def test_relaxation_fit_recovers_constant_Q(Q0):
    tau, c = gsls_unit_coefficients(3, F0 / 5.0, F0 * 5.0)
    assert (c >= 0).all(), "n_sls=3 should give non-negative coefficients"
    w = 2 * np.pi * np.logspace(np.log10(F0 / 5.0), np.log10(F0 * 5.0), 200)
    y = (1.0 / Q0) * c
    iwt = 1j * np.outer(w, tau)
    M = 1.0 + (y * (iwt / (1.0 + iwt))).sum(axis=1)
    Q = M.real / M.imag
    assert np.abs(Q.mean() - Q0) / Q0 < 0.12  # mean within 12 %


# ---------------------------------------------------------------------------
# 2. Elastic limit: no attenuation field == verified elastic propagator
# ---------------------------------------------------------------------------
def test_reduces_to_elastic_2d():
    acq = _acq_2d()
    space = ModelSpace(n=(NZ, NX), d=(D, D), fields=("vp", "vs", "ro"))
    m = _perturb(torch.stack([_full(NZ, NX, VP), _full(NZ, NX, VS), _full(NZ, NX, RO)]))
    F_el = SEMElasticPropagator2D(space, acq, **OPTS)
    F_ve = SEMViscoElasticPropagator2D(space, acq, **VISCO_OPTS)

    m0 = m.clone().requires_grad_(True)
    d0 = F_el(m0)
    (d0**2).sum().backward()
    g0 = m0.grad.detach()
    m1 = m.clone().requires_grad_(True)
    d1 = F_ve(m1)
    (d1**2).sum().backward()
    g1 = m1.grad.detach()

    assert torch.allclose(d0.detach(), d1.detach(), rtol=1e-6, atol=0.0), (
        f"forward differs: {float((d0 - d1).abs().max() / d0.abs().max()):.2e}"
    )
    assert torch.allclose(g0, g1, rtol=1e-5, atol=0.0)


def test_reduces_to_elastic_3d():
    nz = ny = nx = 14
    src = np.array([[nz // 2 * D, ny // 2 * D, 3 * D]])
    rec_z = np.linspace(3 * D, (nz - 3) * D, 6)
    rec = np.stack(
        [rec_z, np.full_like(rec_z, ny // 2 * D), np.full_like(rec_z, (nx - 3) * D)],
        axis=1,
    )
    acq = Acquisition(
        src,
        rec,
        120,
        DT,
        wavelet=ricker(F0, 120, DT, amp0=1e9),
        src_comp="fz",
        rec_comp=("vz",),
    )
    space = ModelSpace(n=(nz, ny, nx), d=(D, D, D), fields=("vp", "vs", "ro"))
    m = torch.stack(
        [
            torch.full((nz, ny, nx), VP, dtype=torch.float64),
            torch.full((nz, ny, nx), VS, dtype=torch.float64),
            torch.full((nz, ny, nx), RO, dtype=torch.float64),
        ]
    )
    F_el = SEMElasticPropagator3D(space, acq, degree=2)
    F_ve = SEMViscoElasticPropagator3D(space, acq, degree=2, f_ref=F0, n_sls=3)
    d0 = F_el(m)
    d1 = F_ve(m)
    assert torch.allclose(d0, d1, rtol=1e-6, atol=0.0)


# ---------------------------------------------------------------------------
# 3. Constant-Q attenuation: spectral-ratio recovery + monotonicity
# ---------------------------------------------------------------------------
def _direct_window_spectrum(trace, t0_idx, half):
    seg = trace[max(0, t0_idx - half) : t0_idx + half]
    seg = seg * np.hanning(len(seg))
    return np.abs(np.fft.rfft(seg, n=NT))


def test_constant_Q_spectral_ratio_2d():
    # homogeneous full space, two in-line receivers at different offsets
    nz, nx = 20, 60
    src = np.array([[nz // 2 * D, 5 * D]])
    r1x, r2x = 25 * D, 50 * D
    rec = np.array([[nz // 2 * D, r1x], [nz // 2 * D, r2x]])
    acq = Acquisition(
        src,
        rec,
        NT,
        DT,
        wavelet=ricker(F0, NT, DT, amp0=1e9),
        src_comp="fx",
        rec_comp=("vx",),
    )
    space = ModelSpace(n=(nz, nx), d=(D, D), fields=("vp", "vs", "ro", "qp", "qs"))

    Q0 = 60.0
    m = torch.stack(
        [
            _full(nz, nx, VP),
            _full(nz, nx, VS),
            _full(nz, nx, RO),
            _full(nz, nx, Q0),
            _full(nz, nx, Q0),
        ]
    )
    F = SEMViscoElasticPropagator2D(
        space,
        acq,
        degree=4,
        f_ref=F0,
        n_sls=3,
        sponge_width=8 * D,
        sponge_strength=200.0,
    )
    with torch.no_grad():
        d = F(m).numpy()[0, 0]  # (nrec, nt)

    tr1, tr2 = d[0], d[1]
    dt1 = (r1x - 5 * D) / VP
    dt2 = (r2x - 5 * D) / VP
    i1, i2 = int(dt1 / DT), int(dt2 / DT)
    half = int((1.0 / F0) / DT)  # ~ one period
    A1 = _direct_window_spectrum(tr1, i1, half)
    A2 = _direct_window_spectrum(tr2, i2, half)

    f = np.fft.rfftfreq(NT, DT)
    band = (f > 0.5 * F0) & (f < 1.8 * F0)
    # ln(A1/A2) = spreading + pi f (t2 - t1) / Q  -> slope in f gives Q
    ratio = np.log(A1[band] / np.maximum(A2[band], 1e-30))
    slope = np.polyfit(f[band], ratio, 1)[0]
    Q_est = np.pi * (dt2 - dt1) / slope
    assert 0.5 * Q0 < Q_est < 1.8 * Q0, f"recovered Q={Q_est:.1f}, target {Q0}"


def test_lower_Q_attenuates_more_2d():
    acq = _acq_2d()
    fields = ("vp", "vs", "ro", "qp", "qs")
    space = ModelSpace(n=(NZ, NX), d=(D, D), fields=fields)
    base = [_full(NZ, NX, VP), _full(NZ, NX, VS), _full(NZ, NX, RO)]

    def peak_energy(Q0):
        m = torch.stack([*base, _full(NZ, NX, Q0), _full(NZ, NX, Q0)])
        F = SEMViscoElasticPropagator2D(space, acq, **VISCO_OPTS)
        with torch.no_grad():
            return float((F(m) ** 2).sum())

    e_hi, e_lo = peak_energy(200.0), peak_energy(20.0)
    assert e_lo < e_hi, "lower Q must dissipate more energy"


# ---------------------------------------------------------------------------
# 4. Differentiability in Q (finite-difference gradient check)
# ---------------------------------------------------------------------------
def test_gradient_wrt_qs_2d():
    acq = _acq_2d()
    fields = ("vp", "vs", "ro", "qp", "qs")
    space = ModelSpace(n=(NZ, NX), d=(D, D), fields=fields)
    m_bg = torch.stack(
        [
            _full(NZ, NX, VP),
            _full(NZ, NX, VS),
            _full(NZ, NX, RO),
            _full(NZ, NX, 80.0),
            _full(NZ, NX, 80.0),
        ]
    )
    F = SEMViscoElasticPropagator2D(space, acq, **VISCO_OPTS)
    with torch.no_grad():
        d_obs = F(_perturb(m_bg, pct=0.05, seed=7))

    m = m_bg.clone().requires_grad_(True)
    J = 0.5 * ((F(m) - d_obs) ** 2).sum()
    J.backward()
    g_ad = m.grad.detach()

    qs_row = 4
    rng = np.random.default_rng(0)
    coords = [
        (int(rng.integers(2, NZ - 2)), int(rng.integers(2, NX - 2))) for _ in range(4)
    ]
    h = 0.5
    for iz, ix in coords:
        mp = m_bg.clone()
        mp[qs_row, iz, ix] += h
        mm = m_bg.clone()
        mm[qs_row, iz, ix] -= h
        with torch.no_grad():
            Jp = 0.5 * float(((F(mp) - d_obs) ** 2).sum())
            Jm = 0.5 * float(((F(mm) - d_obs) ** 2).sum())
        g_fd = (Jp - Jm) / (2 * h)
        g = float(g_ad[qs_row, iz, ix])
        denom = max(abs(g_fd), abs(g), 1e-30)
        assert abs(g - g_fd) / denom < 5e-3, (
            f"qs grad mismatch at ({iz},{ix}): ad={g:.4e} fd={g_fd:.4e}"
        )


# ---------------------------------------------------------------------------
# 5. Checkpointing equivalence
# ---------------------------------------------------------------------------
def test_checkpoint_equivalence_2d():
    acq = _acq_2d()
    fields = ("vp", "vs", "ro", "qp", "qs")
    space = ModelSpace(n=(NZ, NX), d=(D, D), fields=fields)
    m = _perturb(
        torch.stack(
            [
                _full(NZ, NX, VP),
                _full(NZ, NX, VS),
                _full(NZ, NX, RO),
                _full(NZ, NX, 60.0),
                _full(NZ, NX, 60.0),
            ]
        )
    )
    F0_ = SEMViscoElasticPropagator2D(space, acq, **VISCO_OPTS)
    F8 = SEMViscoElasticPropagator2D(space, acq, checkpoint_segments=8, **VISCO_OPTS)

    mp = m.clone().requires_grad_(True)
    d = F0_(mp)
    (d**2).sum().backward()
    g = mp.grad.detach()
    mq = m.clone().requires_grad_(True)
    dc = F8(mq)
    (dc**2).sum().backward()
    gc = mq.grad.detach()

    assert torch.allclose(d.detach(), dc.detach(), rtol=1e-8, atol=0.0)
    assert torch.allclose(g, gc, rtol=1e-6, atol=0.0)
