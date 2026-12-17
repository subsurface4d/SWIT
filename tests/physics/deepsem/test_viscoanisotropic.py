"""Verification for the visco-anisotropic elastic SEM propagators (2-D + 3-D).

Run in the ``swit`` environment (needs torch):

    pytest tests/physics/deepsem/test_viscoanisotropic.py -v

Covers the two reduction limits that make this a strict generalization, plus
constant-Q behaviour, differentiability, and checkpointing:

- **Reduces to anisotropic elastic** (2-D + 3-D): with no attenuation field the
  forward and gradient match ``SEMAnisotropicElasticPropagator{2,3}D`` to
  round-off (``Q -> inf``).
- **Reduces to isotropic viscoelastic**: with isotropic Thomsen parameters
  (``epsilon=delta=0``, no tilt) it matches ``SEMViscoElasticPropagator2D``.
- **Constant-Q in a VTI medium**: a homogeneous VTI model with ``qp=qs=Q0``
  attenuates the vertical qP arrival; a two-receiver spectral ratio recovers
  ``Q0`` within tolerance, and lower Q attenuates more.
- **Differentiability in Thomsen params and Q** (autograd vs finite difference).
- **Checkpointing equivalence.**
"""

import numpy as np
import pytest
import torch

from swit.core import runtime
from swit.core.acquisition import Acquisition
from swit.core.spaces import ModelSpace
from swit.physics.deepsem import (
    SEMAnisotropicElasticPropagator2D,
    SEMAnisotropicElasticPropagator3D,
    SEMViscoAnisotropicElasticPropagator2D,
    SEMViscoAnisotropicElasticPropagator3D,
    SEMViscoElasticPropagator2D,
)
from swit.signals.wavelets import ricker

runtime.set_device("cpu")
runtime.set_dtype(torch.float64)

NZ, NX, D = 24, 24, 10.0
NT, DT, F0 = 300, 1.0e-3, 12.0
VP, VS, RO = 2000.0, 1155.0, 2000.0
EPS, DTA, TH = 0.15, 0.05, 0.35
OPTS = {"degree": 3}
VOPTS = {"degree": 3, "f_ref": F0, "n_sls": 3}


def _full(shape, v):
    return torch.full(shape, float(v), dtype=torch.float64)


def _perturb(m, pct=0.02, seed=3):
    gen = torch.Generator().manual_seed(seed)
    return m * (1.0 + pct * torch.randn(m.shape, generator=gen, dtype=m.dtype))


def _acq_2d(src_comp="fz", rec_comp=("vz", "vx")):
    src = np.array([[NZ // 2 * D, 3 * D]])
    rec_z = np.linspace(3 * D, (NZ - 3) * D, 10)
    rec = np.stack([rec_z, np.full_like(rec_z, (NX - 3) * D)], axis=1)
    return Acquisition(
        src,
        rec,
        NT,
        DT,
        wavelet=ricker(F0, NT, DT, amp0=1e9),
        src_comp=src_comp,
        rec_comp=rec_comp,
    )


# ---------------------------------------------------------------------------
# 1. Reduces to anisotropic elastic (Q -> inf), 2-D and 3-D
# ---------------------------------------------------------------------------
def test_reduces_to_anisotropic_elastic_2d():
    acq = _acq_2d()
    fields = ("vp", "vs", "ro", "epsilon", "delta", "theta")
    space = ModelSpace(n=(NZ, NX), d=(D, D), fields=fields)
    m = _perturb(torch.stack([_full((NZ, NX), v) for v in (VP, VS, RO, EPS, DTA, TH)]))
    F_el = SEMAnisotropicElasticPropagator2D(space, acq, **OPTS)
    F_va = SEMViscoAnisotropicElasticPropagator2D(space, acq, **VOPTS)

    m0 = m.clone().requires_grad_(True)
    d0 = F_el(m0)
    (d0**2).sum().backward()
    g0 = m0.grad.detach()
    m1 = m.clone().requires_grad_(True)
    d1 = F_va(m1)
    (d1**2).sum().backward()
    g1 = m1.grad.detach()

    assert torch.allclose(d0.detach(), d1.detach(), rtol=1e-6, atol=0.0), (
        f"forward differs: {float((d0 - d1).abs().max() / d0.abs().max()):.2e}"
    )
    assert torch.allclose(g0, g1, rtol=1e-5, atol=0.0)


def test_reduces_to_anisotropic_elastic_3d():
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
    fields = ("vp", "vs", "ro", "epsilon", "delta", "gamma", "theta")
    space = ModelSpace(n=(nz, ny, nx), d=(D, D, D), fields=fields)
    m = torch.stack([_full((nz, ny, nx), v) for v in (VP, VS, RO, EPS, DTA, 0.08, TH)])
    F_el = SEMAnisotropicElasticPropagator3D(space, acq, degree=2)
    F_va = SEMViscoAnisotropicElasticPropagator3D(space, acq, degree=2, f_ref=F0)
    assert torch.allclose(F_el(m), F_va(m), rtol=1e-6, atol=0.0)


# ---------------------------------------------------------------------------
# 2. Reduces to isotropic viscoelastic (isotropic Thomsen params)
# ---------------------------------------------------------------------------
def test_reduces_to_isotropic_viscoelastic_2d():
    acq = _acq_2d()
    fields = ("vp", "vs", "ro", "qp", "qs")
    space = ModelSpace(n=(NZ, NX), d=(D, D), fields=fields)
    m = _perturb(torch.stack([_full((NZ, NX), v) for v in (VP, VS, RO, 60.0, 60.0)]))
    F_iso = SEMViscoElasticPropagator2D(space, acq, **VOPTS)
    F_va = SEMViscoAnisotropicElasticPropagator2D(space, acq, **VOPTS)
    # same fields (no epsilon/delta -> isotropic C_ref); should coincide
    assert torch.allclose(F_iso(m), F_va(m), rtol=1e-6, atol=0.0)


# ---------------------------------------------------------------------------
# 3. Constant-Q in a VTI medium: vertical qP spectral ratio
# ---------------------------------------------------------------------------
def _spec(trace, i0, half):
    seg = trace[max(0, i0 - half) : i0 + half]
    seg = seg * np.hanning(len(seg))
    return np.abs(np.fft.rfft(seg, n=NT))


def test_constant_Q_vti_spectral_ratio_2d():
    nz, nx = 60, 20
    src = np.array([[5 * D, nx // 2 * D]])  # top-centre, fz -> qP down
    z1, z2 = 25 * D, 50 * D
    rec = np.array([[z1, nx // 2 * D], [z2, nx // 2 * D]])
    acq = Acquisition(
        src,
        rec,
        NT,
        DT,
        wavelet=ricker(F0, NT, DT, amp0=1e9),
        src_comp="fz",
        rec_comp=("vz",),
    )
    fields = ("vp", "vs", "ro", "epsilon", "delta", "qp", "qs")
    space = ModelSpace(n=(nz, nx), d=(D, D), fields=fields)
    Q0 = 60.0
    m = torch.stack([_full((nz, nx), v) for v in (VP, VS, RO, EPS, DTA, Q0, Q0)])
    F = SEMViscoAnisotropicElasticPropagator2D(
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

    dt1, dt2 = (z1 - 5 * D) / VP, (z2 - 5 * D) / VP  # vertical qP speed = vp
    i1, i2 = int(dt1 / DT), int(dt2 / DT)
    half = int((1.0 / F0) / DT)
    A1, A2 = _spec(d[0], i1, half), _spec(d[1], i2, half)
    f = np.fft.rfftfreq(NT, DT)
    band = (f > 0.5 * F0) & (f < 1.8 * F0)
    slope = np.polyfit(f[band], np.log(A1[band] / np.maximum(A2[band], 1e-30)), 1)[0]
    Q_est = np.pi * (dt2 - dt1) / slope
    assert 0.4 * Q0 < Q_est < 2.2 * Q0, f"recovered Q={Q_est:.1f}, target {Q0}"


def test_lower_Q_attenuates_more_vti_2d():
    acq = _acq_2d()
    fields = ("vp", "vs", "ro", "epsilon", "delta", "qp", "qs")
    space = ModelSpace(n=(NZ, NX), d=(D, D), fields=fields)
    base = [_full((NZ, NX), v) for v in (VP, VS, RO, EPS, DTA)]

    def energy(Q0):
        m = torch.stack([*base, _full((NZ, NX), Q0), _full((NZ, NX), Q0)])
        F = SEMViscoAnisotropicElasticPropagator2D(space, acq, **VOPTS)
        with torch.no_grad():
            return float((F(m) ** 2).sum())

    assert energy(20.0) < energy(200.0)


# ---------------------------------------------------------------------------
# 4. Differentiability in Thomsen params and Q
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("row,name,h", [(3, "epsilon", 1e-3), (5, "qs", 0.5)])
def test_gradient_fd_2d(row, name, h):
    acq = _acq_2d()
    fields = ("vp", "vs", "ro", "epsilon", "delta", "qp", "qs")
    space = ModelSpace(n=(NZ, NX), d=(D, D), fields=fields)
    m_bg = torch.stack([_full((NZ, NX), v) for v in (VP, VS, RO, EPS, DTA, 80.0, 80.0)])
    F = SEMViscoAnisotropicElasticPropagator2D(space, acq, **VOPTS)
    with torch.no_grad():
        d_obs = F(_perturb(m_bg, pct=0.05, seed=7))

    m = m_bg.clone().requires_grad_(True)
    (0.5 * ((F(m) - d_obs) ** 2).sum()).backward()
    g_ad = m.grad.detach()

    rng = np.random.default_rng(0)
    for _ in range(4):
        iz, ix = int(rng.integers(2, NZ - 2)), int(rng.integers(2, NX - 2))
        mp = m_bg.clone()
        mp[row, iz, ix] += h
        mm = m_bg.clone()
        mm[row, iz, ix] -= h
        with torch.no_grad():
            Jp = 0.5 * float(((F(mp) - d_obs) ** 2).sum())
            Jm = 0.5 * float(((F(mm) - d_obs) ** 2).sum())
        g_fd = (Jp - Jm) / (2 * h)
        g = float(g_ad[row, iz, ix])
        denom = max(abs(g_fd), abs(g), 1e-30)
        assert abs(g - g_fd) / denom < 5e-3, (
            f"{name} grad mismatch at ({iz},{ix}): ad={g:.3e} fd={g_fd:.3e}"
        )


# ---------------------------------------------------------------------------
# 5. Checkpointing equivalence
# ---------------------------------------------------------------------------
def test_checkpoint_equivalence_2d():
    acq = _acq_2d()
    fields = ("vp", "vs", "ro", "epsilon", "delta", "theta", "qp", "qs")
    space = ModelSpace(n=(NZ, NX), d=(D, D), fields=fields)
    m = _perturb(
        torch.stack(
            [_full((NZ, NX), v) for v in (VP, VS, RO, EPS, DTA, TH, 60.0, 60.0)]
        )
    )
    F0_ = SEMViscoAnisotropicElasticPropagator2D(space, acq, **VOPTS)
    F8 = SEMViscoAnisotropicElasticPropagator2D(
        space, acq, checkpoint_segments=8, **VOPTS
    )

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
