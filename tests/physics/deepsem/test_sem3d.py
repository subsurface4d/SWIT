"""3-D SEM propagators: contract, physics, autograd, and checkpointing.

Run in the ``swit`` environment (needs torch):

    pytest tests/physics/deepsem/test_sem3d.py -v

Covers construction/contract, an acoustic forward vs the analytical free-space
Green's function (direct arrival), the anisotropic->isotropic reduction, the
moment-tensor zero-net-force invariant, checkpointing equivalence, and a
finite-difference gradient check.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from swit.core import runtime
from swit.core.acquisition import Acquisition
from swit.core.spaces import ModelSpace
from swit.physics.base import BasePropagator
from swit.physics.deepsem import (
    SEMAcousticPropagator3D,
    SEMAnisotropicElasticPropagator3D,
    SEMElasticPropagator3D,
)
from swit.signals.wavelets import ricker

runtime.set_device("cpu")
runtime.set_dtype(torch.float64)

# small model extent (z, y, x); z downward
NZ, NY, NX, D = 13, 13, 13, 20.0
NT, DT, F0 = 140, 1.0e-3, 14.0
VP, VS, RO = 2500.0, 1400.0, 2200.0
OPTS = {"degree": 3}  # sponge-only backend (no absorbing needed for these checks)


def _acq(src_comp="pr", rec_comp=("pr",), moment_tensor=None, amp0=1.0):
    c = (NZ // 2) * D
    src = np.array([[c, c, 3 * D]])  # (z, y, x)
    rz = np.linspace(3 * D, (NZ - 3) * D, 6)
    rec = np.stack([rz, np.full_like(rz, c), np.full_like(rz, (NX - 3) * D)], axis=1)
    return Acquisition(
        src,
        rec,
        NT,
        DT,
        wavelet=ricker(F0, NT, DT, amp0=amp0),
        src_comp=src_comp,
        rec_comp=rec_comp,
        moment_tensor=moment_tensor,
    )


def _full(v):
    return torch.full((NZ, NY, NX), float(v), dtype=torch.float64)


def _perturb(m, pct=0.02, seed=3):
    gen = torch.Generator().manual_seed(seed)
    return m * (1.0 + pct * torch.randn(m.shape, generator=gen, dtype=m.dtype))


# ---------------------------------------------------------------------------
# Contract
# ---------------------------------------------------------------------------
def test_is_base_propagator_and_shapes():
    space = ModelSpace(n=(NZ, NY, NX), d=(D, D, D), fields=("vp",))
    F = SEMAcousticPropagator3D(space, _acq(), **OPTS)
    assert isinstance(F, BasePropagator)
    assert F.domain.shape == (1, NZ, NY, NX)
    assert F.range.shape == (1, 1, 6, NT)
    # diagonal-mass geometry integrates the model volume
    vol = (NZ - 1) * D * (NY - 1) * D * (NX - 1) * D
    assert F.mass_geometry.sum().item() == pytest.approx(vol)


def test_invalid_arguments():
    space = ModelSpace(n=(NZ, NY, NX), d=(D, D, D), fields=("vp",))
    with pytest.raises(ValueError, match="model fields"):
        SEMElasticPropagator3D(space, _acq(src_comp="fz", rec_comp=("vz",)))
    with pytest.raises(ValueError, match="src_comp"):
        SEMAcousticPropagator3D(space, _acq(src_comp="fz", rec_comp=("pr",)))
    # 2-D grid rejected by the 3-D backend
    with pytest.raises(ValueError, match="3-D grids only"):
        SEMAcousticPropagator3D(
            ModelSpace(n=(NZ, NX), d=(D, D), fields=("vp",)), _acq()
        )


# ---------------------------------------------------------------------------
# Physics
# ---------------------------------------------------------------------------
def test_acoustic_matches_analytic_greens():
    """Direct arrival vs p(r,t)=IFT[W(w) e^{-ikr}/(4 pi r)] in a homogeneous box,
    windowed before boundary reflections return."""
    n, d = 41, 30.0  # 1200 m box, ~40 m nodes
    space = ModelSpace(n=(n, n, n), d=(d, d, d), fields=("vp",))
    m = _full_n(n, VP)
    c = (n // 2) * d
    src = np.array([[c, c, c]])
    r_off = 300.0
    rec = np.array([[c, c, c + r_off]])
    nt, dt = 260, 1.5e-3
    acq = Acquisition(
        src,
        rec,
        nt,
        dt,
        wavelet=ricker(F0, nt, dt, amp0=1.0),
        src_comp="pr",
        rec_comp=("pr",),
    )
    F = SEMAcousticPropagator3D(space, acq, degree=4)  # no absorbing; early time
    d_sem = F.simulate(m)[0, 0, 0].numpy()
    # analytic
    r = r_off
    w_src = ricker(F0, nt, dt, amp0=1.0)
    w = w_src.numpy() if torch.is_tensor(w_src) else np.asarray(w_src)
    nfft = 1
    while nfft < 2 * nt:
        nfft <<= 1
    W = np.fft.rfft(w, n=nfft)
    om = 2 * np.pi * np.fft.rfftfreq(nfft, d=dt)
    g = np.exp(-1j * om / VP * r) / (4 * np.pi * r)
    ana = np.fft.irfft(W * g, n=nfft)[:nt]
    tt = np.arange(nt) * dt
    win = tt < 0.33
    # windowed correlation + amplitude ratio (resolution-limited but close)
    a, b = d_sem[win], ana[win]
    corr = float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))
    ratio = a.max() / b.max()
    assert corr > 0.98, f"waveform correlation {corr:.3f}"
    assert 0.8 < ratio < 1.2, f"amplitude ratio {ratio:.3f}"


def _full_n(n, v):
    # single-field model must match the domain shape (nfields=1, nz, ny, nx)
    return torch.full((1, n, n, n), float(v), dtype=torch.float64)


def test_moment_tensor_zero_net_force():
    """A moment tensor injects zero net force (sum over nodes) each component."""
    space = ModelSpace(n=(NZ, NY, NX), d=(D, D, D), fields=("vp", "vs", "ro"))
    mt = np.array([[[1.0, 0.2, 0.3], [0.2, 1.0, 0.1], [0.3, 0.1, 1.0]]]) * 1e9
    F = SEMElasticPropagator3D(space, _acq("mt", ("vz",), moment_tensor=mt), **OPTS)
    net = F.mt_forces.sum(dim=-1)  # (nsrc, 3) net force per component
    assert torch.allclose(
        net, torch.zeros_like(net), atol=1e-3 * F.mt_forces.abs().max()
    )


def test_anisotropic_reduces_to_isotropic():
    space = ModelSpace(n=(NZ, NY, NX), d=(D, D, D), fields=("vp", "vs", "ro"))
    m = _perturb(torch.stack([_full(VP), _full(VS), _full(RO)]))
    acq = _acq("fz", ("vz", "vx"), amp0=1e9)
    F_iso = SEMElasticPropagator3D(space, acq, **OPTS)
    F_ani = SEMAnisotropicElasticPropagator3D(space, acq, **OPTS)
    m0 = m.clone().requires_grad_(True)
    d0 = F_iso(m0)
    (d0**2).sum().backward()
    m1 = m.clone().requires_grad_(True)
    d1 = F_ani(m1)
    (d1**2).sum().backward()
    assert torch.allclose(d0.detach(), d1.detach(), rtol=1e-9, atol=0.0)
    assert torch.allclose(m0.grad, m1.grad, rtol=1e-7, atol=0.0)


@pytest.mark.parametrize(
    "Prop,fields,vals,acq",
    [
        (
            SEMAcousticPropagator3D,
            ("vp", "ro"),
            [VP, RO],
            _acq("pr", ("pr",), amp0=1e5),
        ),
        (
            SEMElasticPropagator3D,
            ("vp", "vs", "ro"),
            [VP, VS, RO],
            _acq("fz", ("vz", "vx"), amp0=1e9),
        ),
    ],
)
def test_checkpoint_matches_plain(Prop, fields, vals, acq):
    space = ModelSpace(n=(NZ, NY, NX), d=(D, D, D), fields=fields)
    m = _perturb(torch.stack([_full(v) for v in vals]))
    F = Prop(space, acq, **OPTS)
    F.checkpoint_segments = 0
    m0 = m.clone().requires_grad_(True)
    d0 = F(m0)
    (d0**2).sum().backward()
    g0 = m0.grad.detach()
    F.checkpoint_segments = 6
    m1 = m.clone().requires_grad_(True)
    d1 = F(m1)
    (d1**2).sum().backward()
    g1 = m1.grad.detach()
    assert torch.equal(d0.detach(), d1.detach())
    assert float((g0 - g1).abs().max() / g0.abs().max()) < 1e-12


def test_gradient_finite_difference():
    """Autograd model gradient vs a central finite difference on vp."""
    n = 11
    space = ModelSpace(n=(n, n, n), d=(D, D, D), fields=("vp",))
    m = _full_n(n, VP)
    acq = _acq_small(n)
    F = SEMAcousticPropagator3D(space, acq, degree=3)
    d_obs = F.simulate(m)

    def misfit(mm):
        return 0.5 * ((F(mm) - d_obs) ** 2).sum()

    m1 = (m * 1.03).clone().requires_grad_(True)
    J = misfit(m1)
    J.backward()
    g = m1.grad.detach()
    # FD at a few random voxels
    gen = torch.Generator().manual_seed(1)
    idx = torch.randint(0, n, (5, 3), generator=gen)
    eps = 1.0
    base = (m * 1.03).clone()
    rel = []
    for iz, iy, ix in idx.tolist():
        mp = base.clone()
        mp[0, iz, iy, ix] += eps
        mm = base.clone()
        mm[0, iz, iy, ix] -= eps
        fd = float((misfit(mp) - misfit(mm)) / (2 * eps))
        an = float(g[0, iz, iy, ix])
        rel.append(abs(fd - an) / (abs(fd) + abs(an) + 1e-30))
    assert max(rel) < 1e-4, f"FD/adjoint mismatch {max(rel):.2e}"


def _acq_small(n):
    c = (n // 2) * D
    src = np.array([[c, c, 2 * D]])
    rz = np.linspace(2 * D, (n - 2) * D, 4)
    rec = np.stack([rz, np.full_like(rz, c), np.full_like(rz, (n - 2) * D)], axis=1)
    return Acquisition(
        src,
        rec,
        90,
        1.0e-3,
        wavelet=ricker(F0, 90, 1.0e-3, amp0=1e5),
        src_comp="pr",
        rec_comp=("pr",),
    )


if __name__ == "__main__":
    import sys

    sys.exit(pytest.main([__file__, "-v"]))
