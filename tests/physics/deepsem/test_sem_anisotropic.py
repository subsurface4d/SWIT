"""Verification for SEMAnisotropicElasticPropagator2D.

Run in the ``swit`` environment (needs torch):

    pytest tests/physics/deepsem/test_sem_anisotropic.py -v

Covers:

- **Reduction to isotropy** — with only ``(vp, vs, ro)`` the anisotropic
  propagator reproduces the verified :class:`SEMElasticPropagator2D` forward
  and gradient to float64 round-off (the material build takes a different
  float path, so this is ``allclose``, not bitwise).
- **VTI/TTI differentiability** — a Thomsen ``(epsilon, delta, theta)``
  model runs, and the autograd gradient of a data misfit matches an
  element-wise finite-difference gradient in the anisotropic parameters.
- **Checkpointing equivalence** — ``checkpoint_segments`` leaves the
  anisotropic forward bitwise-identical and the gradient within round-off.
"""

import numpy as np
import pytest
import torch

from swit.core import runtime
from swit.core.acquisition import Acquisition
from swit.core.spaces import ModelSpace
from swit.physics.deepsem import (
    SEMAnisotropicElasticPropagator2D,
    SEMElasticPropagator2D,
)
from swit.physics.deepsem.anisotropic import (
    _AnisoBuild2DMixin,
    _AnisoBuild3DMixin,
)
from swit.signals.wavelets import ricker

runtime.set_device("cpu")
runtime.set_dtype(torch.float64)

NZ, NX, D = 22, 22, 10.0
NT, DT, F0 = 160, 1.0e-3, 12.0
VP, VS, RO = 2000.0, 1155.0, 2000.0
# the sponge is the only absorbing boundary these backends have
SEM_OPTS = {
    "degree": 3,
    "sponge_width": 8 * D,
    "sponge_strength": 200.0,
    "sponge_include_top": True,
}


def _geom():
    src = np.array([[NZ // 2 * D, 3 * D]])
    rec_z = np.linspace(3 * D, (NZ - 3) * D, 10)
    rec = np.stack([rec_z, np.full_like(rec_z, (NX - 3) * D)], axis=1)
    return src, rec


def _acq():
    src, rec = _geom()
    return Acquisition(
        src,
        rec,
        NT,
        DT,
        wavelet=ricker(F0, NT, DT, amp0=1e9),
        src_comp="fz",
        rec_comp=("vz", "vx"),
    )


def _full(nz, nx, v):
    return torch.full((nz, nx), float(v), dtype=torch.float64)


def _perturb(m, pct=0.02, seed=3):
    gen = torch.Generator().manual_seed(seed)
    return m * (1.0 + pct * torch.randn(m.shape, generator=gen, dtype=m.dtype))


def test_reduces_to_isotropic():
    """Anisotropic class with only (vp, vs, ro) == verified isotropic class."""
    acq = _acq()
    iso_space = ModelSpace(n=(NZ, NX), d=(D, D), fields=("vp", "vs", "ro"))
    m = _perturb(torch.stack([_full(NZ, NX, VP), _full(NZ, NX, VS), _full(NZ, NX, RO)]))

    F_iso = SEMElasticPropagator2D(iso_space, acq, **SEM_OPTS)
    F_ani = SEMAnisotropicElasticPropagator2D(iso_space, acq, **SEM_OPTS)

    m0 = m.clone().requires_grad_(True)
    d0 = F_iso(m0)
    (d0**2).sum().backward()
    g0 = m0.grad.detach()

    m1 = m.clone().requires_grad_(True)
    d1 = F_ani(m1)
    (d1**2).sum().backward()
    g1 = m1.grad.detach()

    assert torch.allclose(d0.detach(), d1.detach(), rtol=1e-9, atol=0.0), (
        f"forward differs: max rel {float((d0 - d1).abs().max() / d0.abs().max()):.2e}"
    )
    assert torch.allclose(g0, g1, rtol=1e-7, atol=0.0), (
        f"gradient differs: max rel {float((g0 - g1).abs().max() / g0.abs().max()):.2e}"
    )


@pytest.mark.parametrize(
    "fields,values",
    [
        (("vp", "vs", "ro", "epsilon", "delta"), [VP, VS, RO, 0.15, 0.05]),  # VTI
        (
            ("vp", "vs", "ro", "epsilon", "delta", "theta"),
            [VP, VS, RO, 0.15, 0.05, 0.35],
        ),  # TTI (tilted)
    ],
)
def test_anisotropic_gradient_vs_fd(fields, values):
    """Autograd gradient matches an element-wise finite-difference gradient."""
    acq = _acq()
    space = ModelSpace(n=(NZ, NX), d=(D, D), fields=fields)
    m_bg = torch.stack([_full(NZ, NX, v) for v in values])
    F = SEMAnisotropicElasticPropagator2D(space, acq, **SEM_OPTS)

    with torch.no_grad():
        d_obs = F(_perturb(m_bg))

    def objective(m):
        with torch.no_grad():
            return 0.5 * float(((F(m) - d_obs) ** 2).sum())

    m = m_bg.clone().requires_grad_(True)
    J = 0.5 * ((F(m) - d_obs) ** 2).sum()
    J.backward()
    g_ad = m.grad.detach()

    # Central FD on a coarse subset of nodes per field (full grid is costly).
    rng = np.random.default_rng(0)
    nf, mz, mx = m_bg.shape
    rel_errs = []
    for f in range(nf):
        scale = float(m_bg[f].abs().mean()) or 1.0
        h = 1e-4 * scale
        for _ in range(4):
            iz, ix = int(rng.integers(mz)), int(rng.integers(mx))
            mp = m_bg.clone()
            mp[f, iz, ix] += h
            mm = m_bg.clone()
            mm[f, iz, ix] -= h
            g_fd = (objective(mp) - objective(mm)) / (2 * h)
            denom = max(abs(g_fd), abs(float(g_ad[f, iz, ix])), 1e-30)
            rel_errs.append(abs(g_fd - float(g_ad[f, iz, ix])) / denom)
    assert max(rel_errs) < 1e-5, f"max rel FD-vs-AD error {max(rel_errs):.2e}"


@pytest.mark.parametrize("segments", [4, 13])
def test_checkpoint_equivalence(segments):
    """Checkpointing leaves the TTI forward/gradient unchanged."""
    acq = _acq()
    fields = ("vp", "vs", "ro", "epsilon", "delta", "theta")
    space = ModelSpace(n=(NZ, NX), d=(D, D), fields=fields)
    m = _perturb(
        torch.stack([_full(NZ, NX, v) for v in [VP, VS, RO, 0.15, 0.05, 0.35]])
    )
    F = SEMAnisotropicElasticPropagator2D(space, acq, **SEM_OPTS)

    def fwd_grad(seg):
        F.checkpoint_segments = seg
        mm = m.clone().requires_grad_(True)
        d = F(mm)
        (d**2).sum().backward()
        return d.detach(), mm.grad.detach()

    d0, g0 = fwd_grad(0)
    d1, g1 = fwd_grad(segments)
    assert torch.equal(d0, d1), "forward differs under checkpointing"
    assert float((g0 - g1).abs().max() / g0.abs().max()) < 1e-12, "grad differs"


def test_tti_tilt_convention_matches_3d():
    """The 2-D TTI tilt must agree with the 3-D rotation at zero azimuth.

    Rotating about ``y`` only mixes ``x`` and ``z``, so the ``(xx, zz, xz)``
    sub-block of a rotated 3-D VTI tensor transforms exactly like the 2-D
    tensor under the same in-plane rotation — the two paths must agree to
    round-off, for every sign of ``theta``.

    This is the regression guard for a transposed 2-D rotation matrix, which
    tilts the symmetry axis toward ``-x`` instead of ``+x``. It leaves
    ``C11, C13, C33, C55`` untouched and only flips the sign of ``C15``/``C35``
    — so every isotropy, VTI, differentiability and checkpoint test in this
    file passes either way, while dipping-TTI forwards come out mirrored about
    the vertical and a ``theta`` inversion recovers the wrong-sign dip.
    """
    theta = torch.tensor([-0.7, -0.2, 0.0, 0.35, 0.9], dtype=torch.float64)
    n = theta.numel()
    eps, dta = 0.24, 0.10
    c33 = torch.full((n,), RO * VP**2, dtype=torch.float64)
    c55 = torch.full((n,), RO * VS**2, dtype=torch.float64)
    c11 = (1.0 + 2.0 * eps) * c33
    gap = c33 - c55
    c13 = torch.sqrt(2.0 * dta * c33 * gap + gap * gap) - c55

    a11, a13, a15, a33, a35, a55 = _AnisoBuild2DMixin._rotate_tti(
        c11, c13, c33, c55, theta
    )

    # the same medium as a 3-D VTI tensor (gamma = 0, so C66 = C44 = C55),
    # rotated by the same tilt at azimuth zero
    C = torch.zeros(n, 6, 6, dtype=torch.float64)
    C[:, 0, 0] = C[:, 1, 1] = c11
    C[:, 2, 2] = c33
    C[:, 3, 3] = C[:, 4, 4] = C[:, 5, 5] = c55
    C[:, 0, 1] = C[:, 1, 0] = c11 - 2.0 * c55
    C[:, 0, 2] = C[:, 2, 0] = c13
    C[:, 1, 2] = C[:, 2, 1] = c13
    Cr = _AnisoBuild3DMixin._rotate_voigt(C, theta, torch.zeros_like(theta))
    # 3-D Voigt rows/cols xx=0, zz=2, xz=4 are the 2-D set's xx, zz, xz
    sub = Cr[:, [0, 2, 4], :][:, :, [0, 2, 4]]

    got = torch.stack([a11, a13, a15, a33, a35, a55], dim=-1)
    want = torch.stack(
        [
            sub[:, 0, 0],
            sub[:, 0, 1],
            sub[:, 0, 2],
            sub[:, 1, 1],
            sub[:, 1, 2],
            sub[:, 2, 2],
        ],
        dim=-1,
    )
    scale = float(want.abs().max())
    assert float((got - want).abs().max()) / scale < 1e-13, (
        "2-D TTI rotation disagrees with the 3-D one at phi=0 "
        f"(max rel {float((got - want).abs().max()) / scale:.2e}); "
        "check the sign convention in _rotate_tti"
    )
    # and the tilt really is toward +x: a positive theta gives a negative C15
    assert float(a15[theta > 0].max()) < 0.0
    assert float(a15[theta < 0].min()) > 0.0


if __name__ == "__main__":
    import sys

    sys.exit(pytest.main([__file__, "-v"]))
