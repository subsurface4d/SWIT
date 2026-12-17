"""Mathematical-structure tests for the deepsem SEM backend (needs torch).

These lock the *invariants* that make the discretization and its autograd
gradients correct, rather than regression baselines:

- ``gather`` / ``scatter_add`` are exact adjoints of each other;
- ``_weak_action`` is the adjoint of ``_local_gradients`` under the GLL
  ``weight_jac`` inner product (the identity that makes the assembled
  stiffness symmetric and the autograd gradient equal the adjoint-state one);
- the undamped explicit march conserves the discrete Newmark energy to
  round-off (float64);
- ``torch.autograd.gradcheck`` passes on a tiny acoustic problem (float64);
- the Bond-matrix stiffness rotation equals the rank-4 tensor rotation it
  replaced, for VTI/TTI and fully triclinic inputs;
- the Thomsen ``c13`` build keeps *finite* gradients at the admissibility
  boundary (regression: ``sqrt(clamp_min(0))`` used to emit NaN/inf there);
- ``checkpoint_segments`` in {1, "auto"} reproduce the plain march bitwise on
  CPU, and auto-mesh kwargs next to an explicit mesh are rejected.

Run in the ``swit`` environment:  pytest tests/physics/deepsem/test_sem_properties.py -v
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from swit.core import runtime
from swit.core.acquisition import Acquisition
from swit.core.spaces import ModelSpace
from swit.physics.deepsem import (
    SEMAcousticPropagator2D,
    SEMElasticPropagator2D,
    SpectralMesh2D,
    assembly,
)
from swit.physics.deepsem.anisotropic import (
    SEMAnisotropicElasticPropagator2D,
    SEMAnisotropicElasticPropagator3D,
    _safe_c13,
)

runtime.set_device("cpu")
runtime.set_dtype(torch.float64)

NZ, NX, D = 12, 12, 10.0
NT, DT = 24, 5.0e-4


def _acoustic(nt=NT, **opts):
    src = np.array([[NZ // 2 * D, NX // 2 * D]])
    rec_z = np.linspace(2 * D, (NZ - 3) * D, 4)
    rec = np.stack([rec_z, np.full_like(rec_z, (NX - 3) * D)], axis=1)
    gen = np.random.default_rng(3)
    w = gen.standard_normal(nt)
    space = ModelSpace(n=(NZ, NX), d=(D, D), fields=("vp",))
    acq = Acquisition(src, rec, nt, DT, wavelet=w, src_comp="pr", rec_comp=("pr",))
    return SEMAcousticPropagator2D(space, acq, degree=2, **opts), space


def _model(space, values, seed=7):
    m = torch.stack([torch.full((NZ, NX), float(v)) for v in values]).double()
    gen = torch.Generator().manual_seed(seed)
    return m * (1.0 + 0.02 * torch.randn(m.shape, generator=gen, dtype=m.dtype))


# ---------------------------------------------------------------------------
# gather / scatter_add adjointness:  <gather(x), y> == <x, scatter_add(y)>
# ---------------------------------------------------------------------------
def test_gather_scatter_adjoint():
    mesh = SpectralMesh2D.structured(
        degree=3, nx_elements=3, nz_elements=2, width=30.0, depth=20.0
    )
    ibool = torch.as_tensor(mesh.ibool)
    ibool_flat = torch.as_tensor(mesh.ibool.reshape(-1))
    gen = torch.Generator().manual_seed(0)
    x = torch.randn(2, 1, mesh.n_nodes, generator=gen, dtype=torch.float64)
    y = torch.randn(2, 1, *mesh.ibool.shape, generator=gen, dtype=torch.float64)
    lhs = (assembly.gather(x, ibool) * y).sum()
    rhs = (x * assembly.scatter_add(y, x, ibool_flat)).sum()
    assert torch.allclose(lhs, rhs, rtol=1e-13, atol=1e-13)


# ---------------------------------------------------------------------------
# weak action is the adjoint of the physical gradient under the wj product:
# sum_e u_e . weak(fx, fz) == sum_e wj (fx du/dx + fz du/dz)
# ---------------------------------------------------------------------------
def test_weak_action_adjoint_of_gradients():
    prop, _space = _acoustic()
    geom = prop._geometry_cached(torch.device("cpu"), torch.float64)
    gen = torch.Generator().manual_seed(1)
    u = torch.randn(1, 1, prop.n_nodes, generator=gen, dtype=torch.float64)
    u_e = assembly.gather(u, geom.ibool)
    fx = torch.randn_like(u_e)
    fz = torch.randn_like(u_e)
    du_dx, du_dz = prop._local_gradients(
        u_e, geom.deriv, geom.xix, geom.etax, geom.xiz, geom.etaz
    )
    weak = prop._weak_action(
        fx, fz, geom.deriv, geom.wj, geom.xix, geom.etax, geom.xiz, geom.etaz
    )
    lhs = (u_e * weak).sum()
    rhs = (geom.wj * (fx * du_dx + fz * du_dz)).sum()
    assert torch.allclose(lhs, rhs, rtol=1e-12, atol=1e-10)


# ---------------------------------------------------------------------------
# undamped Newmark march conserves the discrete energy
#   E_{n+1/2} = 1/2 (u_{n+1}-u_n)^T M (u_{n+1}-u_n)/dt^2 + 1/2 u_{n+1}^T K u_n
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("case", ["acoustic", "elastic"])
def test_energy_conservation(case):
    device, dtype = torch.device("cpu"), torch.float64
    if case == "acoustic":
        prop, space = _acoustic()
        m = _model(space, [2000.0])
    else:
        src = np.array([[NZ // 2 * D, NX // 2 * D]])
        rec = np.array([[2 * D, 2 * D]])
        space = ModelSpace(n=(NZ, NX), d=(D, D), fields=("vp", "vs", "ro"))
        acq = Acquisition(
            src, rec, NT, DT, wavelet=np.zeros(NT), src_comp="fz", rec_comp=("vz",)
        )
        prop = SEMElasticPropagator2D(space, acq, degree=2)
        m = _model(space, [2000.0, 1155.0, 1000.0])
    geom = prop._geometry_cached(device, dtype)
    mats = prop._prepare_mats(prop._materials(prop._nodal_fields(m)), geom)
    mass = prop._mass(mats)  # (1, n), broadcasts

    def K(u):
        return prop._stiffness(u, mats, geom)

    dt = 0.2 * prop.mesh.min_gll_spacing() / 2200.0  # well under CFL
    gen = torch.Generator().manual_seed(2)
    u_prev = torch.randn(1, prop._ncomp_state, prop.n_nodes, generator=gen, dtype=dtype)
    u_cur = u_prev.clone()  # zero velocity

    energies = []
    for _ in range(120):
        u_next = 2.0 * u_cur - u_prev - (dt * dt / mass) * K(u_cur)
        v = (u_next - u_cur) / dt
        e = 0.5 * (mass * v * v).sum() + 0.5 * (u_next * K(u_cur)).sum()
        energies.append(float(e))
        u_prev, u_cur = u_cur, u_next
    e = np.asarray(energies)
    assert abs(e - e[0]).max() <= 1e-10 * abs(e[0])


# ---------------------------------------------------------------------------
# float64 gradcheck on a tiny acoustic problem
# ---------------------------------------------------------------------------
def test_gradcheck_acoustic():
    prop, space = _acoustic(nt=6)
    m = _model(space, [2000.0]).clone().requires_grad_(True)

    def f(mm):
        return prop(mm)

    assert torch.autograd.gradcheck(f, (m,), eps=1e-6, atol=1e-6, rtol=1e-4)


# ---------------------------------------------------------------------------
# Bond rotation == rank-4 tensor rotation (the implementation it replaced)
# ---------------------------------------------------------------------------
def _rank4_rotate_2d(c11, c13, c33, c55, theta):
    n = c11.shape[0]
    cv = torch.zeros(n, 3, 3, dtype=c11.dtype)
    cv[:, 0, 0] = c11
    cv[:, 1, 1] = c33
    cv[:, 2, 2] = c55
    cv[:, 0, 1] = cv[:, 1, 0] = c13
    pair = {(0, 0): 0, (1, 1): 1, (0, 1): 2, (1, 0): 2}
    tens = torch.empty(n, 2, 2, 2, 2, dtype=c11.dtype)
    for i in range(2):
        for j in range(2):
            for k in range(2):
                for q in range(2):
                    tens[:, i, j, k, q] = cv[:, pair[(i, j)], pair[(k, q)]]
    cos, sin = torch.cos(theta), torch.sin(theta)
    rot = torch.zeros(n, 2, 2, dtype=c11.dtype)
    rot[:, 0, 0] = cos
    rot[:, 0, 1] = -sin
    rot[:, 1, 0] = sin
    rot[:, 1, 1] = cos
    r = torch.einsum("nia,njb,nkc,nld,nabcd->nijkl", rot, rot, rot, rot, tens)
    return (
        r[:, 0, 0, 0, 0],
        r[:, 0, 0, 1, 1],
        r[:, 0, 0, 0, 1],
        r[:, 1, 1, 1, 1],
        r[:, 1, 1, 0, 1],
        r[:, 0, 1, 0, 1],
    )


def _rank4_rotate_3d(C, theta, phi):
    vi = {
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
    pairs = [(0, 0), (1, 1), (2, 2), (1, 2), (0, 2), (0, 1)]
    n = C.shape[0]
    T = torch.empty(n, 3, 3, 3, 3, dtype=C.dtype)
    for i in range(3):
        for j in range(3):
            for k in range(3):
                for l in range(3):
                    T[:, i, j, k, l] = C[:, vi[(i, j)], vi[(k, l)]]
    ct, st = torch.cos(theta), torch.sin(theta)
    cp, sp = torch.cos(phi), torch.sin(phi)
    R = torch.zeros(n, 3, 3, dtype=C.dtype)
    R[:, 0, 0] = cp * ct
    R[:, 0, 1] = -sp
    R[:, 0, 2] = cp * st
    R[:, 1, 0] = sp * ct
    R[:, 1, 1] = cp
    R[:, 1, 2] = sp * st
    R[:, 2, 0] = -st
    R[:, 2, 1] = 0.0
    R[:, 2, 2] = ct
    T = torch.einsum("nia,njb,nkc,nld,nabcd->nijkl", R, R, R, R, T)
    out = torch.empty(n, 6, 6, dtype=C.dtype)
    for a, (i, j) in enumerate(pairs):
        for b, (k, l) in enumerate(pairs):
            out[:, a, b] = T[:, i, j, k, l]
    return out


def test_bond_rotation_matches_rank4_2d():
    gen = torch.Generator().manual_seed(4)
    n = 64
    c33 = 4.0 + 16.0 * torch.rand(n, generator=gen, dtype=torch.float64)
    c55 = 1.0 + 2.0 * torch.rand(n, generator=gen, dtype=torch.float64)
    c11 = c33 * (1.0 + 0.5 * torch.rand(n, generator=gen, dtype=torch.float64))
    c13 = (c33 - c55) * torch.rand(n, generator=gen, dtype=torch.float64)
    theta = (torch.rand(n, generator=gen, dtype=torch.float64) - 0.5) * np.pi
    got = SEMAnisotropicElasticPropagator2D._rotate_tti(c11, c13, c33, c55, theta)
    ref = _rank4_rotate_2d(c11, c13, c33, c55, theta)
    for g, r in zip(got, ref, strict=False):
        assert torch.allclose(g, r, rtol=1e-12, atol=1e-10)


def test_bond_rotation_matches_rank4_3d():
    gen = torch.Generator().manual_seed(5)
    n = 32
    A = torch.randn(n, 6, 6, generator=gen, dtype=torch.float64)
    C = A + A.transpose(-1, -2)  # symmetric (triclinic)
    theta = torch.rand(n, generator=gen, dtype=torch.float64) * np.pi
    phi = torch.rand(n, generator=gen, dtype=torch.float64) * 2.0 * np.pi
    got = SEMAnisotropicElasticPropagator3D._rotate_voigt(C, theta, phi)
    ref = _rank4_rotate_3d(C, theta, phi)
    assert torch.allclose(got, ref, rtol=1e-12, atol=1e-10)


# ---------------------------------------------------------------------------
# c13 gradients stay finite at the Thomsen admissibility boundary
# (regression: sqrt(clamp_min(0)) produced NaN below and inf at the boundary)
# ---------------------------------------------------------------------------
def test_safe_c13_finite_gradients_at_boundary():
    c33 = torch.tensor([4.0, 4.0, 4.0], dtype=torch.float64)
    c55 = torch.tensor([1.0, 4.0, 1.0], dtype=torch.float64)  # mid: gap == 0
    # delta at/below the boundary: arg = 2*delta*c33*gap + gap^2 <= 0
    dta = torch.tensor([-9.0 / 8.0, 0.0, -2.0], dtype=torch.float64, requires_grad=True)
    out = _safe_c13(dta, c33, c55).sum()
    out.backward()
    assert torch.isfinite(dta.grad).all()
    # and well inside the admissible region the value is untouched
    dta2 = torch.tensor([0.1], dtype=torch.float64)
    gap = 3.0
    expect = np.sqrt(2 * 0.1 * 4.0 * gap + gap * gap) - 1.0
    got = _safe_c13(
        dta2,
        torch.tensor([4.0], dtype=torch.float64),
        torch.tensor([1.0], dtype=torch.float64),
    )
    assert torch.allclose(got, torch.tensor([expect], dtype=torch.float64))


# ---------------------------------------------------------------------------
# reduced-channel viscoelastic memory (SPECFEM trace-free identity) matches a
# dense all-channel reference: R_zz(t) == -R_xx(t) in 2-D, so the stored
# layout (bulk, xx, xz) + reconstruction is exact, not an approximation
# ---------------------------------------------------------------------------
def test_visco_reduced_memory_matches_dense_reference():
    from swit.physics.deepsem import SEMViscoElasticPropagator2D

    src = np.array([[NZ // 2 * D, NX // 2 * D]])
    rec = np.array([[2 * D, 2 * D]])
    space = ModelSpace(n=(NZ, NX), d=(D, D), fields=("vp", "vs", "ro", "qp", "qs"))
    acq = Acquisition(
        src, rec, NT, DT, wavelet=np.zeros(NT), src_comp="fz", rec_comp=("vz",)
    )
    F = SEMViscoElasticPropagator2D(space, acq, degree=2, f_ref=15.0)
    m = _model(space, [2000.0, 1155.0, 1000.0, 60.0, 40.0])
    geom = F._geometry_cached(torch.device("cpu"), torch.float64)
    mats = F._prepare_mats(F._materials(F._nodal_fields(m)), geom)

    gen = torch.Generator().manual_seed(11)
    B, L = 2, F.n_sls
    E, p1 = F.ibool.shape[0], F.ibool.shape[1]
    a = F.relax_decay.double().view(1, L, 1, 1, 1)
    oma = (1.0 - F.relax_decay.double()).view(1, L, 1, 1, 1)
    dk = mats["drive_kappa"][F.ibool].movedim(-1, 0)  # (L, E, p1, p1)
    dm2 = mats["drive_mu2"][F.ibool].movedim(-1, 0)

    # evolve both representations from zero over several random-strain steps
    dense = torch.zeros(B, 4, L, E, p1, p1, dtype=torch.float64)  # bulk,xx,zz,xz
    red = F._init_memory(B, torch.device("cpu"), torch.float64)  # bulk,xx,xz
    assert red.shape[1] == 3  # reduced layout
    for _ in range(12):
        theta = torch.randn(B, E, p1, p1, generator=gen, dtype=torch.float64)
        dev_xx = torch.randn(B, E, p1, p1, generator=gen, dtype=torch.float64)
        dev_xz = torch.randn(B, E, p1, p1, generator=gen, dtype=torch.float64)
        dev = (dev_xx, -dev_xx, dev_xz)  # trace-free
        red = F._update_memory(red, theta, dev, mats)
        dense[:, 0] = a * dense[:, 0] + oma * (dk * theta.unsqueeze(1))
        for i in range(3):
            dense[:, 1 + i] = a * dense[:, 1 + i] + oma * (dm2 * dev[i].unsqueeze(1))

    assert torch.allclose(red[:, 0], dense[:, 0], rtol=1e-12, atol=1e-12)
    assert torch.allclose(red[:, 1], dense[:, 1], rtol=1e-12, atol=1e-12)  # xx
    assert torch.allclose(red[:, 2], dense[:, 3], rtol=1e-12, atol=1e-12)  # xz
    assert torch.allclose(dense[:, 2], -dense[:, 1], rtol=1e-12, atol=1e-12)

    # subtraction with the reconstructed R_zz matches the dense reference
    sU = tuple(
        torch.randn(B, E, p1, p1, generator=gen, dtype=torch.float64) for _ in range(3)
    )
    got = F._subtract_memory(sU, red)
    bulk = dense[:, 0].sum(dim=1)
    ref = (
        sU[0] - dense[:, 1].sum(dim=1) - bulk,
        sU[1] - dense[:, 2].sum(dim=1) - bulk,
        sU[2] - dense[:, 3].sum(dim=1),
    )
    for g, r in zip(got, ref, strict=False):
        assert torch.allclose(g, r, rtol=1e-12, atol=1e-12)


# ---------------------------------------------------------------------------
# checkpoint_segments = 1 and "auto" reproduce the plain march (CPU, f64)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("segments", [1, "auto"])
def test_checkpoint_one_and_auto_match_plain(segments):
    prop0, space = _acoustic()
    prop1, _ = _acoustic(checkpoint_segments=segments)
    m = _model(space, [2000.0]).clone().requires_grad_(True)
    d0 = prop0(m)
    d1 = prop1(m)
    assert torch.equal(d0, d1)
    g0 = torch.autograd.grad(d0.square().sum(), m, retain_graph=False)[0]
    m2 = m.detach().clone().requires_grad_(True)
    g1 = torch.autograd.grad(prop1(m2).square().sum(), m2)[0]
    assert torch.allclose(g0, g1, rtol=1e-12, atol=1e-12)


# ---------------------------------------------------------------------------
# auto-mesh kwargs next to an explicit mesh are rejected, not swallowed
# ---------------------------------------------------------------------------
def test_explicit_mesh_rejects_auto_mesh_kwargs():
    prop, space = _acoustic()
    src = np.array([[NZ // 2 * D, NX // 2 * D]])
    rec = np.array([[2 * D, 2 * D]])
    acq = Acquisition(
        src, rec, NT, DT, wavelet=np.zeros(NT), src_comp="pr", rec_comp=("pr",)
    )
    with pytest.raises(TypeError, match="explicit mesh"):
        SEMAcousticPropagator2D(space, acq, mesh=prop.mesh, degree=5)


if __name__ == "__main__":
    import sys

    sys.exit(pytest.main([__file__, "-v"]))
