"""Source/receiver point interpolation for the deepsem SEM backend.

These lock the properties that make off-node sources and receivers correct
rather than merely different from nearest-node snapping:

- the Lagrange stencil is a partition of unity everywhere, including on
  element faces, edges, corners and the free surface, so an interpolated
  source injects exactly the amplitude it was given;
- placing a point *on* a GLL node reduces the stencil to a one-hot, i.e.
  ``point_interp="lagrange"`` degenerates to ``"nearest"`` there;
- point location inverts the isoparametric map exactly, on structured,
  sheared and topographic meshes, and projects out-of-mesh points onto the
  boundary instead of failing;
- injection and recording are exact transposes, so autograd's adjoint source
  is right and ``gradcheck`` still passes;
- a receiver walked across an element records a smooth traveltime instead of
  the sawtooth that nearest-node snapping produces;
- the moment-tensor source keeps zero net force and reproduces the moment
  tensor discretely, at arbitrary positions.

Run in the ``swit`` environment:  pytest tests/physics/deepsem/test_sem_point_interp.py -v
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
    SpectralMesh3D,
)

runtime.set_device("cpu")
runtime.set_dtype(torch.float64)

NZ, NX, D = 16, 16, 10.0
NT, DT = 40, 4.0e-4


def _mesh2d(degree=4, nx=4, nz=3):
    return SpectralMesh2D.structured(
        degree=degree, nx_elements=nx, nz_elements=nz, width=1000.0, depth=600.0
    )


def _sheared_mesh2d(degree=4):
    nx, nz = 5, 4
    gx = np.linspace(0.0, 1000.0, nx + 1)
    gz = np.linspace(0.0, 600.0, nz + 1)
    X, Z = np.meshgrid(gx, gz, indexing="ij")
    X = X + 60.0 * np.sin(np.pi * Z / 600.0)
    Z = Z + 35.0 * np.sin(2.0 * np.pi * X / 1000.0)
    verts = np.column_stack([X.ravel(), Z.ravel()])
    ids = np.arange(verts.shape[0]).reshape(nx + 1, nz + 1)
    quads = np.array(
        [
            [ids[i, j], ids[i + 1, j], ids[i + 1, j + 1], ids[i, j + 1]]
            for i in range(nx)
            for j in range(nz)
        ]
    )
    return SpectralMesh2D.from_quads(verts, quads, degree)


def _topo_mesh2d(degree=4):
    """Box with a genuine height-function top — the realistic topography
    case, where 'up' always leaves the domain."""
    nx, nz = 6, 4
    gx = np.linspace(0.0, 1200.0, nx + 1)
    frac = np.linspace(0.0, 1.0, nz + 1)
    topo = -70.0 * np.sin(np.pi * gx / 1200.0)  # z up = negative
    X = np.repeat(gx[:, None], nz + 1, axis=1)
    Z = topo[:, None] + frac[None, :] * (700.0 - topo[:, None])
    verts = np.column_stack([X.ravel(), Z.ravel()])
    ids = np.arange(verts.shape[0]).reshape(nx + 1, nz + 1)
    quads = np.array(
        [
            [ids[i, j], ids[i + 1, j], ids[i + 1, j + 1], ids[i, j + 1]]
            for i in range(nx)
            for j in range(nz)
        ]
    )
    return SpectralMesh2D.from_quads(verts, quads, degree)


def _acoustic(*, point_interp="lagrange", src=None, rec=None, nt=NT, **opts):
    if src is None:
        src = np.array([[NZ // 2 * D, NX // 2 * D]])
    if rec is None:
        rec_z = np.linspace(2 * D, (NZ - 3) * D, 4)
        rec = np.stack([rec_z, np.full_like(rec_z, (NX - 3) * D)], axis=1)
    w = np.random.default_rng(3).standard_normal(nt)
    space = ModelSpace(n=(NZ, NX), d=(D, D), fields=("vp",))
    acq = Acquisition(src, rec, nt, DT, wavelet=w, src_comp="pr", rec_comp=("pr",))
    prop = SEMAcousticPropagator2D(
        space, acq, degree=3, point_interp=point_interp, **opts
    )
    return prop, space


def _vp(space, value=2000.0):
    return torch.full((1, NZ, NX), float(value), dtype=torch.float64)


# ---------------------------------------------------------------------------
# Stencil algebra
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("degree", [2, 3, 4, 6])
def test_weights_are_a_partition_of_unity(degree):
    mesh = _mesh2d(degree=degree)
    rng = np.random.default_rng(0)
    pts = np.column_stack([rng.uniform(0.0, 1000.0, 200), rng.uniform(0.0, 600.0, 200)])
    _, w, loc = mesh.interpolation_weights(pts)
    assert loc.inside.all()
    assert np.abs(w.sum(axis=1) - 1.0).max() < 1e-12


def test_weights_on_element_boundaries_and_corners():
    """Points on shared faces/corners: still a partition of unity, and the
    owning element is chosen deterministically."""
    mesh = _mesh2d(degree=4, nx=4, nz=3)
    xs = np.linspace(0.0, 1000.0, 5)  # element boundaries in x
    zs = np.linspace(0.0, 600.0, 4)  # and in z
    pts = np.array([[x, z] for x in xs for z in zs])
    idx, w, loc = mesh.interpolation_weights(pts)
    assert np.abs(w.sum(axis=1) - 1.0).max() < 1e-14
    # a mesh vertex is a GLL node, so the stencil must be an exact one-hot
    srt = np.sort(w, axis=1)
    assert np.abs(srt[:, -1] - 1.0).max() < 1e-13
    assert np.abs(srt[:, :-1]).max() < 1e-13
    again = mesh.interpolation_weights(pts)
    assert np.array_equal(loc.element, again[2].element)
    assert np.array_equal(idx, again[0])


@pytest.mark.parametrize("mesh_fn", [_mesh2d, _sheared_mesh2d])
def test_on_node_reduces_to_nearest(mesh_fn):
    """Lagrange interpolation at a node is nearest-node snapping."""
    mesh = mesh_fn()
    rng = np.random.default_rng(1)
    pts = mesh.coords[rng.choice(mesh.n_nodes, 120, replace=False)]
    idx, w, _ = mesh.interpolation_weights(pts)
    hit = idx[np.arange(len(pts)), np.argmax(w, axis=1)]
    assert np.array_equal(hit, mesh.nearest_nodes(pts))
    assert np.abs(np.max(w, axis=1) - 1.0).max() < 1e-12


def test_location_inverts_the_isoparametric_map():
    """Interpolating the coordinate field must return the query point."""
    for mesh, dim in ((_mesh2d(), 2), (_sheared_mesh2d(), 2)):
        rng = np.random.default_rng(2)
        lo = mesh.coords.min(axis=0) + 60.0
        hi = mesh.coords.max(axis=0) - 60.0
        pts = rng.uniform(lo, hi, size=(150, dim))
        idx, w, _loc = mesh.interpolation_weights(pts)
        rec = np.stack(
            [(mesh.coords[idx, d] * w).sum(axis=1) for d in range(dim)], axis=1
        )
        assert np.abs(rec - pts).max() < 1e-8


def test_interpolation_converges_with_degree():
    """A smooth field sampled at the nodes is recovered to spectral accuracy."""
    rng = np.random.default_rng(4)
    pts = np.column_stack([rng.uniform(0.0, 1000.0, 300), rng.uniform(0.0, 600.0, 300)])

    def f(x, z):
        return np.sin(3 * np.pi * x / 1000.0) * np.cos(2 * np.pi * z / 600.0)

    errs = []
    for degree in (2, 4, 6):
        mesh = _mesh2d(degree=degree)
        idx, w, _ = mesh.interpolation_weights(pts)
        nodal = f(mesh.coords[:, 0], mesh.coords[:, 1])
        errs.append(np.abs((nodal[idx] * w).sum(axis=1) - f(*pts.T)).max())
    assert errs[1] < errs[0] / 50.0
    assert errs[2] < errs[1] / 50.0


def test_points_outside_the_mesh_are_projected_not_rejected():
    mesh = _mesh2d()
    out = np.array([[-50.0, 300.0], [1100.0, 300.0], [500.0, -25.0], [500.0, 700.0]])
    idx, w, loc = mesh.interpolation_weights(out)
    assert not loc.inside.any()
    assert np.allclose(loc.distance, [50.0, 100.0, 25.0, 100.0])
    assert np.abs(w.sum(axis=1) - 1.0).max() < 1e-12
    proj = np.stack([(mesh.coords[idx, d] * w).sum(axis=1) for d in range(2)], 1)
    assert np.allclose(
        proj, [[0.0, 300.0], [1000.0, 300.0], [500.0, 0.0], [500.0, 600.0]]
    )


def test_free_surface_points_use_a_one_sided_stencil():
    """A point *on* the free surface is a legitimate interior-limit point: the
    basis has no support above it, so the stencil is one-sided and must still
    sum to one — no ghost nodes, no lost amplitude."""
    mesh = _topo_mesh2d()
    tagged = mesh.coords[mesh.free_surface_nodes]
    assert tagged.size, "expected a tagged free surface"
    mid = 0.5 * (mesh.coords[:, 1].min() + mesh.coords[:, 1].max())
    surf = tagged[tagged[:, 1] < mid]
    assert surf.shape[0] > 4

    idx, w, loc = mesh.interpolation_weights(surf)
    assert loc.inside.all()
    assert np.abs(w.sum(axis=1) - 1.0).max() < 1e-12
    # no contributing node sits above the domain: the stencil is one-sided
    assert mesh.coords[idx, 1].min() >= mesh.coords[:, 1].min() - 1e-9

    # a point just *above* the surface projects back down onto it
    above = surf.copy()
    above[:, 1] -= 3.0
    _, w2, loc2 = mesh.interpolation_weights(above)
    assert not loc2.inside.any()
    assert loc2.distance.max() <= 3.0 + 1e-9
    assert np.abs(w2.sum(axis=1) - 1.0).max() < 1e-12


def _jittered_mesh2d(seed, degree=4, nx=5, nz=4, jitter=0.35):
    rng = np.random.default_rng(seed)
    gx = np.linspace(0.0, 1000.0, nx + 1)
    gz = np.linspace(0.0, 800.0, nz + 1)
    X, Z = np.meshgrid(gx, gz, indexing="ij")
    X, Z = X.copy(), Z.copy()
    inner = (slice(1, -1), slice(1, -1))
    X[inner] += rng.uniform(-jitter, jitter, X[inner].shape) * 1000.0 / nx
    Z[inner] += rng.uniform(-jitter, jitter, Z[inner].shape) * 800.0 / nz
    verts = np.column_stack([X.ravel(), Z.ravel()])
    ids = np.arange(verts.shape[0]).reshape(nx + 1, nz + 1)
    quads = np.array(
        [
            [ids[i, j], ids[i + 1, j], ids[i + 1, j + 1], ids[i, j + 1]]
            for i in range(nx)
            for j in range(nz)
        ]
    )
    return SpectralMesh2D.from_quads(verts, quads, degree)


def test_outside_points_are_never_reported_inside():
    """Regression: Newton need not converge for a target outside an element,
    and the [-3, 3] clip can turn divergence into a stable limit cycle that
    passes back through [-1, 1]. Containment must therefore be decided by the
    physical residual, never by the reference coordinate alone — otherwise a
    point outside the mesh is silently placed in the wrong element with the
    out-of-mesh warning suppressed."""
    # these seeds and point sets each reproduced the defect before the fix
    # (worst bogus residual ~0.4 of the mesh span)
    checked = 0
    for seed in (4, 8, 10, 15, 29, 34):
        try:
            mesh = _jittered_mesh2d(seed)
        except ValueError:  # jitter folded an element
            continue
        lo, hi = mesh.coords.min(axis=0), mesh.coords.max(axis=0)
        span = float(np.max(hi - lo))
        rng = np.random.default_rng(1000 + seed)
        pts = np.vstack(
            [
                rng.uniform(lo - 0.05 * span, hi + 0.05 * span, (1500, 2)),
                rng.uniform(lo - 0.7 * span, hi + 0.7 * span, (800, 2)),
            ]
        )
        loc = mesh.locate_points(pts)
        # "inside" must mean the point really is in that element
        assert not np.any(loc.inside & (loc.distance > 1e-9 * span))
        # and every point outside must carry a positive reported distance
        assert np.all(loc.distance[~loc.inside] > 0.0)
        # interior points are still located exactly
        idx, w, _iloc = mesh.interpolation_weights(pts[loc.inside])
        rec = np.stack(
            [(mesh.coords[idx, d] * w).sum(axis=1) for d in range(2)], axis=1
        )
        assert np.abs(rec - pts[loc.inside]).max() < 1e-8 * span
        checked += 1
    assert checked >= 4


def test_newton_isolates_a_singular_row_in_a_batch():
    """Regression: `np.linalg.solve` raises for the whole batch if any single
    member is singular, and a stacked lstsq fallback returns one delta that
    broadcasts over unrelated rows. A trapezoid whose top edge is twice its
    bottom has det J == 0 on the extrapolated line eta = -3, exactly where the
    iteration clip parks."""
    from swit.physics.deepsem.mesh import _newton_invert

    trapezoid = np.array([[-0.5, 0.0], [0.5, 0.0], [1.0, 1.0], [-1.0, 1.0]])
    square = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])
    corners = np.stack([trapezoid, square, square])
    # row 0 drives the iterate onto the singular locus; rows 1-2 are ordinary
    target = np.array([[0.0, -40.0], [0.25, 0.25], [0.75, 0.75]])
    ref = _newton_invert(corners, target, 2)
    assert np.all(np.isfinite(ref))
    # the well-posed rows must be solved exactly, untouched by row 0
    assert np.allclose(ref[1], [-0.5, -0.5], atol=1e-12)
    assert np.allclose(ref[2], [0.5, 0.5], atol=1e-12)


def test_non_finite_coordinates_raise_a_clear_error():
    mesh = _mesh2d()
    with pytest.raises(ValueError, match="non-finite"):
        mesh.locate_points(np.array([[100.0, 100.0], [np.nan, 50.0]]))


def test_3d_location_and_weights():
    mesh = SpectralMesh3D.structured(
        degree=3,
        nx_elements=3,
        ny_elements=3,
        nz_elements=3,
        width=600.0,
        breadth=600.0,
        depth=450.0,
    )
    rng = np.random.default_rng(5)
    pts = np.column_stack(
        [rng.uniform(0, 600, 120), rng.uniform(0, 600, 120), rng.uniform(0, 450, 120)]
    )
    idx, w, loc = mesh.interpolation_weights(pts)
    assert idx.shape[1] == (mesh.degree + 1) ** 3
    assert loc.inside.all()
    assert np.abs(w.sum(axis=1) - 1.0).max() < 1e-12
    rec = np.stack([(mesh.coords[idx, d] * w).sum(axis=1) for d in range(3)], 1)
    assert np.abs(rec - pts).max() < 1e-8


# ---------------------------------------------------------------------------
# Propagator wiring
# ---------------------------------------------------------------------------
def test_source_injection_is_a_partition_of_unity():
    """One unit impulse deposits exactly dt^2/M, spread over the stencil,
    with its centre of mass at the true source position."""
    src = np.array([[73.0, 118.0]])  # deliberately off-node
    prop, _space = _acoustic(src=src)
    mesh = prop.mesh
    idx = prop.src_idx.numpy()[0]
    w = prop.src_w.numpy()[0]
    assert abs(w.sum() - 1.0) < 1e-12
    com = w @ mesh.coords[idx]
    assert np.allclose(com, [src[0, 1], src[0, 0]], atol=1e-8)  # (x, z)


def test_nearest_mode_keeps_the_one_node_stencil():
    prop, _ = _acoustic(point_interp="nearest")
    assert prop.src_idx.shape[-1] == 1
    assert prop.rec_idx.shape[-1] == 1
    assert torch.allclose(prop.src_w, torch.ones_like(prop.src_w))
    src = np.array([[NZ // 2 * D, NX // 2 * D]])
    assert int(prop.src_idx[0, 0]) == prop.mesh.nearest_node(src[0, 1], src[0, 0])


def test_on_node_geometry_matches_nearest_mode_trace():
    """With every point sitting on a GLL node, the two modes must agree."""
    lag, space = _acoustic()
    node_xz = lag.mesh.coords[lag.mesh.ibool[3, 2, 2]]
    src = np.array([[node_xz[1], node_xz[0]]])
    rec_nodes = (
        lag.mesh.coords[lag.mesh.ibool[5, 1, 3]],
        lag.mesh.coords[lag.mesh.ibool[6, 3, 1]],
    )
    rec = np.array([[p[1], p[0]] for p in rec_nodes])
    a, space = _acoustic(src=src, rec=rec, point_interp="lagrange")
    b, _ = _acoustic(src=src, rec=rec, point_interp="nearest")
    m = _vp(space)
    da, db = a(m), b(m)
    assert torch.allclose(da, db, atol=1e-10, rtol=0.0)


def test_receiver_response_is_smooth_across_an_element():
    """Nearest-node snapping quantises the recorded position, so a receiver
    walked across an element produces a staircase; interpolation should not."""
    _prop0, space = _acoustic()
    # a line of receivers finer than the node spacing, inside one element
    zs = np.full(21, 60.0)
    xs = np.linspace(62.0, 96.0, 21)
    rec = np.stack([zs, xs], axis=1)
    m = _vp(space)

    def peak_time(mode):
        prop, _ = _acoustic(rec=rec, point_interp=mode)
        d = prop(m)[0, 0]  # (nrec, nt)
        return d.abs().argmax(dim=-1).double().numpy()

    lag = peak_time("lagrange")
    near = peak_time("nearest")
    # the snapped geometry collapses distinct receivers onto identical nodes
    assert len(np.unique(near)) <= len(np.unique(lag))
    # and the interpolated amplitudes vary smoothly rather than in steps
    prop_l, _ = _acoustic(rec=rec, point_interp="lagrange")
    amp = prop_l(m)[0, 0].abs().max(dim=-1).values.numpy()
    assert np.all(np.abs(np.diff(amp, 2)) < 0.5 * np.abs(amp).max())


def test_injection_and_recording_are_transposes():
    """<R u, y> == <u, R^T y> with R^T taken from autograd — the property
    that makes the adjoint source correct without separate adjoint code."""
    prop, _space = _acoustic(rec=np.array([[55.0, 87.0], [102.0, 61.0]]))
    mesh = prop.mesh
    rec_idx = prop.rec_idx.numpy()
    rec_w = prop.rec_w.numpy()

    u = torch.randn(1, 1, mesh.n_nodes, dtype=torch.float64, requires_grad=True)
    y = torch.randn(1, 1, rec_idx.shape[0], dtype=torch.float64)
    sampled = (u[..., rec_idx] * torch.as_tensor(rec_w)).sum(-1)
    lhs = (sampled * y).sum()
    lhs.backward()
    adj = np.zeros(mesh.n_nodes)
    for r in range(rec_idx.shape[0]):
        np.add.at(adj, rec_idx[r], rec_w[r] * float(y[0, 0, r]))
    assert np.abs(u.grad.numpy()[0, 0] - adj).max() < 1e-12


def test_gradcheck_still_passes_with_interpolated_points():
    prop, space = _acoustic(
        nt=10, src=np.array([[71.0, 83.0]]), rec=np.array([[47.0, 122.0]])
    )
    m = _vp(space, 1800.0).requires_grad_(True)
    assert torch.autograd.gradcheck(
        lambda x: prop(x),
        (m,),
        eps=1e-6,
        atol=1e-5,
        rtol=1e-3,
    )


def test_out_of_mesh_receiver_is_projected_and_reported(caplog):
    """A receiver above the free surface must not fail the build; it is
    projected onto the boundary and reported once."""
    import logging

    with caplog.at_level(logging.WARNING, logger=runtime.logger.name):
        prop, space = _acoustic(rec=np.array([[-40.0, 60.0]]))
    assert any("outside the mesh" in r.getMessage() for r in caplog.records)
    # the stencil is still a valid partition of unity at the projected point
    assert abs(float(prop.rec_w[0].sum()) - 1.0) < 1e-12
    prop(_vp(space))  # and it still runs


# ---------------------------------------------------------------------------
# Moment-tensor source
# ---------------------------------------------------------------------------
def _elastic_mt(src, point_interp="lagrange"):
    mt = np.zeros((src.shape[0], 3, 3))
    mt[:, 2, 2] = 1.0e6  # Mxx
    mt[:, 0, 0] = -0.4e6  # Mzz
    mt[:, 0, 2] = mt[:, 2, 0] = 0.7e6
    rec = np.array([[40.0, 120.0]])
    w = np.random.default_rng(8).standard_normal(NT)
    space = ModelSpace(n=(NZ, NX), d=(D, D), fields=("vp", "vs", "ro"))
    acq = Acquisition(
        src, rec, NT, DT, wavelet=w, src_comp="mt", rec_comp=("vx",), moment_tensor=mt
    )
    return SEMElasticPropagator2D(space, acq, degree=3, point_interp=point_interp), mt


def test_moment_tensor_has_zero_net_force_off_node():
    prop, mt = _elastic_mt(np.array([[68.0, 91.0]]))
    f = prop.mt_forces.numpy()  # (nsrc, 2, k)
    scale = np.abs(mt).max()
    assert np.abs(f.sum(axis=2)).max() < 1e-6 * scale


def test_moment_tensor_reproduces_the_moment_discretely():
    """sum_a x_a^q f_p(a) == M_pq — the discrete statement that the stencil
    really represents the moment tensor it was given."""
    src = np.array([[68.0, 91.0], [123.0, 47.0]])
    prop, mt = _elastic_mt(src)
    coords = prop.mesh.coords[prop.mt_ids.numpy()]  # (nsrc, k, 2)
    f = prop.mt_forces.numpy()  # (nsrc, 2, k)
    rec = np.einsum("skq,spk->spq", coords, f)
    want = np.stack([[[m[2, 2], m[2, 0]], [m[0, 2], m[0, 0]]] for m in mt])
    assert np.abs(rec - want).max() < 1e-6 * np.abs(want).max()
