"""SpectralMesh3D geometry and free-surface tagging (pure-numpy, no torch).

- structured box: diagonal-mass geometry integrates the domain volume, the
  curvilinear metrics are diagonal, and the top face is tagged as the free
  surface (every other boundary is handled by the absorbing sponge);
- topography via the extrusion path (structured footprint ->
  ``extrude_footprint`` -> ``from_hex``) preserves a positive Jacobian and
  integrates the true deformed volume;
- ``from_hex`` merges shared nodes (continuity) and integrates sheared-element
  volume exactly; the tolerance-based merge heals near-duplicate nodes, and
  coincident-but-unmerged nodes are rejected as a cracked mesh;
- ``save``/``load`` round-trips a mesh.
"""

from __future__ import annotations

import numpy as np
import pytest

from swit.physics.deepsem import SpectralMesh3D, extrude_footprint


def test_structured_volume_and_metrics():
    Lx, Ly, Lz = 300.0, 250.0, 200.0
    m = SpectralMesh3D.structured(
        degree=4,
        nx_elements=5,
        ny_elements=4,
        nz_elements=3,
        width=Lx,
        breadth=Ly,
        depth=Lz,
    )
    assert m.mass_geometry.sum() == pytest.approx(Lx * Ly * Lz)
    off = max(
        np.abs(m.xiy).max(),
        np.abs(m.xiz).max(),
        np.abs(m.etax).max(),
        np.abs(m.etaz).max(),
        np.abs(m.zetax).max(),
        np.abs(m.zetay).max(),
    )
    assert off < 1e-10  # axis-aligned box -> diagonal metrics


def test_free_surface_tagging():
    Lx, Ly, Lz = 300.0, 250.0, 200.0
    m = SpectralMesh3D.structured(
        degree=4,
        nx_elements=5,
        ny_elements=4,
        nz_elements=3,
        width=Lx,
        breadth=Ly,
        depth=Lz,
    )
    z = m.coords[:, 2]
    top = np.where(z == z.min())[0]
    # exactly the top plane is tagged free surface; the sponge (not the mesh)
    # handles the sides/bottom, so no Stacey weights exist on the mesh anymore
    assert set(m.free_surface_nodes.tolist()) == set(top.tolist())
    assert not hasattr(m, "stacey_wx")
    # every boundary node is recorded (diagnostic); interior nodes are not
    assert m.boundary_nodes.size > m.free_surface_nodes.size


def _structured_footprint(Lx, Ly, nx, ny):
    gx = np.linspace(0.0, Lx, nx + 1)
    gy = np.linspace(0.0, Ly, ny + 1)
    GX, GY = np.meshgrid(gx, gy, indexing="ij")
    xy = np.stack([GX.reshape(-1), GY.reshape(-1)], axis=1)

    def nid(i, j):
        return i * (ny + 1) + j

    quads = np.array(
        [
            [nid(i, j), nid(i + 1, j), nid(i + 1, j + 1), nid(i, j + 1)]
            for i in range(nx)
            for j in range(ny)
        ],
        dtype=np.int64,
    )
    return xy, quads


def test_extruded_topography_volume():
    # topography goes through the extrusion path: structured footprint ->
    # extrude_footprint -> from_hex, so node coordinates stay consistent with
    # the trilinear element geometry by construction.
    Lx, Ly, Lz = 300.0, 250.0, 200.0

    def topo(x, y):
        return -20.0 * np.exp(-(((x - 150.0) / 80.0) ** 2 + ((y - 125.0) / 80.0) ** 2))

    foot_xy, foot_quads = _structured_footprint(Lx, Ly, 24, 20)
    fracs = np.linspace(0.0, 1.0, 5)
    verts, hexes = extrude_footprint(foot_xy, foot_quads, fracs, Lz, topography=topo)
    m = SpectralMesh3D.from_hex(verts, hexes, degree=3)
    gx = np.linspace(0, Lx, 601)
    gy = np.linspace(0, Ly, 601)
    X, Y = np.meshgrid(gx, gy, indexing="ij")
    integ = np.trapezoid if hasattr(np, "trapezoid") else np.trapz
    true_vol = integ(integ(Lz - topo(X, Y), gy, axis=1), gx)
    assert m.mass_geometry.sum() == pytest.approx(true_vol, rel=2e-3)
    assert m.coords[:, 2].min() == pytest.approx(-20.0, abs=1.0)


def test_from_hex_sheared_volume_and_continuity():
    # single sheared hex: shear preserves volume (100^3)
    base = (
        np.array(
            [
                [0, 0, 0],
                [1, 0, 0],
                [1, 1, 0],
                [0, 1, 0],
                [0, 0, 1],
                [1, 0, 1],
                [1, 1, 1],
                [0, 1, 1],
            ],
            float,
        )
        * 100.0
    )
    shear = base.copy()
    shear[4:, 0] += 40.0
    mh = SpectralMesh3D.from_hex(shear, np.arange(8)[None, :], degree=4)
    assert mh.mass_geometry.sum() == pytest.approx(1.0e6, rel=1e-9)

    # 2-hex stack sharing an interior face -> merged (continuous) node count
    v = (
        np.array(
            [
                [0, 0, 0],
                [1, 0, 0],
                [1, 1, 0],
                [0, 1, 0],
                [0, 0, 1],
                [1, 0, 1],
                [1, 1, 1],
                [0, 1, 1],
                [2, 0, 0],
                [2, 1, 0],
                [2, 0, 1],
                [2, 1, 1],
            ],
            float,
        )
        * 100
    )
    hexes = np.array([[0, 1, 2, 3, 4, 5, 6, 7], [1, 8, 9, 2, 5, 10, 11, 6]])
    ms = SpectralMesh3D.from_hex(v, hexes, degree=3)
    assert ms.n_nodes < 2 * (3 + 1) ** 3  # shared face merged
    assert ms.mass_geometry.sum() == pytest.approx(2.0e6, rel=1e-9)


def test_from_hex_merges_near_duplicate_nodes():
    # the shared-face corners of the second cube are perturbed by ~1e-13 —
    # a floating-point-level duplicate that plain rounded-key hashing can
    # split; the tolerance merge must heal it into a continuous mesh.
    base = np.array(
        [
            [0, 0, 0],
            [1, 0, 0],
            [1, 1, 0],
            [0, 1, 0],
            [0, 0, 1],
            [1, 0, 1],
            [1, 1, 1],
            [0, 1, 1],
        ],
        float,
    )
    shift = [*base, 1.0, 0.0, 0.0]
    shift[[0, 3, 4, 7]] += 1.0e-13
    verts = np.vstack([base, shift])
    hexes = np.array([np.arange(8), np.arange(8) + 8])
    m = SpectralMesh3D.from_hex(verts, hexes, degree=2)
    ref = SpectralMesh3D.structured(
        degree=2,
        nx_elements=2,
        ny_elements=1,
        nz_elements=1,
        width=2.0,
        breadth=1.0,
        depth=1.0,
    )
    assert m.n_nodes == ref.n_nodes


def test_from_hex_rejects_cracked_mesh():
    # same geometry, but with a merge tolerance too tight to merge the
    # duplicates: the build must refuse the resulting zero-width crack
    # instead of silently producing a spurious internal free surface.
    base = np.array(
        [
            [0, 0, 0],
            [1, 0, 0],
            [1, 1, 0],
            [0, 1, 0],
            [0, 0, 1],
            [1, 0, 1],
            [1, 1, 1],
            [0, 1, 1],
        ],
        float,
    )
    shift = [*base, 1.0, 0.0, 0.0]
    shift[[0, 3, 4, 7]] += 1.0e-13
    verts = np.vstack([base, shift])
    hexes = np.array([np.arange(8), np.arange(8) + 8])
    with pytest.raises(ValueError, match="crack"):
        SpectralMesh3D.from_hex(verts, hexes, degree=2, tol=1e-15)


def test_nearest_nodes_batch_matches_bruteforce():
    m = SpectralMesh3D.structured(
        degree=3,
        nx_elements=3,
        ny_elements=2,
        nz_elements=2,
        width=300.0,
        breadth=250.0,
        depth=200.0,
    )
    pts = np.random.default_rng(1).uniform([0, 0, 0], [300, 250, 200], (40, 3))
    ids = m.nearest_nodes(pts)
    d2 = ((m.coords[None, :, :] - pts[:, None, :]) ** 2).sum(-1)
    assert np.array_equal(ids, np.argmin(d2, axis=1))
    # scalar convenience wrapper agrees
    assert m.nearest_node(*pts[0]) == ids[0]


def test_save_load_roundtrip(tmp_path):
    m = SpectralMesh3D.structured(
        degree=3,
        nx_elements=2,
        ny_elements=2,
        nz_elements=2,
        width=100.0,
        breadth=100.0,
        depth=100.0,
    )
    path = tmp_path / "mesh.npz"
    m.save(path)
    m2 = SpectralMesh3D.load(path)
    assert m2.n_nodes == m.n_nodes
    assert np.allclose(m2.weight_jac, m.weight_jac)
    assert np.array_equal(m2.ibool, m.ibool)


def test_from_meshio_requires_hexahedra():
    pytest.importorskip("meshio")
    import meshio

    pts = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], float)
    tet = meshio.Mesh(points=pts, cells=[("tetra", np.array([[0, 1, 2, 3]]))])
    with pytest.raises(ValueError, match="hexahedr"):
        SpectralMesh3D.from_meshio(tet, degree=2)


if __name__ == "__main__":
    import sys

    sys.exit(pytest.main([__file__, "-v"]))
