"""Mesh generation: size fields, vertical layering, and footprint extrusion.

The size field, ``layer_fractions``, and ``extrude_footprint`` are pure NumPy
and always tested; the gmsh-backed ``box_mesh_2d`` / ``box_mesh_3d`` generators
are skipped when ``pygmsh`` is unavailable.
"""

from __future__ import annotations

import numpy as np
import pytest

from swit.physics.deepsem import (
    MeshSizeField,
    SpectralMesh3D,
    extrude_footprint,
    layer_fractions,
)

integ = np.trapezoid if hasattr(np, "trapezoid") else np.trapz


# ---------------------------------------------------------------------------
# Size field
# ---------------------------------------------------------------------------
def test_size_field_uniform_and_graded():
    u = MeshSizeField.uniform(30.0)
    assert u(0.0, 0.0) == 30.0 and u(1.0, 2.0, 3.0) == 30.0

    g = MeshSizeField.graded_by_depth(20.0, 80.0, 0.0, 500.0)
    assert g(0.0, 0.0) == pytest.approx(20.0)  # surface: fine
    assert g(0.0, 500.0) == pytest.approx(80.0)  # bottom: coarse
    assert g(0.0, 250.0) == pytest.approx(50.0)  # linear midpoint
    # clamped outside [z_top, z_bottom]
    assert g(0.0, -100.0) == pytest.approx(20.0)
    assert g(0.0, 900.0) == pytest.approx(80.0)


def test_size_field_from_grid_interpolates_and_clamps():
    ax = (np.array([0.0, 100.0]), np.array([0.0, 400.0]))  # (x, z)
    sizes = np.array([[10.0, 40.0], [10.0, 40.0]])  # depends on z only
    f = MeshSizeField.from_grid(sizes, ax)
    assert f(50.0, 0.0) == pytest.approx(10.0)
    assert f(50.0, 400.0) == pytest.approx(40.0)
    assert f(50.0, 200.0) == pytest.approx(25.0)
    assert f(50.0, 1000.0) == pytest.approx(40.0)  # clamps to border


def test_size_field_from_velocity_resolution_rule():
    ax = (np.array([0.0, 100.0]), np.array([0.0, 100.0]))
    vp = np.array([[1500.0, 1500.0], [3000.0, 3000.0]])  # x-varying
    f = MeshSizeField.from_velocity(vp, ax, f_max=10.0, elements_per_wavelength=1.0)
    # h = vp / (f_max * epw): slow material -> finer element
    assert f(0.0, 0.0) == pytest.approx(150.0)
    assert f(100.0, 0.0) == pytest.approx(300.0)
    # clamps
    fc = MeshSizeField.from_velocity(vp, ax, f_max=10.0, min_size=200.0, max_size=250.0)
    assert fc(0.0, 0.0) == pytest.approx(200.0)
    assert fc(100.0, 0.0) == pytest.approx(250.0)


# ---------------------------------------------------------------------------
# Vertical layering
# ---------------------------------------------------------------------------
def test_layer_fractions_graded_and_normalized():
    g = MeshSizeField.graded_by_depth(20.0, 85.0, 0.0, 500.0)
    fr = layer_fractions(g, 0.0, 500.0)
    assert fr[0] == 0.0 and fr[-1] == pytest.approx(1.0)
    assert np.all(np.diff(fr) > 0)  # monotone
    dz = np.diff(fr) * 500.0
    assert dz[0] < dz[-1]  # finer near surface
    assert dz[0] == pytest.approx(20.0, abs=1e-6)


def test_layer_fractions_too_fine_raises():
    tiny = MeshSizeField.uniform(0.01)
    with pytest.raises(ValueError, match="max_layers"):
        layer_fractions(tiny, 0.0, 500.0, max_layers=50)


# ---------------------------------------------------------------------------
# Footprint extrusion -> hex mesh
# ---------------------------------------------------------------------------
def _footprint(nx, ny, width, breadth):
    xs = np.linspace(0.0, width, nx + 1)
    ys = np.linspace(0.0, breadth, ny + 1)
    X, Y = np.meshgrid(xs, ys, indexing="ij")
    foot = np.column_stack([X.ravel(), Y.ravel()])

    def nid(i, j):
        return i * (ny + 1) + j

    quads = np.array(
        [
            [nid(i, j), nid(i + 1, j), nid(i + 1, j + 1), nid(i, j + 1)]
            for i in range(nx)
            for j in range(ny)
        ]
    )
    return foot, quads


def test_extrude_flat_volume_exact():
    foot, quads = _footprint(4, 3, 800.0, 600.0)
    g = MeshSizeField.graded_by_depth(20.0, 85.0, 0.0, 500.0)
    fr = layer_fractions(g, 0.0, 500.0)
    verts, hexes = extrude_footprint(foot, quads, fr, 500.0)
    m = SpectralMesh3D.from_hex(verts, hexes, 3)
    assert m.mass_geometry.sum() == pytest.approx(800.0 * 600.0 * 500.0)


def test_extrude_topography_positive_jacobian_and_volume():
    # relief across a coarse element exceeds the top layer thickness — the case
    # that folds a naive z-sorted ordering.
    foot, quads = _footprint(8, 6, 800.0, 600.0)
    g = MeshSizeField.graded_by_depth(20.0, 85.0, 0.0, 500.0)
    fr = layer_fractions(g, 0.0, 500.0, (400.0, 300.0))

    def topo(x, y):
        return -60.0 * np.exp(
            -(((x - 400.0) / 250.0) ** 2 + ((y - 300.0) / 250.0) ** 2)
        )

    verts, hexes = extrude_footprint(foot, quads, fr, 500.0, topography=topo)
    m = SpectralMesh3D.from_hex(verts, hexes, 3)  # raises on a folded element

    gx = np.linspace(0.0, 800.0, 801)
    gy = np.linspace(0.0, 600.0, 601)
    X, Y = np.meshgrid(gx, gy, indexing="ij")
    true_vol = integ(integ(500.0 - topo(X, Y), gy, axis=1), gx)
    assert m.mass_geometry.sum() == pytest.approx(true_vol, rel=5e-3)
    assert m.coords[:, 2].min() == pytest.approx(-60.0, abs=2.0)
    # the extruded mesh is well shaped
    assert not m.check_quality().is_degenerate()


def test_extrude_explicit_layers():
    foot, quads = _footprint(2, 2, 200.0, 200.0)
    fr = np.array([0.0, 0.25, 0.5, 0.75, 1.0])
    verts, hexes = extrude_footprint(foot, quads, fr, 400.0)
    assert hexes.shape == (2 * 2 * 4, 8)
    m = SpectralMesh3D.from_hex(verts, hexes, 2)
    assert m.mass_geometry.sum() == pytest.approx(200.0 * 200.0 * 400.0)


# ---------------------------------------------------------------------------
# gmsh-backed generators (optional)
# ---------------------------------------------------------------------------
def test_box_mesh_2d_quads():
    pytest.importorskip("pygmsh")
    pytest.importorskip("gmsh")
    from swit.physics.deepsem import box_mesh_2d

    def topo(x):
        return -30.0 * np.exp(-(((x - 500.0) / 200.0) ** 2))

    m = box_mesh_2d(
        width=1000.0,
        depth=800.0,
        degree=4,
        size_field=MeshSizeField.graded_by_depth(60.0, 160.0, 0.0, 800.0),
        topography=topo,
    )
    assert m.n_elements > 0
    assert not m.check_quality().is_degenerate()


def test_box_mesh_3d_hexes():
    pytest.importorskip("pygmsh")
    pytest.importorskip("gmsh")
    from swit.physics.deepsem import box_mesh_3d

    def topo(x, y):
        return -40.0 * np.exp(
            -(((x - 500.0) / 250.0) ** 2 + ((y - 400.0) / 250.0) ** 2)
        )

    m = box_mesh_3d(
        width=1000.0,
        breadth=800.0,
        depth=700.0,
        degree=3,
        size_field=MeshSizeField.graded_by_depth(120.0, 240.0, 0.0, 700.0),
        topography=topo,
    )
    assert m.n_elements > 0
    assert not m.check_quality().is_degenerate()
