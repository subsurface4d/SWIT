"""Mesh health check: shape metrics, stability, and resolution.

Structured boxes score perfectly; a sheared element is flagged degenerate; an
over-stretched element trips the aspect-ratio warning; and the resolution and
stable-time-step estimates behave as expected. Pure NumPy geometry.
"""

from __future__ import annotations

import numpy as np
import pytest

from swit.physics.deepsem import SpectralMesh2D, SpectralMesh3D


def test_structured_box_is_pristine_3d():
    m = SpectralMesh3D.structured(
        degree=4,
        nx_elements=6,
        ny_elements=6,
        nz_elements=6,
        width=1200.0,
        breadth=1200.0,
        depth=1200.0,
    )
    r = m.check_quality(velocity=3000.0, f_max=12.0)
    assert r.min_scaled_jacobian == pytest.approx(1.0)
    assert r.max_aspect_ratio == pytest.approx(1.0)
    assert not r.is_degenerate()
    assert r.warnings == []
    assert r.stable_dt == pytest.approx(0.3 * r.min_gll_spacing / 3000.0)
    assert "Mesh quality" in r.summary()


def test_structured_box_is_pristine_2d():
    m = SpectralMesh2D.structured(
        degree=4, nx_elements=8, nz_elements=8, width=1000.0, depth=1000.0
    )
    r = m.check_quality(velocity=2000.0, f_max=15.0)
    assert r.dim == 2
    assert r.min_scaled_jacobian == pytest.approx(1.0)
    assert r.max_aspect_ratio == pytest.approx(1.0)
    assert not r.is_degenerate()


def test_suggested_dt_scales_with_velocity_and_courant():
    m = SpectralMesh3D.structured(
        degree=3,
        nx_elements=4,
        ny_elements=4,
        nz_elements=4,
        width=400.0,
        breadth=400.0,
        depth=400.0,
    )
    r = m.check_quality()
    dt_slow = r.suggested_dt(vp_max=1500.0)
    dt_fast = r.suggested_dt(vp_max=3000.0)
    assert dt_slow == pytest.approx(2.0 * dt_fast)  # dt ~ 1/vp
    assert r.suggested_dt(vp_max=1500.0, courant=0.6) == pytest.approx(2.0 * dt_slow)
    with pytest.raises(ValueError):
        r.suggested_dt()  # no velocity known


def test_sheared_element_flagged_degenerate():
    good = np.array(
        [
            [0, 0, 0],
            [100, 0, 0],
            [100, 100, 0],
            [0, 100, 0],
            [0, 0, 100],
            [100, 0, 100],
            [100, 100, 100],
            [0, 100, 100],
        ],
        float,
    )
    bad = good.copy()
    bad[4:] += np.array([600.0, 0.0, -70.0])  # strong shear + thin
    verts = np.vstack([good, bad + np.array([400.0, 0.0, 0.0])])
    hexes = np.array([[0, 1, 2, 3, 4, 5, 6, 7], [8, 9, 10, 11, 12, 13, 14, 15]])
    m = SpectralMesh3D.from_hex(verts, hexes, 2)
    r = m.check_quality(velocity=1500.0)
    assert r.is_degenerate()
    assert r.worst_jacobian_element == 1
    assert any("degenerate" in w for w in r.warnings)
    with pytest.raises(ValueError):
        r.raise_if_degenerate()


def test_over_stretched_element_warns_on_aspect():
    # a thin but orthogonal slab: scaled Jacobian stays 1, aspect ratio is large
    box = np.array(
        [
            [0, 0, 0],
            [100, 0, 0],
            [100, 100, 0],
            [0, 100, 0],
            [0, 0, 4],
            [100, 0, 4],
            [100, 100, 4],
            [0, 100, 4],
        ],
        float,
    )
    m = SpectralMesh3D.from_hex(box, np.array([[0, 1, 2, 3, 4, 5, 6, 7]]), 2)
    r = m.check_quality(aspect_warn=10.0)
    assert r.min_scaled_jacobian == pytest.approx(1.0)  # orthogonal
    assert r.max_aspect_ratio == pytest.approx(25.0)  # 100 / 4
    assert any("over-stretched" in w for w in r.warnings)
    assert not r.is_degenerate()  # thin != degenerate


def test_resolution_warning():
    m = SpectralMesh3D.structured(
        degree=4,
        nx_elements=2,
        ny_elements=2,
        nz_elements=2,
        width=1000.0,
        breadth=1000.0,
        depth=1000.0,
    )
    # coarse mesh (500 m elements) vs a short wavelength (1500/20 = 75 m)
    r = m.check_quality(velocity=1500.0, f_max=20.0, resolution_target=1.0)
    assert r.min_elements_per_wavelength < 1.0
    assert any("under-resolved" in w for w in r.warnings)


def test_velocity_array_per_node():
    m = SpectralMesh3D.structured(
        degree=3,
        nx_elements=3,
        ny_elements=3,
        nz_elements=3,
        width=600.0,
        breadth=600.0,
        depth=600.0,
    )
    vp = 1500.0 + 2.0 * m.coords[:, 2]  # gradient with depth
    r = m.check_quality(velocity=vp, f_max=10.0)
    assert r.vp_min == pytest.approx(float(vp.min()))
    assert r.vp_max == pytest.approx(float(vp.max()))
    assert r.stable_dt == pytest.approx(0.3 * r.min_gll_spacing / r.vp_max)
    with pytest.raises(ValueError):
        m.check_quality(velocity=np.ones(5))  # wrong length
