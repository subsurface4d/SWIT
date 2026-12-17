"""Light behavior tests for the ``swit.models.synthetic`` builders.

Builders produce the documented layer/anomaly/checkerboard values.
"""

from __future__ import annotations

import numpy as np
import pytest

from swit.models.synthetic import (
    build_checkerboard,
    build_ellipse_anomaly,
    build_gaussian_anomaly,
    build_layered_model,
    build_marmousi2_nearsurface,
)


def test_layered_model_values() -> None:
    m = build_layered_model(
        nx=5,
        nz=10,
        dh=10.0,
        depths=[30.0, 60.0],
        velocities=[1500.0, 2500.0, 3500.0],
    )
    assert m.shape == (10, 5) and m.dtype == np.float32
    assert np.all(m[0:3] == 1500.0)  # z = 0, 10, 20
    assert np.all(m[3:6] == 2500.0)  # z = 30, 40, 50
    assert np.all(m[6:] == 3500.0)  # bottom half-space


def test_layered_model_matched_lengths() -> None:
    """len(velocities) == len(depths): last velocity fills to bottom."""
    m = build_layered_model(
        nx=3,
        nz=6,
        dh=10.0,
        depths=[20.0, 40.0],
        velocities=[1000.0, 2000.0],
    )
    assert np.all(m[0:2] == 1000.0)
    assert np.all(m[2:] == 2000.0)  # rows z >= 20 filled by the last value


def test_ellipse_anomaly_inside_outside() -> None:
    m = build_ellipse_anomaly(
        nx=7,
        nz=7,
        dh=10.0,
        center=(30.0, 30.0),
        radii=(15.0, 15.0),
        value=500.0,
    )
    assert m.shape == (7, 7)
    assert m[3, 3] == 500.0  # center
    assert m[0, 0] == 0.0  # far corner
    assert m[3, 0] == 0.0  # outside the x radius


@pytest.mark.parametrize(
    "cutoff,zeroed,kept", [("top", (2, 3), (4, 3)), ("bottom", (4, 3), (2, 3))]
)
def test_ellipse_anomaly_cutoff(cutoff, zeroed, kept) -> None:
    m = build_ellipse_anomaly(
        nx=7,
        nz=7,
        dh=10.0,
        center=(30.0, 30.0),
        radii=(15.0, 15.0),
        value=500.0,
        cutoff=cutoff,
    )
    assert m[zeroed] == 0.0
    assert m[kept] == 500.0
    assert m[3, 3] == 500.0  # the center row survives either cutoff


def test_gaussian_anomaly_peak_and_purity() -> None:
    base = np.full((11, 11), 2000.0, dtype=np.float32)
    out = build_gaussian_anomaly(
        base,
        dh=10.0,
        center=(50.0, 50.0),
        sigmas=(20.0, 20.0),
        amplitude=100.0,
    )
    assert out[5, 5] == pytest.approx(2100.0)  # peak exactly at the center
    assert out[0, 0] < 2100.0
    assert np.all(base == 2000.0)  # input untouched (copy semantics)


def test_gaussian_anomaly_cutoff_top() -> None:
    base = np.zeros((11, 11), dtype=np.float64)
    out = build_gaussian_anomaly(
        base,
        dh=10.0,
        center=(50.0, 50.0),
        sigmas=(20.0, 20.0),
        amplitude=100.0,
        cutoff="top",
    )
    assert np.all(out[:5, :] == 0.0)  # above center zeroed
    assert out[5, 5] == pytest.approx(100.0)


def test_checkerboard_pattern() -> None:
    m = build_checkerboard(
        nx=20,
        nz=20,
        dx=10.0,
        dz=10.0,
        period_x=200.0,
        period_z=200.0,
        amplitude=50.0,
    )
    assert m.shape == (20, 20)
    assert np.abs(m).max() <= 50.0 + 1e-9
    assert m[5, 5] == pytest.approx(50.0)  # quarter period: + peak
    assert m[5, 15] == pytest.approx(-50.0)  # opposite check: - peak
    assert m[0, :] == pytest.approx(0.0)  # nodal line at z = 0


def test_marmousi2_nearsurface_shapes_and_units() -> None:
    vp, vs, ro = build_marmousi2_nearsurface(nx=60, nz=40, dh=1.5)
    for field in (vp, vs, ro):
        assert field.shape == (40, 60) and field.dtype == np.float32
    # near-surface velocities and Gardner density are physically sane
    assert 120.0 <= vs.min() < vs.max() <= 1200.0
    assert np.all(vp > vs)  # P faster than S everywhere
    assert 1000.0 < ro.min() and ro.max() < 3000.0


def test_marmousi2_nearsurface_compaction_and_ratio() -> None:
    vp, vs, _ = build_marmousi2_nearsurface(channel=False, seed=None)
    # shear velocity increases with depth (laterally averaged compaction)
    col = vs.mean(axis=1)
    assert np.all(np.diff(col) > 0.0)
    # vp/vs eases from a high near-surface Poisson ratio to a lower one
    assert (vp / vs)[0].mean() > (vp / vs)[-1].mean()


def test_marmousi2_nearsurface_channel_lowers_vs() -> None:
    _, vs_ch, _ = build_marmousi2_nearsurface(channel=True, seed=None)
    _, vs_no, _ = build_marmousi2_nearsurface(channel=False, seed=None)
    # the lens only removes velocity, and by a meaningful amount
    assert np.all(vs_ch <= vs_no + 1e-3)
    assert (vs_no - vs_ch).max() > 50.0
