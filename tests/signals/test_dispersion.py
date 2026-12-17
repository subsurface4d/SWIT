"""Tests for swit.signals.dispersion (phase-shift method)."""

from __future__ import annotations

import numpy as np
import pytest

from swit.signals.dispersion import (
    dispersion_image,
    frequency_axis,
    phase_shift_transform,
    pick_dispersion_curve,
    velocity_axis,
)

DT = 0.002
NT = 512
NX = 48


def _true_velocity(f):
    """Linear dispersion law used by the synthetic (m/s)."""
    return np.clip(900.0 - 8.0 * (np.asarray(f) - 10.0), 300.0, 2000.0)


def _dispersive_gather(offsets: np.ndarray) -> np.ndarray:
    """Numpy-only dispersive arrival: per-frequency phase velocity c(f)."""
    f = np.fft.rfftfreq(NT, DT)
    c = _true_velocity(f)
    band = np.exp(-0.5 * ((f - 15.0) / 8.0) ** 2)
    spec = band[None, :] * np.exp(
        -2j * np.pi * f[None, :] * offsets[:, None] / c[None, :]
    )
    return np.fft.irfft(spec, n=NT, axis=1)


OFFSETS = 10.0 + 5.0 * np.arange(NX)
GATHER = _dispersive_gather(OFFSETS)


class TestAxes:
    def test_velocity_axis_is_arange(self):
        np.testing.assert_array_equal(
            velocity_axis(200.0, 1000.0, 50.0), np.arange(200.0, 1000.0, 50.0)
        )

    def test_frequency_axis_band_and_padding(self):
        f = frequency_axis(NT, DT, fmin=8.0, fmax=25.0)
        assert f[0] >= 8.0 and f[-1] <= 25.0
        df = f[1] - f[0]
        np.testing.assert_allclose(df, 1.0 / (NT * DT))
        f2 = frequency_axis(NT, DT, fmin=8.0, fmax=25.0, pad_factor=2.0)
        np.testing.assert_allclose(f2[1] - f2[0], df / 2.0)


class TestPhaseShiftTransform:
    def test_ridge_peaks_at_true_phase_velocity(self):
        fv, f_axis, v_axis = phase_shift_transform(
            GATHER,
            DT,
            OFFSETS,
            vmin=300.0,
            vmax=1500.0,
            dv=5.0,
            fmin=8.0,
            fmax=25.0,
        )
        assert fv.shape == (len(v_axis), len(f_axis))
        ridge = v_axis[np.argmax(fv, axis=0)]
        assert np.abs(ridge - _true_velocity(f_axis)).max() <= 2 * 5.0

    def test_panel_normalized_to_unit_max(self):
        fv, _, _ = phase_shift_transform(
            GATHER,
            DT,
            OFFSETS,
            vmin=300.0,
            vmax=1500.0,
            dv=10.0,
            fmin=8.0,
            fmax=25.0,
        )
        np.testing.assert_allclose(np.max(np.abs(fv)), 1.0)

    def test_amp_components(self):
        for amp in ("abs", "real", "imag"):
            fv, _, _ = phase_shift_transform(
                GATHER,
                DT,
                OFFSETS,
                300.0,
                1200.0,
                20.0,
                fmin=10.0,
                fmax=20.0,
                amp=amp,
            )
            assert np.isrealobj(fv)
        with pytest.raises(ValueError):
            phase_shift_transform(GATHER, DT, OFFSETS, 300.0, 1200.0, 20.0, amp="phase")

    def test_non_2d_rejected(self):
        with pytest.raises(ValueError):
            phase_shift_transform(GATHER[0], DT, OFFSETS, 300.0, 1200.0)

    def test_exact_zero_spectrum_bins_stay_finite(self):
        # single-bin cosines leave every other rfft bin exactly zero
        n = np.arange(NT)
        gather = np.stack([np.cos(2 * np.pi * 16 * n / NT + 0.1 * i) for i in range(8)])
        fv, _, _ = phase_shift_transform(
            gather,
            DT,
            10.0 + 5.0 * np.arange(8),
            300.0,
            1200.0,
            20.0,
            fmin=5.0,
            fmax=40.0,
        )
        assert np.isfinite(fv).all()


class TestPickDispersionCurve:
    def test_picks_follow_true_curve(self):
        fv, f_axis, v_axis = phase_shift_transform(
            GATHER,
            DT,
            OFFSETS,
            vmin=300.0,
            vmax=1500.0,
            dv=5.0,
            fmin=8.0,
            fmax=25.0,
        )
        picks = pick_dispersion_curve(fv, f_axis, v_axis, smooth=5)
        assert picks.shape == f_axis.shape
        assert np.abs(picks - _true_velocity(f_axis)).max() <= 4 * 5.0

    def test_median_smoothing_suppresses_outlier_column(self):
        fv, f_axis, v_axis = phase_shift_transform(
            GATHER,
            DT,
            OFFSETS,
            vmin=300.0,
            vmax=1500.0,
            dv=5.0,
            fmin=8.0,
            fmax=25.0,
        )
        corrupted = fv.copy()
        j = len(f_axis) // 2
        corrupted[:, j] = 0.0
        corrupted[-1, j] = 10.0  # spurious ridge at the fastest velocity
        raw = pick_dispersion_curve(corrupted, f_axis, v_axis, smooth=1)
        smoothed = pick_dispersion_curve(corrupted, f_axis, v_axis, smooth=5)
        true_j = _true_velocity(f_axis[j])
        assert abs(raw[j] - true_j) > 300.0  # outlier really was picked
        assert abs(smoothed[j] - true_j) <= 6 * 5.0

    def test_shape_validation(self):
        with pytest.raises(ValueError):
            pick_dispersion_curve(np.zeros((4, 5)), np.zeros(3), np.zeros(4))


class TestDispersionImage:
    def test_two_sided_gather_and_column_normalization(self):
        offsets = np.concatenate([-OFFSETS[7::-1], OFFSETS[:8]])
        data = np.concatenate(
            [_dispersive_gather(OFFSETS[7::-1]), _dispersive_gather(OFFSETS[:8])]
        )
        fv, f_axis, v_axis = dispersion_image(
            data,
            DT,
            offsets,
            vmin=300.0,
            vmax=1200.0,
            dv=20.0,
            fmin=8.0,
            fmax=25.0,
        )
        assert fv.shape == (len(v_axis), len(f_axis))
        np.testing.assert_allclose(np.max(fv, axis=0), 1.0)

    def test_dead_traces_dropped(self):
        data = GATHER[:8].copy()
        data[3] = 0.0
        fv, _, _ = dispersion_image(
            data,
            DT,
            OFFSETS[:8],
            vmin=300.0,
            vmax=1200.0,
            dv=20.0,
            fmin=8.0,
            fmax=25.0,
        )
        assert np.isfinite(fv).all()

    def test_too_few_traces_raises(self):
        with pytest.raises(ValueError):
            dispersion_image(GATHER[:3], DT, OFFSETS[:3], vmin=300.0, vmax=1200.0)

    def test_offset_shape_checked(self):
        with pytest.raises(ValueError):
            dispersion_image(GATHER, DT, OFFSETS[:-1])
