"""Tests for ``swit/signals/resample.py``.

Round-trips must preserve band-limited signals, decimation must
suppress (not fold) energy above the new Nyquist, and the rational
``dt`` ratio guard must reject irrational resampling requests.
"""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("scipy")

from swit.signals import resample
from swit.signals.wavelets import ricker


def _amp_at(x, freq, dt):
    freqs = np.fft.rfftfreq(x.shape[-1], dt)
    amp = np.abs(np.fft.rfft(x, axis=-1))
    return amp[..., np.argmin(np.abs(freqs - freq))]


class TestInterpolateTime:
    def test_upsample_matches_analytic(self):
        coarse = ricker(15.0, 501, 0.002)
        fine = resample.interpolate_time(coarse, dt=0.002, dt_new=0.001)
        assert fine.shape == (1002,)
        ref = ricker(15.0, 1002, 0.001)
        assert np.max(np.abs(fine - ref)) < 5e-3  # unit-peak wavelet

    def test_round_trip_band_limited(self):
        dt = 0.001
        t = np.arange(2000) * dt
        x = sum(np.sin(2 * np.pi * f * t) for f in (10.0, 30.0, 70.0))
        up = resample.interpolate_time(x, dt, dt / 2)
        back = resample.interpolate_time(up, dt / 2, dt)
        assert back.shape == x.shape
        interior = slice(50, -50)
        assert np.max(np.abs(back[interior] - x[interior])) < 5e-3

    def test_identity_ratio_is_copy(self):
        x = np.arange(32, dtype=np.float64)
        out = resample.interpolate_time(x, 0.002, 0.002)
        np.testing.assert_array_equal(out, x)
        assert not np.shares_memory(out, x)

    def test_rational_ratio_two_thirds(self):
        x = np.zeros(300)
        out = resample.interpolate_time(x, 0.001, 0.0015)  # up 2, down 3
        assert out.shape == (200,)

    def test_irrational_ratio_raises(self):
        with pytest.raises(ValueError):
            resample.interpolate_time(np.zeros(64), 0.001, 0.001 * np.pi)

    def test_validation(self):
        with pytest.raises(ValueError):
            resample.interpolate_time(np.zeros(64), 0.0, 0.001)
        with pytest.raises(ValueError):
            resample.interpolate_time(np.zeros(64), 0.001, -0.001)

    def test_dtype_and_axis(self):
        rng = np.random.default_rng(0)
        data = rng.standard_normal((3, 400)).astype(np.float32)
        out = resample.interpolate_time(data, 0.002, 0.001)
        assert out.dtype == np.float32 and out.shape == (3, 800)
        out0 = resample.interpolate_time(data.T, 0.002, 0.001, axis=0)
        np.testing.assert_allclose(out0, out.T, atol=1e-6)


class TestDecimateTime:
    def test_anti_alias(self):
        dt = 0.001
        t = np.arange(4000) * dt
        # 15 Hz survives a factor-10 decimation (new Nyquist 50 Hz);
        # 80 Hz must be filtered out, not folded to 20 Hz.
        x = np.sin(2 * np.pi * 15.0 * t) + np.sin(2 * np.pi * 80.0 * t)
        y = resample.decimate_time(x, dt, factor=10)
        assert y.shape == (400,)
        in_ref = _amp_at(np.sin(2 * np.pi * 15.0 * t), 15.0, dt) / 10.0
        assert _amp_at(y, 15.0, 10 * dt) > 0.9 * in_ref
        assert _amp_at(y, 20.0, 10 * dt) < 0.05 * in_ref  # alias bin

    def test_matches_interpolate(self):
        rng = np.random.default_rng(1)
        x = rng.standard_normal(1000)
        np.testing.assert_allclose(
            resample.decimate_time(x, 0.001, 4),
            resample.interpolate_time(x, 0.001, 0.004),
            atol=1e-12,
        )

    def test_factor_one_is_copy(self):
        x = np.arange(16, dtype=float)
        out = resample.decimate_time(x, 0.001, 1)
        np.testing.assert_array_equal(out, x)
        assert not np.shares_memory(out, x)

    def test_validation(self):
        with pytest.raises(ValueError):
            resample.decimate_time(np.zeros(64), 0.001, factor=0)
        with pytest.raises(ValueError):
            resample.decimate_time(np.zeros(64), 0.001, factor=2.5)
        with pytest.raises(ValueError):
            resample.decimate_time(np.zeros(64), 0.0, factor=2)


class TestResampleTraces:
    def test_pad_and_truncate(self):
        rng = np.random.default_rng(2)
        data = rng.standard_normal((3, 250))
        padded = resample.resample_traces(data, 0.002, 0.001, nt_new=600)
        assert padded.shape == (3, 600)
        np.testing.assert_array_equal(padded[:, 500:], 0.0)  # zero pad
        cut = resample.resample_traces(data, 0.002, 0.001, nt_new=300)
        assert cut.shape == (3, 300)
        full = resample.interpolate_time(data, 0.002, 0.001)
        np.testing.assert_array_equal(cut, full[:, :300])

    def test_default_keeps_natural_length(self):
        data = np.zeros((2, 250))
        out = resample.resample_traces(data, 0.002, 0.001)
        assert out.shape == (2, 500)

    def test_validation(self):
        with pytest.raises(ValueError):
            resample.resample_traces(np.zeros((2, 64)), 0.002, 0.001, nt_new=0)
