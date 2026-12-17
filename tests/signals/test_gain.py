"""Tests for ``swit/signals/gain.py``.

AGC is locked sample-for-sample against the reference ``gain_traces`` loop,
``tpow`` against the analytic gain curve, and ``correct_3d_to_2d``
against both the reference formula and the closed-form -45 degree / ``sqrt(t)``
response of a pure tone.
"""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("scipy")

from swit.signals import gain


def _agc_reference(data, dt, window):
    """Reference ``gain_traces(..., gain_type='agc')`` AGC loop."""
    out = data.copy()
    win = max(1, int(window / dt))
    for i in range(out.shape[0]):
        trace = out[i]
        energy = np.convolve(trace**2, np.ones(win), mode="same")
        g = np.sqrt(energy)
        g[g == 0] = 1
        out[i] = trace / g
    return out


class TestAGC:
    def test_matches_reference_loop(self):
        rng = np.random.default_rng(0)
        data = rng.standard_normal((8, 500))
        out = gain.agc(data, dt=0.002, window=0.2)
        np.testing.assert_allclose(
            out, _agc_reference(data, 0.002, 0.2), rtol=1e-14, atol=0
        )

    def test_window_floor_one_sample(self):
        rng = np.random.default_rng(1)
        data = rng.standard_normal((2, 64))
        out = gain.agc(data, dt=0.002, window=1e-9)  # win -> 1 sample
        np.testing.assert_allclose(out, np.sign(data), atol=1e-12)

    def test_flattens_envelope(self):
        t = np.arange(2000) * 0.001
        tone = 5.0 * np.sin(2 * np.pi * 30.0 * t)[None, :]
        out = gain.agc(tone, dt=0.001, window=0.1)
        env = np.abs(out[0, 300:1700])
        assert env.max() < 3 * np.median(env[env > 0.01])

    def test_axis_and_purity(self):
        rng = np.random.default_rng(2)
        data = rng.standard_normal((6, 300))
        copy = data.copy()
        out = gain.agc(data, dt=0.002, window=0.1)
        np.testing.assert_array_equal(data, copy)  # input untouched
        out_t = gain.agc(data.T, dt=0.002, window=0.1, axis=0)
        np.testing.assert_allclose(out_t, out.T, rtol=1e-14)

    def test_validation(self):
        with pytest.raises(ValueError):
            gain.agc(np.zeros((2, 8)), dt=0.0)
        with pytest.raises(ValueError):
            gain.agc(np.zeros((2, 8)), dt=0.001, window=0.0)


class TestTpow:
    def test_power_curves(self):
        ones = np.ones((3, 100))
        t = np.arange(100) * 0.01
        np.testing.assert_allclose(
            gain.tpow(ones, 0.01, power=2.0), np.broadcast_to(t**2, (3, 100))
        )
        np.testing.assert_allclose(
            gain.tpow(ones, 0.01, power=1.0), np.broadcast_to(t, (3, 100))
        )

    def test_first_sample_conventions(self):
        ones = np.ones(50)
        assert gain.tpow(ones, 0.01, power=2.0)[0] == 0.0  # t[0] = 0
        neg = gain.tpow(ones, 0.01, power=-1.0)
        assert np.isfinite(neg).all()  # guarded t[0] = t[1]

    def test_dtype_and_axis(self):
        data = np.ones((2, 4, 32), dtype=np.float32)
        out = gain.tpow(data, 0.004, power=2.0)
        assert out.dtype == np.float32 and out.shape == data.shape
        out0 = gain.tpow(np.moveaxis(data, -1, 0), 0.004, 2.0, axis=0)
        np.testing.assert_allclose(np.moveaxis(out0, 0, -1), out)


class TestNormalizeTraces:
    def test_unit_peak_and_dead_traces(self):
        rng = np.random.default_rng(3)
        data = rng.standard_normal((4, 300))
        data[2] = 0.0
        out = gain.normalize_traces(data)
        peaks = np.abs(out).max(axis=-1)
        np.testing.assert_allclose(peaks[[0, 1, 3]], 1.0, rtol=1e-12)
        np.testing.assert_array_equal(out[2], 0.0)

    def test_axis(self):
        rng = np.random.default_rng(4)
        data = rng.standard_normal((5, 40))
        np.testing.assert_allclose(
            gain.normalize_traces(data.T, axis=0), gain.normalize_traces(data).T
        )


class TestBalanceTraces:
    def test_equalizes_to_median_rms(self):
        t = np.arange(400) * 0.002
        base = np.sin(2 * np.pi * 12.0 * t)
        data = np.stack([0.1 * base, base, 10.0 * base, np.zeros_like(base)])
        out = gain.balance_traces(data)
        rms = np.sqrt(np.mean(out[:3] ** 2, axis=-1))
        target = np.sqrt(np.mean(base**2))
        np.testing.assert_allclose(rms, target, rtol=1e-12)
        np.testing.assert_array_equal(out[3], 0.0)  # dead trace untouched

    def test_all_zero_input(self):
        out = gain.balance_traces(np.zeros((3, 16)))
        np.testing.assert_array_equal(out, 0.0)


class TestCorrect3DTo2D:
    def test_tone_gets_minus_45_and_sqrt_t(self):
        nt, dt = 2000, 0.001
        t = np.arange(nt) * dt
        x = np.cos(2 * np.pi * 25.0 * t)[None, :]  # 50 exact periods
        out = gain.correct_3d_to_2d(x, dt)
        t_gain = t.copy()
        t_gain[0] = t_gain[1]
        expected = np.cos(2 * np.pi * 25.0 * t - np.pi / 4) * np.sqrt(t_gain)
        np.testing.assert_allclose(out[0], expected, atol=1e-9)

    def test_zero_phase_is_pure_sqrt_t_gain(self):
        rng = np.random.default_rng(5)
        data = rng.standard_normal((3, 512))
        out = gain.correct_3d_to_2d(data, 0.004, phase_deg=0.0)
        t = np.arange(512) * 0.004
        t[0] = t[1]
        np.testing.assert_allclose(out, data * np.sqrt(t), atol=1e-9)

    def test_matches_analytic_formula(self):
        rng = np.random.default_rng(6)
        data = rng.standard_normal((3, 512))
        spec = np.fft.rfft(data, axis=-1) * np.exp(1j * np.deg2rad(-45.0))
        ref = np.fft.irfft(spec, n=512, axis=-1)
        t = np.arange(512) * 0.004
        t[0] = t[1]
        ref *= np.sqrt(t)
        np.testing.assert_allclose(gain.correct_3d_to_2d(data, 0.004), ref, atol=1e-12)

    def test_axis_and_dtype(self):
        rng = np.random.default_rng(7)
        data = rng.standard_normal((2, 3, 128)).astype(np.float32)
        out = gain.correct_3d_to_2d(data, 0.004)
        assert out.shape == data.shape and out.dtype == np.float32
        out0 = gain.correct_3d_to_2d(np.moveaxis(data, -1, 0), 0.004, axis=0)
        np.testing.assert_allclose(np.moveaxis(out0, 0, -1), out, atol=1e-6)

    def test_validation(self):
        with pytest.raises(ValueError):
            gain.correct_3d_to_2d(np.zeros((2, 8)), dt=0.0)
