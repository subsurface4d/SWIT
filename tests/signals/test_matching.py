"""Tests for swit.signals.matching (cross-equalization)."""

from __future__ import annotations

import numpy as np
import pytest

from swit.signals.matching import (
    apply_matching_filter,
    balance_amplitude,
    estimate_matching_filter,
    remove_timeshift,
    xcorr_timelag,
)

DT = 0.002
NT = 128


def _ricker(t, f0, t0):
    a = (np.pi * f0 * (t - t0)) ** 2
    return (1.0 - 2.0 * a) * np.exp(-a)


def _fft_shift(trace, shift_samples, dt=DT):
    """Sub-sample circular delay of a trace (positive = later)."""
    nt = trace.shape[-1]
    f = np.fft.rfftfreq(nt, dt)
    ramp = np.exp(-2j * np.pi * f * shift_samples * dt)
    return np.fft.irfft(np.fft.rfft(trace, axis=-1) * ramp, n=nt, axis=-1)


class TestEstimateMatchingFilter:
    def test_recovers_known_convolution_kernel(self):
        rng = np.random.default_rng(7)
        monitor = rng.standard_normal((8, NT))
        kernel = np.zeros(NT)
        kernel[0], kernel[1], kernel[2] = 1.0, -0.5, 0.2
        kernel[-1] = 0.1  # negative-lag tap (circular convention)
        spec = np.fft.fft(kernel)
        baseline = np.real(np.fft.ifft(np.fft.fft(monitor, axis=-1) * spec, axis=-1))

        flt = estimate_matching_filter(baseline, monitor)
        assert flt.shape == (NT,)
        np.testing.assert_allclose(flt, kernel, atol=1e-10)

        matched = apply_matching_filter(monitor, flt)
        np.testing.assert_allclose(matched, baseline, atol=1e-10)

    def test_identity_filter_is_zero_lag_spike(self):
        rng = np.random.default_rng(3)
        data = rng.standard_normal((4, 64))
        flt = estimate_matching_filter(data, data)
        spike = np.zeros(64)
        spike[0] = 1.0
        np.testing.assert_allclose(flt, spike, atol=1e-12)

    def test_single_trace_input(self):
        rng = np.random.default_rng(1)
        trace = rng.standard_normal(64)
        flt = estimate_matching_filter(trace, trace)
        assert flt.shape == (64,)

    def test_shape_mismatch_raises(self):
        with pytest.raises(ValueError):
            estimate_matching_filter(np.zeros((2, 64)), np.zeros((3, 64)))


class TestApplyMatchingFilter:
    def test_length_mismatch_raises(self):
        with pytest.raises(ValueError):
            apply_matching_filter(np.zeros((2, 64)), np.zeros(32))

    def test_filter_must_be_1d(self):
        with pytest.raises(ValueError):
            apply_matching_filter(np.zeros((2, 64)), np.zeros((2, 64)))

    def test_broadcasts_over_gather_axes(self):
        rng = np.random.default_rng(5)
        data = rng.standard_normal((2, 3, 64))
        spike = np.zeros(64)
        spike[0] = 1.0
        np.testing.assert_allclose(apply_matching_filter(data, spike), data, atol=1e-12)


class TestBalanceAmplitude:
    def test_per_trace_rms_restored(self):
        rng = np.random.default_rng(11)
        baseline = rng.standard_normal((5, NT))
        scale = np.array([0.1, 0.5, 1.0, 2.0, 10.0])[:, None]
        monitor = baseline * scale
        balanced = balance_amplitude(baseline, monitor)
        np.testing.assert_allclose(balanced, baseline, atol=1e-12)

    def test_global_scaling_uses_one_factor(self):
        rng = np.random.default_rng(2)
        baseline = rng.standard_normal((4, 64))
        balanced = balance_amplitude(baseline, 3.0 * baseline, per_trace=False)
        np.testing.assert_allclose(balanced, baseline, atol=1e-12)

    def test_zero_monitor_unchanged(self):
        baseline = np.ones((2, 16))
        monitor = np.zeros((2, 16))
        np.testing.assert_array_equal(balance_amplitude(baseline, monitor), monitor)


class TestXcorrTimelag:
    def test_integer_shift_and_sign_convention(self):
        t = np.arange(NT) * DT
        baseline = np.tile(_ricker(t, 20.0, 0.12), (3, 1))
        monitor = np.roll(baseline, 5, axis=-1)  # monitor delayed 5 samples
        lags = xcorr_timelag(baseline, monitor, DT, subsample=False)
        # sign convention: monitor(t) ~ baseline(t + lag) -> delayed => lag < 0
        np.testing.assert_allclose(lags, -5 * DT, atol=1e-12)

    def test_subsample_shift_recovered(self):
        t = np.arange(NT) * DT
        baseline = _ricker(t, 20.0, 0.12)[None, :]
        shift = 3.4  # samples (integer + subsample)
        monitor = _fft_shift(baseline, shift)
        lags = xcorr_timelag(baseline, monitor, DT)
        np.testing.assert_allclose(lags, -shift * DT, atol=0.1 * DT)

    def test_subsample_refinement_stays_near_integer_peak(self):
        t = np.arange(NT) * DT
        baseline = _ricker(t, 20.0, 0.12)[None, :]
        monitor = np.roll(baseline, 4, axis=-1)
        lags = xcorr_timelag(baseline, monitor, DT, subsample=True)
        np.testing.assert_allclose(lags, -4 * DT, atol=0.05 * DT)

    def test_gather_shape(self):
        rng = np.random.default_rng(0)
        data = rng.standard_normal((2, 3, 64))
        lags = xcorr_timelag(data, data, DT)
        assert lags.shape == (2, 3)
        np.testing.assert_allclose(lags, 0.0, atol=1e-12)

    def test_shape_mismatch_raises(self):
        with pytest.raises(ValueError):
            xcorr_timelag(np.zeros((2, 64)), np.zeros((2, 32)), DT)


class TestRemoveTimeshift:
    def test_roundtrip_integer_shift(self):
        t = np.arange(NT) * DT
        baseline = np.tile(_ricker(t, 20.0, 0.12), (4, 1))
        monitor = np.roll(baseline, 6, axis=-1)
        lags = xcorr_timelag(baseline, monitor, DT, subsample=False)
        aligned = remove_timeshift(monitor, lags, DT)
        np.testing.assert_allclose(aligned, baseline, atol=1e-10)

    def test_roundtrip_subsample_shift(self):
        t = np.arange(NT) * DT
        baseline = _ricker(t, 20.0, 0.12)[None, :]
        monitor = _fft_shift(baseline, 2.7)
        lags = xcorr_timelag(baseline, monitor, DT)
        aligned = remove_timeshift(monitor, lags, DT)
        resid = np.abs(aligned - baseline).max() / np.abs(baseline).max()
        assert resid < 5e-3

    def test_scalar_lag_applies_to_all_traces(self):
        t = np.arange(NT) * DT
        baseline = np.tile(_ricker(t, 20.0, 0.12), (2, 1))
        monitor = np.roll(baseline, 3, axis=-1)
        aligned = remove_timeshift(monitor, -3 * DT, DT)
        np.testing.assert_allclose(aligned, baseline, atol=1e-10)
