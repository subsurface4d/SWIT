"""Tests for swit.signals.align (lags, alignment, moveout)."""

from __future__ import annotations

import numpy as np
import pytest

from swit.signals.align import (
    align_peak,
    align_traces,
    align_two_traces,
    linear_moveout,
    shift_traces,
    xcorr_lag,
)

DT = 0.002
NT = 128


def _ricker(t, f0, t0):
    a = (np.pi * f0 * (t - t0)) ** 2
    return (1.0 - 2.0 * a) * np.exp(-a)


class TestXcorrLag:
    def test_integer_delay_positive_lag(self):
        t = np.arange(NT) * DT
        a = _ricker(t, 20.0, 0.1)
        b = np.roll(a, 7)  # b delayed by 7 samples
        assert np.isclose(xcorr_lag(a, b, DT, subsample=False), 7 * DT)

    def test_subsample_delay(self):
        t = np.arange(NT) * DT
        a = _ricker(t, 20.0, 0.1)
        f = np.fft.rfftfreq(NT, DT)
        b = np.fft.irfft(np.fft.rfft(a) * np.exp(-2j * np.pi * f * 4.6 * DT), n=NT)
        assert abs(xcorr_lag(a, b, DT) - 4.6 * DT) < 0.1 * DT

    def test_zero_lag_for_identical(self):
        rng = np.random.default_rng(0)
        a = rng.standard_normal(64)
        assert abs(xcorr_lag(a, a, DT)) < 1e-12

    def test_requires_matching_1d_traces(self):
        with pytest.raises(ValueError):
            xcorr_lag(np.zeros((2, 8)), np.zeros((2, 8)), DT)
        with pytest.raises(ValueError):
            xcorr_lag(np.zeros(8), np.zeros(9), DT)


class TestAlignTwoTraces:
    def test_rolled_trace_realigned_exactly(self):
        t = np.arange(NT) * DT
        ref = _ricker(t, 25.0, 0.1)
        target = np.roll(ref, 9)
        np.testing.assert_array_equal(align_two_traces(ref, target), ref)

    def test_length_mismatch_raises(self):
        with pytest.raises(ValueError):
            align_two_traces(np.zeros(8), np.zeros(9))


class TestAlignTraces:
    def test_zeroes_relative_lags(self):
        t = np.arange(NT) * DT
        ref = _ricker(t, 25.0, 0.12)
        shifts = [0, 3, -4, 8, -11]
        gather = np.stack([np.roll(ref, s) for s in shifts])
        aligned = align_traces(gather, ref_id=0)
        for i in range(len(shifts)):
            np.testing.assert_array_equal(aligned[i], ref)

    def test_relative_lags_after_alignment_are_zero(self):
        t = np.arange(NT) * DT
        ref = _ricker(t, 25.0, 0.12)
        gather = np.stack([np.roll(ref, s) for s in (2, -5, 7)])
        aligned = align_traces(gather, ref_id=0)
        for i in range(aligned.shape[0]):
            lag = xcorr_lag(aligned[0], aligned[i], DT, subsample=False)
            assert lag == 0.0

    def test_ref_id_out_of_bounds(self):
        with pytest.raises(ValueError):
            align_traces(np.zeros((3, 16)), ref_id=3)


class TestAlignPeak:
    def test_peaks_moved_to_target_time(self):
        t = np.arange(NT) * DT
        gather = np.stack([_ricker(t, 25.0, tp) for tp in (0.05, 0.1, 0.18)])
        aligned = align_peak(gather, dt=DT, target_time=0.12)
        target_idx = int(0.12 / DT)
        peaks = np.argmax(np.abs(aligned), axis=-1)
        np.testing.assert_array_equal(peaks, target_idx)

    def test_single_trace_returns_1d(self):
        t = np.arange(NT) * DT
        trace = _ricker(t, 25.0, 0.05)
        aligned = align_peak(trace, dt=DT, target_time=0.1)
        assert aligned.ndim == 1
        assert np.argmax(np.abs(aligned)) == int(0.1 / DT)

    def test_target_outside_trace_raises(self):
        with pytest.raises(ValueError):
            align_peak(np.zeros((2, 64)), dt=DT, target_time=10.0)


class TestLinearMoveout:
    def test_flattens_linear_event(self):
        nrec = 8
        velocity = 1500.0
        offsets = 100.0 + np.arange(nrec) * velocity * DT * 3  # 3-sample steps
        t = np.arange(NT) * DT
        t0 = 0.05
        gather = np.stack([_ricker(t, 25.0, t0 + off / velocity) for off in offsets])
        flat = linear_moveout(gather, DT, offsets, velocity)
        peaks = np.argmax(np.abs(flat), axis=-1)
        np.testing.assert_array_equal(peaks, peaks[0])

    def test_shift_relative_to_first_offset(self):
        # trace 0 is untouched (zero relative shift)
        gather = np.arange(2 * NT, dtype=float).reshape(2, NT)
        offsets = np.array([200.0, 200.0 + 1500.0 * DT * 5])
        out = linear_moveout(gather, DT, offsets, 1500.0)
        np.testing.assert_array_equal(out[0], gather[0])
        np.testing.assert_array_equal(out[1, : NT - 5], gather[1, 5:])
        np.testing.assert_array_equal(out[1, NT - 5 :], 0.0)

    def test_negative_relative_offset_delays_trace(self):
        gather = np.zeros((2, NT))
        gather[1, 20] = 1.0
        offsets = np.array([200.0, 200.0 - 1500.0 * DT * 4])
        out = linear_moveout(gather, DT, offsets, 1500.0)
        assert out[1, 24] == 1.0
        np.testing.assert_array_equal(out[1, :4], 0.0)

    def test_offsets_shape_checked(self):
        with pytest.raises(ValueError):
            linear_moveout(np.zeros((3, 16)), DT, np.zeros(2), 1000.0)


class TestShiftTraces:
    def test_integer_shift_matches_roll(self):
        rng = np.random.default_rng(4)
        data = rng.standard_normal((3, NT))
        shifted = shift_traces(data, 6 * DT, DT)
        np.testing.assert_allclose(shifted, np.roll(data, 6, axis=-1), atol=1e-10)

    def test_subsample_roundtrip(self):
        t = np.arange(NT) * DT
        trace = _ricker(t, 20.0, 0.12)
        back = shift_traces(shift_traces(trace, 3.3 * DT, DT), -3.3 * DT, DT)
        np.testing.assert_allclose(back, trace, atol=1e-12)

    def test_per_trace_shift_array(self):
        t = np.arange(NT) * DT
        ref = _ricker(t, 20.0, 0.12)
        data = np.tile(ref, (3, 1))
        shifts = np.array([0.0, 2 * DT, -3 * DT])
        out = shift_traces(data, shifts, DT)
        np.testing.assert_allclose(out[0], ref, atol=1e-12)
        np.testing.assert_allclose(out[1], np.roll(ref, 2), atol=1e-10)
        np.testing.assert_allclose(out[2], np.roll(ref, -3), atol=1e-10)
