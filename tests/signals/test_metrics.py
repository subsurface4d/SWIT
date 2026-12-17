"""Tests for swit.signals.metrics (NRMS/PRED/SNR).

Conventions pinned here: :func:`nrms` and :func:`predictability` return
*fractions* (0 / 2.0 for identical / sign-flipped NRMS, 1 for perfectly
predictable), and :func:`snr` returns decibels of the window power ratio.
"""

from __future__ import annotations

import numpy as np
import pytest

from swit.signals.metrics import nrms, predictability, snr

DT = 0.002
NT = 64


def _gather(seed: int, shape=(3, 5, NT)) -> np.ndarray:
    return np.random.default_rng(seed).standard_normal(shape)


class TestNrms:
    a = _gather(0)

    def test_identical_is_zero(self):
        out = nrms(self.a, self.a)
        assert out.shape == (3, 5)
        np.testing.assert_array_equal(out, 0.0)

    def test_sign_flip_is_two(self):
        # Fraction convention: 2.0 (i.e. 200%) for polarity-reversed data.
        np.testing.assert_allclose(nrms(self.a, -self.a), 2.0, rtol=1e-9)

    @pytest.mark.parametrize("s", [0.5, 0.9, 2.5])
    def test_amplitude_scaling_closed_form(self, s):
        # monitor = s * baseline: rms(diff) = |1-s| rms(a), so
        # nrms = 2 |1-s| rms(a) / ((1+s) rms(a)) = 2 |1-s| / (1+s).
        expected = 2.0 * abs(1.0 - s) / (1.0 + s)
        np.testing.assert_allclose(nrms(self.a, s * self.a), expected, rtol=1e-9)

    def test_uncorrelated_equal_power_near_sqrt2(self):
        # Docstring value: independent equal-power noise gives ~1.41.
        a = _gather(1, (2, 8192))
        b = _gather(2, (2, 8192))
        np.testing.assert_allclose(nrms(a, b), np.sqrt(2.0), atol=0.05)

    def test_gather_shape_reduces_time_axis(self):
        b = _gather(3)
        out = nrms(self.a, b)
        assert out.shape == (3, 5)
        # per-trace values match single-trace calls
        np.testing.assert_allclose(out[1, 2], nrms(self.a[1, 2], b[1, 2]))

    def test_axis_argument(self):
        b = _gather(4)
        moved = nrms(np.moveaxis(self.a, -1, 0), np.moveaxis(b, -1, 0), axis=0)
        np.testing.assert_allclose(moved, nrms(self.a, b))

    def test_shape_mismatch_raises(self):
        with pytest.raises(ValueError, match=r"[Ss]hape"):
            nrms(self.a, self.a[..., : NT // 2])


class TestPredictability:
    a = _gather(0)

    def test_identical_is_one(self):
        out = predictability(self.a, self.a, DT)
        assert out.shape == (3, 5)
        np.testing.assert_allclose(out, 1.0)

    def test_amplitude_and_polarity_blind(self):
        # The metric is quadratic: scaling and sign flips do not matter.
        np.testing.assert_allclose(predictability(self.a, -2.0 * self.a, DT), 1.0)

    def test_uncorrelated_noise_is_low(self):
        n1 = _gather(3, (512,))
        n2 = _gather(4, (512,))
        assert predictability(n1, n2, DT) < 0.05

    def test_full_lag_window_is_identically_one(self):
        # Documented Parseval property: max_lag >= (nt-1)*dt -> PRED == 1
        # for any pair, so the window must stay below the trace length.
        n1 = _gather(3, (512,))
        n2 = _gather(4, (512,))
        full = predictability(n1, n2, DT, max_lag=511 * DT)
        np.testing.assert_allclose(full, 1.0)

    def test_time_shift_versus_lag_window(self):
        # A 10-sample shift kills the zero-lag PRED; a lag window wide
        # enough to hold the shifted correlation energy restores it.
        f0, nt, shift = 60.0, 256, 10
        t = (np.arange(48) - 24) * DT
        w = np.zeros(nt)
        arg = (np.pi * f0 * t) ** 2
        w[:48] = (1.0 - 2.0 * arg) * np.exp(-arg)
        wsh = np.roll(w, shift)

        assert predictability(w, wsh, DT) < 0.05  # zero lag
        assert predictability(w, wsh, DT, max_lag=5 * DT) < 0.1  # too narrow
        assert predictability(w, wsh, DT, max_lag=20 * DT) > 0.99

    def test_shape_mismatch_raises(self):
        with pytest.raises(ValueError, match="same shape"):
            predictability(self.a, self.a[..., : NT // 2], DT)


class TestSnr:
    nt = 200
    dt = 0.001

    def _data(self, sig=10.0, noise=1.0) -> np.ndarray:
        d = np.zeros((2, 3, self.nt))
        d[..., 0:50] = noise  # noise window (0, 0.05)
        d[..., 100:150] = sig  # signal window (0.1, 0.15)
        return d

    def test_constructed_db_value(self):
        # P_sig / P_noise = (10/1)^2 -> 10 log10(100) = 20 dB exactly.
        out = snr(self._data(), self.dt, (0.1, 0.15), (0.0, 0.05))
        assert out.shape == (2, 3)
        np.testing.assert_allclose(out, 20.0)

    def test_equal_power_is_zero_db(self):
        out = snr(self._data(), self.dt, (0.0, 0.05), (0.0, 0.05))
        np.testing.assert_allclose(out, 0.0)

    def test_zero_noise_window_is_positive_infinity(self):
        d = np.zeros(self.nt)
        d[100:150] = 3.0
        assert np.isposinf(snr(d, self.dt, (0.1, 0.15), (0.0, 0.05)))

    def test_axis_argument(self):
        d = np.moveaxis(self._data(), -1, 0)
        out = snr(d, self.dt, (0.1, 0.15), (0.0, 0.05), axis=0)
        np.testing.assert_allclose(out, 20.0)

    def test_single_trace_scalar_output(self):
        d = self._data()[0, 0]
        out = snr(d, self.dt, (0.1, 0.15), (0.0, 0.05))
        assert np.ndim(out) == 0
        np.testing.assert_allclose(out, 20.0)

    def test_window_validation(self):
        d = self._data()
        with pytest.raises(ValueError, match="signal"):
            snr(d, self.dt, (0.15, 0.1), (0.0, 0.05))  # inverted
        with pytest.raises(ValueError, match="noise"):
            snr(d, self.dt, (0.1, 0.15), (0.0, 0.5))  # outside trace
        with pytest.raises(ValueError, match="signal"):
            snr(d, self.dt, (0.1, 0.1), (0.0, 0.05))  # empty
