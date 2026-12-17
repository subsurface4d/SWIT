"""Tests for ``swit/signals/filtering.py``.

Band filters must remove out-of-band energy with zero phase lag (checked
against a ``filtfilt`` reference), the notch must kill a line while
preserving neighbors, and ``wiener``/``spectral_division`` must invert
known spectral relations under stabilization.
"""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("scipy")

import scipy.signal

from swit.signals import filtering

DT = 0.001
NT = 4000
T = np.arange(NT) * DT


def _tone(freq):
    return np.sin(2 * np.pi * freq * T)


def _amp_at(x, freq, dt=DT):
    freqs = np.fft.rfftfreq(x.shape[-1], dt)
    amp = np.abs(np.fft.rfft(x, axis=-1))
    return amp[..., np.argmin(np.abs(freqs - freq))]


def _lag(a, b):
    xc = np.correlate(a, b, mode="full")
    return int(np.argmax(np.abs(xc))) - (b.size - 1)


class TestBandpass:
    def test_removes_out_of_band(self):
        x = _tone(5.0) + _tone(40.0)
        y = filtering.bandpass(x, DT, fmin=20.0, fmax=60.0)
        assert _amp_at(y, 5.0) < 0.01 * _amp_at(y, 40.0)
        assert _amp_at(y, 40.0) == pytest.approx(_amp_at(x, 40.0), rel=0.05)

    def test_zero_phase(self):
        x = _tone(40.0)
        y = filtering.bandpass(x, DT, 20.0, 60.0)
        assert _lag(y, x) == 0

    def test_matches_filtfilt_reference(self):
        rng = np.random.default_rng(0)
        x = rng.standard_normal(NT)
        y = filtering.bandpass(x, DT, 10.0, 80.0, order=4)
        nyq = 0.5 / DT
        b, a = scipy.signal.butter(4, [10.0 / nyq, 80.0 / nyq], "bandpass")
        ref = scipy.signal.filtfilt(b, a, x)
        interior = slice(500, NT - 500)
        np.testing.assert_allclose(
            y[interior], ref[interior], atol=1e-5 * np.abs(x).max()
        )

    def test_shapes_axis_dtype(self):
        rng = np.random.default_rng(1)
        cube = rng.standard_normal((2, 3, 512)).astype(np.float32)
        out = filtering.bandpass(cube, DT, 20.0, 60.0)
        assert out.shape == cube.shape and out.dtype == np.float32
        per_trace = np.stack(
            [
                [filtering.bandpass(cube[i, j], DT, 20.0, 60.0) for j in range(3)]
                for i in range(2)
            ]
        )
        np.testing.assert_allclose(out, per_trace, atol=1e-6)
        moved = filtering.bandpass(np.moveaxis(cube, -1, 0), DT, 20.0, 60.0, axis=0)
        np.testing.assert_allclose(np.moveaxis(moved, 0, -1), out, atol=1e-6)

    def test_validation(self):
        x = np.zeros(256)
        with pytest.raises(ValueError):
            filtering.bandpass(x, DT, 0.0, 60.0)
        with pytest.raises(ValueError):
            filtering.bandpass(x, DT, 20.0, 500.0)  # at Nyquist
        with pytest.raises(ValueError):
            filtering.bandpass(x, DT, 60.0, 20.0)
        with pytest.raises(ValueError):
            filtering.bandpass(x, 0.0, 20.0, 60.0)


class TestLowHighPass:
    def test_lowpass(self):
        x = _tone(5.0) + _tone(80.0)
        y = filtering.lowpass(x, DT, fmax=40.0)
        assert _amp_at(y, 80.0) < 0.05 * _amp_at(x, 80.0)
        assert _amp_at(y, 5.0) == pytest.approx(_amp_at(x, 5.0), rel=0.05)

    def test_highpass(self):
        x = _tone(5.0) + _tone(80.0)
        y = filtering.highpass(x, DT, fmin=40.0)
        assert _amp_at(y, 5.0) < 0.05 * _amp_at(x, 5.0)
        assert _amp_at(y, 80.0) == pytest.approx(_amp_at(x, 80.0), rel=0.05)


class TestNotch:
    def test_kills_line_keeps_neighbors(self):
        x = _tone(12.0) + _tone(50.0)  # 50 Hz power line
        y = filtering.notch(x, DT, f0=50.0, width=4.0)
        assert _amp_at(y, 50.0) < 0.05 * _amp_at(x, 50.0)
        assert _amp_at(y, 12.0) == pytest.approx(_amp_at(x, 12.0), rel=0.05)

    def test_default_width(self):
        y = filtering.notch(_tone(50.0), DT, f0=50.0)
        assert _amp_at(y, 50.0) < 0.2 * _amp_at(_tone(50.0), 50.0)

    def test_validation(self):
        with pytest.raises(ValueError):
            filtering.notch(np.zeros(256), DT, f0=50.0, width=0.0)
        with pytest.raises(ValueError):
            filtering.notch(np.zeros(256), DT, f0=1.0, width=4.0)


class TestWiener:
    def test_recovers_shared_convolution(self):
        rng = np.random.default_rng(2)
        nt = 2000
        base = rng.standard_normal((4, nt))
        h = np.zeros(nt)
        h[0], h[3], h[7] = 1.0, -0.5, 0.25
        desired = np.real(np.fft.ifft(np.fft.fft(base, axis=-1) * np.fft.fft(h)))
        matched, filt = filtering.wiener(
            base, desired, water_level=1e-8, return_filter=True
        )
        err = np.linalg.norm(matched - desired) / np.linalg.norm(desired)
        assert err < 1e-3
        assert filt.shape == (nt // 2 + 1,) and np.iscomplexobj(filt)

    def test_single_trace(self):
        rng = np.random.default_rng(3)
        x = rng.standard_normal(512)
        np.testing.assert_allclose(
            filtering.wiener(x, x, water_level=1e-10), x, atol=1e-8
        )

    def test_validation(self):
        with pytest.raises(ValueError):
            filtering.wiener(np.zeros((2, 8)), np.zeros((3, 8)))
        with pytest.raises(ValueError):
            filtering.wiener(np.zeros(8), np.zeros(8), water_level=-1.0)


class TestSpectralDivision:
    def test_inverts_product(self):
        rng = np.random.default_rng(4)
        den = rng.standard_normal(101) + 1j * rng.standard_normal(101)
        den += 3.0  # keep |den| away from zero
        g = rng.standard_normal(101) + 1j * rng.standard_normal(101)
        out = filtering.spectral_division(g * den, den, water_level=1e-12)
        np.testing.assert_allclose(out, g, rtol=1e-4, atol=1e-6)

    def test_water_level_stabilizes_zeros(self):
        out = filtering.spectral_division(np.ones(8), np.zeros(8), water_level=1e-2)
        assert np.isfinite(out).all()

    def test_unit_numerator_matches_reference_inverse(self):
        rng = np.random.default_rng(5)
        spec = rng.standard_normal(65) + 1j * rng.standard_normal(65)
        water = 1e-2
        power = np.abs(spec) ** 2
        lam = water * (power.max() + 1e-12) + 1e-12
        ref = np.conj(spec) / (power + lam)  # stabilized spectral inverse
        np.testing.assert_allclose(
            filtering.spectral_division(1.0, spec, water), ref, rtol=1e-12
        )

    def test_validation(self):
        with pytest.raises(ValueError):
            filtering.spectral_division(1.0, np.ones(4), water_level=-0.1)
