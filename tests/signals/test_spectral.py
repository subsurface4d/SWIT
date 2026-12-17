"""Tests for ``swit/signals/spectral.py``.

Locks the amplitude-spectrum semantics (``|rfft|`` plus
``rfftfreq`` axis), checks the phase spectrum of a delayed spike, the
spectrogram shape contract, and the dominant frequency of pure tones.
"""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("scipy")

from swit.signals import spectral

DT = 0.001


def _tones(freqs, nt=1000):
    t = np.arange(nt) * DT
    return np.stack([np.sin(2 * np.pi * f * t) for f in freqs])


class TestAmplitudeSpectrum:
    def test_matches_reference_semantics(self):
        rng = np.random.default_rng(0)
        data = rng.standard_normal((4, 500))
        freqs, amp = spectral.amplitude_spectrum(data, DT)
        np.testing.assert_array_equal(freqs, np.fft.rfftfreq(500, d=DT))
        np.testing.assert_array_equal(amp, np.abs(np.fft.rfft(data, axis=-1)))
        assert amp.shape == (4, 251)

    def test_tone_peak_bin(self):
        data = _tones([30.0])  # 1 Hz bins
        freqs, amp = spectral.amplitude_spectrum(data, DT)
        assert freqs[np.argmax(amp[0])] == pytest.approx(30.0, abs=0.51)

    def test_axis_and_validation(self):
        data = _tones([10.0, 20.0])
        _freqs, amp = spectral.amplitude_spectrum(data.T, DT, axis=0)
        _, ref = spectral.amplitude_spectrum(data, DT)
        np.testing.assert_allclose(amp, ref.T)
        with pytest.raises(ValueError):
            spectral.amplitude_spectrum(data, dt=0.0)


class TestPhaseSpectrum:
    def test_delayed_spike_linear_phase(self):
        delay = 37
        spike = np.zeros(512)
        spike[delay] = 1.0
        freqs, phase = spectral.phase_spectrum(spike, 0.002, unwrap=True)
        slope = np.polyfit(freqs, phase, 1)[0]
        assert slope == pytest.approx(-2 * np.pi * delay * 0.002, abs=1e-6)

    def test_unwrap_flag(self):
        spike = np.zeros(512)
        spike[100] = 1.0
        _, wrapped = spectral.phase_spectrum(spike, DT)
        assert np.abs(wrapped).max() <= np.pi + 1e-12
        _, unwrapped = spectral.phase_spectrum(spike, DT, unwrap=True)
        assert np.abs(unwrapped).max() > np.pi


class TestSpectrogram:
    def test_shape_contract_1d(self):
        x = _tones([30.0], nt=2048)[0]
        freqs, times, sxx = spectral.spectrogram(x, DT, nperseg=256)
        assert sxx.shape == (freqs.size, times.size)
        assert freqs.size == 129  # 256 // 2 + 1

    def test_shape_contract_gather(self):
        data = _tones([10.0, 25.0, 40.0], nt=2048)
        freqs, times, sxx = spectral.spectrogram(data, DT, nperseg=256)
        assert sxx.shape == (3, freqs.size, times.size)

    def test_tone_concentration(self):
        x = _tones([30.0], nt=4096)[0]
        freqs, _, sxx = spectral.spectrogram(x, DT, nperseg=512)
        peak = freqs[np.argmax(sxx.mean(axis=-1))]
        assert peak == pytest.approx(30.0, abs=1.0 / (512 * DT) + 1e-9)

    def test_short_trace_clips_nperseg(self):
        x = np.zeros(100)
        freqs, times, sxx = spectral.spectrogram(x, DT, nperseg=256)
        assert freqs.size == 51  # nperseg clipped to nt = 100
        assert sxx.shape == (freqs.size, times.size)


class TestDominantFrequency:
    def test_pure_tone(self):
        x = _tones([30.0])[0]
        assert float(spectral.dominant_frequency(x, DT)) == pytest.approx(
            30.0, abs=0.51
        )

    def test_gather_and_axis(self):
        data = _tones([10.0, 25.0, 40.0])
        np.testing.assert_allclose(
            spectral.dominant_frequency(data, DT), [10.0, 25.0, 40.0]
        )
        np.testing.assert_allclose(
            spectral.dominant_frequency(data.T, DT, axis=0), [10.0, 25.0, 40.0]
        )
