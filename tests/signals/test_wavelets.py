"""Tests for ``swit/signals/wavelets.py``.

Locks the numerical conventions (default peak time ``t0 = 1.2 / f0``,
peak amplitude ``amp0`` at ``t0``, unit-peak Ormsby/Klauder) against
closed forms, checks spectral properties via FFT, and covers the phase
shift, scaling, and resampling utilities.
"""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("scipy")

from swit.signals import wavelets

DT = 0.001


class TestRicker:
    def test_default_t0_peak(self):
        w = wavelets.ricker(f0=10.0, nt=2001, dt=DT)
        assert w.shape == (2001,)
        assert int(np.argmax(np.abs(w))) == 120  # t0 = 1.2 / f0 = 0.12 s
        assert w[120] == pytest.approx(1.0, abs=1e-12)

    def test_closed_form(self):
        f0, nt = 10.0, 2001
        w = wavelets.ricker(f0, nt, DT)
        t = np.arange(nt) * DT
        a = (np.pi * f0) ** 2
        tau = t - 1.2 / f0
        ref = (1 - 2 * a * tau**2) * np.exp(-a * tau**2)
        np.testing.assert_array_equal(w, ref)

    def test_spectral_peak_at_f0(self):
        f0 = 10.0
        w = wavelets.ricker(f0, 2001, DT)
        nfft = 16384
        freqs = np.fft.rfftfreq(nfft, DT)
        peak = freqs[np.argmax(np.abs(np.fft.rfft(w, n=nfft)))]
        assert peak == pytest.approx(f0, abs=0.2)

    def test_amp0_and_explicit_t0(self):
        w1 = wavelets.ricker(10.0, 1001, DT)
        w3 = wavelets.ricker(10.0, 1001, DT, amp0=3.0)
        np.testing.assert_allclose(w3, 3.0 * w1, rtol=1e-15, atol=1e-300)
        w = wavelets.ricker(10.0, 1001, DT, t0=0.3)
        assert int(np.argmax(np.abs(w))) == 300

    @pytest.mark.parametrize("kwargs", [{"f0": 0.0}, {"nt": 0}, {"dt": 0.0}])
    def test_validation(self, kwargs):
        full = {"f0": 10.0, "nt": 100, "dt": DT, **kwargs}
        with pytest.raises(ValueError):
            wavelets.ricker(**full)


class TestGaussian:
    def test_peak_and_positivity(self):
        g = wavelets.gaussian(f0=10.0, nt=2001, dt=DT)
        assert int(np.argmax(g)) == 120
        assert g[120] == pytest.approx(1.0, abs=1e-12)
        assert (g >= 0).all()  # unipolar (tails may underflow to 0)

    def test_closed_form(self):
        f0, nt = 8.0, 1501
        g = wavelets.gaussian(f0, nt, DT, t0=0.2, amp0=2.5)
        t = np.arange(nt) * DT
        ref = 2.5 * np.exp(-((np.pi * f0) ** 2) * (t - 0.2) ** 2)
        np.testing.assert_array_equal(g, ref)


class TestOrmsby:
    CORNERS = (5.0, 10.0, 40.0, 60.0)

    def test_unit_peak(self):
        w = wavelets.ormsby(*self.CORNERS, nt=2001, dt=DT)
        assert np.max(np.abs(w)) == pytest.approx(1.0, abs=1e-12)

    def test_trapezoid_spectrum(self):
        w = wavelets.ormsby(*self.CORNERS, nt=2001, dt=DT)
        freqs = np.fft.rfftfreq(2001, DT)
        amp = np.abs(np.fft.rfft(w))

        def amp_at(f):
            return amp[np.argmin(np.abs(freqs - f))]

        assert amp_at(15.0) == pytest.approx(amp_at(35.0), rel=0.05)  # flat
        assert amp_at(2.0) < 0.02 * amp_at(15.0)  # below low-cut
        assert amp_at(80.0) < 0.02 * amp_at(15.0)  # above high-cut

    def test_validation(self):
        with pytest.raises(ValueError):
            wavelets.ormsby(10.0, 5.0, 40.0, 60.0, nt=1001, dt=DT)
        with pytest.raises(ValueError):  # f4 above Nyquist
            wavelets.ormsby(5.0, 10.0, 40.0, 600.0, nt=1001, dt=DT)


class TestKlauder:
    def test_peak_and_symmetry(self):
        w = wavelets.klauder(10.0, 40.0, nt=4001, dt=DT)
        ipeak = int(np.argmax(np.abs(w)))
        assert ipeak == 120  # default t0 = 1.2 / f1
        assert w[120] == pytest.approx(1.0, abs=1e-12)
        j = np.arange(1, 120)
        np.testing.assert_allclose(w[120 + j], w[120 - j], atol=1e-12)

    def test_band_limits(self):
        f1, f2 = 10.0, 40.0
        w = wavelets.klauder(f1, f2, nt=8001, dt=DT)
        freqs = np.fft.rfftfreq(8001, DT)
        amp = np.abs(np.fft.rfft(w))
        dom = freqs[np.argmax(amp)]
        assert f1 <= dom <= f2
        # -6 dB band tracks the sweep band
        inband = np.nonzero(amp >= 0.5 * amp.max())[0]
        assert freqs[inband[0]] == pytest.approx(f1, abs=1.5)
        assert freqs[inband[-1]] == pytest.approx(f2, abs=1.5)

    def test_validation(self):
        with pytest.raises(ValueError):
            wavelets.klauder(40.0, 10.0, nt=1001, dt=DT)
        with pytest.raises(ValueError):  # f2 at/above Nyquist
            wavelets.klauder(10.0, 500.0, nt=1001, dt=DT)


class TestPhaseShiftWavelet:
    def test_zero_phase_is_identity(self):
        w = wavelets.ricker(15.0, 1001, DT)
        np.testing.assert_allclose(
            wavelets.phase_shift_wavelet(w, phase_deg=0.0), w, atol=1e-12
        )

    def test_quarter_turn_is_hilbert(self):
        import scipy.signal

        w = wavelets.ricker(15.0, 1001, DT)
        shifted = wavelets.phase_shift_wavelet(w, phase_deg=90.0)
        np.testing.assert_allclose(
            shifted, np.imag(scipy.signal.hilbert(w)), atol=1e-10
        )

    def test_amp_scale_and_validation(self):
        w = wavelets.ricker(15.0, 1001, DT)
        np.testing.assert_allclose(
            wavelets.phase_shift_wavelet(w, 0.0, amp_scale=2.0),
            2.0 * w,
            atol=1e-12,
        )
        with pytest.raises(ValueError):
            wavelets.phase_shift_wavelet(np.zeros((2, 4)))


class TestScaleWavelet:
    def setup_method(self):
        self.w = wavelets.ricker(12.0, 801, DT, amp0=0.3)

    def test_modes(self):
        peak = wavelets.scale_wavelet(self.w, target=2.0, mode="peak")
        assert np.max(np.abs(peak)) == pytest.approx(2.0, rel=1e-12)
        rms = wavelets.scale_wavelet(self.w, target=1.5, mode="rms")
        assert np.sqrt(np.mean(rms**2)) == pytest.approx(1.5, rel=1e-12)
        energy = wavelets.scale_wavelet(self.w, target=5.0, mode="energy")
        assert np.sum(energy**2) == pytest.approx(5.0, rel=1e-9)
        np.testing.assert_allclose(
            wavelets.scale_wavelet(self.w, 3.0, mode="factor"), 3.0 * self.w
        )

    def test_zero_wavelet_passthrough(self):
        out = wavelets.scale_wavelet(np.zeros(16), target=1.0, mode="peak")
        np.testing.assert_array_equal(out, np.zeros(16))

    def test_bad_mode(self):
        with pytest.raises(ValueError):
            wavelets.scale_wavelet(self.w, mode="loudness")


class TestResampleWavelet:
    def test_upsample_matches_analytic(self):
        f0 = 15.0
        coarse = wavelets.ricker(f0, 501, 0.002)
        fine = wavelets.resample_wavelet(coarse, dt=0.002, dt_new=0.001)
        assert fine.shape == (1002,)
        ref = wavelets.ricker(f0, 1002, 0.001)
        assert np.max(np.abs(fine - ref)) < 5e-3  # unit peak amplitude

    def test_requires_1d(self):
        with pytest.raises(ValueError):
            wavelets.resample_wavelet(np.zeros((2, 8)), 0.002, 0.001)
