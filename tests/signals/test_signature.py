"""Tests for ``swit/signals/signature.py``.

``estimate_source`` must recover an injected wavelet from noisy
synthetic traces and honor the keep-percent selection semantics;
``deconvolve_source`` must approximately invert a known convolution
(zero-lag alignment, convolution-model consistency, ``t0`` phase-ramp
convention); ``wavelet_qc`` reports sane scalar metrics.

``estimate_wavelet``/``update_wavelet`` are the torch pair: a matched
observed/synthetic pair must leave the wavelet essentially unchanged,
and the module must live in ``swit.signals``, not ``swit.problem``.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

pytest.importorskip("scipy")

from swit.signals import signature
from swit.signals.wavelets import ricker

DT = 0.001


@pytest.fixture()
def rng():
    return np.random.default_rng(42)


class TestEstimateSource:
    def test_plain_mean_when_keep_is_one(self, rng):
        data = rng.standard_normal((10, 200))
        np.testing.assert_array_equal(
            signature.estimate_source(data), data.mean(axis=0)
        )

    def test_keep_one_honors_return_mask(self, rng):
        # return_mask is honored consistently: an all-True mask and
        # unit similarities are returned.
        data = rng.standard_normal((10, 200))
        stacked, mask, sims = signature.estimate_source(
            data, keep_percent=1.0, return_mask=True
        )
        np.testing.assert_array_equal(stacked, data.mean(axis=0))
        assert mask.all() and mask.shape == (10,)
        np.testing.assert_array_equal(sims, np.ones(10))

    def test_recovers_injected_wavelet(self, rng):
        nrec, nt = 48, 500
        wavelet = ricker(20.0, nt, DT, t0=0.06)
        data = np.tile(wavelet, (nrec, 1))
        data += 0.05 * rng.standard_normal((nrec, nt))
        bad = np.arange(8)  # corrupted traces: pure strong noise
        data[bad] = rng.standard_normal((bad.size, nt))

        stacked, mask, _sims = signature.estimate_source(
            data, keep_percent=0.75, return_mask=True
        )
        assert mask.sum() == int(0.75 * nrec)
        assert mask[bad].sum() <= 1  # outliers rejected
        cc_robust = np.corrcoef(stacked, wavelet)[0, 1]
        cc_mean = np.corrcoef(data.mean(axis=0), wavelet)[0, 1]
        assert cc_robust > 0.99
        assert cc_robust > cc_mean

    def test_keep_floor_is_one_trace(self, rng):
        data = rng.standard_normal((7, 64))
        _, mask, _ = signature.estimate_source(
            data, keep_percent=1e-9, return_mask=True
        )
        assert mask.sum() == 1

    def test_validation(self, rng):
        with pytest.raises(ValueError):
            signature.estimate_source(np.zeros(16))
        with pytest.raises(ValueError):
            signature.estimate_source(np.zeros((2, 16)), keep_percent=0.0)
        with pytest.raises(ValueError):
            signature.estimate_source(np.zeros((2, 16)), keep_percent=1.5)


def _synthetic(rng, nrec=6, nt=1000, t0=0.1):
    """Random sparse reflectivity convolved with a delayed Ricker."""
    wavelet = ricker(20.0, nt, DT, t0=t0)
    refl = np.zeros((nrec, nt))
    for i in range(nrec):
        pos = rng.choice(np.arange(50, 800), size=5, replace=False)
        refl[i, pos] = rng.uniform(0.5, 1.5, 5) * rng.choice([-1, 1], 5)
    data = np.array([np.convolve(r, wavelet)[:nt] for r in refl])
    return wavelet, refl, data


def _lag(a, b):
    """Lag (samples) of the peak of xcorr(a, b); 0 means aligned."""
    xc = np.correlate(a, b, mode="full")
    return int(np.argmax(np.abs(xc))) - (b.size - 1)


class TestDeconvolveSource:
    def test_impulse_alignment_without_t0(self, rng):
        wavelet, refl, data = _synthetic(rng)
        decon = signature.deconvolve_source(
            data, wavelet, DT, water_level=1e-4, fband=None
        )
        # conj(W) inverse unwinds the wavelet delay: impulse times
        for i in range(refl.shape[0]):
            assert abs(_lag(decon[i], refl[i])) <= 1

    def test_t0_re_delays_to_recorded_times(self, rng):
        wavelet, refl, data = _synthetic(rng, t0=0.1)
        decon = signature.deconvolve_source(
            data, wavelet, DT, water_level=1e-4, fband=None, t0=0.1
        )
        assert abs(_lag(decon[0], refl[0]) - 100) <= 1  # recorded-time convention

    def test_convolution_model_consistency(self, rng):
        wavelet, _refl, data = _synthetic(rng)
        nt = data.shape[1]
        decon, filt, freqs = signature.deconvolve_source(
            data,
            wavelet,
            DT,
            water_level=1e-4,
            fband=(3.0, 100.0),
            return_filter=True,
        )
        assert filt[0] == 0.0  # DC killed
        assert freqs.shape == (nt // 2 + 1,)
        recon = np.array([np.convolve(d, wavelet)[:nt] for d in decon])
        alpha = np.vdot(recon, data) / np.vdot(recon, recon)
        resid = np.linalg.norm(alpha * recon - data)
        assert resid / np.linalg.norm(data) < 0.15

    def test_band_limit_applies(self, rng):
        wavelet, _, data = _synthetic(rng)
        decon = signature.deconvolve_source(data, wavelet, DT, fband=(10.0, 60.0))
        amp = np.abs(np.fft.rfft(decon, axis=-1)).mean(axis=0)
        freqs = np.fft.rfftfreq(data.shape[1], DT)
        inband = amp[np.argmin(np.abs(freqs - 30.0))]
        outband = amp[np.argmin(np.abs(freqs - 150.0))]
        assert outband < 1e-6 * inband

    def test_validation(self):
        data = np.zeros((2, 64))
        with pytest.raises(ValueError):
            signature.deconvolve_source(np.zeros(64), np.zeros(64), DT)
        with pytest.raises(ValueError):
            signature.deconvolve_source(data, np.zeros(32), DT)
        with pytest.raises(ValueError):
            signature.deconvolve_source(data, np.zeros(64), dt=0.0)


class TestWaveletQC:
    def test_ricker_metrics(self):
        f0, t0 = 25.0, 0.08
        qc = signature.wavelet_qc(ricker(f0, 1000, DT, t0=t0), DT)
        assert qc["peak_time"] == pytest.approx(t0, abs=2 * DT)
        assert qc["peak_amplitude"] == pytest.approx(1.0, abs=1e-9)
        assert qc["dominant_frequency"] == pytest.approx(f0, abs=1.5)
        assert qc["f_low"] < f0 < qc["f_high"]
        assert qc["f_low"] < qc["centroid_frequency"] < qc["f_high"]

    def test_validation(self):
        with pytest.raises(ValueError):
            signature.wavelet_qc(np.zeros((2, 8)), DT)
        with pytest.raises(ValueError):
            signature.wavelet_qc(np.zeros(8), dt=-1.0)


# ---------------------------------------------------------------------------
# Torch Wiener update (moved here from ``swit.problem.wavelet``)
# ---------------------------------------------------------------------------
class TestWaveletUpdate:
    """The between-stage Wiener source update."""

    @staticmethod
    def _wavelet(nt: int = 64) -> torch.Tensor:
        t = torch.linspace(0, 1, nt)
        return torch.sin(2 * np.pi * 5 * t) * torch.exp(-20 * (t - 0.3) ** 2)

    def test_matched_pair_is_identity(self):
        w = self._wavelet()
        wav = w.view(1, -1).repeat(2, 1)
        d = w.view(1, 1, 1, -1).repeat(1, 2, 3, 1)
        est = signature.estimate_wavelet(d, d, wav, eps=1e-12)
        assert torch.allclose(est, wav, atol=1e-4)

    def test_amplitude_ratio_is_preserved(self):
        # A common per-trace factor keeps the obs/syn scale: twice the data
        # means twice the source — not a unit-amplitude match.
        w = self._wavelet()
        wav = w.view(1, -1).repeat(2, 1)
        d = w.view(1, 1, 1, -1).repeat(1, 2, 3, 1)
        d_syn = d * torch.tensor([1.0, 0.5, 0.25]).view(1, 1, 3, 1)  # offsets
        est = signature.estimate_wavelet(2.0 * d_syn, d_syn, wav, eps=1e-12)
        assert torch.allclose(est, 2.0 * wav, atol=1e-4)

    def test_dead_trace_pairs_are_dropped_from_both_sides(self):
        w = self._wavelet()
        wav = w.view(1, -1).repeat(2, 1)
        d = w.view(1, 1, 1, -1).repeat(1, 2, 3, 1)
        d_obs = d.clone()
        d_obs[:, :, 1] = 0.0  # dead observed receiver, live synthetic
        est = signature.estimate_wavelet(d_obs, d, wav, eps=1e-12)
        ref = signature.estimate_wavelet(
            d[:, :, [0, 2]], d[:, :, [0, 2]], wav, eps=1e-12
        )
        assert torch.allclose(est, ref, atol=1e-6)

    def test_default_water_level_damps_rather_than_amplifies(self):
        w = self._wavelet()
        wav = w.view(1, -1).repeat(2, 1)
        d = w.view(1, 1, 1, -1).repeat(1, 2, 3, 1)
        est = signature.estimate_wavelet(d, d, wav)  # eps = 1e-2
        assert torch.allclose(est, wav, atol=5e-2)

    def test_update_shapes(self):
        w = self._wavelet()
        wav = w.view(1, -1).repeat(2, 1)
        d = w.view(1, 1, 1, -1).repeat(1, 2, 3, 1)
        assert signature.update_wavelet(d, d, wav).shape == wav.shape
        stacked = signature.update_wavelet(d, d, wav, stack_all=True)
        assert stacked.shape == wav.shape
        assert torch.allclose(stacked[0], stacked[1])

    def test_validation(self):
        w = self._wavelet()
        with pytest.raises(ValueError):
            signature.estimate_wavelet(
                torch.zeros(2, 8), torch.zeros(2, 8), w.view(1, -1)
            )

    def test_lives_in_signals_not_problem(self):
        import swit.problem as problem

        assert not hasattr(problem, "wavelet")
        assert "wavelet" not in problem.__all__
        assert "estimate_wavelet" not in problem.__all__
        assert {"estimate_wavelet", "update_wavelet"} <= set(signature.__all__)
