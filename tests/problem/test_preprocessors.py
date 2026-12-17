"""Preprocessor operators used inside ``Problem``.

The dispersion extractor is checked against a synthetic dispersive
wavefield whose phase velocity is known analytically, so the phase-shift
transform and the soft pick are tested for *accuracy*, not just shape; the
remaining tests cover the shot-batch contract ``Problem`` relies on,
gradient flow, dtype behaviour, the image output, and the guard rails.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from swit.core import runtime
from swit.core.acquisition import Acquisition
from swit.core.spaces import DataSpace
from swit.problem.preprocessors import DispersionExtractor

# ---------------------------------------------------------------------------
# a dispersive plane wave with a known phase-velocity curve
# ---------------------------------------------------------------------------
NT, DT, NREC = 1024, 0.002, 48
REC_X = 10.0 + 2.0 * np.arange(NREC)
SRC_X = np.array([0.0, 120.0])  # one off-end shot, one split spread


def _c_true(f: np.ndarray) -> np.ndarray:
    return 200.0 + 10.0 * f  # m/s, normally dispersive


def _dispersive_gathers() -> np.ndarray:
    """``(1, nsrc, nrec, nt)`` waves of phase velocity ``_c_true`` (SI)."""
    f = np.fft.rfftfreq(NT, DT)
    c = _c_true(f)
    amp = np.exp(-(((f - 20.0) / 10.0) ** 2))
    shots = []
    for sx in SRC_X:
        dist = np.abs(REC_X - sx)
        spec = amp[None, :] * np.exp(
            -2j * np.pi * f[None, :] * dist[:, None] / c[None, :]
        )
        shots.append(np.fft.irfft(spec, n=NT, axis=1))
    return np.stack(shots)[None]


def _extractor(**kw) -> DispersionExtractor:
    space = DataSpace(nsrc=len(SRC_X), nrec=NREC, nt=NT, dt=DT)
    opts = {
        "fmin": 8.0,
        "fmax": 32.0,
        "vmin": 150.0,
        "vmax": 650.0,
        "dv": 2.0,
        "dist_min": 5.0,
        "dist_max": 300.0,
    }
    opts.update(kw)
    return DispersionExtractor(space, rec_x=REC_X, src_x=SRC_X, **opts)


@pytest.fixture(autouse=True)
def _cpu_f64():
    with runtime.use(device="cpu", dtype="float64"):
        torch.manual_seed(0)
        yield


def test_spaces_and_axes() -> None:
    ext = _extractor()
    assert ext.domain.shape == (1, 2, NREC, NT)
    assert [ax.name for ax in ext.range.axes] == ["src", "freq"]
    f = ext.f.numpy()
    assert f[0] >= 8.0 and f[-1] <= 32.0
    np.testing.assert_allclose(np.diff(f), 1.0 / (NT * DT))
    assert ext.range.axes[1].d == pytest.approx(1.0 / (NT * DT))
    np.testing.assert_allclose(ext.v.numpy()[[0, -1]], [150.0, 650.0])


def test_picks_recover_the_analytic_dispersion_curve() -> None:
    """Off-end and split-spread shots both pick ``c(f)`` to within ``dv``."""
    ext = _extractor()
    x = torch.as_tensor(_dispersive_gathers())
    curves = ext(x)
    c_true = _c_true(ext.f.numpy())
    for isrc in range(len(SRC_X)):
        err = np.abs(curves[isrc].numpy() - c_true)
        assert err.max() < 2.0 * ext.v[1].sub(ext.v[0]).item()


def test_shot_batches_match_the_full_survey() -> None:
    """``shot_idxs`` (as Problem passes it) selects the matching sources."""
    ext = _extractor()
    x = torch.as_tensor(_dispersive_gathers())
    full = ext(x)
    for idxs in ([1], [0, 1], slice(1, 2), torch.tensor([1])):
        sel = list(range(2))[idxs] if isinstance(idxs, slice) else list(map(int, idxs))
        batch = ext(x[:, sel], shot_idxs=idxs)
        torch.testing.assert_close(batch, full[sel])


def test_gradient_flows_to_the_traces_and_is_finite() -> None:
    ext = _extractor()
    x = torch.as_tensor(_dispersive_gathers()).requires_grad_(True)
    ext(x).sum().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()
    assert float(x.grad.abs().max()) > 0.0


def test_output_follows_input_dtype() -> None:
    ext = _extractor()
    x64 = torch.as_tensor(_dispersive_gathers())
    assert ext(x64).dtype == torch.float64
    assert ext(x64.to(torch.float32)).dtype == torch.float32
    torch.testing.assert_close(
        ext(x64.to(torch.float32)).double(), ext(x64), rtol=0.0, atol=1.0
    )


def test_amplitude_invariance() -> None:
    """Unit spectra: scaling a trace (or the gather) leaves the picks alone."""
    ext = _extractor()
    x = torch.as_tensor(_dispersive_gathers())
    ref = ext(x)
    scaled = x.clone()
    scaled[:, :, ::3] *= 40.0
    torch.testing.assert_close(ext(scaled * 1e-9), ref, rtol=0.0, atol=1e-6)


def test_image_output_is_a_unit_max_panel_peaking_on_the_curve() -> None:
    ext = _extractor(output="image")
    assert [ax.name for ax in ext.range.axes] == ["src", "vel", "freq"]
    x = torch.as_tensor(_dispersive_gathers())
    img = ext(x)
    assert img.shape == ext.range.shape
    peaks = img.amax(dim=1)
    torch.testing.assert_close(peaks, torch.ones_like(peaks))
    ridge = ext.v[img[0].argmax(dim=0)].numpy()
    assert np.abs(ridge - _c_true(ext.f.numpy())).max() < 2.0 * 2.0
    # QC helper returns the same panels whatever the configured output
    torch.testing.assert_close(_extractor().image(x), img)


def test_aperture_selects_traces_and_too_few_traces_give_a_dead_row() -> None:
    x = torch.as_tensor(_dispersive_gathers())
    # shot 1 (x = 120) has only 5 receivers within 10 m; min_traces=6 kills it
    ext = _extractor(dist_min=0.0, dist_max=10.0, min_traces=6)
    curves = ext(x)
    assert torch.all(curves[1] == 0.0)
    assert torch.all(curves[0] == 0.0)  # shot 0: only x = 10 lies within 10 m
    # a wide aperture brings every shot back to life
    assert torch.all(_extractor()(x) > 0.0)


def test_dead_traces_are_dropped_not_stacked() -> None:
    ext = _extractor()
    x = torch.as_tensor(_dispersive_gathers())
    ref = ext(x)
    killed = x.clone()
    killed[:, :, 5:9] = 0.0
    curves = ext(killed)
    c_true = _c_true(ext.f.numpy())
    assert np.abs(curves[0].numpy() - c_true).max() < 4.0
    assert torch.isfinite(curves).all() and not torch.equal(curves, ref)


def test_pad_factor_refines_the_frequency_axis() -> None:
    coarse, fine = _extractor(), _extractor(pad_factor=4.0)
    assert fine.f.numel() > 3 * coarse.f.numel()
    assert fine.range.axes[1].d == pytest.approx(coarse.range.axes[1].d / 4.0)


def test_continuity_guard_holds_the_previous_pick_on_jumps() -> None:
    ext = _extractor(threshold_vel=30.0)
    pick = torch.tensor([300.0, 305.0, 600.0, 310.0], dtype=torch.float64)
    ext.f = torch.tensor([10.0, 12.0, 14.0, 16.0], dtype=torch.float64)
    guarded = ext._continuity_guard(pick)
    torch.testing.assert_close(
        guarded, torch.tensor([300.0, 305.0, 305.0, 310.0], dtype=torch.float64)
    )


def test_from_acquisition() -> None:
    wav = np.zeros(NT)
    wav[10] = 1.0
    acq = Acquisition(
        src_coord=np.stack([np.ones(2), SRC_X], axis=1),
        rec_coord=np.stack([np.ones(NREC), REC_X], axis=1),
        nt=NT,
        dt=DT,
        wavelet=wav,
        src_comp="fz",
        rec_comp=("vz",),
    )
    ext = DispersionExtractor.from_acquisition(
        acq, fmin=8.0, fmax=32.0, vmin=150.0, vmax=650.0, dist_min=5.0, dist_max=300.0
    )
    assert ext.domain == acq.data_space
    np.testing.assert_allclose(ext.rec_x.numpy(), REC_X)
    np.testing.assert_allclose(ext.src_x.numpy(), SRC_X)
    with pytest.raises(ValueError, match="single recorded component"):
        DispersionExtractor.from_acquisition(
            acq.replace(rec_comp=("vz", "vx")),
            fmin=8.0,
            fmax=32.0,
            vmin=150.0,
            vmax=650.0,
            dist_min=5.0,
            dist_max=300.0,
        )


@pytest.mark.parametrize(
    ("kw", "match"),
    [
        ({"fmin": 30.0, "fmax": 8.0}, "fmin < fmax"),
        ({"vmin": 0.0}, "vmin < vmax"),
        ({"dv": 0.0}, "dv"),
        ({"dist_min": 50.0, "dist_max": 10.0}, "dist_min < dist_max"),
        ({"beta": 0.0}, "beta"),
        ({"pad_factor": 0.5}, "pad_factor"),
        ({"output": "curves"}, "output"),
        ({"fmin": 8.0, "fmax": 8.2}, "FFT bin"),
    ],
)
def test_invalid_arguments(kw, match) -> None:
    with pytest.raises(ValueError, match=match):
        _extractor(**kw)


def test_rejects_multicomponent_data_and_bad_geometry() -> None:
    with pytest.raises(ValueError, match="single-component"):
        DispersionExtractor(
            DataSpace(nsrc=2, nrec=NREC, nt=NT, dt=DT, components=("vz", "vx")),
            rec_x=REC_X,
            src_x=SRC_X,
            fmin=8.0,
            fmax=32.0,
            vmin=150.0,
            vmax=650.0,
            dist_min=5.0,
            dist_max=300.0,
        )
    with pytest.raises(ValueError, match="rec_x has"):
        DispersionExtractor(
            DataSpace(nsrc=2, nrec=NREC, nt=NT, dt=DT),
            rec_x=REC_X[:-1],
            src_x=SRC_X,
            fmin=8.0,
            fmax=32.0,
            vmin=150.0,
            vmax=650.0,
            dist_min=5.0,
            dist_max=300.0,
        )
