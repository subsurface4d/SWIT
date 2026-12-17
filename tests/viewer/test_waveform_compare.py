"""Tests for the waveform comparison additions to :mod:`swit.viewer`.

Covers the residual metrics (one per misfit family, including the ones
that honestly have no residual image), the image-plus-wiggle overlay
mode, wiggle styling, the interleave residual panel, and the amplitude
spectrum preset.
"""

from __future__ import annotations

import numpy as np
import plotly.graph_objects as go
import pytest

from swit.core.spaces import DataSpace
from swit.viewer.image import image
from swit.viewer.presets import (
    DATA_MODES,
    RESIDUAL_METRICS,
    _analytic,
    _unit_traces,
    plot_data_comparison,
    plot_data_spectrum,
    plot_loss_map,
    residual_field,
)


@pytest.fixture()
def gathers():
    """Observed and synthetic gathers differing by a small time shift."""
    nrec, nt = 8, 128
    t = np.arange(nt)
    wavelet = np.exp(-(((t - 40) / 5.0) ** 2)) * np.cos(0.35 * (t - 40))
    obs = np.stack([np.roll(wavelet, 2 * i) for i in range(nrec)])
    syn = np.stack([0.9 * np.roll(wavelet, 2 * i + 3) for i in range(nrec)])
    return obs, syn


@pytest.fixture()
def data_space():
    return DataSpace(nsrc=1, nrec=8, nt=128, dt=0.002, components=("pr",))


# ---------------------------------------------------------------------------
# analytic signal + residual metrics
# ---------------------------------------------------------------------------
def test_analytic_envelope_of_a_cosine_is_constant():
    # an on-grid frequency (integer cycles over the window) avoids spectral
    # leakage, so the FFT-based analytic signal is exact; an off-grid tone
    # would ripple ~1% for any FFT Hilbert (scipy included), not a bug.
    n = 2048
    x = np.cos(2 * np.pi * 32 * np.arange(n) / n)[None, :]
    envelope = np.abs(_analytic(x))
    # away from the edges the envelope of a unit cosine is 1
    assert np.allclose(envelope[0, 200:-200], 1.0, atol=1e-6)


def test_analytic_handles_odd_and_even_lengths():
    for n in (64, 65):
        x = np.random.default_rng(0).normal(size=(2, n))
        # the real part of the analytic signal is the signal itself
        assert np.allclose(_analytic(x).real, x, atol=1e-9)


def test_unit_traces_normalize_and_keep_dead_traces_zero():
    out = _unit_traces(np.array([[3.0, 4.0], [0.0, 0.0]]))
    assert np.allclose(out[0], [0.6, 0.8])
    assert np.allclose(out[1], 0.0)


@pytest.mark.parametrize(
    "metric", [k for k, v in RESIDUAL_METRICS.items() if not v["reason"]]
)
def test_residual_metrics_that_produce_an_image(gathers, metric):
    obs, syn = gathers
    residual, reason = residual_field(obs, syn, metric)
    assert reason is None
    assert residual.shape == obs.shape
    assert np.isfinite(residual).all()


@pytest.mark.parametrize(
    "metric", [k for k, v in RESIDUAL_METRICS.items() if v["reason"]]
)
def test_residual_metrics_without_an_image_explain_themselves(gathers, metric):
    obs, syn = gathers
    residual, reason = residual_field(obs, syn, metric)
    assert residual is None
    assert reason and len(reason) > 20  # a sentence, not a shrug


def test_residual_difference_is_the_plain_difference(gathers):
    obs, syn = gathers
    residual, _ = residual_field(obs, syn, "difference")
    assert np.allclose(residual, syn - obs)


def test_residual_phase_is_wrapped(gathers):
    obs, syn = gathers
    residual, _ = residual_field(obs, syn, "phase")
    assert residual.min() >= -np.pi - 1e-9
    assert residual.max() <= np.pi + 1e-9


def test_residual_normalized_is_scale_invariant(gathers):
    obs, syn = gathers
    plain, _ = residual_field(obs, syn, "normalized")
    scaled, _ = residual_field(obs * 1000.0, syn, "normalized")
    assert np.allclose(plain, scaled)


def test_residual_rejects_unknown_metric_and_bad_shapes(gathers):
    obs, syn = gathers
    with pytest.raises(ValueError, match="unknown residual metric"):
        residual_field(obs, syn, "nope")
    with pytest.raises(ValueError, match="shape mismatch"):
        residual_field(obs, syn[:, :10], "difference")


# ---------------------------------------------------------------------------
# comparison modes
# ---------------------------------------------------------------------------
def _heatmaps(fig):
    return [t for t in fig.data if t.type == "heatmap"]


@pytest.mark.parametrize("mode", list(DATA_MODES))
def test_every_documented_mode_renders(gathers, data_space, mode):
    obs, syn = gathers
    fig = plot_data_comparison(obs, syn, data_space, mode=mode)
    assert isinstance(fig, go.Figure)
    assert _heatmaps(fig)


def test_mode_panel_counts(gathers, data_space):
    obs, syn = gathers
    counts = {
        mode: len(_heatmaps(plot_data_comparison(obs, syn, data_space, mode=mode)))
        for mode in DATA_MODES
    }
    assert counts["OBS|SYN"] == 2
    assert counts["overlay"] == 1  # one image, the other drawn as wiggles
    assert counts["interleave"] == 2  # zebra + residual
    assert counts["RES"] == 3


def test_overlay_draws_wiggles_from_the_other_dataset(gathers, data_space):
    obs, syn = gathers
    fig = plot_data_comparison(
        obs, syn, data_space, mode="overlay", wiggle_color="crimson"
    )
    lines = [t for t in fig.data if t.type == "scatter"]
    assert lines
    assert any(t.line.color == "crimson" for t in lines)
    assert any(t.fillcolor == "crimson" for t in lines)


def test_overlay_can_swap_which_dataset_is_the_image(gathers, data_space):
    obs, syn = gathers
    default = plot_data_comparison(obs, syn, data_space, mode="overlay")
    swapped = plot_data_comparison(
        obs, syn, data_space, mode="overlay", overlay_image="syn"
    )
    assert not np.allclose(_heatmaps(default)[0].z, _heatmaps(swapped)[0].z)


def test_unavailable_residual_drops_the_panel_and_annotates(gathers, data_space):
    obs, syn = gathers
    fig = plot_data_comparison(obs, syn, data_space, mode="RES", residual="traveltime")
    assert len(_heatmaps(fig)) == 2
    notes = [a.text for a in fig.layout.annotations if "residual" in a.text]
    assert notes and "time shift" in notes[0]


def test_residual_in_other_units_gets_its_own_scale(gathers, data_space):
    obs, syn = gathers
    same = plot_data_comparison(obs, syn, data_space, mode="RES", residual="difference")
    other = plot_data_comparison(obs, syn, data_space, mode="RES", residual="phase")
    # shared units -> one colour axis; radians beside amplitudes -> three
    assert same.layout.coloraxis is not None
    assert other.layout.coloraxis2 is not None


def test_labels_rename_the_panels(gathers, data_space):
    obs, syn = gathers
    fig = plot_data_comparison(
        obs, syn, data_space, mode="OBS|SYN", labels=("initial", "inverted")
    )
    titles = [a.text for a in fig.layout.annotations]
    assert "initial" in titles and "inverted" in titles


def test_unknown_mode_is_rejected(gathers, data_space):
    obs, syn = gathers
    with pytest.raises(ValueError, match="mode must be one of"):
        plot_data_comparison(obs, syn, data_space, mode="sideways")


# ---------------------------------------------------------------------------
# wiggle styling on the image family
# ---------------------------------------------------------------------------
def test_wiggle_colour_and_fill_side(gathers, data_space):
    obs, _ = gathers
    fig = image(
        obs,
        data_space,
        wiggle=True,
        wiggle_color="royalblue",
        wiggle_fill="gold",
        wiggle_fill_side="negative",
    )
    lines = [t for t in fig.data if t.type == "scatter"]
    assert any(t.line.color == "royalblue" for t in lines)
    assert any(t.fillcolor == "gold" for t in lines)


def test_wiggle_fill_side_none_leaves_unfilled_traces(gathers, data_space):
    obs, _ = gathers
    filled = image(obs, data_space, wiggle=True, wiggle_interval=2)
    unfilled = image(
        obs, data_space, wiggle=True, wiggle_interval=2, wiggle_fill_side="none"
    )
    assert len(unfilled.data) < len(filled.data)


def test_wiggle_data_must_match_the_panel(gathers, data_space):
    obs, _ = gathers
    with pytest.raises(ValueError, match="expected"):
        image(obs, data_space, wiggle=True, wiggle_data=obs[:, :5])


def test_wiggle_data_length_must_match_panel_count(gathers, data_space):
    obs, syn = gathers
    with pytest.raises(ValueError, match="entries for"):
        image([obs, syn], data_space, wiggle=True, wiggle_data=[obs, syn, obs])


def test_responsive_leaves_width_unset(gathers, data_space):
    obs, _ = gathers
    assert image(obs, data_space).layout.width is not None
    assert image(obs, data_space, responsive=True).layout.width is None


# ---------------------------------------------------------------------------
# spectra
# ---------------------------------------------------------------------------
def test_spectrum_one_curve_per_dataset(gathers, data_space):
    obs, syn = gathers
    fig = plot_data_spectrum([obs, syn], data_space, labels=["OBS", "SYN"], band=False)
    curves = [t for t in fig.data if t.mode == "lines"]
    assert len(curves) == 2
    assert {t.name for t in curves} == {"OBS", "SYN"}


def test_spectrum_band_adds_a_filled_area_behind_the_curves(gathers, data_space):
    obs, syn = gathers
    plain = plot_data_spectrum([obs, syn], data_space, band=False)
    banded = plot_data_spectrum([obs, syn], data_space, band=True)
    assert len(banded.data) == len(plain.data) + 2
    # bands are drawn first so the means stay on top
    assert banded.data[0].fill == "toself"


def test_spectrum_frequency_axis_uses_the_time_sampling(gathers, data_space):
    obs, _ = gathers
    fig = plot_data_spectrum(obs, data_space)
    # Nyquist for dt = 2 ms is 250 Hz
    assert fig.layout.xaxis.range[1] == pytest.approx(250.0)
    assert "Hz" in fig.layout.xaxis.title.text


def test_spectrum_without_a_space_falls_back_to_sample_units(gathers):
    obs, _ = gathers
    fig = plot_data_spectrum(obs)
    assert "cycles/sample" in fig.layout.xaxis.title.text


def test_spectrum_db_scale_is_referenced_to_the_joint_peak(gathers, data_space):
    obs, syn = gathers
    fig = plot_data_spectrum([obs, syn], data_space, band=False, scale="db")
    curves = [t for t in fig.data if t.mode == "lines"]
    peaks = [float(np.max(t.y)) for t in curves]
    # the louder dataset touches 0 dB; the quieter one stays below it
    assert max(peaks) == pytest.approx(0.0, abs=1e-9)
    assert min(peaks) < 0.0


def test_spectrum_fmax_limits_the_axis(gathers, data_space):
    obs, _ = gathers
    fig = plot_data_spectrum(obs, data_space, fmax=60.0)
    assert fig.layout.xaxis.range[1] == pytest.approx(60.0)


def test_spectrum_caps_the_transformed_trace_count(data_space):
    big = np.random.default_rng(0).normal(size=(4000, 128))
    space = DataSpace(nsrc=1, nrec=4000, nt=128, dt=0.002)
    fig = plot_data_spectrum(big, space, max_traces=64, band=False)
    assert isinstance(fig, go.Figure)


def test_spectrum_ignores_dead_traces(data_space):
    live = np.tile(np.sin(np.arange(128) * 0.3), (4, 1))
    padded = np.vstack([live, np.zeros((12, 128))])
    space = DataSpace(nsrc=1, nrec=16, nt=128, dt=0.002)
    only_live = plot_data_spectrum(
        live, DataSpace(nsrc=1, nrec=4, nt=128, dt=0.002), band=False
    )
    with_pads = plot_data_spectrum(padded, space, band=False)
    assert np.allclose(only_live.data[0].y, with_pads.data[0].y)


# ---------------------------------------------------------------------------
# misfit maps: multi-panel support for the same comparison
# ---------------------------------------------------------------------------
def test_loss_map_accepts_several_panels():
    before = np.random.default_rng(0).random((5, 7))
    after = np.random.default_rng(1).random((5, 7))
    fig = plot_loss_map([before, after], titles=["before", "after"])
    assert len([t for t in fig.data if t.type == "heatmap"]) == 2


def test_loss_map_single_panel_unchanged():
    fig = plot_loss_map(np.random.default_rng(0).random((5, 7)))
    assert len([t for t in fig.data if t.type == "heatmap"]) == 1
