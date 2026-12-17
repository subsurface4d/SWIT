"""Tests for the image figure options.

Colour groups (so a difference keeps its own scale and colorbar),
symmetric limits, interpolation, the aspect release, well markers, and
multi-location well logs.
"""

from __future__ import annotations

import numpy as np
import plotly.graph_objects as go
import pytest

from swit.core.spaces import ModelSpace
from swit.viewer._style import _clim
from swit.viewer.image import (
    _clim_groups,
    _coloraxis,
    _per_group,
    _per_group_clim,
    image,
)
from swit.viewer.presets import plot_wavelet, plot_well


def _subplot_titles(fig) -> list[str]:
    """Subplot titles of a composed figure, in panel order."""
    return [a.text for a in fig.layout.annotations if a.text]


@pytest.fixture()
def model_space():
    return ModelSpace(n=(12, 20), d=(10.0, 10.0), fields=("vp",))


@pytest.fixture()
def panels():
    rng = np.random.default_rng(0)
    a = 2000.0 + 400.0 * rng.random((12, 20))
    b = a + 60.0 * rng.standard_normal((12, 20))
    return a, b


# ---------------------------------------------------------------------------
# group bookkeeping
# ---------------------------------------------------------------------------
def test_clim_groups_from_bools_and_sequences():
    assert _clim_groups(True, 3) == [0, 0, 0]
    assert _clim_groups(False, 3) == [0, 1, 2]
    assert _clim_groups([0, 0, 1], 3) == [0, 0, 1]
    # arbitrary ids are renumbered contiguously, since they name axes
    assert _clim_groups([5, 5, 9], 3) == [0, 0, 1]


def test_clim_groups_rejects_a_bad_length():
    with pytest.raises(ValueError, match="entries for 3 panel"):
        _clim_groups([0, 0], 3)


def test_coloraxis_names_match_plotly():
    assert [_coloraxis(g) for g in range(3)] == [
        "coloraxis",
        "coloraxis2",
        "coloraxis3",
    ]


def test_per_group_broadcasts_and_maps():
    assert _per_group("Viridis", 2, "cmap") == ["Viridis", "Viridis"]
    assert _per_group(["a", "b"], 2, "cmap") == ["a", "b"]
    with pytest.raises(ValueError, match="colour group"):
        _per_group(["a", "b", "c"], 2, "cmap")


def test_per_group_clim_tells_one_pair_from_a_list_of_pairs():
    # one pair shared by both groups, not one number each
    assert _per_group_clim((0.0, 1.0), 2) == [(0.0, 1.0), (0.0, 1.0)]
    assert _per_group_clim([(0.0, 1.0), None], 2) == [(0.0, 1.0), None]
    assert _per_group_clim(None, 2) == [None, None]


# ---------------------------------------------------------------------------
# symmetric limits
# ---------------------------------------------------------------------------
def test_clim_symmetry_can_be_forced_either_way():
    signed = np.array([-1.0, 0.5, 3.0])
    lo, hi = _clim(signed)
    assert lo == -hi  # straddles zero -> symmetric automatically
    lo, hi = _clim(signed, symmetric=False)
    assert lo != -hi

    one_sided = np.array([1500.0, 2000.0, 3000.0])
    lo, hi = _clim(one_sided)
    assert lo > 0
    lo, hi = _clim(one_sided, symmetric=True)
    assert lo == -hi  # a difference keeps zero at the neutral colour


# ---------------------------------------------------------------------------
# the whole point: independent colorbars for a difference
# ---------------------------------------------------------------------------
def test_grouping_survives_the_kwarg_boundary(panels, model_space):
    """Regression: share_clim must not be collapsed to a bool.

    A grouping like ``[0, 0, 1]`` is truthy, so coercing it silently put
    the difference back on the models' colour axis — the side-by-side
    plus difference layout looked right but scaled wrong.
    """
    a, b = panels
    fig = image([a, b, b - a], model_space, share_clim=[0, 0, 1])
    assert [t.coloraxis for t in fig.data] == ["coloraxis", "coloraxis", "coloraxis2"]
    assert fig.layout.coloraxis2.cmin is not None
    # and the difference is nowhere near the velocity range
    assert abs(fig.layout.coloraxis2.cmin) < fig.layout.coloraxis.cmin


def test_shared_group_draws_one_colorbar(panels, model_space):
    a, b = panels
    fig = image([a, b], model_space, share_clim=[0, 0])
    assert fig.layout.coloraxis is not None
    assert "coloraxis2" not in fig.layout  # one shared group → no second axis
    assert {t.coloraxis for t in fig.data} == {"coloraxis"}


def test_difference_gets_its_own_axis_scale_and_colormap(panels, model_space):
    a, b = panels
    fig = image(
        [a, b, b - a],
        model_space,
        share_clim=[0, 0, 1],
        cmap=["Viridis", "RdBu"],
        symmetric=[None, True],
    )
    assert [t.coloraxis for t in fig.data] == ["coloraxis", "coloraxis", "coloraxis2"]
    models, difference = fig.layout.coloraxis, fig.layout.coloraxis2
    # the models keep velocity limits; the difference is centred on zero
    assert models.cmin > 0
    assert difference.cmin == pytest.approx(-difference.cmax)
    assert models.colorscale != difference.colorscale


def test_per_group_clip_and_limits(panels, model_space):
    a, b = panels
    fig = image(
        [a, b, b - a],
        model_space,
        share_clim=[0, 0, 1],
        clim=[(1000.0, 4000.0), (-50.0, 50.0)],
    )
    assert (fig.layout.coloraxis.cmin, fig.layout.coloraxis.cmax) == (1000.0, 4000.0)
    assert (fig.layout.coloraxis2.cmin, fig.layout.coloraxis2.cmax) == (-50.0, 50.0)


def test_colorbars_are_stacked_not_overlaid(panels, model_space):
    a, b = panels
    fig = image([a, b, b - a], model_space, share_clim=[0, 0, 1])
    bars = [fig.layout.coloraxis.colorbar, fig.layout.coloraxis2.colorbar]
    assert bars[0].y != bars[1].y
    assert bars[0].len == pytest.approx(0.45)


def test_one_pair_of_limits_still_applies_to_every_group(panels, model_space):
    a, b = panels
    fig = image([a, b, b - a], model_space, share_clim=[0, 0, 1], clim=(0.0, 1.0))
    assert (fig.layout.coloraxis.cmin, fig.layout.coloraxis.cmax) == (0.0, 1.0)
    assert (fig.layout.coloraxis2.cmin, fig.layout.coloraxis2.cmax) == (0.0, 1.0)


# ---------------------------------------------------------------------------
# interpolation, aspect, markers
# ---------------------------------------------------------------------------
def test_interpolation_reaches_the_heatmap(panels, model_space):
    a, _ = panels
    assert image(a, model_space).data[0].zsmooth is None
    assert image(a, model_space, zsmooth="best").data[0].zsmooth == "best"


def test_colorbar_can_be_turned_off(panels, model_space):
    a, _ = panels
    assert image(a, model_space).layout.coloraxis.showscale is True
    assert image(a, model_space, colorbar=False).layout.coloraxis.showscale is False


def test_model_grids_lock_the_aspect_unless_freed(panels, model_space):
    a, _ = panels
    locked = image(a, model_space)
    assert locked.layout.yaxis.scaleanchor == "x"
    freed = image(a, model_space, aspect="free")
    assert freed.layout.yaxis.scaleanchor is None
    stretched = image(a, model_space, aspect=2.0)
    assert stretched.layout.yaxis.scaleratio == 2.0


def test_vlines_mark_every_panel(panels, model_space):
    a, b = panels
    fig = image([a, b], model_space, vlines=[50.0, 120.0])
    lines = [s for s in fig.layout.shapes if s.type == "line"]
    assert len(lines) == 4  # two markers on each of two panels


def test_no_vlines_by_default(panels, model_space):
    a, _ = panels
    assert not [s for s in image(a, model_space).layout.shapes if s.type == "line"]


# ---------------------------------------------------------------------------
# well logs at several locations
# ---------------------------------------------------------------------------
def test_well_logs_at_one_location(model_space):
    m = np.random.default_rng(0).random((1, 12, 20))
    fig = plot_well(m, model_space, 100.0)
    assert isinstance(fig, go.Figure)
    assert len(fig.data) == 1


def test_second_well_gets_its_own_subplot(model_space):
    m = np.random.default_rng(0).random((1, 12, 20))
    one = plot_well(m, model_space, 50.0)
    two = plot_well(m, model_space, [50.0, 150.0])
    # one field, two locations -> two panels, not two curves in one
    assert len(_subplot_titles(one)) == 1
    assert len(_subplot_titles(two)) == 2
    assert _subplot_titles(two) == ["VP @ x=50 m", "VP @ x=150 m"]


def test_models_stay_overlaid_within_each_well_panel(model_space):
    rng = np.random.default_rng(0)
    a, b = rng.random((1, 12, 20)), rng.random((1, 12, 20))
    fig = plot_well([a, b], model_space, [50.0, 150.0], labels=["init", "final"])
    # two panels, each holding both models
    assert len(_subplot_titles(fig)) == 2
    assert len(fig.data) == 4
    assert {t.name for t in fig.data} == {"init", "final"}


def test_well_panels_are_field_major(model_space):
    two_fields = ModelSpace(n=(12, 20), d=(10.0, 10.0), fields=("vp", "vs"))
    m = np.random.default_rng(0).random((2, 12, 20))
    fig = plot_well(m, two_fields, [50.0, 150.0])
    # same field side by side, so the value axes are comparable
    assert _subplot_titles(fig) == [
        "VP @ x=50 m",
        "VP @ x=150 m",
        "VS @ x=50 m",
        "VS @ x=150 m",
    ]


def test_well_logs_title_lists_the_locations(model_space):
    m = np.random.default_rng(0).random((1, 12, 20))
    assert "50, 150" in plot_well(m, model_space, [50.0, 150.0]).layout.title.text


def test_well_logs_responsive(model_space):
    m = np.random.default_rng(0).random((1, 12, 20))
    assert plot_well(m, model_space, 100.0).layout.width is not None
    assert plot_well(m, model_space, 100.0, responsive=True).layout.width is None


# ---------------------------------------------------------------------------
# the wavelet always comes with its spectrum
# ---------------------------------------------------------------------------
def test_wavelet_draws_trace_and_spectrum():
    fig = plot_wavelet(np.hanning(64), 0.002)
    assert _subplot_titles(fig) == ["time domain", "amplitude spectrum"]
    assert len(fig.data) == 2


def test_two_wavelets_overlay_in_both_panels():
    a, b = np.hanning(64), 0.5 * np.hanning(64)
    fig = plot_wavelet([a, b], 0.002, labels=["run a", "run b"])
    assert _subplot_titles(fig) == ["time domain", "amplitude spectrum"]
    # two curves in each of the two panels
    assert len(fig.data) == 4
    assert fig.layout.showlegend is True


def test_wavelets_of_different_length_are_truncated():
    fig = plot_wavelet([np.hanning(64), np.hanning(50)], 0.002, labels=["a", "b"])
    assert len(fig.data[0].x) == 50


def test_wavelet_fmax_limits_the_spectrum_panel():
    fig = plot_wavelet(np.hanning(64), 0.002, fmax=80.0)
    assert fig.layout.xaxis2.range == (0.0, 80.0)


def test_wavelet_responsive():
    assert plot_wavelet(np.hanning(64), 0.002).layout.width is not None
    assert plot_wavelet(np.hanning(64), 0.002, responsive=True).layout.width is None


# ---------------------------------------------------------------------------
# one series, one colour, in every panel of a composed figure
# ---------------------------------------------------------------------------
def _panel_colors(fig, n_series):
    """Line colours grouped per panel, in panel order."""
    colors = [t.line.color for t in fig.data]
    return [colors[i : i + n_series] for i in range(0, len(colors), n_series)]


def test_well_log_colours_are_consistent_across_subplots(model_space):
    rng = np.random.default_rng(0)
    a, b = rng.random((1, 12, 20)), rng.random((1, 12, 20))
    fig = plot_well([a, b], model_space, [50.0, 150.0], labels=["init", "final"])
    per_panel = _panel_colors(fig, 2)
    assert len(per_panel) == 2
    # the same model keeps its colour from one well panel to the next
    assert per_panel[0] == per_panel[1]
    assert per_panel[0][0] != per_panel[0][1]


def test_well_log_legend_is_grouped_by_model(model_space):
    rng = np.random.default_rng(0)
    a, b = rng.random((1, 12, 20)), rng.random((1, 12, 20))
    fig = plot_well([a, b], model_space, [50.0, 150.0], labels=["init", "final"])
    assert {t.legendgroup for t in fig.data} == {"init", "final"}


def test_wavelet_colours_match_between_time_and_spectrum():
    a, b = np.hanning(64), 0.5 * np.hanning(64)
    fig = plot_wavelet([a, b], 0.002, labels=["run a", "run b"])
    per_panel = _panel_colors(fig, 2)
    assert len(per_panel) == 2
    assert per_panel[0] == per_panel[1]


# ---------------------------------------------------------------------------
# acquisition geometry
# ---------------------------------------------------------------------------
def test_acquisition_draws_black_receivers_and_red_sources():
    from types import SimpleNamespace

    from swit.viewer.presets import plot_acquisition

    acq = SimpleNamespace(
        src_coord=np.array([[0.0, 100.0], [0.0, 300.0]]),
        rec_coord=np.array([[0.0, 50.0], [0.0, 150.0], [0.0, 250.0]]),
    )
    fig = plot_acquisition(acq)
    by_name = {t.name: t for t in fig.data}
    assert by_name["receivers"].marker.color == "black"
    assert by_name["sources"].marker.color == "red"


def test_geometry_overlay_receivers_are_black_with_a_light_rim(panels, model_space):
    from types import SimpleNamespace

    a, _ = panels
    acq = SimpleNamespace(
        src_coord=np.array([[0.0, 100.0]]),
        rec_coord=np.array([[0.0, 50.0], [0.0, 150.0]]),
    )
    fig = image(a, model_space, acquisition=acq)
    by_name = {t.name: t for t in fig.data if t.name}
    receivers = by_name["receivers"]
    assert receivers.marker.color == "black"
    # the rim is what keeps them visible over a dark colormap
    assert receivers.marker.line.color == "white"
    assert by_name["sources"].marker.color == "red"
