"""Tests for the six plot families (``line``, ``hist``, ``scatter``,
``image``, ``slices``, ``volume``).

Every public family returns a ``plotly`` ``Figure`` (``volume`` may
return ``None`` for the cigvis engine) and never calls ``.show()``.
These tests exercise shapes, the seismic conveniences (pclip, wiggle,
depth-down axes) and the input-validation contracts.
"""

from __future__ import annotations

import numpy as np
import plotly.graph_objects as go
import pytest

from swit.core.spaces import DataSpace, ModelSpace
from swit.viewer import hist, image, line, scatter, slices, volume


@pytest.fixture()
def model_space_2d():
    return ModelSpace(n=(24, 32), d=(10.0, 10.0), fields=("vp",))


@pytest.fixture()
def model_space_2d_2f():
    return ModelSpace(n=(24, 32), d=(10.0, 10.0), fields=("vp", "vs"))


@pytest.fixture()
def model_space_3d():
    return ModelSpace(n=(10, 12, 14), d=(10.0, 10.0, 10.0), fields=("vp",))


@pytest.fixture()
def data_space():
    return DataSpace(nsrc=3, nrec=11, nt=64, dt=0.002, components=("pr",))


# ---------------------------------------------------------------------------
# line
# ---------------------------------------------------------------------------
def test_line_single_curve():
    fig = line(np.arange(20.0))
    assert isinstance(fig, go.Figure)
    assert len(fig.data) == 1


def test_line_stack_overlaid():
    fig = line(np.random.rand(3, 20))
    assert len(fig.data) == 3


def test_line_stack_per_panel():
    fig = line(np.random.rand(3, 20), shared=False)
    assert len(fig.data) == 3
    # one column of 3 panels -> 3 y-axes
    assert len(list(fig.select_yaxes())) == 3


def test_line_list_of_ragged_curves():
    fig = line([np.arange(5.0), np.arange(8.0)])
    assert len(fig.data) == 2


def test_line_log_y_sets_log_axis():
    fig = line(np.geomspace(1.0, 1e-3, 12), log_y=True)
    assert fig.layout.yaxis.type == "log"


def test_line_vertical_reverses_y():
    fig = line(np.arange(10.0), vertical=True)
    assert fig.layout.yaxis.autorange == "reversed"


def test_line_shared_rejects_list_titles():
    with pytest.raises(ValueError, match="single string"):
        line(np.random.rand(2, 10), titles=["a", "b"])


def test_line_labels_length_mismatch_raises():
    with pytest.raises(ValueError, match="labels"):
        line(np.random.rand(2, 10), labels=["only-one"])


def test_line_rejects_3d():
    with pytest.raises(ValueError, match="shape"):
        line(np.random.rand(2, 3, 4))


# ---------------------------------------------------------------------------
# hist
# ---------------------------------------------------------------------------
def test_hist_single():
    fig = hist(np.random.randn(500))
    assert len(fig.data) == 1


def test_hist_compare_two_series():
    fig = hist(np.random.randn(300), compare=np.random.randn(300))
    assert len(fig.data) == 2
    assert fig.layout.showlegend is True


def test_hist_titles_mismatch_raises():
    with pytest.raises(ValueError, match="dataset"):
        hist(np.random.randn(50), titles=["a", "b"])  # only one dataset


def test_hist_density_toggle_labels_axis():
    fig = hist(np.random.randn(100), density=False)
    assert fig.layout.yaxis.title.text == "count"


# ---------------------------------------------------------------------------
# scatter
# ---------------------------------------------------------------------------
def test_scatter_single_series_with_color():
    fig = scatter(np.random.rand(50), np.random.rand(50), color=np.random.rand(50))
    assert len(fig.data) == 1
    assert fig.data[0].marker.showscale is True


def test_scatter_multi_series():
    fig = scatter(
        [np.random.rand(20), np.random.rand(20)],
        [np.random.rand(20), np.random.rand(20)],
    )
    assert len(fig.data) == 2


def test_scatter_density_with_marginals():
    fig = scatter(
        np.random.rand(200), np.random.rand(200), density=True, marginals=True
    )
    # one Histogram2d + two marginal Histograms
    assert len(fig.data) == 3


def test_scatter_series_count_mismatch_raises():
    with pytest.raises(ValueError, match="series"):
        scatter([np.arange(5.0)], [np.arange(5.0), np.arange(5.0)])


def test_scatter_color_needs_single_series():
    with pytest.raises(ValueError, match="single"):
        scatter(
            [np.arange(5.0), np.arange(5.0)],
            [np.arange(5.0), np.arange(5.0)],
            density=True,
        )


# ---------------------------------------------------------------------------
# image
# ---------------------------------------------------------------------------
def test_image_model_single_panel(model_space_2d):
    fig = image(np.random.rand(1, 24, 32) * 1000 + 1500, model_space_2d)
    assert len(fig.data) == 1
    # a model space locks the shared coloraxis
    assert fig.layout.coloraxis.cmin is not None


def test_image_multifield_one_panel_per_field(model_space_2d_2f):
    fig = image(np.random.rand(2, 24, 32), model_space_2d_2f)
    assert len(fig.data) == 2
    # non-shared clim -> separate colour axes
    assert fig.layout.coloraxis is not None
    assert fig.layout.coloraxis2 is not None


def test_image_list_of_panels(model_space_2d):
    m = np.random.rand(1, 24, 32)
    fig = image([m, m, m], model_space_2d, titles=["a", "b", "c"])
    assert len(fig.data) == 3


def test_image_reverse_cmap_sets_reversescale(model_space_2d):
    fig = image(np.random.rand(1, 24, 32), model_space_2d, cmap="Viridis_r")
    assert fig.layout.coloraxis.reversescale is True


def test_image_gather_has_downward_time(data_space):
    d = np.random.randn(11, 64)
    fig = image(d, data_space)
    yr = fig.layout.yaxis.range
    assert yr is not None and yr[0] > yr[1]  # time increases downward


def test_image_gather_wiggle_adds_traces(data_space):
    d = np.random.randn(11, 64)
    base = image(d, data_space)
    wig = image(d, data_space, wiggle=True, wiggle_interval=3)
    assert len(wig.data) > len(base.data)


def test_image_panel_not_2d_raises(model_space_2d):
    with pytest.raises(ValueError, match=r"2-D|shape"):
        image(np.random.rand(2, 3, 4, 5), model_space_2d)


def test_image_mismatched_panel_shapes_raise(model_space_2d):
    with pytest.raises(ValueError, match="differ"):
        image([np.random.rand(24, 32), np.random.rand(24, 30)], model_space_2d)


def test_image_explicit_clim_disables_clipping(model_space_2d):
    fig = image(np.random.rand(1, 24, 32), model_space_2d, clim=(0.0, 1.0))
    assert fig.layout.coloraxis.cmin == 0.0
    assert fig.layout.coloraxis.cmax == 1.0


# ---------------------------------------------------------------------------
# slices
# ---------------------------------------------------------------------------
def test_slices_three_views(model_space_3d):
    fig = slices(np.random.rand(10, 12, 14), model_space_3d)
    # map + side + front heatmaps
    assert len(fig.data) == 3


def test_slices_multifield_selects_field():
    ms = ModelSpace(n=(8, 9, 10), d=(1.0, 1.0, 1.0), fields=("vp", "vs"))
    fig = slices(np.random.rand(2, 8, 9, 10), ms, field="vs")
    assert isinstance(fig, go.Figure)


def test_slices_multifield_without_field_raises():
    ms = ModelSpace(n=(8, 9, 10), d=(1.0, 1.0, 1.0), fields=("vp", "vs"))
    with pytest.raises(ValueError, match="field"):
        slices(np.random.rand(2, 8, 9, 10), ms)


def test_slices_rejects_non_3d(model_space_3d):
    with pytest.raises(ValueError):
        slices(np.random.rand(10, 12), model_space_3d)


def test_slices_rejects_list_titles(model_space_3d):
    with pytest.raises(ValueError, match="single string"):
        slices(np.random.rand(10, 12, 14), model_space_3d, titles=["a", "b"])


# ---------------------------------------------------------------------------
# volume
# ---------------------------------------------------------------------------
def test_volume_plotly_default(model_space_3d):
    fig = volume(np.random.rand(10, 12, 14), model_space_3d)
    assert isinstance(fig, go.Figure)
    assert len(fig.data) == 1


def test_volume_isosurface(model_space_3d):
    fig = volume(np.random.rand(10, 12, 14), model_space_3d, isomin=0.3, isomax=0.7)
    assert isinstance(fig.data[0], go.Isosurface)


def test_volume_multifield_without_field_raises():
    ms = ModelSpace(n=(6, 7, 8), d=(1.0, 1.0, 1.0), fields=("vp", "vs"))
    with pytest.raises(ValueError, match="field"):
        volume(np.random.rand(2, 6, 7, 8), ms)


def test_volume_bad_engine_raises(model_space_3d):
    with pytest.raises(ValueError, match="engine"):
        volume(np.random.rand(10, 12, 14), model_space_3d, engine="nope")


def test_volume_cigvis_without_dep_raises(model_space_3d):
    pytest.importorskip  # noqa: B018 - keep import order stable
    try:
        import cigvis  # noqa: F401
    except ImportError:
        with pytest.raises(ImportError, match="cigvis"):
            volume(np.random.rand(10, 12, 14), model_space_3d, engine="cigvis")
    else:  # pragma: no cover - cigvis not installed in CI
        pytest.skip("cigvis installed; skip the missing-dep path")
