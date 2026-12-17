"""Tests for the FWI presets composed from the plot families.

Presets add selection and layout composition on top of the families and
must preserve the "returns a Figure, never shows it" contract.
"""

from __future__ import annotations

import numpy as np
import plotly.graph_objects as go
import pytest

from swit.core.acquisition import Acquisition
from swit.core.spaces import DataSpace, ModelSpace
from swit.viewer import presets as P


@pytest.fixture()
def ms2d():
    return ModelSpace(n=(24, 32), d=(10.0, 10.0), fields=("vp",))


@pytest.fixture()
def ms3d():
    return ModelSpace(n=(10, 12, 14), d=(10.0, 10.0, 10.0), fields=("vp",))


@pytest.fixture()
def ds():
    return DataSpace(nsrc=3, nrec=11, nt=64, dt=0.002, components=("pr",))


@pytest.fixture()
def model_2d():
    return np.random.rand(1, 24, 32).astype("float32") * 1000 + 1500


@pytest.fixture()
def data_4d():
    return np.random.randn(1, 3, 11, 64).astype("float32")


@pytest.fixture()
def acq():
    nt = 64
    w = np.zeros(nt)
    w[8] = 1.0
    return Acquisition.regular_2d(
        nsrc=3,
        src_x0=20.0,
        src_dx=100.0,
        src_z=10.0,
        nrec=11,
        rec_x0=0.0,
        rec_dx=29.0,
        rec_z=10.0,
        nt=nt,
        dt=0.002,
        wavelet=w,
    )


# ---------------------------------------------------------------------------
# models
# ---------------------------------------------------------------------------
def test_plot_model_2d_uses_image(ms2d, model_2d):
    fig = P.plot_model(model_2d, ms2d)
    assert isinstance(fig, go.Figure)
    assert len(fig.data) == 1


def test_plot_model_3d_uses_slices(ms3d):
    fig = P.plot_model(np.random.rand(1, 10, 12, 14), ms3d)
    assert len(fig.data) == 3


def test_plot_model_3d_rejects_list(ms3d):
    with pytest.raises(ValueError, match=r"one volume|one by one"):
        P.plot_model([np.random.rand(1, 10, 12, 14)], ms3d)


# ---------------------------------------------------------------------------
# data
# ---------------------------------------------------------------------------
def test_plot_data_single_shot(ds, data_4d):
    fig = P.plot_data(data_4d, ds, isrc=0)
    assert len(fig.data) == 1


def test_plot_data_multi_shot_grid(ds, data_4d):
    fig = P.plot_data(data_4d, ds, isrc=[0, 1, 2])
    assert len(fig.data) == 3


def test_plot_data_selects_component_by_name():
    ds2 = DataSpace(nsrc=2, nrec=6, nt=32, dt=0.002, components=("vx", "vz"))
    d = np.random.randn(2, 2, 6, 32).astype("float32")
    fig = P.plot_data(d, ds2, isrc=0, comp="vz")
    assert isinstance(fig, go.Figure)


def test_animate_data_selects_component_by_name():
    ds2 = DataSpace(nsrc=3, nrec=6, nt=32, dt=0.002, components=("vx", "vz"))
    d = np.random.randn(2, 3, 6, 32).astype("float32")
    fig = P.animate_data(d, ds2, comp="vx")
    assert len(fig.frames) == 3


def test_plot_data_comparison_side_by_side(ds, data_4d):
    fig = P.plot_data_comparison(data_4d, data_4d * 1.1, ds, mode="OBS|SYN")
    assert len(fig.data) == 2


def test_plot_data_comparison_interleave(ds, data_4d):
    fig = P.plot_data_comparison(data_4d, data_4d * 1.1, ds, mode="interleave")
    assert len(fig.data) == 2  # zebra panel + residual (see DATA_MODES)


def test_plot_data_comparison_res_three_panels(ds, data_4d):
    fig = P.plot_data_comparison(data_4d, data_4d * 1.1, ds, mode="RES")
    assert len(fig.data) == 3


def test_plot_data_comparison_bad_mode_raises(ds, data_4d):
    with pytest.raises(ValueError, match="mode"):
        P.plot_data_comparison(data_4d, data_4d, ds, mode="bogus")


def test_plot_data_comparison_shape_mismatch_raises(ds):
    o = np.random.randn(1, 3, 11, 64)
    s = np.random.randn(1, 3, 11, 32)
    with pytest.raises(ValueError, match=r"mismatch|shape"):
        P.plot_data_comparison(o, s, ds)


# ---------------------------------------------------------------------------
# loss diagnostics
# ---------------------------------------------------------------------------
def test_plot_loss_curve_single_normalized():
    fig = P.plot_loss_curve(np.linspace(10.0, 1.0, 20))
    assert len(fig.data) == 1
    # normalized to J/J0 -> starts at 1.0
    assert fig.data[0].y[0] == pytest.approx(1.0)


def test_plot_loss_curve_multi_run():
    fig = P.plot_loss_curve([np.linspace(1, 0.1, 10), np.linspace(1, 0.2, 10)])
    assert len(fig.data) == 2


def test_plot_loss_curve_no_normalize():
    fig = P.plot_loss_curve(np.array([10.0, 5.0]), normalize=False)
    assert fig.data[0].y[0] == pytest.approx(10.0)


def test_plot_loss_hist_before_after():
    fig = P.plot_loss_hist(np.random.rand(100), np.random.rand(100))
    assert len(fig.data) == 2


def test_plot_loss_map_2d():
    fig = P.plot_loss_map(np.random.rand(3, 11))
    assert isinstance(fig, go.Figure)
    assert len(fig.data) == 1


def test_plot_loss_map_rejects_non_2d():
    with pytest.raises(ValueError, match="2-D"):
        P.plot_loss_map(np.random.rand(3, 11, 2))


# ---------------------------------------------------------------------------
# acquisition / wavelet / wells
# ---------------------------------------------------------------------------
def test_plot_acquisition(acq, ms2d):
    fig = P.plot_acquisition(acq, ms2d)
    assert len(fig.data) == 2  # receivers + sources


def test_plot_wavelet_time_and_spectrum(acq):
    fig = P.plot_wavelet(acq.wavelet, acq.dt, fmax=40.0)
    assert len(fig.data) == 2


def test_plot_wavelet_rejects_bad_shape():
    with pytest.raises(ValueError, match="wavelet"):
        P.plot_wavelet(np.random.rand(2, 3, 4), dt=0.002)


def test_plot_well_overlays_models(ms2d, model_2d):
    fig = P.plot_well(
        [model_2d, model_2d * 1.1], ms2d, 150.0, labels=["true", "inverted"]
    )
    assert isinstance(fig, go.Figure)
    assert len(fig.data) >= 2


# ---------------------------------------------------------------------------
# Bayesian summary maps
# ---------------------------------------------------------------------------
def test_plot_posterior_maps(ms2d, model_2d):
    fig = P.plot_posterior_maps(model_2d, model_2d * 0.1, ms2d)
    assert len(fig.data) == 2


def test_plot_posterior_maps_rejects_3d(ms3d):
    with pytest.raises(ValueError, match="2-D"):
        P.plot_posterior_maps(
            np.random.rand(1, 10, 12, 14), np.random.rand(1, 10, 12, 14), ms3d
        )


# ---------------------------------------------------------------------------
# animations
# ---------------------------------------------------------------------------
def test_animate_models_frames(ms2d, model_2d):
    fig = P.animate_models([model_2d, model_2d * 1.05, model_2d * 1.1], ms2d)
    assert len(fig.frames) == 3
    # play/stop controls + slider present
    assert fig.layout.updatemenus
    assert fig.layout.sliders


def test_animate_models_rejects_3d(ms3d):
    with pytest.raises(ValueError, match="2-D"):
        P.animate_models([np.random.rand(1, 10, 12, 14)], ms3d)


def test_animate_data_frames(ds, data_4d):
    fig = P.animate_data(data_4d, ds)
    assert len(fig.frames) == 3  # one frame per shot


def test_animate_data_rejects_bad_shape(ds):
    with pytest.raises(ValueError, match="nsrc"):
        P.animate_data(np.random.randn(11, 64), ds)
