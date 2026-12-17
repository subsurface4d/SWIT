"""Tests for the :class:`~swit.viewer.Viewer` facade.

The facade injects session defaults (space/acquisition/theme) into the
family and preset calls and owns figure output (HTML always, PNG on
request).
"""

from __future__ import annotations

import numpy as np
import plotly.graph_objects as go
import pytest

from swit.core.acquisition import Acquisition
from swit.core.spaces import DataSpace, ModelSpace
from swit.viewer import Viewer


@pytest.fixture()
def ms():
    return ModelSpace(n=(24, 32), d=(10.0, 10.0), fields=("vp",))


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


def test_defaults_stored(ms):
    v = Viewer(space=ms, theme="dark", path="figs")
    assert v.space is ms
    assert v.theme == "dark"
    assert str(v.path) == "figs"


def test_space_resolution_prefers_argument(ms):
    v = Viewer(space=ms)
    other = ModelSpace(n=(4, 5), d=(1.0, 1.0), fields=("vp",))
    assert v._space(other) is other
    assert v._space(None) is ms


def test_data_space_from_acquisition(acq):
    v = Viewer(acquisition=acq)
    assert isinstance(v._data_space(None), DataSpace)


def test_model_requires_space():
    v = Viewer()
    with pytest.raises(ValueError, match="space"):
        v.model(np.random.rand(1, 4, 5))


def test_model_uses_session_space(ms):
    v = Viewer(space=ms)
    fig = v.model(np.random.rand(1, 24, 32) * 1000 + 1500)
    assert isinstance(fig, go.Figure)


def test_theme_injected_into_family(ms):
    v = Viewer(space=ms, theme="dark")
    fig = v.image(np.random.rand(1, 24, 32))
    # dark theme resolves to the plotly_dark template
    assert fig.layout.template is not None


def test_wavelet_defaults_from_acquisition(acq):
    v = Viewer(acquisition=acq)
    fig = v.wavelet()
    assert isinstance(fig, go.Figure)


def test_wavelet_without_source_raises():
    v = Viewer()
    with pytest.raises(ValueError, match="wavelet"):
        v.wavelet()


def test_acquisition_map_requires_acq(ms):
    v = Viewer(space=ms)
    with pytest.raises(ValueError, match="acquisition"):
        v.acquisition_map()


def test_save_writes_html(tmp_path, ms):
    v = Viewer(space=ms, path=tmp_path)
    fig = v.image(np.random.rand(1, 24, 32))
    written = v.save(fig, "fig")
    assert len(written) == 1
    assert written[0].suffix == ".html"
    assert written[0].is_file()


def test_save_png_without_kaleido_raises(tmp_path, ms):
    pytest.importorskip("plotly")
    try:
        import kaleido  # noqa: F401
    except ImportError:
        v = Viewer(space=ms, path=tmp_path)
        fig = v.image(np.random.rand(1, 24, 32))
        with pytest.raises(ImportError, match="kaleido"):
            v.save(fig, "fig", png=True)
        # HTML was still written before the PNG attempt failed
        assert (tmp_path / "fig.html").is_file()
    else:  # pragma: no cover - kaleido not installed in CI
        pytest.skip("kaleido installed; skip the missing-dep path")


def test_repr_is_informative(ms):
    r = repr(Viewer(space=ms, theme="light"))
    assert "Viewer(" in r
    assert "theme='light'" in r
