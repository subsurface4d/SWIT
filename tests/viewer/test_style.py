"""Unit tests for the private styling/conversion helpers in
:mod:`swit.viewer._style` — the shared foundation every plot family
relies on (tensor conversion, colour limits, colormap resolution, axis
metadata extraction, theming).
"""

from __future__ import annotations

import numpy as np
import pytest

from swit.core.spaces import Axis, DataSpace, ModelSpace
from swit.viewer import _style


# ---------------------------------------------------------------------------
# tensor -> numpy (duck-typed; must not import torch)
# ---------------------------------------------------------------------------
def test_to_numpy_passthrough_ndarray():
    a = np.arange(6.0)
    out = _style._to_numpy(a)
    assert isinstance(out, np.ndarray)
    np.testing.assert_array_equal(out, a)


def test_to_numpy_detaches_torch_tensor():
    torch = pytest.importorskip("torch")
    t = torch.arange(4.0, requires_grad=True) * 2
    out = _style._to_numpy(t)
    assert isinstance(out, np.ndarray)
    np.testing.assert_allclose(out, [0, 2, 4, 6])


def test_to_numpy_duck_types_without_torch():
    """Anything exposing detach()/cpu() is handled without importing torch."""

    class FakeTensor:
        def __init__(self, arr):
            self._arr = arr

        def detach(self):
            return self

        def cpu(self):
            return self

        def __array__(self, dtype=None):
            return np.asarray(self._arr, dtype=dtype)

    out = _style._to_numpy(FakeTensor([1.0, 2.0, 3.0]))
    np.testing.assert_array_equal(out, [1.0, 2.0, 3.0])


# ---------------------------------------------------------------------------
# colour limits
# ---------------------------------------------------------------------------
def test_clim_explicit_wins():
    assert _style._clim(np.arange(10.0), clim=(2.0, 8.0)) == (2.0, 8.0)


def test_clim_signed_is_symmetric():
    data = np.linspace(-10.0, 5.0, 1000)
    lo, hi = _style._clim(data, pclip=100.0)
    assert lo == pytest.approx(-hi)
    assert hi > 0


def test_clim_one_signed_uses_two_tails():
    data = np.linspace(1000.0, 4000.0, 1000)
    lo, hi = _style._clim(data, pclip=90.0)
    assert lo > 1000.0
    assert hi < 4000.0
    assert lo < hi


def test_clim_all_nan_falls_back():
    assert _style._clim(np.full(5, np.nan)) == (0.0, 1.0)


def test_clim_ignores_nonfinite():
    data = np.array([np.nan, np.inf, -np.inf, -2.0, 2.0])
    lo, hi = _style._clim(data, pclip=100.0)
    assert np.isfinite(lo) and np.isfinite(hi)
    assert lo == pytest.approx(-hi)


# ---------------------------------------------------------------------------
# colormap resolution
# ---------------------------------------------------------------------------
def test_resolve_cmap_default():
    assert _style._resolve_cmap(None, "Greys") == ("Greys", False)


def test_resolve_cmap_reverse_suffix():
    assert _style._resolve_cmap("Viridis_r", "model") == ("Viridis", True)


def test_resolve_cmap_family_alias():
    name, reverse = _style._resolve_cmap("residual", "model")
    assert name == _style.FAMILY_CMAPS["residual"]
    assert reverse is False


def test_resolve_cmap_family_alias_reversed():
    name, reverse = _style._resolve_cmap("gather_r", "model")
    assert name == _style.FAMILY_CMAPS["gather"]
    assert reverse is True


# ---------------------------------------------------------------------------
# titles
# ---------------------------------------------------------------------------
def test_resolve_titles_none_single():
    assert _style._resolve_titles(None, 1) == [""]


def test_resolve_titles_none_multi():
    assert _style._resolve_titles(None, 3, default="curve") == [
        "curve 0",
        "curve 1",
        "curve 2",
    ]


def test_resolve_titles_broadcast_string():
    assert _style._resolve_titles("t", 2) == ["t", "t"]


def test_resolve_titles_sequence():
    assert _style._resolve_titles(["a", "b"], 2) == ["a", "b"]


def test_resolve_titles_length_mismatch_raises():
    with pytest.raises(ValueError, match="panel"):
        _style._resolve_titles(["a", "b"], 3)


# ---------------------------------------------------------------------------
# axis metadata extraction
# ---------------------------------------------------------------------------
def test_axis_label_and_fallback():
    assert _style._axis_label(Axis("z", 10, 1.0, unit="m")) == "z (m)"
    assert _style._axis_label(None, "fallback") == "fallback"


def test_axis_coords_uses_axis_when_length_matches():
    ax = Axis("x", 4, 2.0, o=1.0)
    np.testing.assert_allclose(_style._axis_coords(ax, 4), [1.0, 3.0, 5.0, 7.0])


def test_axis_coords_falls_back_to_index_on_length_mismatch():
    ax = Axis("x", 4, 2.0)
    np.testing.assert_array_equal(_style._axis_coords(ax, 3), [0, 1, 2])


def test_find_axis_returns_named_axis_or_none():
    space = ModelSpace(n=(8, 10), d=(5.0, 5.0), fields=("vp",))
    assert _style._find_axis(space, "x").name == "x"
    assert _style._find_axis(space, "nope") is None
    assert _style._find_axis(None, "x") is None


def test_space_duck_checks():
    ms = ModelSpace(n=(8, 10), d=(5.0, 5.0), fields=("vp",))
    ds = DataSpace(nsrc=2, nrec=4, nt=16, dt=0.002)
    assert _style._is_model_space(ms) is True
    assert _style._is_model_space(ds) is False
    assert _style._is_data_space(ds) is True
    assert _style._is_data_space(ms) is False


def test_field_unit_lookup():
    ms = ModelSpace(n=(8, 10), d=(5.0, 5.0), fields=("vp",))
    # ModelSpace derives m/s for vp; unknown field returns ''.
    assert _style._field_unit(ms, "vp") in ("m/s", "")
    assert _style._field_unit(ms, "not_a_field") == ""


# ---------------------------------------------------------------------------
# theming
# ---------------------------------------------------------------------------
def test_apply_theme_maps_names():
    import plotly.graph_objects as go

    light = _style.apply_theme(go.Figure(), "light")
    assert light.layout.template is not None
    dark = _style.apply_theme(go.Figure(), "dark")
    assert dark.layout.template is not None


def test_apply_theme_passes_through_raw_template():
    import plotly.graph_objects as go

    fig = _style.apply_theme(go.Figure(), "plotly")
    assert fig.layout.font.family == _style.FONT_FAMILY


def test_lazy_plotly_helpers_are_cached():
    go1 = _style._go()
    go2 = _style._go()
    assert go1 is go2
