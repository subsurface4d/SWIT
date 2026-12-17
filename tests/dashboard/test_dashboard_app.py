"""Tests for :mod:`swit.dashboard.app` — page builders, shared helpers
and the application factory.

The dashboard is strictly read-only and its figures come from
:mod:`swit.viewer`. Callbacks are closures created inside
``_register_callbacks``; the module-level page builders and helpers hold
the branching logic and are exercised directly here. ``create_app`` is
smoke-tested (no live server).
"""

from __future__ import annotations

import numpy as np
import plotly.graph_objects as go
import pytest

from pathlib import Path

from swit.core.spaces import DataSpace, ModelSpace
from swit.dashboard import _data, _layout
from swit.dashboard import app as A


# ---------------------------------------------------------------------------
# small shared helpers
# ---------------------------------------------------------------------------
def test_theme_normalizes():
    assert A._theme("dark") == "dark"
    assert A._theme("light") == "light"
    assert A._theme(None) == "light"
    assert A._theme("garbage") == "light"


def test_run_path_extraction():
    assert A._run_path({"path": "/tmp/x"}) == "/tmp/x"
    assert A._run_path({}) is None
    assert A._run_path(None) is None


def test_run_label():
    assert A._run_label("/data/proj/fwi-run") == "proj/fwi-run"


def test_spatial_ndim_model_space():
    ms2 = ModelSpace(n=(8, 10), d=(1.0, 1.0), fields=("vp",))
    ms3 = ModelSpace(n=(6, 7, 8), d=(1.0, 1.0, 1.0), fields=("vp",))
    assert A._spatial_ndim(ms2) == 2
    assert A._spatial_ndim(ms3) == 3


def test_nsrc_from_space_and_shape():
    ds = DataSpace(nsrc=5, nrec=4, nt=16, dt=0.002)
    assert A._nsrc(ds, np.zeros((1, 5, 4, 16))) == 5
    # no space metadata -> infer from array
    assert A._nsrc(None, np.zeros((7, 4, 16))) == 7
    assert A._nsrc(None, np.zeros((4, 16))) == 1


def test_select_field_picks_and_squeezes():
    ms = ModelSpace(n=(8, 10), d=(1.0, 1.0), fields=("vp", "vs"))
    arr = np.random.rand(2, 8, 10)
    vs = A._select_field(arr, ms, "vs")
    assert vs.shape == (8, 10)
    # single leading axis squeezes
    one = A._select_field(np.random.rand(1, 8, 10), ms, None)
    assert one.shape == (8, 10)


def test_fmt_formats_values():
    assert A._fmt(1.23456) == "1.235"
    assert A._fmt(None) == ""
    assert A._fmt("x") == "x"
    assert A._fmt(3) == "3"


def test_blank_fig_is_annotated_figure():
    fig = A._blank_fig("dark", "nothing here")
    assert isinstance(fig, go.Figure)
    assert fig.layout.annotations[0].text == "nothing here"


def test_viewer_figure_wraps_errors_as_message():
    def boom(*a, **k):
        raise RuntimeError("kaboom")

    fig = A._viewer_figure("light", boom)
    assert isinstance(fig, go.Figure)
    assert "cannot render" in fig.layout.annotations[0].text


# ---------------------------------------------------------------------------
# summary-table rendering (JSON shape polymorphism)
# ---------------------------------------------------------------------------
def test_summary_table_nested_dict():
    out = A._summary_table({"m": {"r_hat": 1.01, "ess": 420.0}})
    assert out is not None


def test_summary_table_flat_dict():
    out = A._summary_table({"r_hat": 1.01, "ess": 420.0})
    assert out is not None


def test_summary_table_list_of_records():
    out = A._summary_table([{"a": 1, "b": 2}, {"a": 3, "b": 4}])
    assert out is not None


def test_summary_table_unrenderable_returns_none():
    assert A._summary_table(None) is None
    assert A._summary_table("scalar") is None
    assert A._summary_table({}) is None


# ---------------------------------------------------------------------------
# page builders
# ---------------------------------------------------------------------------
def _active(run_dir):
    return {"path": run_dir, "label": "proj/fwi-run"}


@pytest.mark.parametrize("path", sorted(A._PAGE_BUILDERS))
def test_page_builders_no_active_run(path, results_root):
    builder = A._PAGE_BUILDERS[path]
    out = builder(str(results_root), None)
    assert isinstance(out, list) and out


@pytest.mark.parametrize("path", sorted(A._PAGE_BUILDERS))
def test_page_builders_with_active_run(path, results_root, run_dir):
    builder = A._PAGE_BUILDERS[path]
    out = builder(str(results_root), _active(run_dir))
    assert isinstance(out, list) and out


def test_page_runs_lists_run(results_root, run_dir):
    out = A._page_runs(str(results_root), _active(run_dir))
    assert out  # header + card with the table


def test_page_runs_empty_root(tmp_path):
    out = A._page_runs(str(tmp_path), None)
    assert len(out) == 2  # header + empty-state


def test_page_model_no_outputs(tmp_path):
    run = tmp_path / "proj" / "empty-run"
    (run / "model").mkdir(parents=True)
    out = A._page_model(str(tmp_path), {"path": str(run), "label": "x"})
    assert len(out) == 2  # header + empty-state


def test_no_standalone_compare_page():
    # comparison moved into every card; the page and its builder are gone
    assert "/compare" not in A._PAGE_BUILDERS
    assert not hasattr(A, "_page_compare")
    assert all(path != "/compare" for path, _ in _layout.PAGES)


def test_page_uncertainty_has_maps(results_root, run_dir):
    out = A._page_uncertainty(str(results_root), _active(run_dir))
    assert len(out) >= 2


def test_page_missing_fallback():
    out = A._page_missing("/root", None)
    assert len(out) == 2


# ---------------------------------------------------------------------------
# comparison plumbing: A alone, A with B, and the layouts between them
# ---------------------------------------------------------------------------
def _ref(run_dir, name):
    return _data.dataset_ref(run_dir, "file", name)


def _obs_ref(run_dir):
    return _data.dataset_ref(run_dir, "derived", _data.DERIVED_OBS)


def test_selectable_ignores_group_separators():
    assert not A._selectable([{"label": "— run —", "value": "x",
                              "disabled": True}])
    assert A._selectable([{"label": "— run —", "value": "x",
                           "disabled": True},
                          {"label": "m.h5", "value": "r::file::m.h5"}])


def test_first_ref_prefers_the_active_run_then_the_name(results_root, run_dir):
    options = _data.catalog(str(results_root), ("model",))
    assert A._first_ref(options, run_dir, ("m_final",)) == _ref(
        run_dir, "model/m_final.h5"
    )
    # an unknown preference still yields something selectable
    assert A._first_ref(options, run_dir, ("nope",)) in [
        o["value"] for o in options if not o.get("disabled")
    ]
    assert A._first_ref([], None) is None


def test_compare_panels_single_dataset():
    a = np.zeros((4, 5))
    data, titles, is_diff = A._compare_panels(a, None, "A|B", ("A", "B"))
    assert data is a and titles == "A" and is_diff == [False]


def test_compare_panels_layouts():
    a, b = np.zeros((4, 5)), np.ones((4, 5))
    data, titles, is_diff = A._compare_panels(a, b, "A|B", ("A", "B"))
    assert len(data) == 2 and titles == ["A", "B"]
    assert is_diff == [False, False]

    data, titles, is_diff = A._compare_panels(a, b, "diff", ("A", "B"))
    assert np.allclose(data, 1.0) and titles == "B − A"
    assert is_diff == [True]

    data, titles, is_diff = A._compare_panels(a, b, "A|B|diff", ("A", "B"))
    assert len(data) == 3 and len(titles) == 3
    assert np.allclose(data[2], b - a)
    assert is_diff == [False, False, True]

    # an unknown layout falls back to side by side rather than failing
    data, _, _ = A._compare_panels(a, b, None, ("A", "B"))
    assert len(data) == 2


def test_compare_panels_rejects_mismatched_grids():
    with pytest.raises(ValueError, match="same grid"):
        A._compare_panels(np.zeros((4, 5)), np.zeros((6, 7)), "A|B", ("A", "B"))


def test_residual_note_only_for_modes_that_show_one():
    # a metric with no residual image explains itself, but only where a
    # residual panel was expected
    assert A._residual_note("RES", "traveltime")
    assert A._residual_note("interleave", "transport")
    assert A._residual_note("OBS|SYN", "traveltime") == ""
    assert A._residual_note("overlay", "traveltime") == ""
    assert A._residual_note("RES", "difference") == ""
    assert A._residual_note("RES", None) == ""


def test_map_options_keeps_maps_and_prunes_empty_groups():
    options = [
        {"label": "— run a —", "value": "__run::a", "disabled": True},
        {"label": "data/misfit_map.h5", "value": "a::file::data/misfit_map.h5"},
        {"label": "— run b —", "value": "__run::b", "disabled": True},
        {"label": "data/d_syn.h5", "value": "b::file::data/d_syn.h5"},
    ]
    kept = A._map_options(options)
    values = [o["value"] for o in kept if not o.get("disabled")]
    assert values == ["a::file::data/misfit_map.h5"]
    # the group that lost every entry is gone too
    assert all("run b" not in str(o["label"]) for o in kept)


def test_map_options_empty_when_nothing_matches():
    assert A._map_options(
        [{"label": "data/d_syn.h5", "value": "a::file::data/d_syn.h5"}]
    ) == []


# ---------------------------------------------------------------------------
# gather rendering: one dataset, two datasets, four modes
# ---------------------------------------------------------------------------
def test_render_gathers_without_a_dataset():
    fig, note = A._render_gathers(None, None, "OBS|SYN", 0, None, "light")
    assert isinstance(fig, go.Figure) and note == ""


def test_render_gathers_single_dataset(run_dir):
    fig, note = A._render_gathers(
        _obs_ref(run_dir), None, "OBS|SYN", 0, None, "light"
    )
    assert isinstance(fig, go.Figure) and len(fig.data) >= 1
    assert note == ""


@pytest.mark.parametrize(
    "mode", ["OBS|SYN", "overlay", "interleave", "RES"]
)
def test_render_gathers_every_mode(run_dir, mode):
    fig, _ = A._render_gathers(
        _obs_ref(run_dir),
        _ref(run_dir, "data/d_syn_stage0.h5"),
        mode,
        0,
        "difference",
        "light",
    )
    assert isinstance(fig, go.Figure)
    assert len(fig.data) >= 1


def test_render_gathers_overlay_draws_wiggle_traces(run_dir):
    fig, _ = A._render_gathers(
        _obs_ref(run_dir),
        _ref(run_dir, "data/d_syn_stage0.h5"),
        "overlay",
        0,
        "difference",
        "light",
        {"wiggle_color": "crimson"},
    )
    # one heatmap plus the wiggle line/fill pairs, in the chosen colour
    lines = [t for t in fig.data if t.type == "scatter"]
    assert lines, "overlay drew no wiggles"
    assert any(
        getattr(t.line, "color", None) == "crimson" for t in lines
    )


def test_render_gathers_interleave_gains_a_residual_panel(run_dir):
    fig, _ = A._render_gathers(
        _obs_ref(run_dir),
        _ref(run_dir, "data/d_syn_stage0.h5"),
        "interleave",
        0,
        "difference",
        "light",
    )
    heatmaps = [t for t in fig.data if t.type == "heatmap"]
    assert len(heatmaps) == 2  # zebra + residual


def test_render_gathers_reports_a_missing_residual(run_dir):
    fig, note = A._render_gathers(
        _obs_ref(run_dir),
        _ref(run_dir, "data/d_syn_stage0.h5"),
        "RES",
        0,
        "traveltime",
        "light",
    )
    heatmaps = [t for t in fig.data if t.type == "heatmap"]
    assert len(heatmaps) == 2  # the two datasets, no invented residual
    assert "no residual panel" in note.lower()


def test_render_gathers_shot_clamped(run_dir):
    fig, _ = A._render_gathers(
        _obs_ref(run_dir),
        _ref(run_dir, "data/d_syn_stage0.h5"),
        "OBS|SYN",
        9999,
        "difference",
        "light",
    )
    assert isinstance(fig, go.Figure)


def test_render_gathers_applies_display_row(run_dir):
    fig, _ = A._render_gathers(
        _obs_ref(run_dir),
        _ref(run_dir, "data/d_syn_stage0.h5"),
        "OBS|SYN",
        0,
        "difference",
        "light",
        {"cmap": "Greys_r", "clim": (-2.0, 2.0)},
    )
    coloraxis = fig.layout.coloraxis
    assert coloraxis.reversescale is True
    assert (coloraxis.cmin, coloraxis.cmax) == (-2.0, 2.0)


def test_render_gathers_mismatched_shapes_explain_themselves(
    results_root, run_dir
):
    fig, note = A._render_gathers(
        _obs_ref(run_dir),
        _ref(run_dir, "model/m_final.h5"),  # a model, not a gather
        "OBS|SYN",
        0,
        "difference",
        "light",
    )
    assert isinstance(fig, go.Figure)
    assert "shapes differ" in note


# ---------------------------------------------------------------------------
# axis helpers behind the position sliders
# ---------------------------------------------------------------------------
def test_axis_of_finds_named_axes():
    ms = ModelSpace(n=(8, 10), d=(1.0, 2.0), fields=("vp",))
    assert A._axis_of(ms, "x") is not None
    assert A._axis_of(ms, "y") is None
    assert A._axis_of(None, "x") is None


def test_bounds_from_axis_and_fallback():
    ms = ModelSpace(n=(8, 10), d=(1.0, 2.0), fields=("vp",))
    lo, hi, step = A._bounds(A._axis_of(ms, "x"))
    assert (lo, step) == (0.0, 2.0)
    assert hi > lo
    assert A._bounds(None) == (0.0, 1.0, None)


# ---------------------------------------------------------------------------
# the display controls each page contributes
# ---------------------------------------------------------------------------
def _walk(node):
    """Every component in a dash tree, depth first."""
    yield node
    children = getattr(node, "children", None)
    if isinstance(children, list | tuple):
        for child in children:
            yield from _walk(child)
    elif children is not None:
        yield from _walk(children)


def _ids(children) -> set[str]:
    """Every component id in a page (a list of cards)."""
    return {
        cid
        for node in children
        for cid in (getattr(c, "id", None) for c in _walk(node))
        if cid
    }


def _is_hidden(children, target: str) -> bool:
    """Whether ``target`` sits under a ``display: none`` wrapper."""

    def search(node, buried: bool) -> bool | None:
        style = getattr(node, "style", None) or {}
        buried = buried or style.get("display") == "none"
        if getattr(node, "id", None) == target:
            return buried
        kids = getattr(node, "children", None)
        kids = kids if isinstance(kids, list | tuple) else [kids]
        for kid in kids:
            if kid is None:
                continue
            out = search(kid, buried)
            if out is not None:
                return out
        return None

    for node in children:
        out = search(node, False)
        if out is not None:
            return out
    return False


_DISPLAY = ("cmap", "flags", "pclip", "vmin", "vmax", "aspect")


def _display_ids(prefix: str) -> set[str]:
    return {f"{prefix}-{suffix}" for suffix in _DISPLAY}


def test_page_model_display_controls(results_root, run_dir):
    out = A._page_model(str(results_root), _active(run_dir))
    ids = _ids(out)
    assert _display_ids("model") <= ids
    assert {"model-field", "model-well-x", "model-well-y"} <= ids
    # 2-D grid: the slice trio and the well y-slider exist but stay hidden
    assert {"model-slice-x", "model-slice-y", "model-slice-z"} <= ids
    assert _is_hidden(out, "model-slice-x")
    assert _is_hidden(out, "model-well-y")
    assert not _is_hidden(out, "model-well-x")


def test_page_model_field_options_2d(results_root, run_dir):
    out = A._page_model(str(results_root), _active(run_dir))
    field = next(
        c
        for node in out
        for c in _walk(node)
        if getattr(c, "id", None) == "model-field"
    )
    values = [o["value"] for o in field.options]
    assert values == [A._ALL, "vp"]
    assert field.value == A._ALL


def test_page_model_volume_shows_slice_controls(tmp_path):
    import torch

    from swit.io.base import write
    from swit.workflow.manifest import Manifest

    run = tmp_path / "proj" / "vol-run"
    (run / "model").mkdir(parents=True)
    # the catalog is manifest-driven, so the run needs one to be found
    Manifest(project="proj", task="fwi", tag="vol",
             status="completed").save(run)
    ms = ModelSpace(n=(6, 7, 8), d=(10.0, 10.0, 10.0), fields=("vp", "vs"))
    write(run / "model" / "m_final.h5", ms, torch.rand(2, 6, 7, 8))

    out = A._page_model(str(tmp_path), {"path": str(run), "label": "vol"})
    assert not _is_hidden(out, "model-slice-x")
    assert not _is_hidden(out, "model-well-y")
    field = next(
        c
        for node in out
        for c in _walk(node)
        if getattr(c, "id", None) == "model-field"
    )
    # a slice trio draws one field at a time -> no "all fields" entry
    assert [o["value"] for o in field.options] == ["vp", "vs"]
    assert field.value == "vp"


def test_page_data_display_controls(results_root, run_dir):
    ids = _ids(A._page_data(str(results_root), _active(run_dir)))
    assert _display_ids("data") <= ids
    assert {
        "data-wiggle-interval",
        "data-wiggle-color",
        "data-residual",
        "data-fmax",
        "data-domain",
        "data-spectrum-graph",
    } <= ids
    assert _display_ids("data-map") <= ids  # the run writes a misfit map


def test_page_data_spectrum_panel_starts_hidden(results_root, run_dir):
    out = A._page_data(str(results_root), _active(run_dir))
    # the card opens in the time domain; the spectrum exists but is folded
    assert _is_hidden(out, "data-spectrum-graph")
    assert not _is_hidden(out, "data-graph")


def test_page_data_seeds_obs_against_syn(results_root, run_dir):
    out = A._page_data(str(results_root), _active(run_dir))
    picks = {
        getattr(c, "id", None): c
        for node in out
        for c in _walk(node)
        if getattr(c, "id", None) in ("data-a", "data-b")
    }
    # the pair a user almost always wants first
    assert _data.parse_ref(picks["data-a"].value)[1] == "derived"
    assert "d_syn" in _data.parse_ref(picks["data-b"].value)[2]


def test_gather_display_controls_stay_folded(results_root, run_dir):
    # the gather card carries far more knobs than a model card, so it is
    # the one that keeps them out of the way
    out = A._page_data(str(results_root), _active(run_dir))
    summaries = [
        c for node in out for c in _walk(node)
        if getattr(c, "className", None) == "swit-details"
    ]
    assert summaries, "no Display disclosure on the data page"
    assert all(not getattr(d, "open", False) for d in summaries)


def test_page_convergence_display_controls(results_root, run_dir):
    ids = _ids(A._page_convergence(str(results_root), _active(run_dir)))
    assert {"conv-loss-flags", "conv-col-a", "conv-col-b", "conv-flags"} <= ids


def test_page_convergence_seeds_the_panel_columns(results_root, run_dir):
    out = A._page_convergence(str(results_root), _active(run_dir))
    columns = {
        getattr(c, "id", None): c
        for node in out
        for c in _walk(node)
        if getattr(c, "id", None) in ("conv-col-a", "conv-col-b")
    }
    # the fixture log carries the LBFGS columns
    assert columns["conv-col-a"].value == "alpha"
    assert columns["conv-col-b"].value == "gnorm"


def test_every_comparing_card_exposes_a_and_b(results_root, run_dir):
    active = _active(run_dir)
    for builder, prefixes in (
        (A._page_model, ("model",)),
        (A._page_data, ("data", "data-map")),
        (A._page_convergence, ("conv",)),
        (A._page_uncertainty, ("unc",)),
    ):
        ids = _ids(builder(str(results_root), active))
        for prefix in prefixes:
            assert f"{prefix}-a" in ids, f"{prefix} has no Dataset A"
            assert f"{prefix}-b" in ids, f"{prefix} has no Dataset B"


def test_comparison_mode_is_present_but_disabled_without_b(
    results_root, run_dir
):
    out = A._page_model(str(results_root), _active(run_dir))
    mode = next(
        c for node in out for c in _walk(node)
        if getattr(c, "id", None) == "model-mode"
    )
    # present, in its fixed place, and inert: choosing B must not reflow
    assert not _is_hidden(out, "model-mode")
    assert mode.disabled is True


def test_model_primary_controls_keep_a_fixed_order(results_root, run_dir):
    out = A._page_model(str(results_root), _active(run_dir))
    row = next(
        node for node in _walk(out[1])
        if "swit-controls-data" in str(getattr(node, "className", ""))
    )
    order = [
        cid for cid in (getattr(c, "id", None) for c in _walk(row)) if cid
    ]
    # loading by path sits with the model pickers, not on a line of its own
    assert order == [
        "model-a", "model-b", "model-path", "model-field", "model-mode"
    ]


def test_well_switches_share_one_line(results_root, run_dir):
    out = A._page_model(str(results_root), _active(run_dir))
    slot = next(
        node for node in _walk(out[2])
        if "swit-control-inline" in str(getattr(node, "className", ""))
    )
    assert "model-well-flags" in {
        getattr(c, "id", None) for c in _walk(slot)
    }


def test_model_card_offers_difference_and_figure_controls(
    results_root, run_dir
):
    out = A._page_model(str(results_root), _active(run_dir))
    ids = _ids(out)
    # the difference gets its own colour scale; the figure gets colormap,
    # range, clip, interpolation, aspect and height
    assert _display_ids("model") <= ids
    assert {
        "model-diff-cmap",
        "model-diff-flags",
        "model-diff-pclip",
        "model-diff-vmin",
        "model-diff-vmax",
    } <= ids
    assert "model-path" in ids  # models from outside the results root


def test_model_display_controls_are_visible_not_folded(
    results_root, run_dir
):
    out = A._page_model(str(results_root), _active(run_dir))
    folded = [
        d for node in out for d in _walk(node)
        if getattr(d, "className", None) == "swit-details"
        and not getattr(d, "open", False)
        and "model-cmap" in {
            getattr(c, "id", None) for c in _walk(d)
        }
    ]
    assert not folded, "the model's figure controls are hidden in a fold"


def test_grouped_kwargs_splits_the_difference_onto_its_own_axis():
    main = {"cmap": "Viridis", "pclip": 99.0, "zsmooth": False}
    diff = {"cmap": "RdBu", "pclip": 98.0, "symmetric": True}

    same = A._grouped_kwargs(main, diff, [False, False])
    assert same["share_clim"] == [0, 0]
    assert same["cmap"] == ["Viridis"]

    mixed = A._grouped_kwargs(main, diff, [False, False, True])
    assert mixed["share_clim"] == [0, 0, 1]
    assert mixed["cmap"] == ["Viridis", "RdBu"]
    assert mixed["pclip"] == [99.0, 98.0]
    assert mixed["symmetric"] == [None, True]
    # settings that describe the picture, not the quantity, are not split
    assert mixed["zsmooth"] is False


def test_grouped_kwargs_difference_alone_uses_the_difference_row():
    main = {"cmap": "Viridis", "pclip": 99.0}
    diff = {"cmap": "RdBu", "pclip": 98.0, "symmetric": True}
    only = A._grouped_kwargs(main, diff, [True])
    assert only["share_clim"] == [0]
    assert only["cmap"] == ["RdBu"] and only["symmetric"] == [True]


def test_well_locations_follow_the_flags():
    assert A._well_locations(["on"], 100.0, 300.0) == [100.0]
    assert A._well_locations(["on", "second"], 100.0, 300.0) == [100.0, 300.0]
    # a blank second box is simply not a location
    assert A._well_locations(["on", "second"], 100.0, None) == [100.0]
    assert A._well_locations([], None, None) == []


def test_page_model_well_card_has_a_toggle_and_two_locations(
    results_root, run_dir
):
    ids = _ids(A._page_model(str(results_root), _active(run_dir)))
    assert {
        "model-well-flags",
        "model-well-x",
        "model-well-x2",
        "model-well-wrap",
    } <= ids


# ---------------------------------------------------------------------------
# acquisition page
# ---------------------------------------------------------------------------
def test_page_acquisition_without_geometry(tmp_path):
    # an empty results root: no surveys and no models to pick at all
    out = A._page_acquisition(str(tmp_path), None)
    assert len(out) == 2  # header + empty state


def test_page_acquisition_renders_with_models_only(results_root, run_dir):
    # the fixture run writes no acquisition.npz, but its models are
    # selectable, so the page opens with its pickers, not an empty state
    out = A._page_acquisition(str(results_root), _active(run_dir))
    assert len(out) > 2


def test_acquisition_comes_before_model_in_the_sidebar():
    order = [path for path, _ in _layout.PAGES]
    assert order.index("/acquisition") < order.index("/model")


def test_page_data_offers_an_acquisition_for_the_data(results_root, run_dir):
    import numpy as _np

    _np.savez(
        Path(run_dir) / "data" / "acquisition.npz",
        src_coord=_np.array([[0.0, 100.0], [0.0, 300.0], [0.0, 500.0]]),
        rec_coord=_np.array([[0.0, 50.0], [0.0, 550.0]]),
        nt=_np.array(64),
        dt=_np.array(0.002),
    )
    ids = _ids(A._page_data(str(results_root), _active(run_dir)))
    assert "data-acq" in ids


def test_shot_note_reports_the_source_position(results_root, run_dir):
    import numpy as _np

    _np.savez(
        Path(run_dir) / "data" / "acquisition.npz",
        src_coord=_np.array([[0.0, 100.0], [0.0, 300.0], [0.0, 500.0]]),
        rec_coord=_np.array([[0.0, 50.0], [0.0, 550.0]]),
        nt=_np.array(64),
        dt=_np.array(0.002),
    )
    ref = _data.dataset_ref(run_dir, "file", "data/acquisition.npz")
    note = A._shot_note(ref, 1, 3)
    assert "shot 1 of 3" in note
    assert "x = 300 m" in note
    assert "2 receivers spanning 50–550 m" in note
    # a gather without a survey simply says nothing
    assert A._shot_note(None, 1, 3) == ""


def test_shot_note_clamps_and_explains_a_short_survey(results_root, run_dir):
    import numpy as _np

    _np.savez(
        Path(run_dir) / "data" / "acquisition.npz",
        src_coord=_np.array([[0.0, 100.0]]),
        rec_coord=_np.array([[0.0, 50.0]]),
        nt=_np.array(64),
        dt=_np.array(0.002),
    )
    # nsrc says 5 but the survey holds 1 source: say so, do not guess
    ref = _data.dataset_ref(run_dir, "file", "data/acquisition.npz")
    assert "outside it" in A._shot_note(ref, 4, 5)


def test_page_acquisition_with_geometry(results_root, run_dir):
    import numpy as _np

    _np.savez(
        Path(run_dir) / "data" / "acquisition.npz",
        src_coord=_np.array([[0.0, 100.0], [0.0, 300.0]]),
        rec_coord=_np.array([[0.0, 50.0], [0.0, 150.0]]),
        nt=_np.array(64),
        dt=_np.array(0.002),
    )
    _np.save(Path(run_dir) / "model" / "wavelet.npy", _np.arange(20.0))
    out = A._page_acquisition(str(results_root), _active(run_dir))
    ids = _ids(out)
    assert {
        "acq-a",
        "acq-b",
        "acq-geometry-graph",
        "acq-wavelet-graph",
        "acq-fmax",
        "acq-model-graph",
        "acq-summary",
    } <= ids
    assert _display_ids("acq") <= ids


def test_acquisitions_are_selected_directly(results_root, run_dir):
    import numpy as _np

    _np.savez(
        Path(run_dir) / "data" / "acquisition.npz",
        src_coord=_np.array([[0.0, 100.0]]),
        rec_coord=_np.array([[0.0, 50.0]]),
        nt=_np.array(64),
        dt=_np.array(0.002),
    )
    out = A._page_acquisition(str(results_root), _active(run_dir))
    picker = next(
        c for node in out for c in _walk(node)
        if getattr(c, "id", None) == "acq-a"
    )
    # the survey is chosen in its own right (as a file reference),
    # not inherited from a run
    ref = _data.dataset_ref(run_dir, "file", "data/acquisition.npz")
    values = [o["value"] for o in picker.options if not o.get("disabled")]
    assert picker.value == ref
    assert values == [ref]


def test_acquisition_summary_rows(run_dir):
    import numpy as _np

    payload = {
        "src_coord": _np.array([[0.0, 100.0], [0.0, 300.0]]),
        "rec_coord": _np.array([[10.0, 50.0], [10.0, 250.0]]),
        "nt": _np.array(64),
        "dt": _np.array(0.002),
    }
    rows = dict(A._acquisition_rows(run_dir, payload))
    assert rows["sources"] == "2"
    assert rows["receivers"] == "2"
    assert rows["record length (s)"] == "0.128"
    assert rows["x extent (m)"] == "50 … 250"


def test_acquisition_object_is_duck_typed(run_dir):
    import numpy as _np

    payload = {
        "src_coord": _np.zeros((2, 2)),
        "rec_coord": _np.ones((3, 2)),
    }
    acq = A._acquisition_object(payload)
    assert acq.src_coord.shape == (2, 2)
    assert acq.rec_coord.shape == (3, 2)


def test_page_uncertainty_display_controls(results_root, run_dir):
    ids = _ids(A._page_uncertainty(str(results_root), _active(run_dir)))
    assert _display_ids("unc") <= ids


def test_page_uncertainty_bins_control_with_particles(results_root, run_dir):
    from pathlib import Path

    # the particle-spread card (and its bin count) needs the SVGD draws
    Path(run_dir, "posterior", "posterior.nc").write_bytes(b"")
    ids = _ids(A._page_uncertainty(str(results_root), _active(run_dir)))
    assert "unc-bins" in ids


# ---------------------------------------------------------------------------
# application factory (smoke; no server started)
# ---------------------------------------------------------------------------
def test_create_app_smoke(results_root):
    app = A.create_app(str(results_root))
    assert app.layout is not None
    # index template carries the embedded stylesheet
    assert "swit-app" in app.index_string
