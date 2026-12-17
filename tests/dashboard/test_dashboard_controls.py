"""Tests for :mod:`swit.dashboard._controls` — the per-figure display
controls.

The module has two halves and they are tested apart: the decoders
(``image_kwargs``, ``number``, ``flag_on``, ``cmap_options``,
``column_options``, ``first_present``) are pure and carry all the
branching, so they get the bulk of the cases; the factories only need to
be checked for the ids and defaults the callbacks depend on.
"""

from __future__ import annotations

import pytest

from swit.dashboard import _controls as C


# ---------------------------------------------------------------------------
# value coercion
# ---------------------------------------------------------------------------
def test_number_parses_and_rejects():
    assert C.number(3) == 3.0
    assert C.number("3.5") == 3.5
    assert C.number(None) is None
    assert C.number("") is None
    assert C.number("abc") is None
    assert C.number(float("nan")) is None
    assert C.number(float("inf")) is None


def test_flag_on_tolerates_empty_checklists():
    assert C.flag_on(["reverse"], "reverse")
    assert not C.flag_on(["reverse"], "wiggle")
    assert not C.flag_on([], "reverse")
    assert not C.flag_on(None, "reverse")


# ---------------------------------------------------------------------------
# display-row decoding
# ---------------------------------------------------------------------------
def test_image_kwargs_empty_row_keeps_viewer_defaults():
    assert C.image_kwargs() == {}
    assert C.image_kwargs(None, None, None, None, None) == {}


def test_image_kwargs_colormap_and_reverse():
    assert C.image_kwargs("Viridis")["cmap"] == "Viridis"
    assert C.image_kwargs("Viridis", ["reverse"])["cmap"] == "Viridis_r"


def test_image_kwargs_ignores_group_separators():
    # the disabled separator entries must never reach the viewer
    assert "cmap" not in C.image_kwargs("__sequential")
    assert "cmap" not in C.image_kwargs("__diverging", ["reverse"])


def test_image_kwargs_pclip_range():
    assert C.image_kwargs(pclip=97.5)["pclip"] == 97.5
    assert C.image_kwargs(pclip=100)["pclip"] == 100.0
    assert "pclip" not in C.image_kwargs(pclip=0)
    assert "pclip" not in C.image_kwargs(pclip=101)
    assert "pclip" not in C.image_kwargs(pclip="")


def test_image_kwargs_needs_both_color_limits():
    assert C.image_kwargs(vmin=-1.0, vmax=1.0)["clim"] == (-1.0, 1.0)
    # a half-filled pair has no meaning without recomputing the other end
    assert "clim" not in C.image_kwargs(vmin=-1.0)
    assert "clim" not in C.image_kwargs(vmax=1.0)
    # and an inverted pair is a typo, not a request
    assert "clim" not in C.image_kwargs(vmin=1.0, vmax=-1.0)
    assert "clim" not in C.image_kwargs(vmin=1.0, vmax=1.0)


def test_image_kwargs_wiggle_flag_turns_the_overlay_on():
    off = C.image_kwargs("Greys", [])
    assert "wiggle" not in off
    on = C.image_kwargs("Greys", ["wiggle"])
    assert on["wiggle"] is True


def test_image_kwargs_wiggle_style_is_independent_of_the_flag():
    # the image+wiggle mode draws wiggles of its own accord, so styling
    # must reach the viewer even when the flag is not ticked
    styled = C.image_kwargs(
        "Greys", [], wiggle_interval=7, wiggle_color="crimson"
    )
    assert styled["wiggle_interval"] == 7
    assert styled["wiggle_color"] == "crimson"
    assert "wiggle" not in styled


def test_image_kwargs_wiggle_spacing_falls_back_to_the_viewer_default():
    assert "wiggle_interval" not in C.image_kwargs("Greys", ["wiggle"])
    assert "wiggle_interval" not in C.image_kwargs(
        "Greys", ["wiggle"], wiggle_interval=0
    )
    assert "wiggle_color" not in C.image_kwargs("Greys", ["wiggle"])


def test_image_kwargs_full_row():
    assert C.image_kwargs(
        "RdBu", ["reverse", C.FLAG_COLORBAR], 95.0, -2.0, 2.0
    ) == {
        "cmap": "RdBu_r",
        "pclip": 95.0,
        "clim": (-2.0, 2.0),
    }


# ---------------------------------------------------------------------------
# colormap options
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("primary", ["sequential", "diverging"])
def test_cmap_options_lead_with_the_requested_group(primary):
    options = C.cmap_options(primary)
    assert options[0] == {
        "label": f"— {primary} —",
        "value": f"__{primary}",
        "disabled": True,
    }
    expected = (
        C.SEQUENTIAL_CMAPS if primary == "sequential" else C.DIVERGING_CMAPS
    )
    assert options[1]["value"] == expected[0]


def test_cmap_options_are_unique_and_cover_both_families():
    values = [o["value"] for o in C.cmap_options()]
    assert len(values) == len(set(values))  # duplicates break dropdowns
    named = [v for v in values if not v.startswith("__")]
    assert set(C.SEQUENTIAL_CMAPS) <= set(named)
    assert set(C.DIVERGING_CMAPS) <= set(named)


def test_cmap_options_separators_are_disabled():
    for option in C.cmap_options():
        assert option.get("disabled", False) == option["value"].startswith(
            "__"
        )


# ---------------------------------------------------------------------------
# optimizer-log columns
# ---------------------------------------------------------------------------
_ROWS = [
    {"niter": 0, "fcost": 1.0, "gnorm": 2.0, "alpha": 1.0, "custom": 7.0},
    {"niter": 1, "fcost": 0.5, "gnorm": 1.0, "alpha": 1.0, "custom": 8.0},
]


def test_column_options_skip_the_iteration_axis():
    values = [o["value"] for o in C.column_options(_ROWS)]
    assert "niter" not in values
    assert set(values) == {"fcost", "gnorm", "alpha", "custom"}


def test_column_options_known_columns_lead_and_are_labeled():
    options = C.column_options(_ROWS)
    assert [o["value"] for o in options] == [
        "gnorm",
        "alpha",
        "fcost",
        "custom",
    ]
    assert options[0]["label"] == C.COLUMN_LABELS["gnorm"]
    assert options[-1]["label"] == "custom"  # unknown: name is the label


def test_column_options_empty_log():
    assert C.column_options([]) == []


def test_first_present_falls_back_to_the_first_option():
    options = C.column_options(_ROWS)
    assert C.first_present(("alpha",), options) == "alpha"
    assert C.first_present(("nope", "fcost"), options) == "fcost"
    assert C.first_present(("nope",), options) == "gnorm"
    assert C.first_present(("alpha",), []) is None
    assert C.first_present(("b",), ["a", "b"]) == "b"  # plain values too


# ---------------------------------------------------------------------------
# control factories (ids and defaults the callbacks rely on)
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


def _ids(node) -> set[str]:
    return {
        i for i in (getattr(c, "id", None) for c in _walk(node)) if i
    }


def test_display_row_emits_every_figure_control():
    assert _ids(C.display_row("model")) == {
        "model-cmap",
        "model-flags",
        "model-pclip",
        "model-vmin",
        "model-vmax",
        "model-aspect",
    }


def test_display_row_ships_the_colorbar_ticked():
    flags = next(
        c for c in _walk(C.display_row("model"))
        if getattr(c, "id", None) == "model-flags"
    )
    assert C.FLAG_COLORBAR in flags.value
    assert C.FLAG_COLORBAR in [o["value"] for o in flags.options]


def test_colorbar_decodes():
    # ticked (or absent) leaves the viewer default alone
    assert "colorbar" not in C.image_kwargs("Viridis", [C.FLAG_COLORBAR])
    assert "colorbar" not in C.image_kwargs("Viridis", None)
    # an unticked box is a decision
    assert C.image_kwargs("Viridis", [])["colorbar"] is False


def test_display_row_can_add_the_difference_controls():
    plain = _ids(C.display_row("model"))
    with_diff = _ids(C.display_row("model", diff=True))
    assert with_diff - plain == {
        "model-diff-cmap",
        "model-diff-flags",
        "model-diff-pclip",
        "model-diff-vmin",
        "model-diff-vmax",
    }


def test_diff_inputs_match_the_diff_row():
    assert [d.component_id for d in C.diff_inputs("model")] == [
        "model-diff-cmap",
        "model-diff-flags",
        "model-diff-pclip",
        "model-diff-vmin",
        "model-diff-vmax",
    ]


def test_diff_row_defaults_to_symmetric_and_diverging():
    by_id = {getattr(c, "id", None): c for c in _walk(C.diff_row("model"))}
    assert by_id["model-diff-cmap"].value == "RdBu"
    # zero belongs at the neutral colour on a difference
    assert C.FLAG_SYMMETRIC in by_id["model-diff-flags"].value


def test_diff_kwargs_always_states_the_symmetry():
    on = C.diff_kwargs("RdBu", [C.FLAG_SYMMETRIC], 98.0)
    assert on == {"cmap": "RdBu", "pclip": 98.0, "symmetric": True}
    off = C.diff_kwargs("RdBu", [])
    assert off["symmetric"] is False


def test_diff_kwargs_never_hides_the_colorbar():
    # its flag list has no colorbar box, so it must not imply one is off
    assert "colorbar" not in C.diff_kwargs("RdBu", [C.FLAG_SYMMETRIC])
    assert "colorbar" not in C.diff_kwargs("RdBu", [])


def test_aspect_decodes():
    # "auto" means "let the family decide", so nothing is emitted
    assert "aspect" not in C.image_kwargs(aspect="auto")
    assert "aspect" not in C.image_kwargs(aspect="nonsense")
    assert C.image_kwargs(aspect="free")["aspect"] == "free"
    assert C.image_kwargs(aspect="1:1")["aspect"] == 1.0
    assert C.image_kwargs(aspect="1:2")["aspect"] == 0.5


def test_aspect_ladder_covers_near_surface_exaggeration():
    # shallow, wide models need strong vertical exaggeration
    assert C.ASPECTS["10:1"] == 10.0
    assert C.ASPECTS["1:10"] == 0.1
    assert C.ASPECTS["4:1"] == 4.0
    assert C.ASPECTS["1:4"] == 0.25
    # and the ladder reads in order, flattened to stretched
    ratios = [v for v in C.ASPECTS.values() if isinstance(v, float)]
    assert ratios == sorted(ratios)


def test_inline_flags_get_a_content_width_slot():
    wide = C.flag_control("f", [("a", "a"), ("b", "b")])
    tight = C.flag_control("f", [("a", "a"), ("b", "b")], inline=True)
    assert "swit-control-inline" not in wide.className
    assert "swit-control-inline" in tight.className


def test_field_options_are_uppercase_and_drop_all_for_volumes():
    flat = C.field_options(("vp", "vs"), volume=False)
    assert [o["label"] for o in flat] == ["All", "VP", "VS"]
    assert [o["value"] for o in flat] == ["__all", "vp", "vs"]
    # a slice trio shows one field at a time
    assert [o["label"] for o in C.field_options(("vp",), volume=True)] == [
        "VP"
    ]
    assert C.field_options((), volume=False)[0]["value"] == "__all"


def test_display_row_extras_and_flags():
    row = C.display_row(
        "data",
        cmap="Greys",
        primary="diverging",
        flags=[(C.FLAG_WIGGLE, "wiggle")],
        active=[C.FLAG_WIGGLE],
        extras=[C.number_control("data-wiggle-interval", "Every n", 5)],
    )
    assert "data-wiggle-interval" in _ids(row)
    by_id = {getattr(c, "id", None): c for c in _walk(row)}
    assert by_id["data-cmap"].value == "Greys"
    assert by_id["data-cmap"].options[0]["value"] == "__diverging"
    assert by_id["data-flags"].value == [C.FLAG_COLORBAR, C.FLAG_WIGGLE]
    assert [o["value"] for o in by_id["data-flags"].options] == [
        C.FLAG_REVERSE,
        C.FLAG_COLORBAR,
        C.FLAG_WIGGLE,
    ]
    assert by_id["data-pclip"].value == C.DEFAULT_PCLIP


def test_display_inputs_and_states_match_the_row():
    inputs = C.display_inputs("model")
    states = C.display_states("model")
    assert [d.component_id for d in inputs] == [
        "model-cmap",
        "model-flags",
        "model-pclip",
        "model-vmin",
        "model-vmax",
        "model-aspect",
    ]
    assert [d.component_id for d in states] == [
        d.component_id for d in inputs
    ]
    assert {d.component_property for d in inputs} == {"value"}


def test_position_control_centers_and_hides():
    visible = C.position_control("s", "Slice", (0.0, 100.0, 5.0))
    slider = next(c for c in _walk(visible) if getattr(c, "id", None) == "s")
    assert (slider.min, slider.max, slider.step, slider.value) == (
        0.0,
        100.0,
        5.0,
        50.0,
    )
    assert getattr(visible, "style", None) is None
    hidden = C.position_control("s", "Slice", (0.0, 1.0, None), hidden=True)
    assert hidden.style == {"display": "none"}


def test_choice_and_number_controls():
    choice = C.choice_control("c", "Field", ["vp", "vs"], "vs")
    dropdown = next(
        c for c in _walk(choice) if getattr(c, "id", None) == "c"
    )
    assert dropdown.value == "vs" and dropdown.clearable is False
    number = C.number_control("n", "Bins", 60, minimum=5, step=5)
    box = next(c for c in _walk(number) if getattr(c, "id", None) == "n")
    assert (box.type, box.value, box.min, box.debounce) == (
        "number",
        60,
        5,
        True,
    )


# ---------------------------------------------------------------------------
# comparison controls (A / B and the layout catalogs)
# ---------------------------------------------------------------------------
def test_ab_row_emits_a_b_and_a_disabled_mode():
    row = C.ab_row(
        "model",
        [{"label": "m.h5", "value": "r::file::model/m.h5"}],
        value_a="r::file::model/m.h5",
        modes=C.cmp_options(),
        mode_value="A|B",
    )
    by_id = {getattr(c, "id", None): c for c in _walk(row)}
    assert {"model-a", "model-b", "model-mode"} <= set(by_id)
    # B is optional and clearable; A is not
    assert by_id["model-b"].clearable is True
    assert by_id["model-a"].clearable is False
    # the layout selector is present but inert until B is chosen, so
    # choosing B never reflows the card
    assert by_id["model-mode"].disabled is True


def test_ab_row_enables_the_mode_when_b_is_preset():
    row = C.ab_row(
        "data",
        [{"label": "d.h5", "value": "r::file::data/d.h5"}],
        value_b="r::file::data/d.h5",
        modes=C.data_mode_options(),
    )
    mode = next(
        c for c in _walk(row) if getattr(c, "id", None) == "data-mode"
    )
    assert mode.disabled is False


def test_ab_row_orders_extras_before_the_comparison():
    row = C.ab_row(
        "model",
        [{"label": "m.h5", "value": "r::file::model/m.h5"}],
        modes=C.cmp_options(),
        extras=[C.choice_control("model-field", "Field", ["vp"], "vp")],
    )
    order = [
        cid for cid in (getattr(c, "id", None) for c in _walk(row)) if cid
    ]
    assert order == ["model-a", "model-b", "model-field", "model-mode"]


def test_ab_row_without_modes_has_no_selector():
    row = C.ab_row("conv", [{"label": "run", "value": "/runs/a"}])
    ids = _ids(row)
    assert {"conv-a", "conv-b"} <= ids
    assert "conv-mode" not in ids


def test_cmp_and_data_mode_options_match_their_catalogs():
    assert [o["value"] for o in C.cmp_options()] == list(C.CMP_MODES)
    from swit.viewer.presets import DATA_MODES

    assert [o["value"] for o in C.data_mode_options()] == list(DATA_MODES)


def test_residual_options_mark_the_metrics_without_an_image():
    from swit.viewer.presets import RESIDUAL_METRICS

    options = {o["value"]: o["label"] for o in C.residual_options()}
    assert set(options) == set(RESIDUAL_METRICS)
    for key, spec in RESIDUAL_METRICS.items():
        assert ("no image" in options[key]) == bool(spec["reason"])


def test_wiggle_colours_are_offered_like_a_colormap():
    assert "black" in C.WIGGLE_COLORS
    assert len(set(C.WIGGLE_COLORS)) == len(C.WIGGLE_COLORS)


def test_display_row_can_collapse():
    folded = C.display_row("model", collapsed=True)
    assert folded.className == "swit-details"
    assert not folded.open
    # the controls still exist inside, so callbacks keep firing
    assert "model-cmap" in _ids(folded)
    assert C.display_row("model", collapsed=False).className.startswith(
        "swit-controls"
    )
