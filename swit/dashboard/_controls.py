"""Per-figure display controls — the knobs above each dashboard card.

Two halves, deliberately kept apart so the logic is testable without a
browser:

* **factories** (``cmap_control``, ``display_row``, ``flag_control``,
  ``number_control``, ``choice_control``, ``position_control``) build the
  labeled dash components for one card. All dash imports happen inside
  functions (lazy-dependency policy);
* **decoders** (``image_kwargs``, ``flag_on``, ``number``,
  ``column_options``) are pure functions turning raw control values into
  the keyword arguments :mod:`swit.viewer` already accepts — ``cmap``,
  ``clim``, ``pclip``, ``wiggle`` — so the dashboard still adds no
  plotting logic of its own (viewer reuse rule).

Every image card carries the same five display controls (colormap,
option flags, percentile clip, min, max) under one id prefix, so a
callback wires them with ``*display_inputs(prefix)`` and decodes them
with :func:`image_kwargs`. Cards add their own extras (wiggle spacing,
field or slice selection, bin counts) on top.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

from swit.dashboard import _layout
from swit.viewer.presets import DATA_MODES, RESIDUAL_METRICS

__all__ = [
    "COLUMN_LABELS",
    "CMP_MODES",
    "DEFAULT_PCLIP",
    "DIVERGING_CMAPS",
    "ASPECTS",
    "FLAG_BAND",
    "FLAG_COLORBAR",
    "FLAG_REVERSE",
    "FLAG_SYMMETRIC",
    "FLAG_WIGGLE",
    "PCLIP_MIN",
    "SEQUENTIAL_CMAPS",
    "WIGGLE_COLORS",
    "ab_row",
    "choice_control",
    "cmap_options",
    "cmp_options",
    "column_options",
    "data_mode_options",
    "diff_inputs",
    "diff_kwargs",
    "diff_row",
    "display_inputs",
    "display_row",
    "display_states",
    "field_options",
    "first_present",
    "flag_control",
    "flag_on",
    "image_kwargs",
    "number",
    "number_control",
    "position_control",
    "residual_options",
]

#: Sequential colorscales — velocities, densities, misfit maps, std maps.
#: Perceptually uniform first, then the geophysical standbys and the
#: cmocean scales; ``Greys`` closes the list for print-style figures.
SEQUENTIAL_CMAPS: tuple[str, ...] = (
    "Viridis",
    "Cividis",
    "Plasma",
    "Inferno",
    "Magma",
    "Turbo",
    "Jet",
    "Rainbow",
    "Portland",
    "Earth",
    "thermal",
    "haline",
    "deep",
    "Greys",
)

#: Diverging colorscales — anything signed and zero-centered: gathers,
#: residuals, gradients, model differences.
DIVERGING_CMAPS: tuple[str, ...] = (
    "RdBu",
    "balance",
    "curl",
    "delta",
    "RdGy",
    "PuOr",
    "BrBG",
    "Spectral",
    "Picnic",
    "gray",
)

#: Checklist values understood by :func:`image_kwargs`.
FLAG_REVERSE = "reverse"
FLAG_WIGGLE = "wiggle"
FLAG_BAND = "band"
FLAG_SYMMETRIC = "symmetric"
FLAG_COLORBAR = "colorbar"

#: Aspect choices: label -> what :func:`swit.viewer.image.image` takes.
#:
#: "auto" keeps the family rule (models lock 1:1) and "free" releases it;
#: the rest are explicit vertical exaggerations, listed as a ladder from
#: flattened to stretched. Near-surface models are shallow and wide, so
#: the large ratios are the ones that make them readable.
ASPECTS: dict[str, Any] = {
    "auto": None,
    "free": "free",
    "1:10": 0.1,
    "1:4": 0.25,
    "1:2": 0.5,
    "1:1": 1.0,
    "2:1": 2.0,
    "4:1": 4.0,
    "10:1": 10.0,
}

#: Wiggle-overlay colours — the colormap control's counterpart for
#: waveform traces. Kept to names plotly accepts verbatim, and chosen to
#: stay legible over both grayscale and diverging image panels in either
#: theme.
WIGGLE_COLORS: tuple[str, ...] = (
    "black",
    "white",
    "crimson",
    "royalblue",
    "seagreen",
    "darkorange",
    "magenta",
    "cyan",
    "gold",
    "dimgray",
)

#: How a panel draws two datasets when both A and B are chosen. Shared
#: by every image-family panel (models, misfit maps, posterior maps);
#: the gather panel uses the richer :data:`DATA_MODES` instead.
CMP_MODES: dict[str, str] = {
    "A|B": "side by side",
    "diff": "difference (B − A)",
    "A|B|diff": "side by side, plus the difference",
}

#: Percentile-clip slider: the viewer default, and how far down it goes.
DEFAULT_PCLIP = 99.0
PCLIP_MIN = 80.0

#: Optimizer-log columns: canonical name -> axis label. Keys match the
#: canonical column names produced by ``_data.parse_optimizer_log``.
COLUMN_LABELS: dict[str, str] = {
    "fcost": "misfit f",
    "gnorm": "gradient max-norm ||g||",
    "f_rel": "f / f0",
    "alpha": "step length alpha",
    "nls": "line-search evaluations",
    "ngrad": "gradient evaluations",
    "ncg": "inner CG iterations",
    "nhess": "Hessian-vector products",
    "eta": "inexact-Newton eta",
}

#: Preferred order of the optimizer-log columns in the panel dropdowns.
COLUMN_ORDER: tuple[str, ...] = (
    "gnorm",
    "alpha",
    "fcost",
    "f_rel",
    "nls",
    "ngrad",
    "ncg",
    "nhess",
    "eta",
)


# ---------------------------------------------------------------------------
# decoders (pure; no dash, no plotly)
# ---------------------------------------------------------------------------
def number(value: Any) -> float | None:
    """A finite float from a control value, else ``None``.

    Empty numeric inputs arrive as ``None`` and half-typed ones as
    strings; both mean "not set" rather than an error.
    """
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return out if math.isfinite(out) else None


def flag_on(flags: Any, name: str) -> bool:
    """Whether ``name`` is ticked in a checklist value."""
    return name in {str(f) for f in (flags or ())}


def image_kwargs(
    cmap: Any = None,
    flags: Any = None,
    pclip: Any = None,
    vmin: Any = None,
    vmax: Any = None,
    aspect: Any = None,
    *,
    wiggle_interval: Any = None,
    wiggle_color: Any = None,
) -> dict[str, Any]:
    """Decode one display row into :func:`swit.viewer.image.image` kwargs.

    Parameters
    ----------
    cmap : str, optional
        Colorscale name from the dropdown; the group separators
        (``"__sequential"``/``"__diverging"``) and blanks are ignored.
    flags : sequence of str, optional
        Ticked option flags (:data:`FLAG_REVERSE`, :data:`FLAG_WIGGLE`).
    pclip : float, optional
        Percentile clip, clamped to ``(0, 100]``.
    vmin, vmax : float, optional
        Explicit color limits. Both are required — a single bound has no
        meaning without recomputing the other from the data, so a
        half-filled pair falls back to percentile clipping.
    aspect : str, optional
        Aspect key from :data:`ASPECTS`.
    wiggle_interval : int, optional
        Trace spacing of the wiggle overlay.
    wiggle_color : str, optional
        Line and fill colour of the wiggle overlay. Emitted whenever it
        is set, not only when the wiggle flag is ticked, because the
        image-plus-wiggle mode draws wiggles of its own accord.

    Returns
    -------
    dict
        Keyword arguments to splat into a viewer call; keys are omitted
        rather than passed as ``None`` so the viewer defaults stand.

    Examples
    --------
    >>> image_kwargs("Greys", ["reverse"], 97.5, None, None)
    {'cmap': 'Greys_r', 'pclip': 97.5}
    >>> image_kwargs("RdBu", None, None, -1.0, 1.0)
    {'cmap': 'RdBu', 'clim': (-1.0, 1.0)}
    """
    kw: dict[str, Any] = {}
    name = str(cmap).strip() if cmap else ""
    if name and not name.startswith("__"):
        kw["cmap"] = f"{name}_r" if flag_on(flags, FLAG_REVERSE) else name
    clip = number(pclip)
    if clip is not None and 0.0 < clip <= 100.0:
        kw["pclip"] = clip
    lo, hi = number(vmin), number(vmax)
    if lo is not None and hi is not None and hi > lo:
        kw["clim"] = (lo, hi)
    if flag_on(flags, FLAG_WIGGLE):
        kw["wiggle"] = True
    spacing = number(wiggle_interval)
    if spacing is not None and spacing >= 1.0:
        kw["wiggle_interval"] = int(spacing)
    if wiggle_color:
        kw["wiggle_color"] = str(wiggle_color)
    if aspect in ASPECTS and ASPECTS[aspect] is not None:
        kw["aspect"] = ASPECTS[aspect]
    # the checklist exists, so an unticked box is a decision, not a default
    if flags is not None and not flag_on(flags, FLAG_COLORBAR):
        kw["colorbar"] = False
    return kw


def diff_kwargs(
    cmap: Any = None,
    flags: Any = None,
    pclip: Any = None,
    vmin: Any = None,
    vmax: Any = None,
) -> dict[str, Any]:
    """Decode a difference row: the same five, plus symmetric scaling.

    A difference is a different quantity from what it was computed from,
    so it gets its own colour settings rather than borrowing the models'.
    Symmetric limits are the default here — zero should sit at the
    neutral colour even when the difference happens to be one-signed.
    """
    kw = image_kwargs(cmap, flags, pclip, vmin, vmax)
    # the difference row has no colorbar box of its own; bar visibility is
    # a whole-figure choice made once, on the main row
    kw.pop("colorbar", None)
    kw["symmetric"] = flag_on(flags, FLAG_SYMMETRIC)
    return kw


def field_options(
    fields: Sequence[str], volume: bool, all_value: str = "__all"
) -> list[dict[str, str]]:
    """Field dropdown entries, displayed uppercase as logs name them.

    A 3-D grid draws a slice trio, which shows one field at a time, so
    the "all fields" entry only appears for 2-D grids.
    """
    options = [] if volume else [{"label": "All", "value": all_value}]
    return options + [
        {"label": str(f).upper(), "value": str(f)} for f in fields
    ]


def cmap_options(primary: str = "sequential") -> list[dict[str, Any]]:
    """Colormap dropdown options, grouped by family.

    The group named by ``primary`` comes first (sequential for models
    and maps, diverging for gathers and differences); each group is
    introduced by a disabled separator entry, and a scale listed in both
    families appears once.
    """
    groups: list[tuple[str, tuple[str, ...]]] = [
        ("sequential", SEQUENTIAL_CMAPS),
        ("diverging", DIVERGING_CMAPS),
    ]
    if primary == "diverging":
        groups.reverse()
    options: list[dict[str, Any]] = []
    seen: set[str] = set()
    for label, names in groups:
        fresh = [n for n in names if n.lower() not in seen]
        if not fresh:
            continue
        options.append(
            {"label": f"— {label} —", "value": f"__{label}", "disabled": True}
        )
        for name in fresh:
            seen.add(name.lower())
            options.append({"label": name, "value": name})
    return options


def cmp_options() -> list[dict[str, str]]:
    """Comparison layouts for a two-dataset image panel."""
    return [{"label": text, "value": key} for key, text in CMP_MODES.items()]


def data_mode_options() -> list[dict[str, str]]:
    """Waveform comparison modes, labelled from the viewer's catalog."""
    return [
        {"label": f"{key} — {text}", "value": key}
        for key, text in DATA_MODES.items()
    ]


def residual_options() -> list[dict[str, Any]]:
    """Residual metrics, with the unavailable ones marked but selectable.

    Selectable on purpose: choosing one shows the reason that misfit has
    no residual image, which teaches more than a silently missing entry.
    """
    options: list[dict[str, Any]] = []
    for key, spec in RESIDUAL_METRICS.items():
        label = str(spec["label"])
        if spec["reason"]:
            label = f"{label} — no image"
        options.append({"label": label, "value": key, "title": label})
    return options


def column_options(
    rows: Sequence[dict[str, Any]],
) -> list[dict[str, str]]:
    """Plottable columns of one parsed optimizer log, nicely labeled.

    ``niter`` is the shared x-axis and never offered as a panel; known
    columns lead in :data:`COLUMN_ORDER`, unknown ones follow sorted so
    exotic optimizer logs still expose everything they carry.
    """
    keys = {k for row in rows for k in row if k != "niter"}
    ordered = [k for k in COLUMN_ORDER if k in keys]
    ordered += sorted(keys.difference(COLUMN_ORDER))
    return [{"label": COLUMN_LABELS.get(k, k), "value": k} for k in ordered]


def first_present(candidates: Sequence[str], options: Sequence[Any]) -> Any:
    """First candidate that appears in ``options``, else the first option.

    Used to seed the optimizer-panel dropdowns with the columns the old
    fixed panels drew, degrading to whatever the log actually has.
    """
    values = [o["value"] if isinstance(o, dict) else o for o in options]
    for name in candidates:
        if name in values:
            return name
    return values[0] if values else None


# ---------------------------------------------------------------------------
# control factories (lazy dash imports)
# ---------------------------------------------------------------------------
def choice_control(
    id_: str,
    label: str,
    options: Any,
    value: Any = None,
    *,
    narrow: bool = False,
    wide: bool = False,
    clearable: bool = False,
    placeholder: str | None = None,
    hidden: bool = False,
    disabled: bool = False,
) -> Any:
    """A labeled dropdown; ``clearable`` makes the choice optional."""
    from dash import dcc

    control = _layout.control(
        label,
        dcc.Dropdown(
            id=id_,
            options=options,
            value=value,
            clearable=clearable,
            placeholder=placeholder,
            disabled=disabled,
        ),
        narrow=narrow,
        hidden=hidden,
    )
    if wide:
        control.className = f"{control.className} swit-control-wide"
    return control


def ab_row(
    prefix: str,
    options: Any,
    *,
    value_a: Any = None,
    value_b: Any = None,
    label_a: str = "Dataset A",
    label_b: str = "Dataset B",
    placeholder_b: str = "none — show A alone",
    modes: Any = None,
    mode_value: Any = None,
    mode_label: str = "Comparison",
    placeholder_mode: str = "pick B first",
    extras: Sequence[Any] = (),
) -> Any:
    """The comparison primitive: pick A, optionally pick B, pick a layout.

    Every figure card is built on this. ``<prefix>-a`` is the dataset the
    panel always shows; ``<prefix>-b`` is optional, and the moment it is
    set the panel becomes a comparison. ``<prefix>-mode`` selects how the
    two are drawn; it is always present and always in the same place,
    greyed out until B is chosen, so choosing a second dataset never
    reflows the card.

    Extending this to a new comparison layout means adding an entry to a
    mode catalog, not touching this function.
    """
    items = [
        choice_control(
            f"{prefix}-a", label_a, options, value_a, wide=True
        ),
        choice_control(
            f"{prefix}-b", label_b, options, value_b,
            wide=True, clearable=True, placeholder=placeholder_b,
        ),
        # card-specific choices (Field, ...) sit between the datasets and
        # the comparison, which always reads last
        *extras,
    ]
    if modes is not None:
        items.append(
            choice_control(
                f"{prefix}-mode",
                mode_label,
                modes,
                mode_value,
                disabled=value_b is None,
                placeholder=placeholder_mode,
            )
        )
    return _layout.controls(*items, extra="swit-controls-data")


def flag_control(
    id_: str,
    options: Sequence[tuple[str, str]],
    value: Sequence[str] = (),
    label: str = "Options",
    *,
    inline: bool = False,
) -> Any:
    """A labeled inline checklist from ``(value, label)`` pairs.

    ``inline`` sizes the slot to its content instead of the standard
    column width, so a short set of boxes stays on one line rather than
    wrapping onto a second.
    """
    from dash import dcc

    control = _layout.control(
        label,
        dcc.Checklist(
            id=id_,
            options=[{"label": text, "value": val} for val, text in options],
            value=list(value),
            inline=True,
            className="swit-check",
        ),
    )
    if inline:
        control.className = f"{control.className} swit-control-inline"
    return control


def number_control(
    id_: str,
    label: str,
    value: Any = None,
    *,
    minimum: float | None = None,
    step: float | None = None,
    placeholder: str = "auto",
) -> Any:
    """A narrow numeric box; blank means "leave it to the viewer"."""
    from dash import dcc

    return _layout.control(
        label,
        dcc.Input(
            id=id_,
            type="number",
            value=value,
            min=minimum,
            step=step,
            placeholder=placeholder,
            debounce=True,
            className="swit-input",
        ),
        narrow=True,
    )


def position_control(
    id_: str,
    label: str,
    bounds: tuple[float, float, float | None],
    value: float | None = None,
    *,
    hidden: bool = False,
) -> Any:
    """A labeled position slider over ``(lo, hi, step)`` axis bounds."""
    from dash import dcc

    lo, hi, step = bounds
    return _layout.control(
        label,
        dcc.Slider(
            id=id_,
            min=lo,
            max=hi,
            step=step,
            value=0.5 * (lo + hi) if value is None else value,
            marks=None,
            tooltip={"placement": "bottom"},
        ),
        hidden=hidden,
    )


def display_row(
    prefix: str,
    *,
    cmap: str = "Viridis",
    primary: str = "sequential",
    flags: Sequence[tuple[str, str]] = (),
    active: Sequence[str] = (),
    extras: Sequence[Any] = (),
    collapsed: bool = True,
    summary: str = "Display",
    diff: bool = False,
) -> Any:
    """The five display controls of one image card, as a control row.

    Parameters
    ----------
    prefix : str
        Id prefix; the row emits ``<prefix>-cmap``, ``-flags``,
        ``-pclip``, ``-vmin`` and ``-vmax``, matching the order of
        :func:`display_inputs` and :func:`image_kwargs`.
    cmap : str, optional
        Initial colorscale (the family default of that figure).
    primary : {"sequential", "diverging"}, optional
        Which colormap group is listed first.
    flags : sequence of (value, label), optional
        Extra option flags beyond "reverse" (e.g. wiggle on gathers).
    active : sequence of str, optional
        Flags ticked initially.
    extras : sequence of dash components, optional
        Card-specific controls appended to the row (wiggle spacing, ...).
    collapsed : bool, optional
        Fold the row into a ``Display`` disclosure (default True), so
        the card opens showing its figure and its data choices rather
        than a wall of knobs. The components still exist while folded,
        so every callback keeps firing.
    summary : str, optional
        Label of the disclosure.
    diff : bool, optional
        Also emit a :func:`diff_row`, for cards that can show a
        difference panel on its own colour scale.

    Returns
    -------
    dash component
        A ``.swit-controls.swit-controls-display`` row, wrapped in a
        ``<details>`` when ``collapsed``.
    """
    from dash import dcc

    flag_options = [
        (FLAG_REVERSE, "reverse"), (FLAG_COLORBAR, "colorbar"), *flags
    ]
    active = [FLAG_COLORBAR, *active]
    items = [
        choice_control(
            f"{prefix}-cmap", "Colormap", cmap_options(primary), cmap
        ),
        flag_control(f"{prefix}-flags", flag_options, active),
        *extras,
        _layout.control(
            "Clip (percentile)",
            dcc.Slider(
                id=f"{prefix}-pclip",
                min=PCLIP_MIN,
                max=100.0,
                step=0.5,
                value=DEFAULT_PCLIP,
                marks=None,
                tooltip={"placement": "bottom", "always_visible": True},
            ),
        ),
        number_control(f"{prefix}-vmin", "Min"),
        number_control(f"{prefix}-vmax", "Max"),
        choice_control(
            f"{prefix}-aspect", "Aspect", list(ASPECTS), "auto", narrow=True,
        ),
    ]
    row = _layout.controls(*items, extra="swit-controls-display")
    if not diff:
        return _layout.details(summary, row) if collapsed else row
    diff_controls = diff_row(prefix)
    return (
        _layout.details(summary, row, diff_controls)
        if collapsed
        else _layout.controls(row, diff_controls)
    )


def diff_row(prefix: str, cmap: str = "RdBu") -> Any:
    """The difference panel's own colour controls.

    Compact by design — a colormap, symmetric scaling, a clip and an
    explicit range — and identical on every card that can show a
    difference, so the same five knobs mean the same thing everywhere.
    """
    from dash import dcc

    items = [
        choice_control(
            f"{prefix}-diff-cmap", "Difference colormap",
            cmap_options("diverging"), cmap,
        ),
        flag_control(
            f"{prefix}-diff-flags",
            [(FLAG_REVERSE, "reverse"), (FLAG_SYMMETRIC, "symmetric")],
            [FLAG_SYMMETRIC],
            label="Difference options",
        ),
        _layout.control(
            "Difference clip",
            dcc.Slider(
                id=f"{prefix}-diff-pclip",
                min=PCLIP_MIN, max=100.0, step=0.5, value=DEFAULT_PCLIP,
                marks=None,
                tooltip={"placement": "bottom", "always_visible": True},
            ),
        ),
        number_control(f"{prefix}-diff-vmin", "Diff min"),
        number_control(f"{prefix}-diff-vmax", "Diff max"),
    ]
    return _layout.controls(*items, extra="swit-controls-display")


#: Component ids of a display row, in :func:`image_kwargs` order.
_DISPLAY_SUFFIXES = ("cmap", "flags", "pclip", "vmin", "vmax", "aspect")

#: Component ids of a difference row, in :func:`diff_kwargs` order.
_DIFF_SUFFIXES = ("cmap", "flags", "pclip", "vmin", "vmax")


def diff_inputs(prefix: str) -> list[Any]:
    """The five ``Input``s of a :func:`diff_row`, in decoder order."""
    from dash import Input

    return [Input(f"{prefix}-diff-{s}", "value") for s in _DIFF_SUFFIXES]


def display_inputs(prefix: str) -> list[Any]:
    """The five ``Input``s of a :func:`display_row`, in decoder order."""
    from dash import Input

    return [Input(f"{prefix}-{s}", "value") for s in _DISPLAY_SUFFIXES]


def display_states(prefix: str) -> list[Any]:
    """The same five as ``State``s — for callbacks a row must not trigger."""
    from dash import State

    return [State(f"{prefix}-{s}", "value") for s in _DISPLAY_SUFFIXES]
