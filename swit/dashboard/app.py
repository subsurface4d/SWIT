"""Dash application: :func:`create_app` and :func:`main`.

Pages render through callbacks over a ``dcc.Location`` router: *Runs*
(sortable/filterable manifest table; clicking selects the active run),
*Model* (one or two model datasets, plus well logs), *Data & QC*
(waveform comparison, spectra and misfit maps), *Convergence* (loss
curves and optimizer diagnostics) and *Uncertainty* (posterior maps,
diagnostics, particle spread).

**Comparison lives inside every figure card**, not on a page of its
own. Each card picks Dataset A and, optionally, Dataset B from a
catalog spanning every run under the results root, so initial against
observed, inverted against observed, or one run against another are all
the same gesture. One dataset draws a single panel; two switch the card
into the comparison layout its figure family supports —
:data:`~swit.dashboard._controls.CMP_MODES` for image panels, the
richer :data:`~swit.viewer.presets.DATA_MODES` for waveforms.

Every figure comes from :mod:`swit.viewer` (viewer reuse rule) — this
module adds selection and layout only. It is strictly **read-only**:
nothing here writes to the filesystem. Dash and its optional companions
(dash-mantine-components, arviz) are imported lazily inside functions;
missing outputs surface as informative empty states, never as
crashes.

Each figure card carries its own display controls (colormap, wiggle
colour, percentile clip, explicit color range, plus card-specific
extras) built and decoded by :mod:`swit.dashboard._controls`; the
decoded values are the keyword arguments the viewer already accepts, so
the controls change what is drawn without adding plotting logic here.
Secondary controls fold into a ``Display`` disclosure so a card opens
showing its figure and its data choices, not a wall of knobs.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np

from swit.dashboard import _controls, _data, _layout
from swit.viewer.hist import hist
from swit.viewer.image import image
from swit.viewer.line import line
from swit.viewer.presets import (
    RESIDUAL_METRICS,
    plot_acquisition,
    plot_data,
    plot_data_comparison,
    plot_data_spectrum,
    plot_loss_curve,
    plot_loss_map,
    plot_model,
    plot_posterior_maps,
    plot_wavelet,
    plot_well,
)

__all__ = ["create_app", "main"]

_DASH_HINT = (
    "the SWIT dashboard requires the optional dependency 'dash'. "
    "Install it with: pip install swit-suite[dashboard]"
)

_ARVIZ_HINT = "particle spread needs arviz — pip install arviz"

_GRAPH_CONFIG = {"displaylogo": False}

_H5 = (".h5", ".hdf5")

#: Field-dropdown sentinel: draw every field as its own panel.
_ALL = "__all"

#: Wavelet-dropdown sentinel: the wavelet stored in the survey itself.
_SURVEY = "__survey"

#: Colour settings that :func:`_grouped_kwargs` resolves per colour group.
_COLOR_KEYS = ("cmap", "clim", "pclip", "symmetric")


def _require_dash() -> Any:
    """Import and return ``dash`` lazily (the ``[dashboard]`` extra).

    Raises
    ------
    ImportError
        If dash is not installed (``pip install swit-suite[dashboard]``).
    """
    try:
        import dash
    except ImportError as exc:  # pragma: no cover - environment-dependent
        raise ImportError(_DASH_HINT) from exc
    return dash


# ---------------------------------------------------------------------------
# small shared helpers
# ---------------------------------------------------------------------------
def _theme(theme: Any) -> str:
    """Normalize the theme-store value to ``"light" | "dark"``."""
    return theme if theme in ("light", "dark") else "light"


def _run_path(active: dict[str, Any] | None) -> str | None:
    """Path of the active run from the ``swit-active-run`` store."""
    if isinstance(active, dict) and active.get("path"):
        return str(active["path"])
    return None


def _run_label(run_dir: str) -> str:
    """Short ``<project>/<task>-<tag>`` label from a run path."""
    path = Path(run_dir)
    return f"{path.parent.name}/{path.name}"


def _active_subtitle(active: dict[str, Any] | None) -> str | None:
    return active.get("label") if isinstance(active, dict) else None


def _axis_of(space: Any, name: str) -> Any:
    """The axis called ``name`` in ``space``, or ``None``."""
    for ax in getattr(space, "axes", ()) or ():
        if getattr(ax, "name", "") == name:
            return ax
    return None


def _x_axis(space: Any) -> Any:
    """The horizontal model axis (named ``x``, else the last axis)."""
    axes = list(getattr(space, "axes", ()) or ())
    ax = _axis_of(space, "x")
    if ax is not None:
        return ax
    return axes[-1] if axes else None


def _bounds(axis: Any) -> tuple[float, float, float | None]:
    """``(lo, hi, step)`` of an axis — the slider range it spans.

    Falls back to a unit interval so a slider still renders when an
    output carries no axis metadata.
    """
    if axis is None:
        return 0.0, 1.0, None
    lo, hi = axis.extent
    step = getattr(axis, "d", None)
    return float(lo), float(hi), float(step) if step else None


def _spatial_ndim(space: Any) -> int:
    """Number of spatial dimensions (duck-typed; ModelSpace-aware)."""
    n = getattr(space, "spatial_ndim", None)
    if isinstance(n, int):
        return n
    axes = list(getattr(space, "axes", ()) or ())
    named = [ax for ax in axes if getattr(ax, "name", "") in ("z", "y", "x")]
    return len(named) if named else max(len(axes) - 1, 0)


def _nsrc(space: Any, arr: np.ndarray) -> int:
    """Number of shots in a data output (space metadata else shape)."""
    n = getattr(space, "nsrc", None)
    if isinstance(n, int) and n > 0:
        return n
    if arr.ndim == 4:
        return int(arr.shape[1])
    if arr.ndim == 3:
        return int(arr.shape[0])
    return 1


def _select_field(
    arr: np.ndarray, space: Any, field: str | None
) -> np.ndarray | None:
    """One model field as a spatial array (2-D/3-D), else ``None``."""
    fields = list(getattr(space, "fields", ()) or ())
    if fields and arr.ndim >= 3 and arr.shape[0] == len(fields):
        idx = fields.index(field) if field in fields else 0
        arr = arr[idx]
    elif arr.ndim >= 3 and arr.shape[0] == 1:
        arr = arr[0]
    return arr if arr.ndim in (2, 3) else None


def _selectable(options: list[dict[str, Any]]) -> bool:
    """Whether a catalog holds anything beyond its group separators."""
    return any(not o.get("disabled") for o in options)


def _first_ref(
    options: list[dict[str, Any]],
    run: str | None = None,
    prefer: tuple[str, ...] = (),
) -> str | None:
    """Seed a panel's Dataset A from a catalog.

    The active run only supplies a *default*: its outputs are preferred,
    and among them the names in ``prefer`` win, but a panel is never
    restricted to one run — that is the point of moving comparison into
    the panels.
    """
    choices = [o["value"] for o in options if not o.get("disabled")]
    if not choices:
        return None
    scoped = (
        [c for c in choices if (_data.parse_ref(c) or ("",))[0] == run]
        if run
        else []
    )
    pool = scoped or choices
    for wanted in prefer:
        for ref in pool:
            if wanted in (_data.parse_ref(ref) or ("", "", ""))[2]:
                return ref
    return pool[0]


def _compare_panels(
    a: np.ndarray,
    b: np.ndarray | None,
    mode: str | None,
    labels: tuple[str, str],
) -> tuple[Any, Any, list[bool]]:
    """Panels, titles and a difference flag per panel.

    The single place that turns "A, optionally B, and a layout" into
    what :func:`swit.viewer.image.image` draws, so every image-family
    card behaves identically. The flags feed :func:`_grouped_kwargs`, so
    a difference never shares a colour scale with the quantities it was
    computed from. A new layout is one branch here plus one entry in
    ``_controls.CMP_MODES``.
    """
    if b is None:
        return a, labels[0], [False]
    if a.shape != b.shape:
        raise ValueError(
            f"shapes differ: {labels[0]} is {a.shape}, {labels[1]} is "
            f"{b.shape} — pick datasets on the same grid"
        )
    difference = b - a
    diff_title = f"{labels[1]} − {labels[0]}"
    if mode == "diff":
        return difference, diff_title, [True]
    if mode == "A|B|diff":
        return (
            [a, b, difference],
            [labels[0], labels[1], diff_title],
            [False, False, True],
        )
    return [a, b], list(labels), [False, False]


def _grouped_kwargs(
    main: dict[str, Any], diff: dict[str, Any], is_diff: Sequence[bool]
) -> dict[str, Any]:
    """Merge two display rows into one call with per-group colour axes.

    Panels flagged as differences form their own colour group, so they
    keep their own scale, colormap and colorbar; everything else shares
    one. Non-colour settings (interpolation, aspect) come from the main
    row, since they describe the picture rather than the quantity.
    """
    kinds: list[str] = []
    groups: list[int] = []
    for flag in is_diff:
        kind = "diff" if flag else "main"
        if kind not in kinds:
            kinds.append(kind)
        groups.append(kinds.index(kind))
    rows = [diff if kind == "diff" else main for kind in kinds]

    kw = {k: v for k, v in main.items() if k not in _COLOR_KEYS}
    for key in _COLOR_KEYS:
        values = [row.get(key) for row in rows]
        if any(value is not None for value in values):
            kw[key] = values
    kw["share_clim"] = groups
    return kw


def _shot_note(run: Any, isrc: Any, nsrc: int) -> str:
    """Where the displayed shot sits in the survey, in physical units.

    A ``DataSpace`` carries trace *counts*, not coordinates, so a gather
    alone cannot say where its source was. Pairing the data with an
    acquisition recovers that, which is the difference between "shot 7"
    and "the shot at x = 3.2 km".
    """
    payload = _data.load_survey(run) if run else None
    if payload is None:
        return ""
    src = np.asarray(payload["src_coord"], dtype=float)
    rec = np.asarray(payload["rec_coord"], dtype=float)
    if src.ndim == 3:
        src = src.reshape(-1, src.shape[-1])
    shot = min(max(int(isrc or 0), 0), max(nsrc - 1, 0))
    if shot >= len(src):
        return (
            f"the selected acquisition holds {len(src)} source(s); "
            f"shot {shot} is outside it"
        )
    if rec.ndim == 3:  # per-shot receivers
        rec = rec[min(shot, len(rec) - 1)]
    x, z = float(src[shot, -1]), float(src[shot, 0])
    span = f"{rec[:, -1].min():g}–{rec[:, -1].max():g}"
    return (
        f"shot {shot} of {len(src)} — source at x = {x:g} m, z = {z:g} m; "
        f"{len(rec)} receivers spanning {span} m"
    )


def _well_locations(flags: Any, first: Any, second: Any) -> list[float]:
    """The active well locations — one, or two when the flag is set."""
    positions = [_controls.number(first)]
    if _controls.flag_on(flags, "second"):
        positions.append(_controls.number(second))
    return [p for p in positions if p is not None]


def _blank_fig(theme: str, message: str) -> Any:
    """An empty, annotated figure — the graph-level empty state."""
    import plotly.graph_objects as go

    fig = go.Figure()
    fig.update_layout(
        template="plotly_dark" if theme == "dark" else "plotly_white",
        xaxis={"visible": False},
        yaxis={"visible": False},
        annotations=[
            {
                "text": message,
                "showarrow": False,
                "font": {"size": 14},
                "xref": "paper",
                "yref": "paper",
            }
        ],
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        height=300,
        margin={"t": 30, "b": 30, "l": 30, "r": 30},
    )
    return fig


def _polish(fig: Any) -> Any:
    """Blend a viewer figure into the card (transparent paper)."""
    fig.update_layout(paper_bgcolor="rgba(0,0,0,0)")
    return fig


def _viewer_figure(theme: str, fn: Any, /, *args: Any, **kw: Any) -> Any:
    """Call a viewer preset/family defensively; errors become messages."""
    try:
        return _polish(fn(*args, theme=theme, **kw))
    except Exception as exc:  # odd output -> message, not a crash
        return _blank_fig(theme, f"cannot render: {exc}")


#: Position sliders whose range follows Dataset A, in callback order.
_POSITION_SLIDERS: tuple[str, ...] = (
    "model-slice-z",
    "model-slice-y",
    "model-slice-x",
    "model-well-x",
    "model-well-x2",
    "model-well-y",
)


def _residual_note(mode: str | None, metric: str | None) -> str:
    """Why a residual panel is missing, for the modes that show one."""
    if str(mode).strip().lower() not in ("interleave", "res"):
        return ""
    spec = RESIDUAL_METRICS.get(metric or "difference", {})
    reason = spec.get("reason")
    return f"No residual panel: {reason}." if reason else ""


def _render_gathers(
    ref_a: Any,
    ref_b: Any,
    mode: str | None,
    isrc: int | None,
    residual: str | None,
    theme: Any,
    display: dict[str, Any] | None = None,
) -> tuple[Any, str]:
    """The Data & QC waveform figure, for one dataset or two.

    Returns the figure and a note: with one dataset the panel is a
    plain gather, with two it becomes whichever comparison layout
    ``mode`` names, and the note explains any residual panel that could
    not be drawn.
    """
    theme = _theme(theme)
    display = dict(display or {})
    a = _data.load_dataset(ref_a)
    if a is None:
        return _blank_fig(theme, "select a dataset"), ""
    space, d_a = a
    shot = min(int(isrc or 0), max(_nsrc(space, d_a) - 1, 0))
    label_a = _data.dataset_label(ref_a, short=True)

    if not ref_b:
        return (
            _viewer_figure(
                theme, plot_data, d_a, space, isrc=shot, titles=label_a,
                **display,
            ),
            "",
        )

    b = _data.load_dataset(ref_b)
    if b is None:
        return _blank_fig(theme, "dataset B not found"), ""
    d_b = b[1]
    if d_b.shape != d_a.shape:
        message = (
            f"shapes differ: A is {d_a.shape}, B is {d_b.shape} — pick two "
            "datasets from the same acquisition"
        )
        return _blank_fig(theme, message), message
    metric = residual or "difference"
    return (
        _viewer_figure(
            theme,
            plot_data_comparison,
            d_a,
            d_b,
            space,
            mode=mode or "OBS|SYN",
            isrc=shot,
            residual=metric,
            labels=(label_a, _data.dataset_label(ref_b, short=True)),
            **display,
        ),
        _residual_note(mode, metric),
    )


def _particle_spread(run: Any) -> tuple[np.ndarray | None, str]:
    """Per-cell posterior standard deviation from a run's SVGD draws."""
    post = _data.load_posterior_maps(run) if run else None
    netcdf = post.get("netcdf") if post else None
    if not netcdf:
        return None, "posterior.nc not found"
    try:
        import arviz
    except ImportError:
        return None, _ARVIZ_HINT
    payload = post["metadata"] if isinstance(post, dict) else {}
    site = payload.get("site", "m") if isinstance(payload, dict) else "m"
    try:
        idata = arviz.from_netcdf(netcdf)
        draws = np.asarray(idata.posterior[site].values)
    except Exception as exc:
        return None, f"cannot read posterior.nc: {exc}"
    if draws.ndim < 3:
        return None, "unexpected posterior layout"
    return draws.std(axis=(0, 1)).ravel(), ""


# ---------------------------------------------------------------------------
# page builders (layout only; figures come from callbacks)
# ---------------------------------------------------------------------------
def _page_runs(root: str, active: dict[str, Any] | None) -> list[Any]:
    """Runs page: sortable/filterable table over the scanned manifests."""
    from dash import dash_table, html
    from dash.dash_table.Format import Format, Scheme

    rows = _data.scan_runs(root)
    header = _layout.page_header("Runs", f"{len(rows)} run(s) under {root}")
    if not rows:
        return [
            header,
            _layout.empty_state(
                "No runs found",
                "Point the dashboard at a results root that contains "
                "manifest.json run directories (swit run -c config.yaml).",
            ),
        ]
    columns: list[dict[str, Any]] = [
        {"name": "project", "id": "project"},
        {"name": "task", "id": "task"},
        {"name": "tag", "id": "tag"},
        {"name": "date", "id": "date"},
        {"name": "status", "id": "status"},
        {"name": "iterations", "id": "niter", "type": "numeric"},
        {
            "name": "final misfit",
            "id": "misfit",
            "type": "numeric",
            "format": Format(precision=4, scheme=Scheme.exponent),
        },
    ]
    selected = [
        i
        for i, row in enumerate(rows)
        if active and row["path"] == active.get("path")
    ][:1]
    table = dash_table.DataTable(
        id="runs-table",
        data=rows,
        columns=columns,
        sort_action="native",
        filter_action="native",
        row_selectable="single",
        selected_rows=selected,
        page_size=12,
        style_as_list_view=True,
        style_table={"overflowX": "auto"},
        style_header={
            "backgroundColor": "transparent",
            "color": "var(--swit-muted)",
            "fontWeight": "600",
            "border": "none",
            "fontFamily": "inherit",
        },
        style_cell={
            "backgroundColor": "transparent",
            "color": "var(--swit-text)",
            "fontFamily": "inherit",
            "fontSize": "14px",
            "textAlign": "left",
            "padding": "10px 12px",
            "border": "none",
            "maxWidth": "340px",
            "overflow": "hidden",
            "textOverflow": "ellipsis",
        },
        style_data={"borderBottom": "1px solid var(--swit-border)"},
        style_filter={"backgroundColor": "transparent"},
    )
    hint = html.Div(
        "Select a run to browse it on the other pages.",
        className="swit-sub",
    )
    return [header, _layout.card([table, hint])]


def _page_model(root: str, active: dict[str, Any] | None) -> list[Any]:
    """Model page: one or two models, plus linked well logs.

    The primary row is always the same four controls in the same order —
    Model A, Model B, Field, Comparison — so the card never reflows as
    the selection changes.
    """
    from dash import dcc, html

    header = _layout.page_header(
        "Model", "One model, or two to compare — from any run or path."
    )
    options = _data.catalog(root, ("model", "posterior"))
    if not _selectable(options):
        return [
            header,
            _layout.empty_state(
                "No model outputs",
                f"nothing under model/ in any run below {root}",
            ),
        ]
    ref_a = _first_ref(options, _run_path(active), ("m_final", "m_inv"))
    loaded = _data.load_dataset(ref_a)
    space = loaded[0] if loaded is not None else None
    volume = _spatial_ndim(space) == 3
    fields = list(getattr(space, "fields", ()) or ())
    x_bounds = _bounds(_x_axis(space))
    y_bounds = _bounds(_axis_of(space, "y"))
    z_bounds = _bounds(_axis_of(space, "z"))
    lo, hi, _step = x_bounds
    return [
        header,
        _layout.card(
            [
                _controls.ab_row(
                    "model",
                    options,
                    value_a=ref_a,
                    label_a="Model A",
                    label_b="Model B",
                    placeholder_b="none — show A alone",
                    modes=_controls.cmp_options(),
                    mode_value="A|B",
                    extras=[
                        _layout.control(
                            "Load from path",
                            dcc.Input(
                                id="model-path",
                                type="text",
                                placeholder="/path/to/model.h5",
                                debounce=True,
                                className="swit-input",
                            ),
                        ),
                        _controls.choice_control(
                            "model-field",
                            "Field",
                            _controls.field_options(fields, volume, _ALL),
                            (fields[0] if fields else None)
                            if volume
                            else _ALL,
                            narrow=True,
                        ),
                    ],
                ),
                dcc.Store(id="model-extra", data=[]),
                _layout.controls(
                    _controls.position_control(
                        "model-slice-z", "Slice depth z", z_bounds
                    ),
                    _controls.position_control(
                        "model-slice-y", "Slice y", y_bounds
                    ),
                    _controls.position_control(
                        "model-slice-x", "Slice x", x_bounds
                    ),
                    extra="swit-controls-display",
                    hidden=not volume,
                ),
                _controls.display_row(
                    "model", cmap="Viridis", diff=True, collapsed=False
                ),
                dcc.Graph(id="model-graph", config=_GRAPH_CONFIG),
                _layout.note(None, "model-note"),
            ],
            title="Model",
        ),
        _layout.card(
            [
                _layout.controls(
                    _controls.flag_control(
                        "model-well-flags",
                        [
                            ("on", "show logs"),
                            ("second", "second well"),
                            ("marks", "mark on model"),
                        ],
                        ["on", "marks"],
                        label="Well logs",
                        inline=True,
                    ),
                    _controls.position_control(
                        "model-well-x", "Location 1", x_bounds,
                        value=lo + 0.33 * (hi - lo),
                    ),
                    _controls.position_control(
                        "model-well-x2", "Location 2", x_bounds,
                        value=lo + 0.66 * (hi - lo),
                    ),
                    _controls.position_control(
                        "model-well-y",
                        "Well y-location",
                        y_bounds,
                        hidden=not volume,
                    ),
                ),
                html.Div(
                    dcc.Graph(id="model-well-graph", config=_GRAPH_CONFIG),
                    id="model-well-wrap",
                ),
            ],
            title="Well logs",
        ),
    ]


def _acquisition_object(payload: dict[str, Any]) -> Any:
    """Duck-typed stand-in for ``Acquisition`` from the stored arrays.

    ``plot_acquisition`` and the model overlay only read ``src_coord``
    and ``rec_coord``, so the npz a forward run writes is enough — no
    need to reconstruct the full object (which would pull in torch).
    """
    return SimpleNamespace(
        src_coord=payload["src_coord"], rec_coord=payload["rec_coord"]
    )


def _acquisition_rows(ref: str, payload: dict[str, Any]) -> list[list[str]]:
    """Summary rows for one survey."""
    src = np.asarray(payload["src_coord"]).reshape(-1, payload["src_coord"].shape[-1])
    rec = np.asarray(payload["rec_coord"]).reshape(-1, payload["rec_coord"].shape[-1])
    dt = float(np.ravel(payload.get("dt", [0.0]))[0])
    nt = int(np.ravel(payload.get("nt", [0]))[0])
    return [
        ["source", _data.dataset_label(ref) or str(ref)],
        ["sources", str(len(src))],
        ["receivers", str(len(rec))],
        ["samples", str(nt)],
        ["dt (s)", f"{dt:g}"],
        ["record length (s)", f"{nt * dt:g}"],
        ["x extent (m)", f"{rec[:, -1].min():g} … {rec[:, -1].max():g}"],
        ["depth extent (m)", f"{rec[:, 0].min():g} … {rec[:, 0].max():g}"],
    ]


def _page_acquisition(root: str, active: dict[str, Any] | None) -> list[Any]:
    """Acquisition page: survey geometry, source wavelet and spectrum.

    The survey is chosen as a *file*, because geometry can come from the
    forward task's ``acquisition.npz`` or from the ``/acquisition`` group
    inside a data file — and reading it never touches the waveforms.
    """
    from dash import dcc, html

    header = _layout.page_header(
        "Acquisition", "Survey geometry and source signature."
    )
    options = _data.survey_options(root)
    models = _data.catalog(root, ("model",))
    ref_a = _first_ref(options, _run_path(active))
    if ref_a is None and not _selectable(models):
        return [
            header,
            _layout.empty_state(
                "No survey found",
                "expected data/acquisition.npz, or a swit-h5 file carrying "
                "an /acquisition group, below " + root,
            ),
        ]
    return [
        header,
        _controls.ab_row(
            "acq",
            options,
            value_a=ref_a,
            label_a="Survey A",
            label_b="Survey B",
            placeholder_b="none — show A alone",
        ),
        _layout.controls(
            _layout.control(
                "Load survey from file",
                dcc.Input(
                    id="acq-path",
                    type="text",
                    placeholder="/path/to/data.h5 or acquisition.npz — only "
                    "the geometry is read",
                    debounce=True,
                    className="swit-input",
                ),
            ),
            extra="swit-controls-display",
        ),
        dcc.Store(id="acq-extra", data=[]),
        _layout.note(None, "acq-path-note"),
        _layout.card(
            [dcc.Graph(id="acq-geometry-graph", config=_GRAPH_CONFIG)],
            title="Source and receiver geometry",
        ),
        _layout.card(
            [
                _layout.controls(
                    _controls.choice_control(
                        "acq-wavelet", "Wavelet", [], None
                    ),
                    _controls.number_control(
                        "acq-fmax", "f max", minimum=0, placeholder="all"
                    ),
                    extra="swit-controls-display",
                ),
                dcc.Graph(id="acq-wavelet-graph", config=_GRAPH_CONFIG),
            ],
            title="Source wavelet and amplitude spectrum",
        ),
        _layout.card(
            [
                _layout.controls(
                    _controls.choice_control(
                        "acq-model",
                        "Model",
                        models,
                        _first_ref(models, _run_path(active),
                                   ("m_final", "m_init")),
                        wide=True,
                    ),
                ),
                _controls.display_row("acq", cmap="Viridis", collapsed=False),
                dcc.Graph(id="acq-model-graph", config=_GRAPH_CONFIG),
                _layout.note(None, "acq-note"),
            ],
            title="Geometry over the model",
        ),
        _layout.card(
            html.Div(id="acq-summary"), title="Survey summary"
        ),
    ]


def _page_data(root: str, active: dict[str, Any] | None) -> list[Any]:
    """Data & QC page: waveform comparison, spectra, misfit maps."""
    from dash import dcc, html

    header = _layout.page_header(
        "Data & QC",
        "Any two datasets, from any runs — observed, synthetic, residual.",
    )
    options = _data.catalog(root, ("data",), derived=True)
    if not _selectable(options):
        return [
            header,
            _layout.empty_state(
                "No data outputs",
                f"nothing under data/ in any run below {root}",
            ),
        ]
    run = _run_path(active)
    ref_a = _first_ref(options, run, (_data.DERIVED_OBS,))
    ref_b = _first_ref(options, run, ("d_syn",))
    if ref_b == ref_a:
        ref_b = None
    loaded = _data.load_dataset(ref_a)
    nsrc = _nsrc(loaded[0], loaded[1]) if loaded is not None else 1

    children = [
        header,
        _layout.card(
            [
                _controls.ab_row(
                    "data",
                    options,
                    value_a=ref_a,
                    value_b=ref_b,
                    modes=_controls.data_mode_options(),
                    mode_value="OBS|SYN",
                    mode_label="Waveform mode",
                    extras=[
                        _controls.choice_control(
                            "data-acq",
                            "Acquisition",
                            _data.survey_options(root),
                            _first_ref(_data.survey_options(root), run),
                            clearable=True,
                            placeholder="none",
                        )
                    ],
                ),
                _layout.controls(
                    _layout.control(
                        "Shot",
                        dcc.Slider(
                            id="data-shot",
                            min=0,
                            max=max(nsrc - 1, 0),
                            step=1,
                            value=0,
                            marks=None,
                            tooltip={"placement": "bottom"},
                            disabled=nsrc <= 1,
                        ),
                    ),
                    _layout.control(
                        "Domain",
                        dcc.RadioItems(
                            id="data-domain",
                            options=[
                                {"label": "time", "value": "time"},
                                {"label": "time + spectrum", "value": "both"},
                                {"label": "spectrum", "value": "spectrum"},
                            ],
                            value="time",
                            inline=True,
                            className="swit-radio",
                        ),
                    ),
                ),
                _controls.display_row(
                    "data",
                    cmap="Greys",
                    primary="diverging",
                    flags=[
                        (_controls.FLAG_WIGGLE, "wiggle"),
                        (_controls.FLAG_BAND, "spectrum spread"),
                    ],
                    active=[_controls.FLAG_BAND],
                    extras=[
                        _controls.choice_control(
                            "data-wiggle-color",
                            "Wiggle colour",
                            list(_controls.WIGGLE_COLORS),
                            "black",
                        ),
                        _controls.number_control(
                            "data-wiggle-interval",
                            "Every n",
                            value=5,
                            minimum=1,
                            step=1,
                            placeholder="5",
                        ),
                        _controls.choice_control(
                            "data-residual",
                            "Residual metric",
                            _controls.residual_options(),
                            "difference",
                        ),
                        _controls.number_control(
                            "data-fmax", "f max", minimum=0, placeholder="all"
                        ),
                    ],
                ),
                html.Div(
                    dcc.Graph(id="data-graph", config=_GRAPH_CONFIG),
                    id="data-graph-wrap",
                ),
                html.Div(
                    dcc.Graph(id="data-spectrum-graph", config=_GRAPH_CONFIG),
                    id="data-spectrum-wrap",
                    style={"display": "none"},
                ),
                _layout.note(None, "data-note"),
            ],
            title="Gathers",
        ),
    ]
    maps = _map_options(options)
    if maps:
        children.append(
            _layout.card(
                [
                    _controls.ab_row(
                        "data-map",
                        maps,
                        value_a=_first_ref(maps, run),
                        label_a="Map A",
                        label_b="Map B",
                        modes=_controls.cmp_options(),
                        mode_value="A|B",
                    ),
                    _controls.display_row(
                        "data-map", cmap="Viridis", diff=True,
                        collapsed=False,
                    ),
                    dcc.Graph(id="data-map-graph", config=_GRAPH_CONFIG),
                    _layout.note(None, "data-map-note"),
                ],
                title="Misfit map",
            )
        )
    return children


def _map_options(options: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Catalog entries that look like misfit maps, groups preserved."""
    kept: list[dict[str, Any]] = []
    for option in options:
        if option.get("disabled"):
            kept.append(option)
            continue
        name = str(option.get("label", ""))
        if "map" in name or "misfit" in name:
            kept.append(option)
    # drop separators left without any entries under them
    pruned: list[dict[str, Any]] = []
    for option in kept:
        if option.get("disabled") and pruned and pruned[-1].get("disabled"):
            pruned[-1] = option
            continue
        pruned.append(option)
    if pruned and pruned[-1].get("disabled"):
        pruned.pop()
    return pruned if _selectable(pruned) else []


def _page_convergence(
    root: str, active: dict[str, Any] | None
) -> list[Any]:
    """Convergence page: loss curves + parsed optimizer diagnostics."""
    from dash import dcc

    header = _layout.page_header(
        "Convergence", "One run, or two overlaid for comparison."
    )
    runs = _data.run_options(root)
    if not runs:
        return [header, _layout.empty_state("No runs found", f"under {root}")]
    run_a = _run_path(active) or runs[0]["value"]
    if all(r["value"] != run_a for r in runs):
        run_a = runs[0]["value"]
    records = _data.load_loss(run_a)
    tables = _data.parse_optimizer_log(run_a)
    if not records and not tables:
        return [
            header,
            _controls.ab_row(
                "conv", runs, value_a=run_a,
                label_a="Run A", label_b="Run B",
            ),
            _layout.empty_state(
                "No convergence outputs",
                "expected logs/J_history.json or a parseable optimizer "
                "log",
            ),
        ]
    children: list[Any] = [
        header,
        _controls.ab_row(
            "conv", runs, value_a=run_a, label_a="Run A", label_b="Run B"
        ),
    ]
    if records:
        children.append(
            _layout.card(
                [
                    _layout.controls(
                        _controls.flag_control(
                            "conv-loss-flags",
                            [
                                ("normalize", "normalize J/J0"),
                                ("log", "log misfit axis"),
                            ],
                            ["normalize"],
                            label="Misfit axis",
                        ),
                        extra="swit-controls-display",
                    ),
                    dcc.Graph(id="conv-loss-graph", config=_GRAPH_CONFIG),
                ],
                title="Misfit history",
            )
        )
    if tables:
        names = sorted(tables)
        columns = _controls.column_options(tables[names[0]])
        children.append(
            _layout.card(
                [
                    _layout.controls(
                        _layout.control(
                            "Optimizer log",
                            dcc.Dropdown(
                                id="conv-log",
                                options=names,
                                value=names[0],
                                clearable=False,
                            ),
                        ),
                        _controls.choice_control(
                            "conv-col-a",
                            "Left panel",
                            columns,
                            _controls.first_present(("alpha",), columns),
                        ),
                        _controls.choice_control(
                            "conv-col-b",
                            "Right panel",
                            columns,
                            _controls.first_present(
                                ("gnorm", "fcost"), columns
                            ),
                        ),
                    ),
                    _layout.controls(
                        _controls.flag_control(
                            "conv-flags",
                            [
                                ("log-a", "log left"),
                                ("log-b", "log right"),
                            ],
                            ["log-b"],
                            label="Value axes",
                        ),
                        extra="swit-controls-display",
                    ),
                    _layout.grid(
                        [
                            dcc.Graph(
                                id="conv-step-graph", config=_GRAPH_CONFIG
                            ),
                            dcc.Graph(
                                id="conv-grad-graph", config=_GRAPH_CONFIG
                            ),
                        ]
                    ),
                ],
                title="Optimizer diagnostics",
            )
        )
    return children


def _fmt(value: Any) -> str:
    """Compact cell formatting for diagnostics tables."""
    if isinstance(value, float):
        return f"{value:.4g}"
    return "" if value is None else str(value)


def _summary_table(value: Any) -> Any:
    """Render an r-hat/ESS summary in any of its JSON shapes, or None."""
    if isinstance(value, dict) and value:
        first = next(iter(value.values()))
        if isinstance(first, dict):  # {metric: {stat: value}}
            cols = sorted(
                {
                    key
                    for inner in value.values()
                    if isinstance(inner, dict)
                    for key in inner
                }
            )
            rows = [
                [name, *[_fmt(inner.get(c)) for c in cols]]
                for name, inner in value.items()
                if isinstance(inner, dict)
            ]
            return _layout.records_table(["", *cols], rows)
        return _layout.records_table(
            ["metric", "value"], [[k, _fmt(v)] for k, v in value.items()]
        )
    if (
        isinstance(value, list)
        and value
        and all(isinstance(r, dict) for r in value)
    ):
        cols = list(value[0])
        for record in value[1:]:
            cols.extend(k for k in record if k not in cols)
        rows = [[_fmt(record.get(c)) for c in cols] for record in value]
        return _layout.records_table(cols, rows)
    return None


def _page_uncertainty(
    root: str, active: dict[str, Any] | None
) -> list[Any]:
    """Uncertainty page: posterior maps, diagnostics, particle spread."""
    from dash import dcc

    header = _layout.page_header(
        "Uncertainty", "One posterior, or two runs' posteriors compared."
    )
    runs = [
        r for r in _data.run_options(root)
        if _data.load_posterior_maps(r["value"]) is not None
    ]
    if not runs:
        return [
            header,
            _layout.empty_state(
                "No posterior outputs",
                "expected posterior/mean.h5 + std.h5 from the "
                "uncertainty task",
            ),
        ]
    run_a = _run_path(active)
    if all(r["value"] != run_a for r in runs):
        run_a = runs[0]["value"]
    post = _data.load_posterior_maps(run_a)
    ab = _controls.ab_row(
        "unc", runs, value_a=run_a, label_a="Run A", label_b="Run B",
        modes=_controls.cmp_options(), mode_value="A|B",
    )
    children: list[Any] = [
        header,
        ab,
        _layout.card(
            [
                # One run shows mean beside std; two runs show the means
                # beside their difference, since that is the question two
                # posteriors raise. Each panel keeps its own colour scale,
                # so an explicit Min/Max applies to all of them at once.
                _controls.display_row(
                    "unc", cmap="Viridis", diff=True, collapsed=False
                ),
                dcc.Graph(id="unc-maps-graph", config=_GRAPH_CONFIG),
                _layout.note(None, "unc-note"),
            ],
            title="Posterior maps",
        ),
    ]
    payload = post["metadata"]
    meta = payload.get("metadata") if isinstance(payload, dict) else None
    meta = meta if isinstance(meta, dict) else {}
    summary = None
    for key in ("summary", "diagnostics"):
        summary = _summary_table(meta.get(key))
        if summary is not None:
            break
    if summary is not None:
        children.append(
            _layout.card(summary, title="Diagnostics (r-hat / ESS)")
        )
    rows = [
        ["kind", _fmt(payload.get("kind", "?"))],
        ["sample shape", _fmt(payload.get("sample_shape", "?"))],
        ["dtype", _fmt(payload.get("dtype", "?"))],
    ]
    for key, value in meta.items():
        if key in ("summary", "diagnostics"):
            continue
        if isinstance(value, bool | int | float | str):
            rows.append([key, _fmt(value)])
        if len(rows) >= 18:
            break
    children.append(
        _layout.card(
            _layout.records_table(["key", "value"], rows),
            title="Posterior metadata",
        )
    )
    if payload.get("kind") == "svgd" and post.get("netcdf"):
        children.append(
            _layout.card(
                [
                    _layout.controls(
                        _controls.number_control(
                            "unc-bins",
                            "Bins",
                            value=60,
                            minimum=5,
                            step=5,
                            placeholder="60",
                        ),
                        extra="swit-controls-display",
                    ),
                    dcc.Graph(id="unc-hist-graph", config=_GRAPH_CONFIG),
                ],
                title="Particle spread — both runs overlaid when B is set",
            )
        )
    return children


def _page_missing(root: str, active: dict[str, Any] | None) -> list[Any]:
    """Fallback for unknown paths."""
    return [
        _layout.page_header("Not found"),
        _layout.empty_state(
            "Page not found", "use the sidebar to navigate"
        ),
    ]


_PAGE_BUILDERS: dict[str, Any] = {
    "/": _page_runs,
    "/model": _page_model,
    "/acquisition": _page_acquisition,
    "/data": _page_data,
    "/convergence": _page_convergence,
    "/uncertainty": _page_uncertainty,
}


# ---------------------------------------------------------------------------
# callbacks
# ---------------------------------------------------------------------------
def _register_callbacks(app: Any, results_root: str) -> None:
    """Wire the router, theme, selection and per-page figure callbacks."""
    from dash import Input, Output, State
    from dash.exceptions import PreventUpdate

    # ---- router + sidebar -------------------------------------------------
    @app.callback(
        Output("swit-page", "children"),
        Output("swit-nav", "children"),
        Input("swit-url", "pathname"),
        State("swit-active-run", "data"),
    )
    def _route(pathname: str | None, active: dict[str, Any] | None) -> Any:
        path = pathname or "/"
        builder = _PAGE_BUILDERS.get(path, _page_missing)
        return builder(results_root, active), _layout.nav_links(path)

    # ---- light/dark theme -------------------------------------------------
    @app.callback(
        Output("swit-theme", "data"),
        Output("swit-root", "className"),
        Output("swit-theme-toggle", "children"),
        Input("swit-theme-toggle", "n_clicks"),
    )
    def _toggle_theme(n_clicks: int | None) -> Any:
        theme = "dark" if (n_clicks or 0) % 2 else "light"
        label = "Light mode" if theme == "dark" else "Dark mode"
        return theme, f"swit-app swit-{theme}", label

    # ---- active-run selection ---------------------------------------------
    @app.callback(
        Output("swit-active-run", "data"),
        Input("runs-table", "selected_rows"),
        State("runs-table", "data"),
        prevent_initial_call=True,
    )
    def _select_run(
        selected: list[int] | None, data: list[dict[str, Any]] | None
    ) -> Any:
        if not selected or not data:
            raise PreventUpdate
        row = data[int(selected[0])]
        label = f'{row.get("project")}/{row.get("task")}-{row.get("tag")}'
        return {"path": row["path"], "label": label}

    @app.callback(
        Output("swit-active-chip", "children"),
        Input("swit-active-run", "data"),
    )
    def _chip(active: dict[str, Any] | None) -> str:
        label = _active_subtitle(active)
        return f"run: {label}" if label else "no run selected"

    # ---- comparison-mode availability -------------------------------------
    #
    # One rule, four panels: the layout selector is always present and
    # always in the same place, and only becomes usable once a second
    # dataset is chosen. Disabling rather than hiding keeps every card's
    # geometry fixed, so picking B never makes the page jump.
    for prefix in ("model", "data", "data-map", "unc"):

        @app.callback(
            Output(f"{prefix}-mode", "disabled"),
            Input(f"{prefix}-b", "value"),
        )
        def _mode_enabled(ref_b: Any) -> bool:
            return not ref_b

    # ---- Model ------------------------------------------------------------
    @app.callback(
        Output("model-extra", "data"),
        Output("model-a", "options"),
        Output("model-b", "options"),
        Output("model-a", "value"),
        Output("model-path", "value"),
        Input("model-path", "value"),
        State("model-extra", "data"),
        State("model-a", "value"),
        prevent_initial_call=True,
    )
    def _load_by_path(path: Any, extra: Any, current: Any) -> Any:
        """Add a model that lives outside the results root to the catalog."""
        refs = list(extra or [])
        ref = _data.path_ref(path)
        if ref and ref not in refs:
            refs.append(ref)
        options = _data.catalog(results_root, ("model", "posterior"),
                                extra=refs)
        # clear the box on success so it reads as an action, not a field
        return refs, options, options, ref or current, "" if ref else path

    @app.callback(
        Output("model-field", "options"),
        Output("model-field", "value"),
        *[
            Output(slider, prop)
            for slider in _POSITION_SLIDERS
            for prop in ("min", "max", "value")
        ],
        Input("model-a", "value"),
        State("model-field", "value"),
    )
    def _model_axes(ref_a: Any, field: Any) -> Any:
        """Re-seed field choices and slider ranges from Model A.

        Models can now come from different runs, so the grid is not a
        page-level constant any more; it follows whatever A is.
        """
        loaded = _data.load_dataset(ref_a)
        space = loaded[0] if loaded is not None else None
        volume = _spatial_ndim(space) == 3
        fields = list(getattr(space, "fields", ()) or ())
        options = _controls.field_options(fields, volume, _ALL)
        values = [o["value"] for o in options]
        value = field if field in values else (values[0] if values else None)

        bounds = {
            "model-slice-z": _bounds(_axis_of(space, "z")),
            "model-slice-y": _bounds(_axis_of(space, "y")),
            "model-slice-x": _bounds(_x_axis(space)),
            "model-well-x": _bounds(_x_axis(space)),
            "model-well-x2": _bounds(_x_axis(space)),
            "model-well-y": _bounds(_axis_of(space, "y")),
        }
        fractions = {"model-well-x": 0.33, "model-well-x2": 0.66}
        spans: list[Any] = []
        for slider in _POSITION_SLIDERS:
            lo, hi, _step = bounds[slider]
            spans.extend([lo, hi, lo + fractions.get(slider, 0.5) * (hi - lo)])
        return (options, value, *spans)

    @app.callback(
        Output("model-graph", "figure"),
        Output("model-note", "children"),
        Input("model-a", "value"),
        Input("model-b", "value"),
        Input("model-mode", "value"),
        Input("model-field", "value"),
        Input("model-slice-z", "value"),
        Input("model-slice-y", "value"),
        Input("model-slice-x", "value"),
        Input("model-well-flags", "value"),
        Input("model-well-x", "value"),
        Input("model-well-x2", "value"),
        Input("swit-theme", "data"),
        *_controls.display_inputs("model"),
        *_controls.diff_inputs("model"),
    )
    def _model_figure(
        ref_a: Any,
        ref_b: Any,
        mode: str | None,
        field: str | None,
        slice_z: float | None,
        slice_y: float | None,
        slice_x: float | None,
        well_flags: Any,
        well_x: Any,
        well_x2: Any,
        theme: Any,
        cmap: Any,
        flags: Any,
        pclip: Any,
        vmin: Any,
        vmax: Any,
        aspect: Any,
        d_cmap: Any,
        d_flags: Any,
        d_pclip: Any,
        d_vmin: Any,
        d_vmax: Any,
    ) -> Any:
        theme = _theme(theme)
        a = _data.load_dataset(ref_a)
        if a is None:
            return _blank_fig(theme, "select a model"), ""
        space, m_a = a
        m_b = None
        if ref_b:
            b = _data.load_dataset(ref_b)
            if b is None:
                return _blank_fig(theme, "model B not found"), ""
            m_b = b[1]

        main = _controls.image_kwargs(
            cmap, flags, pclip, vmin, vmax, aspect
        )
        diff = _controls.diff_kwargs(d_cmap, d_flags, d_pclip, d_vmin, d_vmax)
        extra: dict[str, Any] = {"responsive": True}
        if field and field != _ALL:
            extra["field"] = field
        if _spatial_ndim(space) == 3:  # slice positions drive slices()
            for key, value in (
                ("z", slice_z), ("y", slice_y), ("x", slice_x)
            ):
                position = _controls.number(value)
                if position is not None:
                    extra[key] = position
        elif _controls.flag_on(well_flags, "marks"):
            extra["vlines"] = _well_locations(well_flags, well_x, well_x2)

        labels = (
            _data.dataset_label(ref_a, short=True),
            _data.dataset_label(ref_b, short=True) or "B",
        )
        # A slice trio draws one volume, so side by side is unavailable
        # for 3-D grids; the difference is a single volume and still is.
        if m_b is not None and _spatial_ndim(space) == 3 and mode != "diff":
            return (
                _viewer_figure(
                    theme, plot_model, m_a, space, titles=labels[0],
                    **main, **extra,
                ),
                "3-D grids draw one volume at a time — showing Model A. "
                "Choose the difference layout to compare the two.",
            )
        try:
            data, titles, is_diff = _compare_panels(m_a, m_b, mode, labels)
        except ValueError as exc:
            return _blank_fig(theme, str(exc)), str(exc)
        kw = _grouped_kwargs(main, diff, is_diff)
        note = (
            "the difference keeps its own colour scale and bar"
            if any(is_diff) and not all(is_diff)
            else ""
        )
        return (
            _viewer_figure(
                theme, plot_model, data, space, titles=titles, **kw, **extra
            ),
            note,
        )

    @app.callback(
        Output("model-well-wrap", "style"),
        Input("model-well-flags", "value"),
    )
    def _well_visible(flags: Any) -> Any:
        return None if _controls.flag_on(flags, "on") else {"display": "none"}

    @app.callback(
        Output("model-well-graph", "figure"),
        Input("model-well-flags", "value"),
        Input("model-well-x", "value"),
        Input("model-well-x2", "value"),
        Input("model-well-y", "value"),
        Input("model-a", "value"),
        Input("model-b", "value"),
        Input("swit-theme", "data"),
    )
    def _well_figure(
        flags: Any,
        well_x: Any,
        well_x2: Any,
        y_location: float | None,
        ref_a: Any,
        ref_b: Any,
        theme: Any,
    ) -> Any:
        theme = _theme(theme)
        if not _controls.flag_on(flags, "on"):
            return _blank_fig(theme, "")
        a = _data.load_dataset(ref_a)
        if a is None:
            return _blank_fig(theme, "select a model")
        space, m_a = a
        ax = _x_axis(space)
        if ax is None:
            return _blank_fig(theme, "output carries no axis metadata")
        lo, hi = ax.extent
        wells = [
            min(max(x, lo), hi)
            for x in _well_locations(flags, well_x, well_x2)
        ] or [0.5 * (lo + hi)]

        models = [m_a]
        labels = [_data.dataset_label(ref_a, short=True)]
        if ref_b:
            b = _data.load_dataset(ref_b)
            if b is not None and b[1].shape == m_a.shape:
                models.append(b[1])
                labels.append(_data.dataset_label(ref_b, short=True))

        kw: dict[str, Any] = {"labels": labels, "responsive": True}
        if _spatial_ndim(space) == 3:
            y_ax = _axis_of(space, "y")
            if y_ax is not None:
                y_lo, y_hi = y_ax.extent
                y = _controls.number(y_location)
                y = 0.5 * (y_lo + y_hi) if y is None else y
                kw["y_location"] = min(max(y, y_lo), y_hi)
        return _viewer_figure(
            theme, plot_well, models if len(models) > 1 else models[0],
            space, wells, **kw,
        )

    # ---- Acquisition ------------------------------------------------------
    @app.callback(
        Output("acq-extra", "data"),
        Output("acq-a", "options"),
        Output("acq-b", "options"),
        Output("acq-a", "value"),
        Output("acq-path", "value"),
        Output("acq-path-note", "children"),
        Input("acq-path", "value"),
        State("acq-extra", "data"),
        State("acq-a", "value"),
        prevent_initial_call=True,
    )
    def _load_survey_by_path(path: Any, extra: Any, current: Any) -> Any:
        """Point the page at a survey file anywhere on disk."""
        refs = list(extra or [])
        ref = _data.path_ref(path)
        carries = ref is not None and _data.load_survey(ref) is not None
        if carries and ref not in refs:
            refs.append(ref)
        options = _data.survey_options(results_root, refs)
        note = ""
        if path and ref is None:
            note = f"no readable file at {path}"
        elif path and not carries:
            note = (
                f"{Path(str(path)).name} carries no survey geometry — a "
                "swit-h5 file needs an /acquisition group"
            )
        return (
            refs,
            options,
            options,
            ref if carries else current,
            "" if carries else path,
            note,
        )

    @app.callback(
        Output("acq-wavelet", "options"),
        Output("acq-wavelet", "value"),
        Input("acq-a", "value"),
        State("acq-wavelet", "value"),
    )
    def _wavelet_options(ref_a: Any, current: Any) -> Any:
        """Wavelets on offer: the survey's own, then the run's files."""
        options: list[dict[str, str]] = []
        survey = _data.load_survey(ref_a) if ref_a else None
        if survey is not None and survey.get("wavelet") is not None:
            options.append({"label": "from the survey", "value": _SURVEY})
        parsed = _data.parse_ref(ref_a)
        if parsed is not None:
            options += [
                {"label": name, "value": name}
                for name, _ in _data.load_wavelets(parsed[0])
            ]
        values = [o["value"] for o in options]
        value = current if current in values else (
            values[0] if values else None
        )
        return options, value

    @app.callback(
        Output("acq-geometry-graph", "figure"),
        Input("acq-a", "value"),
        Input("acq-model", "value"),
        Input("swit-theme", "data"),
    )
    def _geometry_figure(ref_a: Any, ref: Any, theme: Any) -> Any:
        theme = _theme(theme)
        payload = _data.load_survey(ref_a) if ref_a else None
        if payload is None:
            return _blank_fig(theme, "select a survey")
        loaded = _data.load_dataset(ref)
        return _viewer_figure(
            theme,
            plot_acquisition,
            _acquisition_object(payload),
            loaded[0] if loaded is not None else None,
            titles=f"survey — {_data.dataset_label(ref_a, short=True)}",
        )

    @app.callback(
        Output("acq-model-graph", "figure"),
        Output("acq-note", "children"),
        Input("acq-a", "value"),
        Input("acq-model", "value"),
        Input("swit-theme", "data"),
        *_controls.display_inputs("acq"),
    )
    def _geometry_over_model(
        run_a: Any,
        ref: Any,
        theme: Any,
        cmap: Any,
        flags: Any,
        pclip: Any,
        vmin: Any,
        vmax: Any,
        aspect: Any,
    ) -> Any:
        theme = _theme(theme)
        loaded = _data.load_dataset(ref)
        if loaded is None:
            return _blank_fig(theme, "select a model"), ""
        space, m = loaded
        if _spatial_ndim(space) == 3:
            return (
                _blank_fig(theme, "geometry overlay draws 2-D grids"),
                "the overlay is drawn on 2-D model grids",
            )
        payload = _data.load_survey(run_a) if run_a else None
        kw = _controls.image_kwargs(
            cmap, flags, pclip, vmin, vmax, aspect
        )
        kw["responsive"] = True
        if payload is not None:
            kw["acquisition"] = _acquisition_object(payload)
        note = "" if payload is not None else (
            "no survey selected — showing the model alone"
        )
        return (
            _viewer_figure(theme, plot_model, m, space, **kw),
            note,
        )

    @app.callback(
        Output("acq-wavelet-graph", "figure"),
        Input("acq-a", "value"),
        Input("acq-b", "value"),
        Input("acq-wavelet", "value"),
        Input("acq-fmax", "value"),
        Input("swit-theme", "data"),
    )
    def _wavelet_figure(
        run_a: Any, run_b: Any, name: Any, fmax: Any, theme: Any
    ) -> Any:
        theme = _theme(theme)
        curves, labels, dt = [], [], None
        for ref in (run_a, run_b):
            if not ref:
                continue
            survey = _data.load_survey(ref)
            picked = None
            if name == _SURVEY or name is None:
                picked = survey.get("wavelet") if survey else None
            if picked is None:
                parsed = _data.parse_ref(ref)
                wavelets = dict(
                    _data.load_wavelets(parsed[0]) if parsed else ()
                )
                picked = wavelets.get(name) or (
                    next(iter(wavelets.values())) if wavelets else None
                )
            if picked is None:
                continue
            curves.append(np.asarray(picked, dtype=float))
            labels.append(_data.dataset_label(ref, short=True))
            if dt is None and survey is not None:
                dt = float(np.ravel(survey.get("dt", [0.0]))[0]) or None
        if not curves:
            return _blank_fig(
                theme, "no wavelet in the survey or the run's model/ files"
            )
        # one preset draws the trace and its amplitude spectrum together,
        # for one wavelet or several overlaid
        return _viewer_figure(
            theme,
            plot_wavelet,
            curves if len(curves) > 1 else curves[0],
            dt or 1.0,
            labels=labels,
            fmax=_controls.number(fmax),
            responsive=True,
            titles=(
                "source wavelet"
                if len(curves) > 1
                else f"source wavelet — {labels[0]}"
            ),
        )

    @app.callback(
        Output("acq-summary", "children"),
        Input("acq-a", "value"),
        Input("acq-b", "value"),
    )
    def _acquisition_summary(ref_a: Any, ref_b: Any) -> Any:
        columns: list[list[list[str]]] = []
        for ref in (ref_a, ref_b):
            payload = _data.load_survey(ref) if ref else None
            if payload is not None:
                columns.append(_acquisition_rows(ref, payload))
        if not columns:
            return _layout.note("no survey selected")
        keys = [row[0] for row in columns[0]]
        rows = [
            [key, *[column[i][1] for column in columns]]
            for i, key in enumerate(keys)
        ]
        header = [
            "property",
            *[f"survey {chr(65 + i)}" for i in range(len(columns))],
        ]
        return _layout.records_table(header, rows)

    # ---- Data & QC --------------------------------------------------------
    @app.callback(
        Output("data-shot", "max"),
        Output("data-shot", "disabled"),
        Input("data-a", "value"),
    )
    def _shot_range(ref_a: Any) -> Any:
        loaded = _data.load_dataset(ref_a)
        nsrc = _nsrc(loaded[0], loaded[1]) if loaded is not None else 1
        return max(nsrc - 1, 0), nsrc <= 1

    @app.callback(
        Output("data-graph-wrap", "style"),
        Output("data-spectrum-wrap", "style"),
        Input("data-domain", "value"),
    )
    def _domain_visible(domain: str | None) -> Any:
        hidden = {"display": "none"}
        if domain == "spectrum":
            return hidden, None
        if domain == "both":
            return None, None
        return None, hidden

    @app.callback(
        Output("data-graph", "figure"),
        Output("data-note", "children"),
        Input("data-a", "value"),
        Input("data-b", "value"),
        Input("data-mode", "value"),
        Input("data-shot", "value"),
        Input("data-acq", "value"),
        Input("data-residual", "value"),
        Input("data-wiggle-interval", "value"),
        Input("data-wiggle-color", "value"),
        Input("swit-theme", "data"),
        *_controls.display_inputs("data"),
    )
    def _data_figure(
        ref_a: Any,
        ref_b: Any,
        mode: str | None,
        isrc: int | None,
        survey: Any,
        residual: str | None,
        interval: Any,
        wiggle_color: Any,
        theme: Any,
        cmap: Any,
        flags: Any,
        pclip: Any,
        vmin: Any,
        vmax: Any,
        aspect: Any,
    ) -> Any:
        theme = _theme(theme)
        display = _controls.image_kwargs(
            cmap, flags, pclip, vmin, vmax, aspect,
            wiggle_interval=interval, wiggle_color=wiggle_color,
        )
        display["responsive"] = True
        figure, note = _render_gathers(
            ref_a, ref_b, mode, isrc, residual, theme, display
        )
        loaded = _data.load_dataset(ref_a)
        nsrc = _nsrc(loaded[0], loaded[1]) if loaded is not None else 1
        where = _shot_note(survey, isrc, nsrc)
        return figure, " · ".join(part for part in (where, note) if part)

    @app.callback(
        Output("data-spectrum-graph", "figure"),
        Input("data-a", "value"),
        Input("data-b", "value"),
        Input("data-shot", "value"),
        Input("data-fmax", "value"),
        Input("data-flags", "value"),
        Input("swit-theme", "data"),
        Input("data-domain", "value"),
    )
    def _data_spectrum(
        ref_a: Any,
        ref_b: Any,
        isrc: int | None,
        fmax: Any,
        flags: Any,
        theme: Any,
        domain: str | None,
    ) -> Any:
        theme = _theme(theme)
        if domain == "time":  # panel is hidden; skip the transform
            return _blank_fig(theme, "")
        a = _data.load_dataset(ref_a)
        if a is None:
            return _blank_fig(theme, "select a dataset")
        space, d_a = a
        shot = min(int(isrc or 0), max(_nsrc(space, d_a) - 1, 0))
        datasets = [d_a]
        labels = [_data.dataset_label(ref_a, short=True)]
        if ref_b:
            b = _data.load_dataset(ref_b)
            if b is not None and b[1].shape == d_a.shape:
                datasets.append(b[1])
                labels.append(_data.dataset_label(ref_b, short=True))
        return _viewer_figure(
            theme,
            plot_data_spectrum,
            datasets,
            space,
            isrc=shot,
            labels=labels,
            band=_controls.flag_on(flags, _controls.FLAG_BAND),
            fmax=_controls.number(fmax),
        )

    @app.callback(
        Output("data-map-graph", "figure"),
        Output("data-map-note", "children"),
        Input("data-map-a", "value"),
        Input("data-map-b", "value"),
        Input("data-map-mode", "value"),
        Input("swit-theme", "data"),
        *_controls.display_inputs("data-map"),
        *_controls.diff_inputs("data-map"),
    )
    def _map_figure(
        ref_a: Any,
        ref_b: Any,
        mode: str | None,
        theme: Any,
        cmap: Any,
        flags: Any,
        pclip: Any,
        vmin: Any,
        vmax: Any,
        aspect: Any,
        d_cmap: Any,
        d_flags: Any,
        d_pclip: Any,
        d_vmin: Any,
        d_vmax: Any,
    ) -> Any:
        theme = _theme(theme)
        panels: list[np.ndarray | None] = []
        for ref in (ref_a, ref_b):
            if not ref:
                panels.append(None)
                continue
            loaded = _data.load_dataset(ref)
            if loaded is None:
                return _blank_fig(theme, "map output not found"), ""
            arr = np.squeeze(loaded[1])
            if arr.ndim != 2:
                return _blank_fig(theme, "a misfit map must be 2-D"), ""
            panels.append(arr)
        if panels[0] is None:
            return _blank_fig(theme, "select a misfit map"), ""

        labels = (
            _data.dataset_label(ref_a, short=True),
            _data.dataset_label(ref_b, short=True) or "B",
        )
        main = _controls.image_kwargs(
            cmap, flags, pclip, vmin, vmax, aspect
        )
        diff = _controls.diff_kwargs(d_cmap, d_flags, d_pclip, d_vmin, d_vmax)
        try:
            data, titles, is_diff = _compare_panels(
                panels[0], panels[1], mode, labels
            )
        except ValueError as exc:
            return _blank_fig(theme, str(exc)), str(exc)
        kw = _grouped_kwargs(main, diff, is_diff)
        kw["responsive"] = True
        note = (
            "the difference keeps its own colour scale and bar"
            if any(is_diff) and not all(is_diff)
            else ""
        )
        return (
            _viewer_figure(theme, plot_loss_map, data, titles=titles, **kw),
            note,
        )

    # ---- Convergence ------------------------------------------------------
    @app.callback(
        Output("conv-loss-graph", "figure"),
        Input("conv-a", "value"),
        Input("conv-b", "value"),
        Input("conv-loss-flags", "value"),
        Input("swit-theme", "data"),
    )
    def _loss_figure(
        run_a: Any, run_b: Any, flags: Any, theme: Any
    ) -> Any:
        theme = _theme(theme)
        curves: list[np.ndarray] = []
        labels: list[str] = []
        for run, tag in ((run_a, "A"), (run_b, "B")):
            if not run:
                continue
            records = _data.load_loss(run)
            prefix = f"{_run_label(run)} · " if run_b else ""
            for i, record in enumerate(records):
                curves.append(np.asarray(record["J_history"], dtype=float))
                labels.append(f'{prefix}stage {record.get("stage", i)}')
            _ = tag
        if not curves:
            return _blank_fig(theme, "logs/J_history.json not found")
        kw: dict[str, Any] = {
            "normalize": _controls.flag_on(flags, "normalize"),
            "log_y": _controls.flag_on(flags, "log"),
        }
        if len(curves) == 1:
            return _viewer_figure(theme, plot_loss_curve, curves[0], **kw)
        return _viewer_figure(
            theme, plot_loss_curve, curves, labels=labels, **kw
        )

    @app.callback(
        Output("conv-log", "options"),
        Output("conv-log", "value"),
        Output("conv-col-a", "options"),
        Output("conv-col-a", "value"),
        Output("conv-col-b", "options"),
        Output("conv-col-b", "value"),
        Input("conv-a", "value"),
        State("conv-log", "value"),
    )
    def _optimizer_columns(run_a: Any, current: Any) -> Any:
        tables = _data.parse_optimizer_log(run_a) if run_a else {}
        names = sorted(tables)
        logname = current if current in names else (names[0] if names else None)
        options = _controls.column_options(tables.get(logname or "", []))
        return (
            names,
            logname,
            options,
            _controls.first_present(("alpha",), options),
            options,
            _controls.first_present(("gnorm", "fcost"), options),
        )

    @app.callback(
        Output("conv-step-graph", "figure"),
        Output("conv-grad-graph", "figure"),
        Input("conv-a", "value"),
        Input("conv-b", "value"),
        Input("conv-log", "value"),
        Input("conv-col-a", "value"),
        Input("conv-col-b", "value"),
        Input("conv-flags", "value"),
        Input("swit-theme", "data"),
    )
    def _optimizer_figures(
        run_a: Any,
        run_b: Any,
        logname: str | None,
        col_a: str | None,
        col_b: str | None,
        flags: Any,
        theme: Any,
    ) -> Any:
        theme = _theme(theme)
        series: list[tuple[str, list[dict[str, Any]]]] = []
        for run in (run_a, run_b):
            if not run:
                continue
            tables = _data.parse_optimizer_log(run)
            rows = tables.get(logname or "") or (
                tables[sorted(tables)[0]] if tables else []
            )
            if rows:
                series.append((_run_label(run), rows))
        if not series:
            blank = _blank_fig(theme, "no parseable optimizer log")
            return blank, blank

        def panel(key: str | None, log_y: bool) -> Any:
            """One diagnostics panel: column ``key`` against iteration."""
            curves, coords, labels = [], [], []
            for name, rows in series:
                points = [
                    (float(r.get("niter", i + 1)), float(r[key]))
                    for i, r in enumerate(rows)
                    if key and key in r
                ]
                if not points:
                    continue
                arr = np.asarray(points, dtype=float)
                curves.append(arr[:, 1])
                coords.append(arr[:, 0])
                labels.append(name)
            if not curves:
                return _blank_fig(
                    theme, f"no {key or 'selected'} column in this log"
                )
            label = _controls.COLUMN_LABELS.get(key, key)
            return _viewer_figure(
                theme,
                line,
                curves if len(curves) > 1 else curves[0],
                x=coords[0] if len(curves) == 1 else None,
                log_y=log_y,
                labels=labels if len(curves) > 1 else None,
                titles=label,
                xlabel="iteration",
                ylabel=label,
            )

        return (
            panel(col_a, _controls.flag_on(flags, "log-a")),
            panel(col_b, _controls.flag_on(flags, "log-b")),
        )

    # ---- Uncertainty ------------------------------------------------------
    @app.callback(
        Output("unc-maps-graph", "figure"),
        Output("unc-note", "children"),
        Input("unc-a", "value"),
        Input("unc-b", "value"),
        Input("unc-mode", "value"),
        Input("swit-theme", "data"),
        *_controls.display_inputs("unc"),
        *_controls.diff_inputs("unc"),
    )
    def _uncertainty_maps(
        run_a: Any,
        run_b: Any,
        mode: str | None,
        theme: Any,
        cmap: Any,
        flags: Any,
        pclip: Any,
        vmin: Any,
        vmax: Any,
        aspect: Any,
        d_cmap: Any,
        d_flags: Any,
        d_pclip: Any,
        d_vmin: Any,
        d_vmax: Any,
    ) -> Any:
        theme = _theme(theme)
        post = _data.load_posterior_maps(run_a) if run_a else None
        if post is None:
            return _blank_fig(theme, "no posterior summary maps"), ""
        space, mean = post["mean"]
        main = _controls.image_kwargs(
            cmap, flags, pclip, vmin, vmax, aspect
        )
        diff = _controls.diff_kwargs(d_cmap, d_flags, d_pclip, d_vmin, d_vmax)
        kw = dict(main)
        kw["responsive"] = True

        if run_b:
            other = _data.load_posterior_maps(run_b)
            if other is None:
                return _blank_fig(theme, "run B has no posterior maps"), ""
            labels = (_run_label(run_a), _run_label(run_b))
            try:
                data, titles, is_diff = _compare_panels(
                    mean, other["mean"][1], mode, labels
                )
            except ValueError as exc:
                return _blank_fig(theme, str(exc)), str(exc)
            grouped = _grouped_kwargs(main, diff, is_diff)
            grouped["responsive"] = True
            return (
                _viewer_figure(
                    theme, plot_model, data, space, titles=titles, **grouped
                ),
                "comparing posterior means; the difference keeps its own "
                "colour scale",
            )

        _, std = post["std"]
        if _spatial_ndim(space) == 3:  # slices per map for 3-D grids
            return (
                _viewer_figure(
                    theme, plot_model, mean, space,
                    titles="posterior mean", **kw,
                ),
                "3-D posterior: showing the mean only",
            )
        return (
            _viewer_figure(
                theme, plot_posterior_maps, mean, std, space, **kw
            ),
            "",
        )

    @app.callback(
        Output("unc-hist-graph", "figure"),
        Input("unc-a", "value"),
        Input("unc-b", "value"),
        Input("unc-bins", "value"),
        Input("swit-theme", "data"),
    )
    def _uncertainty_hist(
        run_a: Any, run_b: Any, bins: Any, theme: Any
    ) -> Any:
        theme = _theme(theme)
        spread_a, problem = _particle_spread(run_a)
        if spread_a is None:
            return _blank_fig(theme, problem or "posterior.nc not found")
        nbins = _controls.number(bins)
        kw: dict[str, Any] = {
            "bins": int(nbins) if nbins and nbins >= 2 else 60,
            "titles": "per-cell particle standard deviation",
        }
        if run_b:
            spread_b, _ = _particle_spread(run_b)
            if spread_b is not None:
                kw["compare"] = spread_b
                kw["titles"] = [_run_label(run_a), _run_label(run_b)]
        return _viewer_figure(theme, hist, spread_a, **kw)


# ---------------------------------------------------------------------------
# application factory + runner
# ---------------------------------------------------------------------------
def create_app(results_root: str | Path = ".") -> Any:
    """Build the read-only Dash application over a results root.

    Parameters
    ----------
    results_root : path-like, optional
        Directory scanned (recursively) for run manifests.

    Returns
    -------
    dash.Dash
        Configured application (call ``.run()`` to serve it).

    Raises
    ------
    ImportError
        If dash is missing (``pip install swit-suite[dashboard]``).
    """
    dash = _require_dash()
    root = str(Path(results_root).expanduser().resolve())
    app = dash.Dash(
        __name__,
        title="SWIT results",
        suppress_callback_exceptions=True,
        update_title=None,
    )
    app.index_string = _layout.index_string()
    app.layout = _layout.shell()
    _register_callbacks(app, root)
    return app


def main(
    results_root: str | Path = ".",
    port: int = 8050,
    debug: bool = False,
) -> None:
    """Create and serve the dashboard (blocking; dev server).

    Parameters
    ----------
    results_root : path-like, optional
        Results root to browse (default: current directory).
    port : int, optional
        HTTP port (default 8050).
    debug : bool, optional
        Dash dev tools / hot reload (default False).

    Raises
    ------
    ImportError
        If dash is missing (``pip install swit-suite[dashboard]``).
    """
    app = create_app(results_root)
    app.run(port=port, debug=debug)
