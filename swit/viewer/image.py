"""Image family: 2-D models, shot gathers, misfit maps.

One entry point, :func:`image`, with the seismic conveniences: pclip
percentile clipping, wiggle overlay for gathers, locked aspect for
model grids (from :class:`Axis` extents), and a downward time axis for
gathers (``DataSpace`` detection). Axis labels/extents/units come from
``space.axes``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

from swit.viewer import sync as _sync
from swit.viewer._style import (
    DEFAULT_PCLIP,
    FAMILY_CMAPS,
    _axis_coords,
    _axis_label,
    _clim,
    _field_unit,
    _find_axis,
    _go,
    _is_data_space,
    _is_model_space,
    _resolve_cmap,
    _resolve_titles,
    _subplots,
    _to_numpy,
    apply_theme,
)

if TYPE_CHECKING:  # pragma: no cover - typing only
    import plotly.graph_objects as go

__all__ = ["image"]

#: Sentinel for "share_clim not supplied" (its default depends on the data).
_UNSET = object()


def _squeeze_panel(arr: np.ndarray) -> np.ndarray:
    if arr.ndim == 3 and arr.shape[0] == 1:
        arr = arr[0]
    if arr.ndim != 2:
        raise ValueError(f"each image panel must be 2-D, got shape {arr.shape}")
    return arr


def _frame(space: Any, shape: tuple[int, int]) -> dict[str, Any]:
    """Resolve the shared coordinate frame of all panels from ``space``."""
    if space is not None and _is_model_space(space):
        spatial = list(space.spatial_axes)
        if len(spatial) != 2:
            raise ValueError(
                "image draws 2-D grids; use slices()/volume() for 3-D model spaces"
            )
        z_ax, x_ax = spatial
        z = _axis_coords(z_ax, shape[0])
        x = _axis_coords(x_ax, shape[1])
        return {
            "kind": "model",
            "x": x,
            "y": z,
            "transpose": False,
            "xlabel": _axis_label(x_ax, "x"),
            "ylabel": _axis_label(z_ax, "z"),
            "yrange": [float(z[-1]), float(z[0])],  # depth downward
        }
    if space is not None and _is_data_space(space):
        rec_ax = _find_axis(space, "rec")
        t_ax = _find_axis(space, "time")
        rec = _axis_coords(rec_ax, shape[0])
        t = _axis_coords(t_ax, shape[1])
        return {
            "kind": "gather",
            "x": rec,
            "y": t,
            "transpose": True,  # (nrec, nt) -> z=arr.T
            "xlabel": _axis_label(rec_ax, "trace"),
            "ylabel": _axis_label(t_ax, "time (s)"),
            "yrange": [float(t[-1]), float(t[0])],  # time downward
        }
    axes = list(getattr(space, "axes", ()) or ())
    y_ax = axes[0] if len(axes) == 2 else None
    x_ax = axes[1] if len(axes) == 2 else None
    return {
        "kind": "generic",
        "x": _axis_coords(x_ax, shape[1]),
        "y": _axis_coords(y_ax, shape[0]),
        "transpose": False,
        "xlabel": _axis_label(x_ax, "x"),
        "ylabel": _axis_label(y_ax, "y"),
        "yrange": None,
    }


def _split_panels(
    data: Any, space: Any, field: str | None
) -> tuple[list[np.ndarray], list[str], list[str], bool]:
    """Return (panels, default titles, colorbar titles, share_clim)."""
    fields = list(getattr(space, "fields", ()) or ())

    def pick_field(arr: np.ndarray) -> tuple[np.ndarray, str]:
        if arr.ndim == 3 and fields and arr.shape[0] == len(fields):
            name = field or (fields[0] if len(fields) == 1 else None)
            if name is None:
                raise ValueError(
                    f"model has fields {fields}; pass field=... to select "
                    "one per panel (or pass the tensor itself for a "
                    "field-per-panel figure)"
                )
            return arr[fields.index(name)], name
        return _squeeze_panel(arr), (field or (fields[0] if fields else ""))

    if isinstance(data, list | tuple):
        panels, names = [], []
        for item in data:
            arr, name = pick_field(_to_numpy(item).astype(float))
            panels.append(arr)
            names.append(name)
        titles = [f"panel {i}" for i in range(len(panels))]
        cbar = [_cbar_title(space, n) for n in names]
        return panels, titles, cbar, True

    arr = _to_numpy(data).astype(float)
    if arr.ndim == 2:
        name = field or (fields[0] if len(fields) == 1 else "")
        return [arr], [""], [_cbar_title(space, name)], True
    if arr.ndim == 3:
        if fields and arr.shape[0] == len(fields):
            if field is not None:
                return (
                    [arr[fields.index(field)]],
                    [field],
                    [_cbar_title(space, field)],
                    True,
                )
            panels = [arr[i] for i in range(arr.shape[0])]
            cbar = [_cbar_title(space, f) for f in fields]
            return panels, list(fields), cbar, False
        panels = [arr[i] for i in range(arr.shape[0])]
        return panels, [f"panel {i}" for i in range(len(panels))], [""], True
    raise ValueError(
        f"image expects 2-D panels (or a leading field/panel axis), got "
        f"shape {arr.shape}; for (ncomp, nsrc, nrec, nt) data use "
        "presets.plot_data to select shots"
    )


def _coloraxis(group: int) -> str:
    """Plotly's colour-axis name for a group index."""
    return "coloraxis" if group == 0 else f"coloraxis{group + 1}"


def _clim_groups(share_clim: Any, n: int) -> list[int]:
    """Normalize ``share_clim`` to one contiguous group id per panel.

    ``True`` puts every panel on one colour axis, ``False`` gives each
    its own, and an explicit sequence assigns panels to groups — the
    form that lets two models share a scale while their difference keeps
    its own, e.g. ``[0, 0, 1]``.
    """
    if isinstance(share_clim, bool) or share_clim is None:
        return [0] * n if share_clim else list(range(n))
    ids = [int(g) for g in share_clim]
    if len(ids) != n:
        raise ValueError(f"share_clim has {len(ids)} entries for {n} panel(s)")
    order: list[int] = []
    for value in ids:
        if value not in order:
            order.append(value)
    return [order.index(value) for value in ids]


def _per_group(value: Any, n_groups: int, name: str) -> list[Any]:
    """One setting per colour group: a scalar broadcasts, a list maps."""
    if isinstance(value, list | tuple):
        if len(value) != n_groups:
            raise ValueError(
                f"{name} has {len(value)} entries for {n_groups} colour "
                f"group(s); pass one value per group (or a single value)"
            )
        return list(value)
    return [value] * n_groups


def _per_group_clim(clim: Any, n_groups: int) -> list[Any]:
    """Per-group colour limits, disambiguating one pair from a list of them.

    ``(lo, hi)`` is one limit shared by every group; a sequence whose
    entries are themselves pairs (or ``None``) is one limit per group. A
    single pair wrapped in a one-element sequence (``[(lo, hi)]``) is also
    accepted as the shared case rather than being double-wrapped.
    """
    if clim is None:
        return [None] * n_groups
    entries = list(clim)
    # a bare (lo, hi) pair of scalars: one limit shared by every group
    if len(entries) == 2 and all(
        e is None or isinstance(e, int | float) for e in entries
    ):
        return [clim] * n_groups
    # a sequence of per-group pairs / None, one per colour group
    if len(entries) == n_groups and all(
        e is None or isinstance(e, list | tuple) for e in entries
    ):
        return entries
    # a single pair / None wrapped in a one-element sequence → shared
    if len(entries) == 1 and (
        entries[0] is None or isinstance(entries[0], list | tuple)
    ):
        return [entries[0]] * n_groups
    raise ValueError(
        f"clim has {len(entries)} entries for {n_groups} colour group(s); "
        "pass a single (lo, hi) pair, or one pair (or None) per group"
    )


def _cbar_title(space: Any, name: str) -> str:
    if not name:
        return ""
    unit = _field_unit(space, name)
    return f"{name} ({unit})" if unit else name


def _add_wiggles(
    fig: Any,
    arr: np.ndarray,
    frame: dict[str, Any],
    vmax: float,
    row: int,
    col: int,
    interval: int,
    scale: float,
    color: str = "black",
    fill: str | None = None,
    fill_side: str = "positive",
    name: str = "",
    legend: bool = False,
) -> None:
    """Overlay normalized wiggle traces on a gather panel.

    ``color`` draws the trace line and ``fill`` shades the filled lobe
    (defaulting to ``color``); ``fill_side`` picks which lobe is shaded
    — ``"positive"`` is the seismic convention, ``"negative"`` the
    opposite polarity, ``"none"`` leaves the wiggles unfilled.
    ``legend`` emits a single legend entry for the whole overlay, so an
    image-plus-wiggle panel can name the dataset the wiggles came from.
    """
    go = _go()
    x, t = frame["x"], frame["y"]
    dxr = float(np.median(np.diff(x))) if len(x) > 1 else 1.0
    gain = (scale * dxr) / (vmax if vmax > 0 else 1.0)
    shade = color if fill is None else fill
    first = True
    for i in range(0, arr.shape[0], max(1, int(interval))):
        base = float(x[i])
        amp = arr[i, :] * gain
        fig.add_trace(
            go.Scatter(
                x=base + amp,
                y=t,
                mode="lines",
                line={"color": color, "width": 1.0},
                name=name or "wiggle",
                legendgroup=f"wiggle-{name}",
                showlegend=bool(legend and first),
                hoverinfo="skip",
            ),
            row=row,
            col=col,
        )
        first = False
        if fill_side == "none":
            continue
        lobe = np.maximum(0.0, amp) if fill_side == "positive" else np.minimum(0.0, amp)
        x_poly = np.concatenate([base + lobe, np.full_like(lobe, base)[::-1]])
        y_poly = np.concatenate([t, t[::-1]])
        fig.add_trace(
            go.Scatter(
                x=x_poly,
                y=y_poly,
                fill="toself",
                mode="lines",
                line={"width": 0},
                fillcolor=shade,
                legendgroup=f"wiggle-{name}",
                showlegend=False,
                hoverinfo="skip",
            ),
            row=row,
            col=col,
        )


def _add_acquisition(
    fig: Any, acq: Any, row: int, col: int, *, showlegend: bool
) -> None:
    """Overlay source/receiver markers on a model panel.

    Source/receiver coordinates carry columns ``(z, [y,] x)``; the model
    frame maps x to the horizontal axis and z (depth) downward, so the
    markers land in the panel's data coordinates. Legend entries are
    grouped and drawn once (``showlegend`` on the first panel only).
    """
    go = _go()
    sdim = _to_numpy(acq.src_coord).shape[-1]
    src = _to_numpy(acq.src_coord).astype(float).reshape(-1, sdim)
    rec = _to_numpy(acq.rec_coord).astype(float).reshape(-1, sdim)
    fig.add_trace(
        go.Scatter(
            x=rec[:, -1],
            y=rec[:, 0],
            mode="markers",
            name="receivers",
            legendgroup="receivers",
            showlegend=showlegend,
            marker={
                "symbol": "triangle-down",
                "size": 7,
                "color": "black",
                # a light rim keeps black receivers readable over the dark
                # end of a sequential colormap, where they usually sit
                "line": {"color": "white", "width": 0.6},
            },
            hovertemplate="receiver<br>x %{x:.6g}<br>z %{y:.6g}<extra></extra>",
        ),
        row=row,
        col=col,
    )
    fig.add_trace(
        go.Scatter(
            x=src[:, -1],
            y=src[:, 0],
            mode="markers",
            name="sources",
            legendgroup="sources",
            showlegend=showlegend,
            marker={
                "symbol": "star",
                "size": 12,
                "color": "red",
                "line": {"color": "black", "width": 0.5},
            },
            hovertemplate="source<br>x %{x:.6g}<br>z %{y:.6g}<extra></extra>",
        ),
        row=row,
        col=col,
    )


def image(
    data: Any,
    space: Any = None,
    *,
    titles: Any = None,
    theme: str | None = None,
    cmap: Any = None,
    clim: Any = None,
    pclip: Any = DEFAULT_PCLIP,
    symmetric: Any = None,
    zsmooth: Any = None,
    sync: bool = True,
    wiggle: bool = False,
    wiggle_data: Any = None,
    aspect: Any = None,
    acquisition: Any = None,
    colorbar: bool = True,
    vlines: Any = None,
    responsive: bool = False,
    field: str | None = None,
    share_clim: Any = _UNSET,
    **kw: Any,
) -> go.Figure:
    """Plot 2-D images: models, shot gathers, misfit maps.

    Parameters
    ----------
    data : array-like or sequence of array-like
        A 2-D panel, a list of same-shape panels, or a tensor with a
        leading field axis (with a model ``space``: one panel per
        field). Model panels are ``(nz, nx)``; gather panels are
        ``(nrec, nt)`` and are drawn with time downward.
    space : ModelSpace, DataSpace or VectorSpace, optional
        Axis metadata: labels, extents, units, field names.
        Model spaces lock the aspect and reverse depth; data spaces
        draw a downward time axis.
    titles : str or sequence of str, optional
        Per-panel titles (single string allowed for one panel).
    theme : str, optional
        ``"light"`` (default), ``"dark"``, or a plotly template name.
    cmap : str or sequence of str, optional
        Colorscale; defaults per family (models ``Viridis``, gathers
        ``Greys``). ``"Name_r"`` reverses; the aliases ``"model"``,
        ``"gather"``, ``"residual"`` resolve to the family defaults.
        With several colour groups (see ``share_clim``), pass one name
        per group to draw a difference on its own diverging scale.
    clim : (float, float) or sequence, optional
        Explicit color limits (disable clipping); one pair, or one pair
        (or ``None``) per colour group.
    pclip : float or sequence of float, optional
        Percentile clip (default 99.0); symmetric for signed data. One
        value, or one per colour group.
    symmetric : bool or sequence of bool, optional
        Force colour limits centred on zero (``True``) or a two-tail
        clip (``False``); ``None`` keeps the automatic choice. One
        value, or one per colour group — a difference panel usually
        wants ``True`` so its zero stays the neutral colour.
    zsmooth : {False, "fast", "best"}, optional
        Heatmap interpolation. ``False`` draws hard cells (the honest
        default for coarse grids), ``"best"`` smooths.
    sync : bool, optional
        Link panel axes for synchronous zoom (default True).
    wiggle : bool, optional
        Overlay wiggle traces on gather panels (``wiggle_interval``,
        ``wiggle_scale``, ``wiggle_color``, ``wiggle_fill`` and
        ``wiggle_fill_side`` in ``**kw``).
    wiggle_data : array-like or sequence of array-like, optional
        Draw the wiggle overlay from *this* data instead of the panel
        itself — one array shared by every panel, or one per panel.
        Combined with ``wiggle=True`` this gives the image-plus-wiggle
        comparison: one dataset as variable density, the other as
        filled traces on the same axes, sharing one amplitude scale.
    aspect : float or "free", optional
        y/x scale lock; defaults to 1.0 for model spaces (isometric
        grid) and unlocked otherwise. ``"free"`` releases the lock a
        model grid would otherwise get.
    acquisition : Acquisition, optional
        When given and ``space`` is a model grid, overlay the survey
        geometry on every panel -- receivers as black triangles, sources
        as red stars -- with the legend in the lower-left corner.
        Ignored for gather/generic frames.
    colorbar : bool, optional
        Draw the colour bar(s). Turn it off for a clean figure destined
        for a paper, where the scale is stated in the caption.
    vlines : sequence of float, optional
        Vertical marker positions drawn on every panel — the well
        locations a companion log panel is extracted at, say, so the
        picture and the logs are visibly the same place.
    responsive : bool, optional
        Leave ``width`` unset so the figure fills its container. Use
        this when embedding in a compact panel; the default keeps the
        fixed width that suits notebooks and saved HTML.
    field : str, optional
        Select one field from a multi-field model tensor.
    share_clim : bool or sequence of int, optional
        Colour-axis grouping: ``True`` for one shared colour axis,
        ``False`` for one per panel, or a sequence of group ids such as
        ``[0, 0, 1]`` to give a difference panel its own scale and
        colorbar. Defaults to a per-data choice.
    **kw
        ``xlabel``/``ylabel``,
        ``colorbar_title``,
        ``wiggle_interval`` (5), ``wiggle_scale`` (2.0),
        ``wiggle_color`` ("black"), ``wiggle_fill`` (defaults to
        ``wiggle_color``), ``wiggle_fill_side`` ("positive"),
        ``wiggle_name`` (legend label), ``width``/``height``,
        remaining layout keys.

    Returns
    -------
    go.Figure
        The figure (never shown).

    Examples
    --------
    >>> fig = image(m, space)                              # doctest: +SKIP
    >>> fig = image(d_obs[0, 0], acq.data_space,
    ...             wiggle=True)                           # doctest: +SKIP
    >>> fig = image([m_true, m_init, m_inv], space,
    ...             titles=["true", "init", "inverted"],
    ...             field="vp")                            # doctest: +SKIP
    """
    go = _go()

    panels, def_titles, cbar_titles, share_default = _split_panels(data, space, field)
    # NB: not bool() -- share_clim may be a per-panel grouping such as
    # [0, 0, 1], which is how a difference panel keeps its own colour axis
    if share_clim is _UNSET:
        share_clim = share_default
    n = len(panels)
    frame = _frame(space, panels[0].shape)
    for p in panels:
        if p.shape != panels[0].shape:
            raise ValueError(f"panel shapes differ: {p.shape} vs {panels[0].shape}")

    default_cmap = FAMILY_CMAPS["gather" if frame["kind"] == "gather" else "model"]
    panel_titles = (
        _resolve_titles(titles, n)
        if titles is not None
        else (def_titles if n > 1 else [""])
    )

    xlabel = kw.pop("xlabel", frame["xlabel"])
    ylabel = kw.pop("ylabel", frame["ylabel"])
    cbar_override = kw.pop("colorbar_title", None)
    wiggle_interval = int(kw.pop("wiggle_interval", 5))
    wiggle_scale = float(kw.pop("wiggle_scale", 2.0))
    wiggle_color = str(kw.pop("wiggle_color", "black"))
    wiggle_fill = kw.pop("wiggle_fill", None)
    wiggle_fill_side = str(kw.pop("wiggle_fill_side", "positive"))
    wiggle_name = str(kw.pop("wiggle_name", ""))
    width = kw.pop("width", None)
    height = kw.pop("height", None)

    # wiggle overlay source: the panels themselves, one shared array, or
    # one array per panel
    overlays: list[np.ndarray | None] = [None] * n
    if wiggle_data is not None:
        if isinstance(wiggle_data, list | tuple):
            if len(wiggle_data) not in (1, n):
                raise ValueError(
                    f"wiggle_data has {len(wiggle_data)} entries for {n} "
                    "panel(s); pass one array per panel (or a single array)"
                )
            source = [_to_numpy(w).astype(float) for w in wiggle_data]
            overlays = source * n if len(source) == 1 else source
        else:
            overlays = [_to_numpy(wiggle_data).astype(float)] * n
        for i, over in enumerate(overlays):
            if over is not None and over.shape != panels[i].shape:
                raise ValueError(
                    f"wiggle_data panel {i} has shape {over.shape}, "
                    f"expected {panels[i].shape}"
                )

    # -- colour groups ------------------------------------------------------
    # One colour axis per group: panels in the same group share limits and
    # one colorbar, panels in different groups do not. A model beside its
    # difference map is two groups -- same picture, different quantities.
    groups = _clim_groups(share_clim, n)
    n_axes = max(groups) + 1
    group_cmaps = _per_group(cmap, n_axes, "cmap")
    group_clims = _per_group_clim(clim, n_axes)
    group_pclips = _per_group(pclip, n_axes, "pclip")
    group_symmetry = _per_group(symmetric, n_axes, "symmetric")

    limits: list[tuple[float, float]] = []
    scales: list[tuple[str, bool]] = []
    for g in range(n_axes):
        members = [panels[i] for i in range(n) if groups[i] == g]
        stacked = np.concatenate([m.ravel() for m in members])
        limits.append(
            _clim(stacked, group_clims[g], group_pclips[g], group_symmetry[g])
        )
        scales.append(_resolve_cmap(group_cmaps[g], default_cmap))

    fig = _subplots(
        rows=1,
        cols=n,
        subplot_titles=panel_titles if n > 1 else None,
        horizontal_spacing=0.05,
    )

    hover = (
        f"{xlabel}: %{{x:.6g}}<br>{ylabel}: %{{y:.6g}}"
        "<br>value: %{z:.6g}<extra></extra>"
    )
    for i, panel in enumerate(panels):
        caxis = _coloraxis(groups[i])
        z = panel.T if frame["transpose"] else panel
        heatmap: dict[str, Any] = {
            "z": z,
            "x": frame["x"],
            "y": frame["y"],
            "coloraxis": caxis,
            "hovertemplate": hover,
        }
        if zsmooth is not None:
            heatmap["zsmooth"] = zsmooth
        fig.add_trace(go.Heatmap(**heatmap), row=1, col=i + 1)
        if wiggle and frame["kind"] == "gather":
            traces = panel if overlays[i] is None else overlays[i]
            _add_wiggles(
                fig,
                traces,
                frame,
                abs(limits[groups[i]][1]),
                1,
                i + 1,
                wiggle_interval,
                wiggle_scale,
                color=wiggle_color,
                fill=wiggle_fill,
                fill_side=wiggle_fill_side,
                name=wiggle_name,
                legend=bool(wiggle_name) and i == 0,
            )
        if acquisition is not None and frame["kind"] == "model":
            _add_acquisition(fig, acquisition, 1, i + 1, showlegend=(i == 0))

    # -- color axes + stacked colorbars ------------------------------------
    for g in range(n_axes):
        first = groups.index(g)
        title = (
            cbar_override
            if cbar_override is not None
            else (cbar_titles[first] if first < len(cbar_titles) else cbar_titles[0])
        )
        name, reverse = scales[g]
        fig.update_layout(
            {
                _coloraxis(g): {
                    "colorscale": name,
                    "reversescale": reverse,
                    "cmin": limits[g][0],
                    "cmax": limits[g][1],
                    "showscale": bool(colorbar),
                    "colorbar": {
                        "title": title,
                        "thickness": 15,
                        "x": 1.02,
                        "len": 0.9 / n_axes,
                        "y": 1.0 - (g + 0.5) / n_axes,
                        "yanchor": "middle",
                    },
                }
            }
        )

    # -- axes ---------------------------------------------------------------
    for i in range(n):
        fig.update_xaxes(
            title_text=xlabel if i == 0 or n <= 3 else "", row=1, col=i + 1
        )
        fig.update_yaxes(title_text=ylabel if i == 0 else "", row=1, col=i + 1)
        if frame["yrange"] is not None:
            fig.update_yaxes(range=list(frame["yrange"]), row=1, col=i + 1)
        fig.update_xaxes(
            range=[float(frame["x"][0]), float(frame["x"][-1])],
            row=1,
            col=i + 1,
        )

    # -- markers ------------------------------------------------------------
    for position in list(vlines or ()):
        for i in range(n):
            fig.add_vline(
                x=float(position),
                row=1,
                col=i + 1,
                line={"color": "rgba(255,255,255,0.75)", "width": 1.5, "dash": "dash"},
            )

    # -- synchronization ----------------------------------------------------
    # "free" releases the isometric lock a model grid otherwise gets, so a
    # wide, shallow section can fill its card instead of leaving margins.
    if isinstance(aspect, str):
        aspect = None if aspect.lower() == "free" else float(aspect)
    elif aspect is None and frame["kind"] == "model":
        aspect = 1.0
    if sync:
        if frame["kind"] == "gather":
            _sync.link_time(fig)
        else:
            _sync.link_2d(fig, aspect=aspect)
    elif aspect is not None:
        _sync.link_2d(fig, aspect=aspect)

    apply_theme(fig, theme)
    overlay = acquisition is not None and frame["kind"] == "model"
    layout: dict[str, Any] = {
        "title": titles if (n == 1 and isinstance(titles, str)) else None,
        "height": height or 480,
        "margin": {"l": 70, "r": 110, "t": 60, "b": 60},
    }
    if not responsive:
        layout["width"] = width or min(420 * n + 180, 1700)
    elif width is not None:
        layout["width"] = width
    if overlay or (wiggle and wiggle_name):
        layout["showlegend"] = True
        layout["legend"] = {
            "x": 0.08,
            "y": 0.04,
            "xanchor": "left",
            "yanchor": "bottom",
            "bgcolor": "rgba(255, 255, 255, 0.6)",
            "borderwidth": 0,
        }
    fig.update_layout(**{**layout, **kw})
    return fig
