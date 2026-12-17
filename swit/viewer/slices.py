"""Slices family: orthogonal slice grid of a 3-D volume.

One entry point, :func:`slices`, drawing the classic three-view grid —
map view (y–x at the z slice), side view (z–x at the y slice) and front
view (z–y at the x slice) — with crosshairs and cross-view axis locking
via :func:`swit.viewer.sync.link_slices`.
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
    _go,
    _is_model_space,
    _resolve_cmap,
    _select_volume,
    _subplots,
    apply_theme,
)

if TYPE_CHECKING:  # pragma: no cover - typing only
    import plotly.graph_objects as go

__all__ = ["slices"]

#: Panel roles of the canonical 2x2 grid, consumed by sync.link_slices.
_ROLES: dict[tuple[int, int], tuple[str, str]] = {
    (1, 1): ("x", "y"),  # map view
    (2, 1): ("x", "z"),  # side view
    (2, 2): ("y", "z"),  # front view
}


def slices(
    data: Any,
    space: Any = None,
    *,
    titles: Any = None,
    theme: str | None = None,
    cmap: str | None = None,
    clim: tuple[float, float] | None = None,
    pclip: float = DEFAULT_PCLIP,
    sync: bool = True,
    x: float | None = None,
    y: float | None = None,
    z: float | None = None,
    responsive: bool = False,
    **kw: Any,
) -> go.Figure:
    """Orthogonal slice grid of a 3-D volume with crosshairs.

    Parameters
    ----------
    data : array-like
        Volume ``(nz, ny, nx)`` or model tensor ``(nfields, nz, ny,
        nx)`` (select with ``field=...`` for multi-field spaces).
    space : ModelSpace, optional
        3-D grid metadata: coordinates, labels, units.
    titles : str, optional
        Figure title (default names the slice positions).
    theme : str, optional
        ``"light"`` (default), ``"dark"``, or a plotly template name.
    cmap : str, optional
        Colorscale (default ``Viridis``; ``"Name_r"`` reverses; family
        aliases accepted).
    clim : (float, float), optional
        Explicit color limits.
    pclip : float, optional
        Percentile clip (default 99.0).
    sync : bool, optional
        Cross-view axis locking + crosshairs via
        :func:`swit.viewer.sync.link_slices` (default True).
    x, y, z : float, optional
        Physical slice positions (default: domain centers).
    responsive : bool, optional
        Leave ``width`` unset so the figure fills its container.
    **kw
        ``field``, ``colorbar_title``, ``width``/``height``, remaining
        layout keys.

    Returns
    -------
    go.Figure
        The figure (never shown).

    Examples
    --------
    >>> fig = slices(m, space, x=2500.0, z=800.0)  # doctest: +SKIP
    """
    go = _go()

    field = kw.pop("field", None)
    vol, field_name = _select_volume(data, space, field)
    nz, ny, nx = vol.shape

    if space is not None and _is_model_space(space):
        spatial = list(space.spatial_axes)
        if len(spatial) != 3:
            raise ValueError("slices needs a 3-D model space; use image() for 2-D")
        z_axm, y_axm, x_axm = spatial
    else:
        z_axm = y_axm = x_axm = None
    z_ax = _axis_coords(z_axm, nz)
    y_ax = _axis_coords(y_axm, ny)
    x_ax = _axis_coords(x_axm, nx)
    xlab = _axis_label(x_axm, "x")
    ylab = _axis_label(y_axm, "y")
    zlab = _axis_label(z_axm, "z")

    px = float(x_ax.mean() if x is None else x)
    py = float(y_ax.mean() if y is None else y)
    pz = float(z_ax.mean() if z is None else z)
    ix = int(np.abs(x_ax - px).argmin())
    iy = int(np.abs(y_ax - py).argmin())
    iz = int(np.abs(z_ax - pz).argmin())

    vmin, vmax = _clim(vol, clim, pclip)
    cs_name, cs_reverse = _resolve_cmap(cmap, FAMILY_CMAPS["model"])

    fig = _subplots_grid()
    hover = "%{x:.6g}, %{y:.6g}<br>value: %{z:.6g}<extra></extra>"
    common = {"coloraxis": "coloraxis", "hovertemplate": hover}
    fig.add_trace(go.Heatmap(z=vol[iz, :, :], x=x_ax, y=y_ax, **common), row=1, col=1)
    fig.add_trace(go.Heatmap(z=vol[:, iy, :], x=x_ax, y=z_ax, **common), row=2, col=1)
    fig.add_trace(go.Heatmap(z=vol[:, :, ix], x=y_ax, y=z_ax, **common), row=2, col=2)

    xlim = (float(x_ax[0]), float(x_ax[-1]))
    ylim = (float(y_ax[0]), float(y_ax[-1]))
    zlim = (float(z_ax[0]), float(z_ax[-1]))

    # map view: x across, y up
    fig.update_xaxes(range=list(xlim), showticklabels=False, row=1, col=1)
    fig.update_yaxes(range=list(ylim), title_text=ylab, row=1, col=1)
    # side view: x across, depth downward
    fig.update_xaxes(range=list(xlim), title_text=xlab, row=2, col=1)
    fig.update_yaxes(range=[zlim[1], zlim[0]], title_text=zlab, row=2, col=1)
    # front view: y across, depth downward
    fig.update_xaxes(range=list(ylim), title_text=ylab, row=2, col=2)
    fig.update_yaxes(range=[zlim[1], zlim[0]], showticklabels=False, row=2, col=2)
    # unused top-right cell
    fig.update_xaxes(visible=False, row=1, col=2)
    fig.update_yaxes(visible=False, row=1, col=2)

    if sync:
        _sync.link_slices(
            fig,
            _ROLES,
            positions={"x": px, "y": py, "z": pz},
            extents={"x": xlim, "y": ylim, "z": zlim},
        )

    unit = _field_unit(space, field_name)
    cbar_title = kw.pop(
        "colorbar_title",
        f"{field_name} ({unit})" if unit else field_name,
    )
    fig.update_layout(
        coloraxis={
            "colorscale": cs_name,
            "reversescale": cs_reverse,
            "cmin": vmin,
            "cmax": vmax,
            "colorbar": {"title": cbar_title, "thickness": 15, "x": 1.02, "len": 0.85},
        }
    )

    if titles is None:
        titles = (
            f"slices @ {xlab.split(' ')[0]}={px:g}, "
            f"{ylab.split(' ')[0]}={py:g}, {zlab.split(' ')[0]}={pz:g}"
        )
    elif not isinstance(titles, str):
        raise ValueError("slices takes a single string title")

    apply_theme(fig, theme)
    layout: dict[str, Any] = {
        "title": titles,
        "height": kw.pop("height", 780),
        "margin": {"l": 70, "r": 110, "t": 70, "b": 60},
    }
    width = kw.pop("width", None)
    if not responsive:
        layout["width"] = width or 900
    elif width is not None:
        layout["width"] = width
    fig.update_layout(**layout, **kw)
    return fig


def _subplots_grid() -> Any:
    """The canonical 2x2 slice grid (map / side / front + empty cell)."""
    return _subplots(
        rows=2,
        cols=2,
        subplot_titles=["map view", "", "side view", "front view"],
        horizontal_spacing=0.06,
        vertical_spacing=0.08,
        column_widths=[0.55, 0.45],
        row_heights=[0.42, 0.58],
    )
