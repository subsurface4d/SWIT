"""Subplot/scene synchronization utilities.

The synchronization recipes applied by ``sync=True`` in the plot
families:

- :func:`link_2d` — ``matches='x'/'y'`` across all panels plus
  ``scaleanchor``/``constrain='domain'`` aspect locking (model grids).
- :func:`link_slices` — role-based cross-view matching for orthogonal
  slice grids (all panels showing physical *x* share one axis, all
  depth axes share one, all *y* axes share one — including the
  cross-view pairing of a map view's y-axis with a front view's
  x-axis) plus dotted crosshair shapes.
- :func:`link_3d` — identical ``scene.camera`` eye on every scene plus
  ``uirevision='constant'`` (shared initial view; plotly's limit for
  true 3-D linking).
- :func:`link_time` — matched trace axes and one shared, downward time
  axis for gather-comparison panels.

All functions mutate ``fig`` in place and return it; none imports
plotly (they only touch the figure object handed in).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:  # pragma: no cover - typing only
    import plotly.graph_objects as go

__all__ = ["link_2d", "link_3d", "link_slices", "link_time"]

#: Crosshair line style used by :func:`link_slices`.
CROSSHAIR_LINE: dict[str, Any] = {"color": "black", "dash": "dot", "width": 1.5}


def link_2d(fig: go.Figure, *, aspect: float | None = None) -> go.Figure:
    """Link all 2-D panels for synchronous pan/zoom; optionally lock aspect.

    Every x-axis gets
    ``matches='x'`` and every y-axis ``matches='y'`` (the first panel is
    the anchor), both with ``constrain='domain'``; when ``aspect`` is
    given each y-axis additionally gets ``scaleanchor='x'`` with
    ``scaleratio=aspect`` (1.0 = isometric model grid).

    Parameters
    ----------
    fig : go.Figure
        Figure whose cartesian panels share one coordinate frame.
    aspect : float, optional
        Vertical exaggeration for the y/x scale lock; ``None`` links
        panning/zooming only (gathers, generic images).

    Returns
    -------
    go.Figure
        ``fig``, mutated in place.
    """
    fig.update_xaxes(constrain="domain")
    fig.update_yaxes(constrain="domain")
    seen_x = False
    for ax in fig.select_xaxes():
        if seen_x:
            ax.matches = "x"
        seen_x = True
    seen_y = False
    for ax in fig.select_yaxes():
        if seen_y:
            ax.matches = "y"
        if aspect is not None:
            ax.scaleanchor = "x"
            ax.scaleratio = float(aspect)
        seen_y = True
    return fig


def link_slices(
    fig: go.Figure,
    roles: dict[tuple[int, int], tuple[str, str]],
    *,
    positions: dict[str, float] | None = None,
    extents: dict[str, tuple[float, float]] | None = None,
    line: dict[str, Any] | None = None,
) -> go.Figure:
    """Cross-view axis locking + crosshairs for orthogonal slice grids.

    Every subplot axis is
    assigned a physical *role* (``"x"``, ``"y"`` or ``"z"``), and all
    axes sharing a role are ``matches``-linked to the first axis that
    carries it. In the canonical layout this yields the pairing
    (panels showing physical x ↔ the map view's x-axis; depth panels ↔
    one shared depth axis; physical-y axes ↔ the map view's y-axis,
    which cross-links the map view's *y*-axis with the front view's
    *x*-axis). Dotted crosshair shapes mark the slice positions.

    Parameters
    ----------
    fig : go.Figure
        Figure built with ``make_subplots`` on a full regular grid.
    roles : dict
        ``{(row, col): (x_role, y_role)}`` giving the physical role of
        each panel's axes. Rows/cols are 1-based.
    positions : dict, optional
        ``{role: coordinate}`` slice positions; when given (with
        ``extents``) crosshair lines are drawn in every panel.
    extents : dict, optional
        ``{role: (lo, hi)}`` physical extent per role, used as the
        crosshair line span.
    line : dict, optional
        Shape line style override (default :data:`CROSSHAIR_LINE`).

    Returns
    -------
    go.Figure
        ``fig``, mutated in place.
    """
    if not roles:
        return fig
    ncols = max(c for _, c in roles)

    def axis_id(row: int, col: int) -> int:
        return (row - 1) * ncols + col

    # First axis carrying each role becomes the matches anchor.
    anchors: dict[str, str] = {}
    for row, col in sorted(roles):
        x_role, y_role = roles[(row, col)]
        k = axis_id(row, col)
        anchors.setdefault(x_role, f"x{k}" if k > 1 else "x")
        anchors.setdefault(y_role, f"y{k}" if k > 1 else "y")

    for (row, col), (x_role, y_role) in roles.items():
        k = axis_id(row, col)
        this_x = f"x{k}" if k > 1 else "x"
        this_y = f"y{k}" if k > 1 else "y"
        if anchors[x_role] != this_x:
            fig.update_xaxes(matches=anchors[x_role], row=row, col=col)
        if anchors[y_role] != this_y:
            fig.update_yaxes(matches=anchors[y_role], row=row, col=col)

    if positions and extents:
        style = dict(CROSSHAIR_LINE if line is None else line)
        for (row, col), (x_role, y_role) in roles.items():
            pos_x = positions.get(x_role)
            pos_y = positions.get(y_role)
            span_x = extents.get(x_role)
            span_y = extents.get(y_role)
            if pos_x is not None and span_y is not None:
                fig.add_shape(
                    type="line",
                    x0=pos_x,
                    x1=pos_x,
                    y0=span_y[0],
                    y1=span_y[1],
                    line=style,
                    row=row,
                    col=col,
                )
            if pos_y is not None and span_x is not None:
                fig.add_shape(
                    type="line",
                    x0=span_x[0],
                    x1=span_x[1],
                    y0=pos_y,
                    y1=pos_y,
                    line=style,
                    row=row,
                    col=col,
                )
    return fig


def link_3d(fig: go.Figure, *, camera: dict[str, Any] | None = None) -> go.Figure:
    """Share the camera across all 3-D scenes and pin UI state.

    Every ``scene`` in the
    layout gets the same ``camera`` (default eye ``(1.7, 1.7, 1.7)``)
    and the figure gets ``uirevision='constant'`` so the view survives
    updates. Plotly cannot hard-link 3-D cameras interactively; a shared
    initial view is the documented limit.

    Parameters
    ----------
    fig : go.Figure
        Figure containing one or more ``scene`` subplots.
    camera : dict, optional
        Plotly camera dict override.

    Returns
    -------
    go.Figure
        ``fig``, mutated in place.
    """
    cam = camera or {"eye": {"x": 1.7, "y": 1.7, "z": 1.7}}
    for key in fig.layout:
        if key.startswith("scene"):
            fig.layout[key].camera = cam
    fig.update_layout(uirevision="constant")
    return fig


def link_time(fig: go.Figure) -> go.Figure:
    """Match trace axes and share one time axis across gather panels.

    All x-axes (trace or
    receiver) get ``matches='x'`` and all y-axes (time, drawn downward
    by the image family) get ``matches='y'``, so zooming one gather
    zooms every panel identically.

    Parameters
    ----------
    fig : go.Figure
        Gather-comparison figure (panels share receiver/time frames).

    Returns
    -------
    go.Figure
        ``fig``, mutated in place.
    """
    seen_x = False
    for ax in fig.select_xaxes():
        if seen_x:
            ax.matches = "x"
        seen_x = True
    seen_y = False
    for ax in fig.select_yaxes():
        if seen_y:
            ax.matches = "y"
        seen_y = True
    return fig
