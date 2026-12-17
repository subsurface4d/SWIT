"""Scatter family: 2-D crossplots.

One entry point, :func:`scatter`, covering crossplots (e.g. Vp/Vs vs
Ip) with color-by-third-variable, density shading for large point
clouds, optional marginal histograms, and multiple overlaid series
(used by the acquisition preset).
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

import numpy as np

from swit.viewer._style import (
    FAMILY_CMAPS,
    _go,
    _subplots,
    _to_numpy,
    apply_theme,
)

if TYPE_CHECKING:  # pragma: no cover - typing only
    import plotly.graph_objects as go

__all__ = ["scatter"]


def _as_series(x: Any) -> list[np.ndarray]:
    if isinstance(x, list | tuple):
        if len(x) == 0:
            raise ValueError("scatter expects non-empty x/y data")
        if not np.isscalar(x[0]):
            return [_to_numpy(s).astype(float).ravel() for s in x]
    return [_to_numpy(x).astype(float).ravel()]


def _per_series(value: Any, nser: int, what: str) -> list[Any]:
    """Normalize a per-series marker-style argument to a length-``nser`` list.

    ``None`` becomes all-``None``; a list/tuple must already hold one entry
    per series; anything else (a single scalar or a per-point array) applies
    to every series. Entries may themselves be scalars or per-point arrays,
    so this never tests an entry for truthiness (which would raise on arrays).
    """
    if value is None:
        return [None] * nser
    if isinstance(value, list | tuple):
        if len(value) != nser:
            raise ValueError(f"{what} has {len(value)} entries for {nser} series")
        return list(value)
    return [value] * nser


def scatter(
    x: Any,
    y: Any,
    *,
    color: Any = None,
    titles: Any = None,
    theme: str | None = None,
    density: bool = False,
    marginals: bool = False,
    labels: Sequence[str] | None = None,
    **kw: Any,
) -> go.Figure:
    """Crossplot ``y`` against ``x``.

    Parameters
    ----------
    x, y : array-like or sequence of array-like
        Point coordinates (flattened). A sequence of arrays draws one
        series per entry (shared axes, legend).
    color : array-like, optional
        Third variable coloring the markers (adds a colorbar). Only for
        a single series.
    titles : str, optional
        Figure title.
    theme : str, optional
        ``"light"`` (default), ``"dark"``, or a plotly template name.
    density : bool, optional
        Density shading (2-D histogram) instead of markers — for large
        point clouds. Single series only.
    marginals : bool, optional
        Attach marginal histograms on the top and right.
    labels : sequence of str, optional
        Legend name per series.
    **kw
        ``xlabel``/``ylabel``, ``cmap`` (default Viridis),
        ``colorbar_title``, ``symbols``/``colors``/``sizes`` per-series
        marker style lists, ``width``/``height``, remaining layout keys.

    Returns
    -------
    go.Figure
        The figure (never shown).

    Examples
    --------
    >>> fig = scatter(vp, vs, color=ip, xlabel="Vp (m/s)",
    ...               ylabel="Vs (m/s)")                    # doctest: +SKIP
    >>> fig = scatter(vp, vs, density=True, marginals=True)  # doctest: +SKIP
    """
    go = _go()

    if titles is not None and not isinstance(titles, str):
        raise ValueError("scatter titles must be a string (the figure title)")

    xs, ys = _as_series(x), _as_series(y)
    if len(xs) != len(ys):
        raise ValueError(f"x has {len(xs)} series, y has {len(ys)}")
    nser = len(xs)
    if nser > 1 and (color is not None or density):
        raise ValueError("color/density need a single x/y series")

    if labels is None:
        labels = [f"series {i}" for i in range(nser)]
    elif len(labels) != nser:
        raise ValueError(f"labels has {len(labels)} entries for {nser} series")

    xlabel = kw.pop("xlabel", "x")
    ylabel = kw.pop("ylabel", "y")
    cmap = kw.pop("cmap", None) or FAMILY_CMAPS["model"]
    cbar_title = kw.pop("colorbar_title", "")
    symbols = _per_series(kw.pop("symbols", None), nser, "symbols")
    mcolors = _per_series(kw.pop("colors", None), nser, "colors")
    sizes = _per_series(kw.pop("sizes", None), nser, "sizes")
    width = kw.pop("width", None)
    height = kw.pop("height", None)

    if marginals:
        fig = _subplots(
            rows=2,
            cols=2,
            column_widths=[0.8, 0.2],
            row_heights=[0.2, 0.8],
            shared_xaxes=True,
            shared_yaxes=True,
            horizontal_spacing=0.02,
            vertical_spacing=0.02,
        )
        main = {"row": 2, "col": 1}
    else:
        fig = go.Figure()
        main: dict[str, int] = {}

    for i in range(nser):
        xi, yi = xs[i], ys[i]
        if density:
            trace = go.Histogram2d(
                x=xi,
                y=yi,
                colorscale=cmap,
                colorbar={"title": "count", "thickness": 15},
            )
        else:
            size_i = sizes[i]
            marker: dict[str, Any] = {
                "size": 5 if size_i is None else size_i,
                "opacity": 0.7,
            }
            if symbols[i] is not None:
                marker["symbol"] = symbols[i]
            if mcolors[i] is not None:
                marker["color"] = mcolors[i]
            if color is not None:
                marker.update(
                    color=_to_numpy(color).astype(float).ravel(),
                    colorscale=cmap,
                    showscale=True,
                    colorbar={"title": cbar_title, "thickness": 15},
                )
            trace = go.Scatter(
                x=xi,
                y=yi,
                mode="markers",
                marker=marker,
                name=str(labels[i]),
                showlegend=nser > 1,
            )
        fig.add_trace(trace, **main)

    if marginals:
        for i in range(nser):
            mc = mcolors[i]
            common = {
                "marker_color": mc if isinstance(mc, str) else None,
                "opacity": 0.7,
                "showlegend": False,
            }
            fig.add_trace(go.Histogram(x=xs[i], **common), row=1, col=1)
            fig.add_trace(go.Histogram(y=ys[i], **common), row=2, col=2)
        fig.update_layout(barmode="overlay")
        fig.update_xaxes(title_text=xlabel, row=2, col=1)
        fig.update_yaxes(title_text=ylabel, row=2, col=1)
        fig.update_xaxes(showticklabels=False, row=1, col=1)
        fig.update_yaxes(showticklabels=False, row=2, col=2)
    else:
        fig.update_xaxes(title_text=xlabel)
        fig.update_yaxes(title_text=ylabel)

    apply_theme(fig, theme)
    fig.update_layout(
        title=titles,
        width=width,
        height=height or 500,
        margin={"l": 70, "r": 60, "t": 60, "b": 60},
        **kw,
    )
    return fig
