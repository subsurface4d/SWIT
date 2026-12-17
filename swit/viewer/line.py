"""Line family: curves, misfit histories, well logs, wavelets.

One entry point, :func:`line`, covering 1-D curves ``(n,)`` and curve
stacks ``(n_curves, n)`` with shared or per-curve axes, a ``log_y``
convenience for misfit histories, and a ``vertical`` depth-profile mode
for well logs.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

import numpy as np

from swit.viewer._style import (
    _axis_label,
    _go,
    _resolve_titles,
    _subplots,
    _to_numpy,
    apply_theme,
)

if TYPE_CHECKING:  # pragma: no cover - typing only
    import plotly.graph_objects as go

__all__ = ["line"]


def _as_curves(data: Any) -> list[np.ndarray]:
    """Normalize input to a list of 1-D float arrays."""
    if isinstance(data, list | tuple):
        if len(data) == 0:
            raise ValueError("line expects (n,) or (n_curves, n) data, got []")
        if not np.isscalar(data[0]):
            return [_to_numpy(d).astype(float).ravel() for d in data]
    arr = _to_numpy(data).astype(float)
    if arr.ndim == 1:
        return [arr]
    if arr.ndim == 2:
        return [arr[i] for i in range(arr.shape[0])]
    raise ValueError(f"line expects (n,) or (n_curves, n) data, got shape {arr.shape}")


def line(
    data: Any,
    space: Any = None,
    *,
    titles: Any = None,
    theme: str | None = None,
    x: Any = None,
    labels: Sequence[str] | None = None,
    log_y: bool = False,
    shared: bool = True,
    vertical: bool = False,
    **kw: Any,
) -> go.Figure:
    """Plot 1-D curves: misfit histories, wavelets, logs, profiles.

    Parameters
    ----------
    data : array-like or sequence of array-like
        One curve ``(n,)``, a stack ``(n_curves, n)``, or a sequence of
        1-D arrays (may differ in length). Torch tensors accepted.
    space : VectorSpace, optional
        Axis metadata; the last axis provides coordinates and the
        x-axis label.
    titles : str or sequence of str, optional
        Figure title (``shared=True``) or per-panel titles
        (``shared=False``). The one ``titles`` argument.
    theme : str, optional
        ``"light"`` (default), ``"dark"``, or a plotly template name.
    x : array-like, optional
        Explicit coordinates for all curves (overrides ``space``).
    labels : sequence of str, optional
        Legend name per curve (default ``curve i`` for multi-curve).
    log_y : bool, optional
        Log-scale value axis — the misfit-history convenience.
    shared : bool, optional
        Overlay all curves in one axes (default) or draw one panel per
        curve in a column (per-curve axes) when ``False``.
    vertical : bool, optional
        Depth-profile mode: values on the x-axis, coordinates on a
        downward y-axis (well logs).
    **kw
        ``xlabel``/``ylabel`` overrides, ``width``/``height``, and any
        remaining plotly ``layout`` keys.

    Returns
    -------
    go.Figure
        The figure (never shown; call ``.show()`` yourself).

    Examples
    --------
    >>> fig = line(J_history, log_y=True, titles="Convergence")
    ... # doctest: +SKIP
    >>> fig = line(wavelets, x=t, labels=["5 Hz", "10 Hz"])  # doctest: +SKIP
    """
    curves = _as_curves(data)
    n = len(curves)

    axis_meta = None
    if space is not None:
        axes = getattr(space, "axes", ()) or ()
        axis_meta = axes[-1] if axes else None
    if x is not None:
        x = _to_numpy(x).astype(float).ravel()

    def coords_for(curve: np.ndarray) -> np.ndarray:
        if x is not None and len(x) == len(curve):
            return x
        if axis_meta is not None and getattr(axis_meta, "n", -1) == len(curve):
            return np.asarray(axis_meta.coords, dtype=np.float64)
        return np.arange(len(curve), dtype=np.float64)

    coord_label = _axis_label(axis_meta, "index" if x is None else "x")
    xlabel = kw.pop("xlabel", None)
    ylabel = kw.pop("ylabel", None)
    if vertical:
        xlabel = "value" if xlabel is None else xlabel
        ylabel = coord_label if ylabel is None else ylabel
    else:
        xlabel = coord_label if xlabel is None else xlabel
        ylabel = "value" if ylabel is None else ylabel

    if labels is None:
        labels = [f"curve {i}" for i in range(n)]
    elif len(labels) != n:
        raise ValueError(f"labels has {len(labels)} entries for {n} curve(s)")

    width = kw.pop("width", None)
    height = kw.pop("height", None)

    go = _go()
    if shared:
        fig = go.Figure()
        title = None
        if isinstance(titles, str):
            title = titles
        elif titles is not None:
            raise ValueError("shared=True takes a single string title")
        rowcols = [(None, None)] * n
    else:
        panel_titles = _resolve_titles(titles, n, default="curve")
        fig = _subplots(
            rows=n,
            cols=1,
            shared_xaxes=not vertical,
            subplot_titles=panel_titles,
            vertical_spacing=0.08,
        )
        title = None
        rowcols = [(i + 1, 1) for i in range(n)]

    for curve, name, (row, col) in zip(curves, labels, rowcols, strict=False):
        c = coords_for(curve)
        trace = go.Scatter(
            x=curve if vertical else c,
            y=c if vertical else curve,
            mode="lines",
            name=str(name),
            showlegend=shared and n > 1,
        )
        if row is None:
            fig.add_trace(trace)
        else:
            fig.add_trace(trace, row=row, col=col)

    fig.update_xaxes(title_text=xlabel)
    fig.update_yaxes(title_text=ylabel)
    if vertical:
        fig.update_yaxes(autorange="reversed")
        if log_y:
            fig.update_xaxes(type="log")
    elif log_y:
        fig.update_yaxes(type="log")

    apply_theme(fig, theme)
    fig.update_layout(
        title=title,
        width=width,
        height=height or (300 * n + 100 if not shared else 450),
        margin={"l": 70, "r": 40, "t": 60, "b": 60},
        **kw,
    )
    return fig
