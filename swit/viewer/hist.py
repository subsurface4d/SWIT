"""Histogram family: distributions with basic statistics.

One entry point, :func:`hist`, covering single distributions with
overlaid mean/$\\sigma$/percentile annotations and a before/after comparison
mode (two overlaid histograms with a legend), as used by the loss-
distribution QC figures.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

from swit.viewer._style import _go, _to_numpy, apply_theme

if TYPE_CHECKING:  # pragma: no cover - typing only
    import plotly.graph_objects as go

__all__ = ["hist"]

#: Overlay colors used by ``plot_loss_hist`` comparisons.
_COLORS = ("deepskyblue", "crimson")


def _stats(arr: np.ndarray) -> dict[str, float]:
    return {
        "mean": float(np.nanmean(arr)),
        "std": float(np.nanstd(arr)),
        "p05": float(np.nanpercentile(arr, 5.0)),
        "p95": float(np.nanpercentile(arr, 95.0)),
    }


def _stats_text(name: str, s: dict[str, float]) -> str:
    body = (
        f"mean: {s['mean']:+.3g}<br>std : {s['std']:+.3g}<br>"
        f"p05 : {s['p05']:+.3g}<br>p95 : {s['p95']:+.3g}"
    )
    return f"<b>{name}</b><br><span style='font-family:monospace;'>{body}</span>"


def hist(
    data: Any,
    space: Any = None,
    *,
    titles: Any = None,
    theme: str | None = None,
    bins: int = 50,
    stats: bool = True,
    compare: Any = None,
    **kw: Any,
) -> go.Figure:
    """Plot value distributions with statistics annotations.

    Parameters
    ----------
    data : array-like
        Values (flattened; NaNs ignored). Torch tensors accepted.
    space : VectorSpace, optional
        Used for the default value label (single-field model spaces
        label the x-axis with the field name and unit).
    titles : str or sequence of str, optional
        Single string: figure title. Sequence: legend names for the
        datasets (two entries when ``compare`` is given).
    theme : str, optional
        ``"light"`` (default), ``"dark"``, or a plotly template name.
    bins : int, optional
        Number of bins (default 50).
    stats : bool, optional
        Annotate mean/$\\sigma$/percentiles per dataset (default True).
    compare : array-like, optional
        Second dataset overlaid for before/after comparison.
    **kw
        ``xlabel`` override, ``xlim`` (value range), ``density``
        (default True), ``width``/``height``, remaining layout keys.

    Returns
    -------
    go.Figure
        The figure (never shown).

    Examples
    --------
    >>> fig = hist(residuals, bins=80)                     # doctest: +SKIP
    >>> fig = hist(cc_before, compare=cc_after,
    ...            titles=["before FWI", "after FWI"])     # doctest: +SKIP
    """
    go = _go()

    arrays = [_to_numpy(data).astype(float).ravel()]
    if compare is not None:
        arrays.append(_to_numpy(compare).astype(float).ravel())

    title = None
    names = ["data", "compare"][: len(arrays)]
    if isinstance(titles, str):
        title = titles
    elif titles is not None:
        titles = [str(t) for t in titles]
        if len(titles) != len(arrays):
            raise ValueError(
                f"titles has {len(titles)} entries for {len(arrays)} dataset(s)"
            )
        names = titles

    xlabel = kw.pop("xlabel", None)
    if xlabel is None:
        fields = list(getattr(space, "fields", ()) or ())
        if len(fields) == 1:
            units = list(getattr(space, "units", ()) or ())
            unit = units[0] if units else ""
            xlabel = f"{fields[0]} ({unit})" if unit else fields[0]
        else:
            xlabel = "value"

    xlim = kw.pop("xlim", None)
    density = bool(kw.pop("density", True))
    width = kw.pop("width", None)
    height = kw.pop("height", None)

    fig = go.Figure()
    for i, (arr, name) in enumerate(zip(arrays, names, strict=False)):
        arr = arr[np.isfinite(arr)]
        trace = go.Histogram(
            x=arr,
            name=name,
            nbinsx=int(bins),
            opacity=0.7 if len(arrays) > 1 else 0.9,
            marker_color=_COLORS[i % len(_COLORS)],
            histnorm="probability density" if density else "",
        )
        fig.add_trace(trace)
        if stats and arr.size:
            fig.add_annotation(
                text=_stats_text(name, _stats(arr)),
                xref="paper",
                yref="paper",
                x=1.0,
                y=1.0 - 0.45 * i,
                showarrow=False,
                align="left",
                bordercolor="black",
                borderwidth=1,
                bgcolor="rgba(255,255,255,0.75)",
                font={"size": 11},
            )

    fig.update_layout(barmode="overlay")
    fig.update_xaxes(title_text=xlabel, range=xlim)
    fig.update_yaxes(title_text="density" if density else "count")

    apply_theme(fig, theme)
    fig.update_layout(
        title=title,
        width=width,
        height=height or 450,
        showlegend=len(arrays) > 1,
        legend={"x": 0.02, "y": 0.98},
        margin={"l": 70, "r": 120 if stats else 40, "t": 60, "b": 60},
        **kw,
    )
    return fig
