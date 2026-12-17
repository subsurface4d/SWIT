"""FWI presets composed from the plot families.

Every preset builds on the six family functions (:mod:`line`,
:mod:`hist`, :mod:`scatter`, :mod:`image`, :mod:`slices`,
:mod:`volume`) plus :mod:`sync`; no preset constructs plotly figures
from scratch beyond layout composition. All presets return a
``go.Figure`` and never call ``fig.show()``.

Contents: ``plot_model``, ``plot_data``, ``plot_data_comparison``,
``plot_loss_curve``, ``plot_loss_hist``, ``plot_loss_map``,
``plot_acquisition``, ``plot_wavelet``,
``plot_well``, ``plot_posterior_maps``, and the animation variants
``animate_models`` / ``animate_data`` (plotly frames).
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

import numpy as np

from swit.viewer import sync as _sync
from swit.viewer._style import (
    DEFAULT_PCLIP,
    _clim,
    _find_axis,
    _go,
    _is_data_space,
    _subplots,
    _to_numpy,
    apply_theme,
)
from swit.viewer.hist import hist
from swit.viewer.image import _split_panels, image
from swit.viewer.line import line
from swit.viewer.scatter import scatter
from swit.viewer.slices import slices

if TYPE_CHECKING:  # pragma: no cover - typing only
    import plotly.graph_objects as go

__all__ = [
    "DATA_MODES",
    "RESIDUAL_METRICS",
    "animate_data",
    "animate_models",
    "plot_acquisition",
    "plot_data",
    "plot_data_comparison",
    "plot_data_spectrum",
    "plot_loss_curve",
    "plot_loss_hist",
    "plot_loss_map",
    "plot_model",
    "plot_posterior_maps",
    "plot_wavelet",
    "plot_well",
    "residual_field",
]

#: Comparison layouts offered by :func:`plot_data_comparison`, in menu
#: order: canonical name -> one-line description.
DATA_MODES: dict[str, str] = {
    "OBS|SYN": "observed and synthetic side by side",
    "overlay": "one dataset as an image, the other as filled wiggles",
    "interleave": "alternating trace blocks, plus the residual",
    "RES": "observed, synthetic and the residual",
}

#: Residual images, keyed by the misfit family whose residual they show.
#:
#: ``unit_match`` says whether the residual carries the same units as the
#: data, and can therefore share one colour scale with the OBS/SYN
#: panels. ``reason`` is non-empty for misfits whose residual is simply
#: not an image: no residual panel is drawn and the reason is annotated
#: on the figure, rather than inventing a picture that would mislead.
RESIDUAL_METRICS: dict[str, dict[str, Any]] = {
    "difference": {
        "label": "difference — SYN − OBS (L2, L1)",
        "unit_match": True,
        "reason": None,
    },
    "normalized": {
        "label": "normalized difference (global correlation)",
        "unit_match": False,
        "reason": None,
    },
    "envelope": {
        "label": "envelope difference (envelope misfit)",
        "unit_match": True,
        "reason": None,
    },
    "phase": {
        "label": "instantaneous phase difference (phase misfit)",
        "unit_match": False,
        "reason": None,
    },
    "traveltime": {
        "label": "cross-correlation traveltime (CC)",
        "unit_match": False,
        "reason": (
            "the cross-correlation misfit reduces each trace pair to a "
            "single time shift, so its residual is a curve over traces, "
            "not an image"
        ),
    },
    "transport": {
        "label": "optimal transport (W2)",
        "unit_match": False,
        "reason": (
            "transport misfits compare distributions through a coupling "
            "between samples; there is no pointwise residual to draw"
        ),
    },
    "double_difference": {
        "label": "double difference",
        "unit_match": True,
        "reason": (
            "the double-difference misfit is defined over receiver pairs "
            "and two vintages, which one OBS/SYN gather pair does not "
            "provide"
        ),
    },
}


# ---------------------------------------------------------------------------
# composition helper (layout-level only)
# ---------------------------------------------------------------------------
def _hstack(
    figs: Sequence[Any],
    subplot_titles: Sequence[str],
    *,
    theme: str | None = None,
    shared_y: bool = False,
    **layout: Any,
) -> Any:
    """Compose single-axes family figures side by side (traces copied)."""
    fig = _subplots(
        rows=1,
        cols=len(figs),
        subplot_titles=list(subplot_titles),
        shared_yaxes=shared_y,
        horizontal_spacing=0.07,
    )
    for i, src in enumerate(figs):
        for tr in src.data:
            if i > 0:
                tr.update(showlegend=False)
            fig.add_trace(tr, row=1, col=i + 1)
        xa, ya = src.layout.xaxis, src.layout.yaxis
        fig.update_xaxes(
            title_text=xa.title.text,
            type=xa.type,
            range=xa.range,
            row=1,
            col=i + 1,
        )
        fig.update_yaxes(
            title_text=None if (shared_y and i > 0) else ya.title.text,
            type=ya.type,
            range=ya.range,
            autorange=ya.autorange,
            row=1,
            col=i + 1,
        )
    apply_theme(fig, theme)
    fig.update_layout(margin={"l": 70, "r": 40, "t": 60, "b": 60}, **layout)
    return fig


def _select_component(arr: np.ndarray, space: Any, comp: int | str) -> np.ndarray:
    """Select one component from a 4-D data array's leading axis.

    ``comp`` is a component name (resolved against ``space.components``)
    or a positional index.
    """
    comps = list(getattr(space, "components", ()) or ())
    ic = comps.index(comp) if isinstance(comp, str) else int(comp)
    return arr[ic]


def _gather_2d(d: Any, space: Any, comp: Any, isrc: int) -> np.ndarray:
    """Extract one (nrec, nt) gather from 2-D/3-D/4-D input."""
    arr = _to_numpy(d).astype(float)
    if arr.ndim == 4:
        arr = _select_component(arr, space, comp)
    if arr.ndim == 3:
        arr = arr[int(isrc)]
    if arr.ndim != 2:
        raise ValueError(f"cannot extract a 2-D gather from shape {arr.shape}")
    return arr


# ---------------------------------------------------------------------------
# residuals (one per misfit family; see RESIDUAL_METRICS)
# ---------------------------------------------------------------------------
def _analytic(x: np.ndarray) -> np.ndarray:
    """Analytic signal along the last (time) axis, via the FFT.

    The standard one-sided-spectrum construction, written out rather
    than imported so the viewer keeps its numpy-plus-plotly dependency
    footprint.
    """
    n = x.shape[-1]
    if n == 0:
        return x.astype(complex)
    spectrum = np.fft.fft(x, axis=-1)
    weight = np.zeros(n)
    weight[0] = 1.0
    if n % 2 == 0:
        weight[n // 2] = 1.0
        weight[1 : n // 2] = 2.0
    else:
        weight[1 : (n + 1) // 2] = 2.0
    return np.fft.ifft(spectrum * weight, axis=-1)


def _unit_traces(arr: np.ndarray) -> np.ndarray:
    """Each trace scaled to unit L2 norm; dead traces stay zero."""
    norm = np.linalg.norm(arr, axis=-1, keepdims=True)
    return np.divide(arr, norm, out=np.zeros_like(arr), where=norm > 0)


def residual_field(
    d_obs: Any, d_syn: Any, metric: str = "difference"
) -> tuple[np.ndarray | None, str | None]:
    """The residual image a given misfit family looks at.

    Parameters
    ----------
    d_obs, d_syn : array-like
        Two gathers of identical shape ``(nrec, nt)``, time last.
    metric : str, optional
        A key of :data:`RESIDUAL_METRICS`.

    Returns
    -------
    (ndarray or None, str or None)
        The residual and ``None``, or ``None`` and the reason this
        misfit has no residual image. Callers should draw the reason
        rather than substituting a different residual.

    Raises
    ------
    ValueError
        If ``metric`` is unknown or the shapes differ.

    Examples
    --------
    >>> res, why = residual_field(obs, syn, "envelope")   # doctest: +SKIP
    >>> res, why = residual_field(obs, syn, "traveltime") # doctest: +SKIP
    >>> why is not None                                   # doctest: +SKIP
    True
    """
    if metric not in RESIDUAL_METRICS:
        raise ValueError(
            f"unknown residual metric {metric!r}; choose one of "
            f"{sorted(RESIDUAL_METRICS)}"
        )
    reason = RESIDUAL_METRICS[metric]["reason"]
    if reason:
        return None, str(reason)

    o = _to_numpy(d_obs).astype(float)
    s = _to_numpy(d_syn).astype(float)
    if o.shape != s.shape:
        raise ValueError(f"shape mismatch: obs {o.shape} vs syn {s.shape}")

    if metric == "difference":
        return s - o, None
    if metric == "normalized":
        return _unit_traces(s) - _unit_traces(o), None
    if metric == "envelope":
        return np.abs(_analytic(s)) - np.abs(_analytic(o)), None
    if metric == "phase":
        delta = np.angle(_analytic(s)) - np.angle(_analytic(o))
        # wrap to (-pi, pi]: a phase residual is only defined modulo 2pi
        return -(np.mod(-delta + np.pi, 2.0 * np.pi) - np.pi), None
    raise ValueError(f"residual metric {metric!r} is listed but not implemented")


# ---------------------------------------------------------------------------
# models
# ---------------------------------------------------------------------------
def plot_model(m: Any, space: Any, **kw: Any) -> go.Figure:
    """Plot a model: 2-D grids via :func:`image`, 3-D via :func:`slices`.

    Parameters
    ----------
    m : array-like or list of array-like
        Model tensor(s) ``(nfields, nz, [ny,] nx)``.
    space : ModelSpace
        Grid metadata (labels, extents, units, fields).
    **kw
        Forwarded to the family (``titles``, ``theme``, ``cmap``,
        ``clim``, ``pclip``, ``sync``, ``field``, ...).

    Returns
    -------
    go.Figure

    Examples
    --------
    >>> fig = plot_model(m, space)                        # doctest: +SKIP
    >>> fig = plot_model([m_true, m_inv], space, field="vp",
    ...                  titles=["true", "inverted"])     # doctest: +SKIP
    """
    ndim = int(getattr(space, "spatial_ndim", 2))
    if ndim == 2:
        return image(m, space, **kw)
    if ndim == 3:
        if isinstance(m, list | tuple):
            raise ValueError("3-D slices draw one volume; pass models one by one")
        return slices(m, space, **kw)
    raise ValueError(f"model space must be 2-D or 3-D, got {ndim}-D")


# ---------------------------------------------------------------------------
# data
# ---------------------------------------------------------------------------
def plot_data(
    d: Any,
    space: Any = None,
    *,
    isrc: int | Sequence[int] = 0,
    comp: int | str = 0,
    titles: Any = None,
    **kw: Any,
) -> go.Figure:
    """Plot shot gathers (a gather grid for several sources).

    Parameters
    ----------
    d : array-like
        Waveform data ``(ncomp, nsrc, nrec, nt)``, ``(nsrc, nrec,
        nt)``, or a single gather ``(nrec, nt)``.
    space : DataSpace, optional
        Time/receiver metadata (downward time axis). Use
        ``acq.data_space``.
    isrc : int or sequence of int, optional
        Source index/indices — a sequence draws one panel per shot.
    comp : int or str, optional
        Component index or name (with ``space.components``).
    titles : str or sequence of str, optional
        Panel titles (default ``shot <i>``).
    **kw
        Forwarded to :func:`image` (``wiggle``, ``pclip``, ``clim``,
        ``cmap``, ``sync``, ``theme``, ...).

    Returns
    -------
    go.Figure

    Examples
    --------
    >>> fig = plot_data(d_obs, acq.data_space, isrc=[0, 4, 8],
    ...                 wiggle=True)                       # doctest: +SKIP
    """
    srcs = [int(isrc)] if np.isscalar(isrc) else [int(s) for s in isrc]
    panels = [_gather_2d(d, space, comp, s) for s in srcs]
    if titles is None and (len(srcs) > 1 or np.ndim(_to_numpy(d)) > 2):
        titles = [f"shot {s}" for s in srcs]
    data = panels if len(panels) > 1 else panels[0]
    kw.setdefault("colorbar_title", "amplitude")
    return image(data, space, titles=titles, **kw)


def plot_data_comparison(
    d_obs: Any,
    d_syn: Any,
    space: Any = None,
    *,
    mode: str = "OBS|SYN",
    isrc: int = 0,
    comp: int | str = 0,
    ntrace_interleave: int = 25,
    pclip: float = DEFAULT_PCLIP,
    normalize: bool = False,
    residual: str = "difference",
    overlay_image: str = "obs",
    labels: Sequence[str] = ("OBS", "SYN"),
    titles: Any = None,
    **kw: Any,
) -> go.Figure:
    """Compare observed and synthetic gathers for one source.

    Panels share colour limits computed from ``d_obs`` so amplitude
    differences stay comparable — except when the residual carries
    different units from the data (see :data:`RESIDUAL_METRICS`), in
    which case every panel gets its own scale and colorbar.

    Parameters
    ----------
    d_obs, d_syn : array-like
        Observed/synthetic data (any shape :func:`plot_data` accepts).
        With free dataset selection these are simply the first and
        second dataset; ``labels`` renames the panels accordingly.
    space : DataSpace, optional
        Time/receiver metadata.
    mode : {"OBS|SYN", "overlay", "interleave", "RES"}, optional
        ``"OBS|SYN"``: two panels side by side. ``"overlay"``: one
        panel, the first dataset as a variable-density image with the
        second drawn over it as filled wiggles — the classic phase and
        alignment check. ``"interleave"``: a zebra panel of alternating
        trace blocks, plus the residual. ``"RES"``: three panels, both
        datasets and the residual. See :data:`DATA_MODES`.
    isrc, comp : optional
        Source index and component selection.
    ntrace_interleave : int, optional
        Trace-block width of the zebra plot (default 25).
    pclip : float, optional
        Percentile clip on ``d_obs`` (default 99.0).
    normalize : bool, optional
        Scale every trace of BOTH datasets to unit L2 norm before
        display (default False). Panels share colour limits taken from
        the observed data, so a raw synthetic that sits orders of
        magnitude off the observed amplitude would otherwise render as
        a flat panel; normalizing puts the two on one scale and makes
        the comparison about phase and shape — the same view the ``gc``
        misfit takes. It changes only the picture, never the residual
        metric, which is computed from the normalized data too.
    residual : str, optional
        Which misfit family's residual to draw in the modes that show
        one; a key of :data:`RESIDUAL_METRICS` (default
        ``"difference"``). Metrics with no residual image drop the
        panel and annotate why.
    overlay_image : {"obs", "syn"}, optional
        In ``"overlay"`` mode, which dataset is the image; the other is
        drawn as wiggles (default: image the observed data).
    labels : sequence of str, optional
        Names for the two datasets (default ``("OBS", "SYN")``).
    titles : sequence of str, optional
        Panel title overrides.
    **kw
        Forwarded to :func:`image` (``cmap``, ``wiggle_color``,
        ``wiggle_interval``, ``responsive``, ``sync``, ``theme``, ...).

    Returns
    -------
    go.Figure

    Examples
    --------
    >>> fig = plot_data_comparison(d_obs, d_syn, acq.data_space,
    ...                            mode="RES", isrc=3)     # doctest: +SKIP
    >>> fig = plot_data_comparison(d_obs, d_syn, acq.data_space,
    ...                            mode="overlay",
    ...                            wiggle_color="crimson") # doctest: +SKIP
    """
    o = _gather_2d(d_obs, space, comp, isrc)
    s = _gather_2d(d_syn, space, comp, isrc)
    if o.shape != s.shape:
        raise ValueError(f"shape mismatch: obs {o.shape} vs syn {s.shape}")
    if normalize:
        o, s = _unit_traces(o), _unit_traces(s)
    clim = kw.pop("clim", None) or _clim(o, None, pclip)
    name_a, name_b = ([*list(labels), "OBS", "SYN"])[:2]

    key = mode.strip().lower()
    if key not in _MODE_ALIASES:
        raise ValueError(f"mode must be one of {list(DATA_MODES)}, got {mode!r}")
    key = _MODE_ALIASES[key]

    res_arr: np.ndarray | None = None
    note: str | None = None
    if key in ("interleave", "res"):
        res_arr, note = residual_field(o, s, residual)

    res_label = f"RES · {residual}" if residual != "difference" else "RES"
    same_units = bool(RESIDUAL_METRICS[residual]["unit_match"])
    wiggle_data = None

    if key == "obs|syn":
        panels, names = [o, s], [name_a, name_b]
    elif key == "overlay":
        image_first = str(overlay_image).lower() != "syn"
        panels = [o if image_first else s]
        wiggle_data = [s if image_first else o]
        wiggle_name = name_b if image_first else name_a
        names = [f"{name_a if image_first else name_b} image · {wiggle_name} wiggle"]
        kw.setdefault("wiggle", True)
        kw.setdefault("wiggle_interval", 8)
        kw.setdefault("wiggle_name", wiggle_name)
    elif key == "interleave":
        zebra = o.copy()
        k = max(1, int(ntrace_interleave))
        for i in range(k, o.shape[0], 2 * k):
            zebra[i : i + k, :] = s[i : i + k, :]
        panels = [zebra]
        names = [f"{name_a} | {name_b} interleaved"]
        if res_arr is not None:
            panels.append(res_arr)
            names.append(res_label)
    else:  # res
        panels, names = [o, s], [name_a, name_b]
        if res_arr is not None:
            panels.append(res_arr)
            names.append(res_label)

    # A residual in different units cannot honestly share the data's
    # colour scale, so every panel gets its own bar instead.
    if res_arr is not None and not same_units:
        kw.setdefault("share_clim", False)
        clim = None

    data = panels if len(panels) > 1 else panels[0]
    kw.setdefault("colorbar_title", "amplitude")
    if wiggle_data is not None:
        kw["wiggle_data"] = wiggle_data
    fig = image(data, space, titles=titles or names, clim=clim, pclip=pclip, **kw)
    if note:
        _annotate(fig, f"no residual panel: {note}")
    return fig


#: Accepted spellings of the comparison modes -> canonical key.
_MODE_ALIASES: dict[str, str] = {
    "obs|syn": "obs|syn",
    "obs into syn": "obs|syn",
    "side-by-side": "obs|syn",
    "overlay": "overlay",
    "image+wiggle": "overlay",
    "interleave": "interleave",
    "res": "res",
}


def _annotate(fig: Any, text: str) -> None:
    """Add a muted note under the panels (paper coordinates)."""
    fig.add_annotation(
        text=text,
        xref="paper",
        yref="paper",
        x=0.0,
        y=-0.16,
        xanchor="left",
        yanchor="top",
        showarrow=False,
        font={"size": 11},
        opacity=0.75,
        align="left",
    )
    margin = fig.layout.margin
    fig.update_layout(margin={"b": max(int(margin.b or 60), 92)})


# ---------------------------------------------------------------------------
# amplitude spectra
# ---------------------------------------------------------------------------
#: Series colours for composed figures (hex, so a band can reuse them
#: with an alpha channel).
#:
#: Composed figures copy their traces into one plotly figure, so the
#: default colorway would keep advancing from panel to panel and the
#: same model would change colour between subplots. Assigning colours by
#: *series* index instead keeps one model, or one dataset, the same
#: colour everywhere it appears.
_SERIES_COLORS = ("#1f77b4", "#d62728", "#2ca02c", "#ff7f0e")

#: Amplitudes this far below the reference peak are floored in dB.
SPECTRUM_FLOOR_DB = -60.0


def _color_series(fig: Any, labels: Sequence[str]) -> None:
    """Colour a panel's curves by series, and group them in the legend.

    Called on each panel before composition, so series *i* carries the
    same colour in every panel of the finished figure.
    """
    for i, trace in enumerate(fig.data):
        trace.update(
            line={"color": _SERIES_COLORS[i % len(_SERIES_COLORS)]},
            legendgroup=str(labels[i % len(labels)]) if labels else None,
        )


def _rgba(hex_color: str, alpha: float) -> str:
    """``#rrggbb`` plus an alpha channel as a plotly ``rgba()`` string."""
    text = hex_color.lstrip("#")
    r, g, b = (int(text[i : i + 2], 16) for i in (0, 2, 4))
    return f"rgba({r}, {g}, {b}, {alpha})"


def _trace_spectra(
    gather: np.ndarray, dt: float, max_traces: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Frequency axis plus the mean and 10/90 percentile amplitude spectra.

    Live traces only (all-zero traces are acquisition padding and would
    drag the mean down), and no more than ``max_traces`` of them, taken
    on a regular stride so the sample stays representative across
    offset.
    """
    live = gather[np.any(gather != 0.0, axis=-1)]
    if live.size == 0:
        live = gather
    if max_traces and live.shape[0] > max_traces:
        live = live[:: int(np.ceil(live.shape[0] / max_traces))]
    amp = np.abs(np.fft.rfft(live, axis=-1))
    freq = np.fft.rfftfreq(gather.shape[-1], dt)
    return (
        freq,
        amp.mean(axis=0),
        np.percentile(amp, 10.0, axis=0),
        np.percentile(amp, 90.0, axis=0),
    )


def plot_data_spectrum(
    datasets: Any,
    space: Any = None,
    *,
    isrc: int = 0,
    comp: int | str = 0,
    labels: Sequence[str] | None = None,
    scale: str = "db",
    band: bool = True,
    fmax: float | None = None,
    max_traces: int = 512,
    titles: Any = None,
    theme: str | None = None,
    **kw: Any,
) -> go.Figure:
    """Mean amplitude spectrum of one shot, one curve per dataset.

    The scalable answer to "do these two datasets carry the same
    bandwidth": every trace of the shot is transformed, and each dataset
    is summarized by its mean spectrum with an optional 10–90 percentile
    band showing the trace-to-trace spread. One curve per dataset holds
    its shape for any trace count, where per-trace spectra would become
    an unreadable hairball; the band keeps the variability a bare mean
    would hide.

    Parameters
    ----------
    datasets : array-like or sequence of array-like
        One gather or several of identical shape (any layout
        :func:`plot_data` accepts).
    space : DataSpace, optional
        Supplies the time sampling; without it, and without ``dt`` in
        ``**kw``, the axis is in cycles per sample.
    isrc, comp : optional
        Source index and component selection.
    labels : sequence of str, optional
        Legend name per dataset.
    scale : {"db", "linear"}, optional
        ``"db"`` (default) plots 20 log10 of the amplitude relative to
        the largest peak across datasets, floored at
        :data:`SPECTRUM_FLOOR_DB`; the relative level between datasets
        is preserved, so a synthetic that is quiet stays visibly quiet.
    band : bool, optional
        Shade the 10–90 percentile spread of each dataset (default
        True).
    fmax : float, optional
        Upper limit of the frequency axis.
    max_traces : int, optional
        Cap on transformed traces per dataset (default 512).
    titles : str, optional
        Figure title.
    theme : str, optional
        Viewer theme.
    **kw
        ``dt`` override, ``height`` (default 320), remaining layout
        keys forwarded to :func:`line`.

    Returns
    -------
    go.Figure

    Examples
    --------
    >>> fig = plot_data_spectrum([d_obs, d_syn], acq.data_space,
    ...                          labels=["OBS", "SYN"])    # doctest: +SKIP
    """
    go = _go()
    items = list(datasets) if isinstance(datasets, list | tuple) else [datasets]
    gathers = [_gather_2d(d, space, comp, isrc) for d in items]

    time_axis = _find_axis(space, "time")
    dt = kw.pop("dt", None)
    if dt is None:
        dt = getattr(time_axis, "d", None) or getattr(space, "dt", None)
    xlabel = "frequency (Hz)" if dt else "frequency (cycles/sample)"
    dt = float(dt) if dt else 1.0

    spectra = [_trace_spectra(g, dt, max_traces) for g in gathers]
    freq = spectra[0][0]
    reference = max(float(np.max(s[1])) for s in spectra) or 1.0

    def transform(values: np.ndarray) -> np.ndarray:
        if scale != "db":
            return values
        with np.errstate(divide="ignore"):
            out = 20.0 * np.log10(np.maximum(values, 1e-300) / reference)
        return np.maximum(out, SPECTRUM_FLOOR_DB)

    names = list(labels) if labels else [f"dataset {i}" for i in range(len(gathers))]
    curves = [transform(s[1]) for s in spectra]
    fig = line(
        curves if len(curves) > 1 else curves[0],
        x=freq,
        labels=names,
        titles=titles or "amplitude spectrum",
        xlabel=xlabel,
        ylabel="amplitude (dB re peak)" if scale == "db" else "amplitude",
        theme=theme,
        height=kw.pop("height", 320),
        **kw,
    )
    for i, trace in enumerate(fig.data):
        trace.update(line={"color": _SERIES_COLORS[i % len(_SERIES_COLORS)]})

    if band:
        n_lines = len(fig.data)
        for i, spectrum in enumerate(spectra):
            lo, hi = transform(spectrum[2]), transform(spectrum[3])
            color = _SERIES_COLORS[i % len(_SERIES_COLORS)]
            fig.add_trace(
                go.Scatter(
                    x=np.concatenate([freq, freq[::-1]]),
                    y=np.concatenate([hi, lo[::-1]]),
                    fill="toself",
                    mode="lines",
                    line={"width": 0},
                    fillcolor=_rgba(color, 0.16),
                    name=f"{names[i]} p10–p90",
                    legendgroup=names[i],
                    showlegend=False,
                    hoverinfo="skip",
                )
            )
        # bands belong behind the mean curves
        fig.data = tuple(fig.data[n_lines:]) + tuple(fig.data[:n_lines])

    fig.update_xaxes(range=[0.0, float(fmax)] if fmax else [0.0, float(freq[-1])])
    if scale == "db":
        fig.update_yaxes(range=[SPECTRUM_FLOOR_DB, 3.0])
    fig.update_layout(
        showlegend=len(gathers) > 1,
        legend={"x": 0.99, "y": 0.99, "xanchor": "right", "yanchor": "top"},
        margin={"l": 70, "r": 40, "t": 50, "b": 50},
    )
    return fig


# ---------------------------------------------------------------------------
# loss diagnostics
# ---------------------------------------------------------------------------
def plot_loss_curve(
    J_history: Any,
    *,
    labels: Sequence[str] | None = None,
    normalize: bool = True,
    log_y: bool = False,
    titles: Any = None,
    **kw: Any,
) -> go.Figure:
    """Misfit convergence curve(s) over iterations.

    Parameters
    ----------
    J_history : array-like or sequence of array-like
        Misfit values per iteration (e.g. ``result.J_history``); a
        sequence overlays several runs.
    labels : sequence of str, optional
        Legend name per curve.
    normalize : bool, optional
        Divide each curve by its first value (J/J0, default True).
    log_y : bool, optional
        Log-scale misfit axis.
    titles : str, optional
        Figure title (default ``"misfit convergence"``).
    **kw
        Forwarded to :func:`line`.

    Returns
    -------
    go.Figure

    Examples
    --------
    >>> fig = plot_loss_curve(result.J_history, log_y=True)
    ... # doctest: +SKIP
    """
    if isinstance(J_history, list | tuple) and not np.isscalar(J_history[0]):
        curves = [_to_numpy(c).astype(float).ravel() for c in J_history]
    else:
        curves = [_to_numpy(J_history).astype(float).ravel()]
    if normalize:
        # J/J0 as documented; misfit is non-negative so J0 > 0 in practice.
        curves = [c / c[0] if len(c) and c[0] != 0 else c for c in curves]
    if labels is None:
        labels = [f"run {i}" for i in range(len(curves))]
    return line(
        curves if len(curves) > 1 else curves[0],
        labels=labels,
        log_y=log_y,
        titles=titles or "misfit convergence",
        xlabel="iteration",
        ylabel="normalized misfit J/J0" if normalize else "misfit",
        **kw,
    )


def plot_loss_hist(
    loss_before: Any,
    loss_after: Any = None,
    *,
    titles: Any = None,
    **kw: Any,
) -> go.Figure:
    """Distribution of a loss metric, before/after inversion.

    Parameters
    ----------
    loss_before : array-like
        Per-trace/per-pair loss values (flattened).
    loss_after : array-like, optional
        Values after inversion, overlaid for comparison.
    titles : sequence of str, optional
        Legend names (default ``["before", "after"]``).
    **kw
        Forwarded to :func:`hist` (``bins``, ``stats``, ``xlim``, ...).

    Returns
    -------
    go.Figure

    Examples
    --------
    >>> fig = plot_loss_hist(cc0, cc1, xlabel="correlation")
    ... # doctest: +SKIP
    """
    if titles is None:
        titles = ["before", "after"] if loss_after is not None else "loss"
    kw.setdefault("xlabel", "loss")
    return hist(loss_before, compare=loss_after, titles=titles, **kw)


def plot_loss_map(misfit_map: Any, **kw: Any) -> go.Figure:
    """Source-receiver misfit map.

    Parameters
    ----------
    misfit_map : array-like or sequence of array-like
        2-D misfit values ``(nsrc, nrec)``; a sequence draws one panel
        per map, which is how two runs' maps (and their difference) are
        compared side by side.
    **kw
        Forwarded to :func:`image` (``clim``, ``pclip``, ``cmap``,
        ``titles``, ``theme``, ...).

    Returns
    -------
    go.Figure

    Examples
    --------
    >>> fig = plot_loss_map(cc_map, clim=(0.0, 1.0))       # doctest: +SKIP
    >>> fig = plot_loss_map([before, after],
    ...                     titles=["before", "after"])    # doctest: +SKIP
    """
    maps = list(misfit_map) if isinstance(misfit_map, list | tuple) else [misfit_map]
    panels = []
    for item in maps:
        mm = _to_numpy(item).astype(float)
        if mm.ndim != 2:
            raise ValueError(f"misfit_map must be 2-D (nsrc, nrec), got {mm.shape}")
        panels.append(mm.T)
    kw.setdefault("xlabel", "source")
    kw.setdefault("ylabel", "receiver")
    kw.setdefault("colorbar_title", "misfit")
    kw.setdefault("titles", "misfit map" if len(panels) == 1 else None)
    return image(panels if len(panels) > 1 else panels[0], None, sync=False, **kw)


# ---------------------------------------------------------------------------
# acquisition / wavelet / wells
# ---------------------------------------------------------------------------
def plot_acquisition(
    acq: Any, space: Any = None, *, titles: Any = None, **kw: Any
) -> go.Figure:
    """Source/receiver layout over the model extent.

    2-D geometries draw the x-depth profile view (depth downward,
    receivers as black triangles, sources as red stars); 3-D geometries
    draw the x-y map view. With ``space`` the axes lock to the model
    extent with unit aspect.

    Parameters
    ----------
    acq : Acquisition
        Geometry container (``src_coord``/``rec_coord`` with columns
        ``(z, [y,] x)``).
    space : ModelSpace, optional
        Locks axis ranges to the model extent.
    titles : str, optional
        Figure title (default ``"acquisition geometry"``).
    **kw
        Forwarded to :func:`scatter` (``theme``, ``width``, ...).

    Returns
    -------
    go.Figure

    Examples
    --------
    >>> fig = plot_acquisition(acq, space)                 # doctest: +SKIP
    """
    src = _to_numpy(acq.src_coord).astype(float)
    sdim = src.shape[-1]
    src = src.reshape(-1, sdim)
    rec = _to_numpy(acq.rec_coord).astype(float).reshape(-1, sdim)

    if sdim == 2:
        xs, ys = (rec[:, 1], src[:, 1]), (rec[:, 0], src[:, 0])
        xlabel, ylabel = "x (m)", "z (m)"
        x_axis, y_axis = "x", "z"
    else:
        xs, ys = (rec[:, 2], src[:, 2]), (rec[:, 1], src[:, 1])
        xlabel, ylabel = "x (m)", "y (m)"
        x_axis, y_axis = "x", "y"

    fig = scatter(
        list(xs),
        list(ys),
        labels=["receivers", "sources"],
        symbols=["triangle-down", "star"],
        colors=["black", "red"],
        sizes=[7, 10],
        xlabel=xlabel,
        ylabel=ylabel,
        titles=titles or "acquisition geometry",
        **kw,
    )
    if sdim == 2:
        fig.update_yaxes(autorange="reversed")

    if space is not None:
        axes = {getattr(a, "name", ""): a for a in getattr(space, "axes", ())}
        ax_x, ax_y = axes.get(x_axis), axes.get(y_axis)
        if ax_x is not None:
            fig.update_xaxes(range=list(ax_x.extent))
        if ax_y is not None:
            lo, hi = ax_y.extent
            fig.update_yaxes(range=[hi, lo] if sdim == 2 else [lo, hi])
    _sync.link_2d(fig, aspect=1.0)
    return fig


def plot_wavelet(
    w: Any,
    dt: float,
    *,
    fmax: float | None = None,
    isrc: int = 0,
    labels: Sequence[str] | None = None,
    titles: Any = None,
    theme: str | None = None,
    responsive: bool = False,
    **kw: Any,
) -> go.Figure:
    """Source wavelet and its amplitude spectrum, side by side.

    Parameters
    ----------
    w : array-like or sequence of array-like
        Wavelet ``(nt,)`` or ``(nsrc, nt)`` (select with ``isrc``); a
        sequence overlays several — two runs' source estimates, say —
        in both the time and the spectrum panel.
    dt : float
        Time sampling interval in seconds.
    fmax : float, optional
        Upper frequency limit of the spectrum panel.
    isrc : int, optional
        Source index for 2-D wavelet arrays (default 0).
    labels : sequence of str, optional
        Legend name per wavelet.
    titles : str, optional
        Figure title (default ``"source wavelet"``).
    theme : str, optional
        Viewer theme.
    responsive : bool, optional
        Leave ``width`` unset so the figure fills its container.
    **kw
        Remaining layout keys.

    Returns
    -------
    go.Figure

    Examples
    --------
    >>> fig = plot_wavelet(acq.wavelet, acq.dt, fmax=40.0)
    ... # doctest: +SKIP
    """
    items = list(w) if isinstance(w, list | tuple) else [w]
    curves: list[np.ndarray] = []
    for item in items:
        arr = _to_numpy(item).astype(float)
        if arr.ndim == 2:
            arr = arr[int(isrc)]
        if arr.ndim != 1:
            raise ValueError(f"wavelet must be 1-D or (nsrc, nt), got {arr.shape}")
        curves.append(arr)
    n = min(c.size for c in curves)
    curves = [c[:n] for c in curves]
    names = list(labels) if labels else [f"wavelet {i}" for i in range(len(curves))]

    t = np.arange(n, dtype=np.float64) * float(dt)
    freq = np.fft.rfftfreq(n, float(dt))
    spectra = [np.abs(np.fft.rfft(c)) for c in curves]

    def stack(values: list[np.ndarray]) -> Any:
        return np.stack(values) if len(values) > 1 else values[0]

    time_fig = line(
        stack(curves),
        x=t,
        labels=names,
        xlabel="time (s)",
        ylabel="amplitude",
    )
    spec_fig = line(
        stack(spectra),
        x=freq,
        labels=names,
        xlabel="frequency (Hz)",
        ylabel="|W(f)|",
    )
    _color_series(time_fig, names)
    _color_series(spec_fig, names)
    layout: dict[str, Any] = {
        "title": titles or "source wavelet",
        "height": kw.pop("height", 380),
        "showlegend": len(curves) > 1,
    }
    width = kw.pop("width", None)
    if not responsive:
        layout["width"] = width or 1000
    elif width is not None:
        layout["width"] = width
    fig = _hstack(
        [time_fig, spec_fig],
        ["time domain", "amplitude spectrum"],
        theme=theme,
        **layout,
        **kw,
    )
    if fmax is not None:
        fig.update_xaxes(range=[0.0, float(fmax)], row=1, col=2)
    return fig


def plot_well(
    m: Any,
    space: Any,
    x_location: float | Sequence[float],
    *,
    y_location: float | None = None,
    fields: str | Sequence[str] | None = None,
    labels: Sequence[str] | None = None,
    titles: Any = None,
    theme: str | None = None,
    responsive: bool = False,
    **kw: Any,
) -> go.Figure:
    """Vertical well logs extracted from model grids.

    Parameters
    ----------
    m : array-like or list of array-like
        Model tensor(s) ``(nfields, nz, [ny,] nx)``; a list overlays
        several models (e.g. true vs inverted).
    space : ModelSpace
        Grid metadata (coordinate lookup + labels).
    x_location : float or sequence of float
        Physical x coordinate(s) of the well(s), snapped to the nearest
        grid node. Each location gets its own subplot per field, so a
        second well reads as a second log rather than as more curves in
        the first; models stay overlaid within each panel.
    y_location : float, optional
        Physical y coordinate (3-D grids; default: domain center).
    fields : str or sequence of str, optional
        Field(s) to draw (default: all fields, one panel each).
    labels : sequence of str, optional
        Legend name per model (default ``model i``). With several
        locations the panel titles name the place, so the legend stays
        just the models.
    titles : str, optional
        Figure title (default names the location).
    theme : str, optional
        Viewer theme.
    responsive : bool, optional
        Leave ``width`` unset so the figure fills its container.
    **kw
        Remaining layout keys.

    Returns
    -------
    go.Figure

    Examples
    --------
    >>> fig = plot_well([m_true, m_inv], space, 2500.0,
    ...                 labels=["true", "inverted"])       # doctest: +SKIP
    """
    models = [
        _to_numpy(mm).astype(float)
        for mm in (m if isinstance(m, list | tuple) else [m])
    ]
    all_fields = list(getattr(space, "fields", ()) or ())
    if fields is None:
        fields = all_fields or [""]
    elif isinstance(fields, str):
        fields = [fields]

    spatial = list(space.spatial_axes)
    z_ax = np.asarray(spatial[0].coords, dtype=np.float64)
    x_co = np.asarray(spatial[-1].coords, dtype=np.float64)
    wells = (
        [float(x) for x in x_location]
        if isinstance(x_location, list | tuple | np.ndarray)
        else [float(x_location)]
    )
    picks = [(int(np.abs(x_co - x).argmin()), x) for x in wells]
    iy = None
    if len(spatial) == 3:
        y_co = np.asarray(spatial[1].coords, dtype=np.float64)
        py = float(y_co.mean() if y_location is None else y_location)
        iy = int(np.abs(y_co - py).argmin())

    if labels is None:
        labels = [f"model {i}" for i in range(len(models))]
    multi = len(picks) > 1

    # One panel per (field, location): a second well gets its own subplot
    # rather than four curves fighting over one, and same-field panels sit
    # next to each other so the value axes are directly comparable.
    units = list(getattr(space, "units", ()) or ())
    figs, panel_titles = [], []
    for f in fields:
        fi = all_fields.index(f) if f in all_fields else 0
        unit = units[fi] if fi < len(units) else ""
        for ix, _ in picks:
            traces = []
            for arr in models:
                a = arr if arr.ndim > 2 else arr[np.newaxis]
                traces.append(a[fi, :, iy, ix] if iy is not None else a[fi, :, ix])
            panel = line(
                np.stack(traces),
                x=z_ax,
                vertical=True,
                labels=list(labels),
                xlabel=f"{f} ({unit})" if unit else (f or "value"),
                ylabel=spatial[0].label,
            )
            _color_series(panel, list(labels))
            figs.append(panel)
            name = str(f).upper() or "log"
            panel_titles.append(f"{name} @ x={x_co[ix]:g} m" if multi else name)

    where = ", ".join(f"{x_co[ix]:g}" for ix, _ in picks)
    layout: dict[str, Any] = {
        "height": kw.pop("height", 600),
        "title": titles or f"well log @ x = {where} m",
    }
    width = kw.pop("width", None)
    if not responsive:
        layout["width"] = width or 320 * len(figs) + 120
    elif width is not None:
        layout["width"] = width
    return _hstack(figs, panel_titles, theme=theme, shared_y=True, **layout, **kw)


# ---------------------------------------------------------------------------
# Bayesian summary maps
# ---------------------------------------------------------------------------
def plot_posterior_maps(
    mean: Any, std: Any, space: Any, *, field: str | None = None, **kw: Any
) -> go.Figure:
    """Posterior mean and standard-deviation maps side by side.

    Consumes the ``bayes.diagnostics.summary_maps`` tensors: both
    inputs are model-shaped; each gets its own color scale.

    Parameters
    ----------
    mean, std : array-like
        Posterior mean/std, shaped like the model space.
    space : ModelSpace
        2-D grid metadata (3-D volumes: call :func:`slices` per map).
    field : str, optional
        Field selection for multi-field spaces.
    **kw
        Forwarded to :func:`image`.

    Returns
    -------
    go.Figure

    Examples
    --------
    >>> maps = bayes.diagnostics.summary_maps(post)        # doctest: +SKIP
    >>> fig = plot_posterior_maps(maps["mean"], maps["std"], space)
    ... # doctest: +SKIP
    """
    if int(getattr(space, "spatial_ndim", 2)) != 2:
        raise ValueError(
            "plot_posterior_maps draws 2-D grids; for 3-D call "
            "slices(mean, space) and slices(std, space)"
        )
    fields = list(getattr(space, "fields", ()) or ())
    if len(fields) > 1 and field is None:
        raise ValueError(f"model has fields {fields}; pass field=...")
    kw.setdefault("titles", ["posterior mean", "posterior std"])
    kw.setdefault("share_clim", False)
    return image([mean, std], space, field=field, **kw)


# ---------------------------------------------------------------------------
# animations (plotly frames)
# ---------------------------------------------------------------------------
def _player_controls(n_frames: int, duration: int, prefix: str) -> dict[str, Any]:
    """Play/stop buttons + frame slider for animated figures."""
    return {
        "updatemenus": [
            {
                "type": "buttons",
                "direction": "left",
                "x": 0.0,
                "y": 1.15,
                "buttons": [
                    {
                        "label": "&#9654; Play",
                        "method": "animate",
                        "args": [
                            None,
                            {
                                "frame": {"duration": duration, "redraw": True},
                                "fromcurrent": True,
                            },
                        ],
                    },
                    {
                        "label": "&#9724; Stop",
                        "method": "animate",
                        "args": [
                            [None],
                            {
                                "frame": {"duration": 0, "redraw": False},
                                "mode": "immediate",
                            },
                        ],
                    },
                ],
            }
        ],
        "sliders": [
            {
                "steps": [
                    {
                        "method": "animate",
                        "args": [
                            [str(k)],
                            {
                                "frame": {"duration": duration, "redraw": True},
                                "mode": "immediate",
                            },
                        ],
                        "label": str(k),
                    }
                    for k in range(n_frames)
                ],
                "transition": {"duration": 0},
                "x": 0.0,
                "y": -0.12,
                "len": 1.0,
                "currentvalue": {"prefix": prefix},
            }
        ],
    }


def animate_models(
    models: Sequence[Any],
    space: Any,
    *,
    duration: int = 100,
    **kw: Any,
) -> go.Figure:
    """Animate model evolution over iterations (2-D grids).

    The base figure comes from :func:`image` (one panel per field);
    frames update the heatmaps with per-field color limits locked
    across all iterations (no flicker).

    Parameters
    ----------
    models : sequence of array-like
        Model states, one per iteration.
    space : ModelSpace
        2-D grid metadata.
    duration : int, optional
        Frame duration in ms (default 100).
    **kw
        Forwarded to :func:`image` (``field``, ``cmap``, ``theme``, ...).

    Returns
    -------
    go.Figure

    Examples
    --------
    >>> fig = animate_models(snapshots, space, field="vp")
    ... # doctest: +SKIP
    """
    if int(getattr(space, "spatial_ndim", 2)) != 2:
        raise ValueError("animate_models draws 2-D grids; slice 3-D volumes first")
    go = _go()
    field = kw.get("field")
    frames_panels = [
        _split_panels(_to_numpy(mm).astype(float), space, field)[0] for mm in models
    ]
    n_panels = len(frames_panels[0])

    # lock per-panel color limits across all frames
    clim = kw.pop("clim", None)
    pclip = kw.pop("pclip", DEFAULT_PCLIP)
    limits = [
        _clim(np.stack([f[i] for f in frames_panels]), clim, pclip)
        for i in range(n_panels)
    ]

    fig = image(models[0], space, pclip=pclip, **kw)
    for i, (lo, hi) in enumerate(limits):
        caxis = "coloraxis" if n_panels == 1 else f"coloraxis{i + 1}"
        fig.update_layout({caxis: {"cmin": lo, "cmax": hi}})

    fig.frames = [
        go.Frame(
            data=[{"type": "heatmap", "z": panels[i]} for i in range(n_panels)],
            name=str(k),
            traces=list(range(n_panels)),
        )
        for k, panels in enumerate(frames_panels)
    ]
    fig.update_layout(**_player_controls(len(models), duration, "iteration: "))
    return fig


def animate_data(
    d: Any,
    space: Any = None,
    *,
    comp: int | str = 0,
    duration: int = 100,
    **kw: Any,
) -> go.Figure:
    """Animate shot gathers, scrolling through sources.

    Parameters
    ----------
    d : array-like
        Waveform data ``(ncomp, nsrc, nrec, nt)`` or ``(nsrc, nrec,
        nt)``.
    space : DataSpace, optional
        Time/receiver metadata (downward time axis).
    comp : int or str, optional
        Component selection.
    duration : int, optional
        Frame duration in ms (default 100).
    **kw
        Forwarded to :func:`image` (``pclip``, ``cmap``, ``theme``, ...).

    Returns
    -------
    go.Figure

    Examples
    --------
    >>> fig = animate_data(d_obs, acq.data_space)          # doctest: +SKIP
    """
    go = _go()
    arr = _to_numpy(d).astype(float)
    if arr.ndim == 4:
        arr = _select_component(arr, space, comp)
    if arr.ndim != 3:
        raise ValueError(f"animate_data expects (nsrc, nrec, nt), got {arr.shape}")

    clim = kw.pop("clim", None)
    pclip = kw.pop("pclip", DEFAULT_PCLIP)
    limits = _clim(arr, clim, pclip)
    transpose = space is not None and _is_data_space(space)

    fig = image(arr[0], space, clim=limits, pclip=pclip, **kw)
    fig.frames = [
        go.Frame(
            data=[{"type": "heatmap", "z": arr[k].T if transpose else arr[k]}],
            name=str(k),
            traces=[0],
        )
        for k in range(arr.shape[0])
    ]
    fig.update_layout(**_player_controls(arr.shape[0], duration, "shot: "))
    return fig
