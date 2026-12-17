"""The HMC movie: what a posterior sample *is*, frame by frame.

A standard-deviation map is a summary; this is the thing itself. Each
frame is one draw from the latent posterior, shown three ways at once:

- **left** — the CO2 plume that draw decodes to, painted over the
  baseline geology (grey) at its true depth, with the true plume outline
  dashed on top;
- **top right** — the 4D signal at one receiver (monitor minus the known
  baseline response): the observed wiggle in light black, the draw's
  prediction over it. On the raw trace the direct arrival dwarfs the
  plume and every draw looks equally good; on the difference, a draw
  either matches what the plume did or visibly misses;
- **bottom right** — the log-posterior history, with the current draw
  marked, so the sampler's wandering is visible rather than asserted.

Plotly frames + a play button, written to a self-contained HTML file.
Nothing here is swit-specific plumbing — it is a plotting helper the
example owns, kept out of ``01_run.py`` so the pipeline stays readable.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

__all__ = ["hmc_movie"]

#: Saturation overlay: fully transparent below ~0.05, then warm.
_PLUME_SCALE = [
    [0.00, "rgba(255, 245, 200, 0.0)"],
    [0.06, "rgba(255, 237, 160, 0.0)"],
    [0.12, "rgba(254, 217, 118, 0.55)"],
    [0.35, "rgba(253, 141, 60, 0.80)"],
    [0.65, "rgba(227, 26, 28, 0.90)"],
    [1.00, "rgba(128, 0, 38, 1.0)"],
]


def _axis_coords(space: Any) -> tuple[np.ndarray, np.ndarray]:
    """``(z, x)`` cell-centre coordinates of a 2-D ModelSpace, in metres."""
    (nz, nx), (dz, dx), (oz, ox) = space.n, space.d, space.o
    return oz + dz * np.arange(nz), ox + dx * np.arange(nx)


def hmc_movie(
    *,
    vp_background: np.ndarray,
    space: Any,
    saturations: np.ndarray,
    s_true: np.ndarray,
    space_plume: Any,
    trace_obs: np.ndarray,
    traces_pred: np.ndarray,
    t: np.ndarray,
    log_prob: np.ndarray,
    src_coord: np.ndarray,
    rec_coord: np.ndarray,
    rec_label: str = "",
    duration: int = 120,
    title: str = "HMC in the latent space of a CO2 plume prior",
) -> go.Figure:
    """Assemble the three-panel sampling animation.

    Parameters
    ----------
    vp_background : numpy.ndarray
        ``(nz, nx)`` baseline velocity — drawn in grey as the geological
        backdrop.
    space : ModelSpace
        Grid of ``vp_background`` (supplies depth/offset coordinates).
    saturations : numpy.ndarray
        ``(n_frames, nz_p, nx_p)`` CO2 saturation, one field per frame.
    s_true : numpy.ndarray
        ``(nz_p, nx_p)`` true saturation — drawn as a dashed outline.
    space_plume : ModelSpace
        Grid of the saturation window, positioned inside ``space``.
    trace_obs : numpy.ndarray
        ``(nt,)`` observed 4D trace (monitor minus baseline), normalized
        to its own peak.
    traces_pred : numpy.ndarray
        ``(n_frames, nt)`` predicted 4D trace on the same scale, one per
        frame.
    t : numpy.ndarray
        ``(nt,)`` time axis in seconds.
    log_prob : numpy.ndarray
        ``(n_frames,)`` log-posterior of each frame's draw.
    src_coord, rec_coord : numpy.ndarray
        ``(n, 2)`` ``(z, x)`` acquisition coordinates, in metres.
    rec_label : str, optional
        Annotation for the plotted receiver (e.g. its depth).
    duration : int, optional
        Frame duration in ms (default 120).
    title : str, optional
        Figure title.

    Returns
    -------
    plotly.graph_objects.Figure
        A figure with one frame per draw and a play/pause control.
    """
    n_frames = len(saturations)
    z, x = _axis_coords(space)
    zp, xp = _axis_coords(space_plume)
    draw = np.arange(n_frames)

    fig = make_subplots(
        rows=2,
        cols=2,
        column_widths=[0.58, 0.42],
        row_heights=[0.52, 0.48],
        specs=[
            [{"rowspan": 2}, {}],
            [None, {}],
        ],
        horizontal_spacing=0.09,
        vertical_spacing=0.14,
        subplot_titles=(
            "posterior sample: CO2 saturation over the baseline model",
            f"4D signal: monitor - baseline{rec_label}",
            "log-posterior along the chain",
        ),
    )

    # -- left: geology, plume overlay, truth outline, geometry ----------
    fig.add_trace(  # 0 — the grey backdrop (static)
        go.Heatmap(
            z=vp_background,
            x=x,
            y=z,
            colorscale="Greys",
            showscale=False,
            zsmooth="best",
            hoverinfo="skip",
            opacity=0.45,
        ),
        row=1,
        col=1,
    )
    fig.add_trace(  # 1 — the sampled plume (animated)
        go.Heatmap(
            z=saturations[0],
            x=xp,
            y=zp,
            colorscale=_PLUME_SCALE,
            zmin=0.0,
            zmax=0.8,
            zsmooth="best",
            colorbar={
                "title": "S<sub>CO2</sub>",
                "len": 0.42,
                "y": 0.78,
                "x": 0.53,
                "thickness": 12,
            },
            hovertemplate="x %{x:.0f} m<br>z %{y:.0f} m<br>S %{z:.2f}<extra></extra>",
        ),
        row=1,
        col=1,
    )
    fig.add_trace(  # 2 — the true plume outline (static)
        go.Contour(
            z=s_true,
            x=xp,
            y=zp,
            contours={"start": 0.05, "end": 0.05, "size": 1, "coloring": "none"},
            line={"color": "black", "width": 1.4, "dash": "dot"},
            showscale=False,
            hoverinfo="skip",
            name="truth",
        ),
        row=1,
        col=1,
    )
    fig.add_trace(  # 3 — receivers
        go.Scatter(
            x=rec_coord[:, 1],
            y=rec_coord[:, 0],
            mode="markers",
            marker={"symbol": "triangle-right", "size": 5, "color": "#1f4e79"},
            name="receivers",
            hoverinfo="skip",
        ),
        row=1,
        col=1,
    )
    fig.add_trace(  # 4 — source
        go.Scatter(
            x=src_coord[:, 1],
            y=src_coord[:, 0],
            mode="markers",
            marker={"symbol": "star", "size": 12, "color": "#c00000"},
            name="source",
            hoverinfo="skip",
        ),
        row=1,
        col=1,
    )

    # -- top right: the waveform ---------------------------------------
    fig.add_trace(  # 5 — observed monitor trace (static)
        go.Scatter(
            x=t,
            y=trace_obs,
            mode="lines",
            line={"color": "rgba(0, 0, 0, 0.45)", "width": 2.4},
            name="observed 4D signal",
        ),
        row=1,
        col=2,
    )
    fig.add_trace(  # 6 — the draw's prediction (animated)
        go.Scatter(
            x=t,
            y=traces_pred[0],
            mode="lines",
            line={"color": "#e8743b", "width": 1.4},
            name="sampled plume",
        ),
        row=1,
        col=2,
    )

    # -- bottom right: the chain ---------------------------------------
    fig.add_trace(  # 7 — the whole history (static, faint)
        go.Scatter(
            x=draw,
            y=log_prob,
            mode="lines",
            line={"color": "rgba(31, 78, 121, 0.25)", "width": 1.5},
            name="log-posterior",
            showlegend=False,
        ),
        row=2,
        col=2,
    )
    fig.add_trace(  # 8 — walked so far (animated)
        go.Scatter(
            x=draw[:1],
            y=log_prob[:1],
            mode="lines",
            line={"color": "#1f4e79", "width": 2.0},
            name="visited",
            showlegend=False,
        ),
        row=2,
        col=2,
    )
    fig.add_trace(  # 9 — the current draw (animated)
        go.Scatter(
            x=draw[:1],
            y=log_prob[:1],
            mode="markers",
            marker={
                "size": 9,
                "color": "#e8743b",
                "line": {"color": "white", "width": 1},
            },
            name="current draw",
            showlegend=False,
        ),
        row=2,
        col=2,
    )

    # -- frames ---------------------------------------------------------
    fig.frames = [
        go.Frame(
            name=str(k),
            traces=[1, 6, 8, 9],
            data=[
                go.Heatmap(z=saturations[k]),
                go.Scatter(y=traces_pred[k]),
                go.Scatter(x=draw[: k + 1], y=log_prob[: k + 1]),
                go.Scatter(x=[draw[k]], y=[log_prob[k]]),
            ],
        )
        for k in range(n_frames)
    ]

    # -- layout: depth downward, true aspect, a play button -------------
    amp = float(np.abs(trace_obs).max()) * 1.15
    lp_lo, lp_hi = float(np.min(log_prob)), float(np.max(log_prob))
    pad = 0.08 * max(lp_hi - lp_lo, 1e-6)
    fig.update_yaxes(
        title="depth (m)",
        autorange="reversed",
        scaleanchor="x",
        scaleratio=1.0,
        row=1,
        col=1,
    )
    fig.update_xaxes(title="distance (m)", row=1, col=1)
    fig.update_yaxes(title="amplitude (norm.)", range=[-amp, amp], row=1, col=2)
    fig.update_xaxes(title="time (s)", range=[float(t[0]), float(t[-1])], row=1, col=2)
    fig.update_yaxes(
        title="log p(z | d)", range=[lp_lo - pad, lp_hi + pad], row=2, col=2
    )
    fig.update_xaxes(title="posterior draw", range=[0, n_frames - 1], row=2, col=2)

    play = {"frame": {"duration": duration, "redraw": True}, "mode": "immediate"}
    pause = {"frame": {"duration": 0, "redraw": False}, "mode": "immediate"}
    fig.update_layout(
        title={"text": title, "x": 0.02, "xanchor": "left", "y": 0.97},
        template="plotly_white",
        height=660,
        margin={"l": 70, "r": 30, "t": 80, "b": 120},
        # legend tucked into the quiet bottom-left corner of the section
        legend={
            "x": 0.01,
            "y": 0.02,
            "xanchor": "left",
            "yanchor": "bottom",
            "bgcolor": "rgba(255, 255, 255, 0.75)",
            "borderwidth": 0,
            "font": {"size": 11},
        },
        updatemenus=[
            {
                "type": "buttons",
                "direction": "left",
                "x": 0.0,
                "y": -0.16,
                "xanchor": "left",
                "yanchor": "top",
                "showactive": False,
                "buttons": [
                    {"label": "play", "method": "animate", "args": [None, play]},
                    {
                        "label": "pause",
                        "method": "animate",
                        "args": [[None], pause],
                    },
                ],
            }
        ],
        sliders=[
            {
                "active": 0,
                "x": 0.13,
                "len": 0.85,
                "y": -0.13,
                "yanchor": "top",
                "currentvalue": {"prefix": "draw: ", "font": {"size": 12}},
                "steps": [
                    {
                        "label": str(k),
                        "method": "animate",
                        "args": [
                            [str(k)],
                            {
                                "frame": {"duration": 0, "redraw": True},
                                "mode": "immediate",
                            },
                        ],
                    }
                    for k in range(n_frames)
                ],
            }
        ],
    )
    return fig


# ---------------------------------------------------------------------------
# Restyling without a GPU:  python movie.py [frames] [out.html]
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import sys
    from pathlib import Path

    from swit.core.spaces import ModelSpace

    here = Path(__file__).resolve().parent
    src = Path(sys.argv[1]) if len(sys.argv) > 1 else here / "outputs/movie_frames"
    dst = Path(sys.argv[2]) if len(sys.argv) > 2 else here / "figures/hmc_movie.html"
    sys.path.insert(0, str(here.parents[1]))
    from examples.helper.artifacts import read_bundle

    d = read_bundle(src)

    def _space(tag: str, field: str) -> ModelSpace:
        return ModelSpace(
            n=tuple(int(v) for v in d[f"{tag}_n"]),
            d=tuple(float(v) for v in d[f"{tag}_d"]),
            o=tuple(float(v) for v in d[f"{tag}_o"]),
            fields=(field,),
        )

    figure = hmc_movie(
        vp_background=d["vp_background"],
        space=_space("space", "vp"),
        saturations=d["saturations"],
        s_true=d["s_true"],
        space_plume=_space("plume", "sco2"),
        trace_obs=d["trace_obs"],
        traces_pred=d["traces_pred"],
        t=d["t"],
        log_prob=d["log_prob"],
        src_coord=d["src_coord"],
        rec_coord=d["rec_coord"],
        rec_label=str(d["rec_label"]),
    )
    dst.parent.mkdir(parents=True, exist_ok=True)
    figure.write_html(dst, include_plotlyjs="cdn", auto_play=False)
    print(f"wrote {dst} ({dst.stat().st_size / 1e6:.1f} MB) from {src.name}")
