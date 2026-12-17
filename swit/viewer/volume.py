"""Volume family: 3-D cubes.

One entry point, :func:`volume`. The default engine renders a plotly
``Volume`` (or ``Isosurface`` when iso levels are given) with a
depth-down z-axis, grid-proportional aspect and the shared-camera
recipe from :func:`swit.viewer.sync.link_3d`. ``engine="cigvis"`` is
the single optional cigvis path for large volumes.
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
    _go,
    _is_model_space,
    _resolve_cmap,
    _select_volume,
    apply_theme,
)

if TYPE_CHECKING:  # pragma: no cover - typing only
    import plotly.graph_objects as go

__all__ = ["volume"]

_MISSING_CIGVIS = (
    'volume(engine="cigvis") requires the optional dependency cigvis: '
    "pip install cigvis (or pip install 'swit-suite[more]')"
)


def _auto_stride(shape: tuple[int, ...], max_cells: int) -> int:
    stride = 1
    while np.prod([-(-s // stride) for s in shape]) > max_cells:
        stride += 1
    return stride


def volume(
    data: Any,
    space: Any = None,
    *,
    titles: Any = None,
    theme: str | None = None,
    cmap: str | None = None,
    clim: tuple[float, float] | None = None,
    pclip: float = DEFAULT_PCLIP,
    isomin: float | None = None,
    isomax: float | None = None,
    engine: str = "plotly",
    **kw: Any,
) -> go.Figure | None:
    """Render a 3-D volume.

    Parameters
    ----------
    data : array-like
        Volume ``(nz, ny, nx)`` or model tensor ``(nfields, nz, ny,
        nx)`` (``field=...`` selects for multi-field spaces).
    space : ModelSpace, optional
        3-D grid metadata for coordinates, labels and units.
    titles : str, optional
        Figure title.
    theme : str, optional
        ``"light"`` (default), ``"dark"``, or a plotly template name.
    cmap : str, optional
        Colorscale (default ``Viridis``; ``"Name_r"`` reverses).
    clim : (float, float), optional
        Explicit color limits.
    pclip : float, optional
        Percentile clip (default 99.0).
    isomin, isomax : float, optional
        Iso-value band; when either is given an ``Isosurface`` is drawn
        instead of a translucent ``Volume``.
    engine : {"plotly", "cigvis"}, optional
        ``"plotly"`` (default) returns a figure. ``"cigvis"`` opens the
        interactive cigvis window for large volumes and returns
        ``None`` — the one cigvis path in SWIT.
    **kw
        ``field``, ``stride`` (downsampling step; auto-chosen so at
        most ``max_cells`` cells render, default 400000),
        ``surface_count`` (15 for the ``Volume`` branch, 3 for
        ``Isosurface``), ``opacity`` (0.2 for ``Volume``, 0.6 for
        ``Isosurface``), ``aspect`` (scene aspectratio dict),
        ``width``/``height``, remaining layout keys.

    Returns
    -------
    go.Figure or None
        The figure for ``engine="plotly"`` (never shown); ``None`` for
        the cigvis window path.

    Examples
    --------
    >>> fig = volume(m, space, isomin=3000.0, isomax=3500.0)
    ... # doctest: +SKIP
    """
    if titles is not None and not isinstance(titles, str):
        raise ValueError("volume titles must be a string (the figure title)")
    field = kw.pop("field", None)
    vol, _ = _select_volume(data, space, field)
    nz, ny, nx = vol.shape

    if space is not None and _is_model_space(space):
        spatial = list(space.spatial_axes)
        if len(spatial) != 3:
            raise ValueError("volume needs a 3-D model space")
        z_axm, y_axm, x_axm = spatial
    else:
        z_axm = y_axm = x_axm = None
    z_ax = _axis_coords(z_axm, nz)
    y_ax = _axis_coords(y_axm, ny)
    x_ax = _axis_coords(x_axm, nx)

    vmin, vmax = _clim(vol, clim, pclip)
    cs_name, cs_reverse = _resolve_cmap(cmap, FAMILY_CMAPS["model"])

    if engine == "cigvis":
        return _volume_cigvis(vol, cs_name, (vmin, vmax), **kw)
    if engine != "plotly":
        raise ValueError(f'engine must be "plotly" or "cigvis", got {engine!r}')

    go = _go()

    max_cells = int(kw.pop("max_cells", 400_000))
    stride = kw.pop("stride", None)
    s = int(stride) if stride else _auto_stride((nz, ny, nx), max_cells)
    vol_s = vol[::s, ::s, ::s]
    zc, yc, xc = z_ax[::s], y_ax[::s], x_ax[::s]
    Zg, Yg, Xg = np.meshgrid(zc, yc, xc, indexing="ij")

    common = {
        "x": Xg.ravel(),
        "y": Yg.ravel(),
        "z": Zg.ravel(),
        "value": vol_s.ravel(),
        "colorscale": cs_name,
        "reversescale": cs_reverse,
        "cmin": vmin,
        "cmax": vmax,
        "colorbar": {"thickness": 15, "len": 0.8},
        "caps": {"x_show": False, "y_show": False, "z_show": False},
    }
    if isomin is not None or isomax is not None:
        trace = go.Isosurface(
            isomin=isomin,
            isomax=isomax,
            surface_count=int(kw.pop("surface_count", 3)),
            opacity=float(kw.pop("opacity", 0.6)),
            **common,
        )
    else:
        trace = go.Volume(
            surface_count=int(kw.pop("surface_count", 15)),
            opacity=float(kw.pop("opacity", 0.2)),
            **common,
        )
    fig = go.Figure(data=[trace])

    n = max(nx, ny, nz)
    aspect = kw.pop("aspect", None) or {"x": nx / n, "y": ny / n, "z": nz / n}
    fig.update_layout(
        scene={
            "xaxis": {
                "title": _axis_label(x_axm, "x"),
                "range": [float(x_ax[0]), float(x_ax[-1])],
            },
            "yaxis": {
                "title": _axis_label(y_axm, "y"),
                "range": [float(y_ax[0]), float(y_ax[-1])],
            },
            "zaxis": {
                "title": _axis_label(z_axm, "z"),
                "range": [float(z_ax[-1]), float(z_ax[0])],  # depth down
            },
            "aspectmode": "manual",
            "aspectratio": aspect,
        }
    )
    _sync.link_3d(fig)

    apply_theme(fig, theme)
    fig.update_layout(
        title=titles,
        width=kw.pop("width", 800),
        height=kw.pop("height", 700),
        margin={"l": 10, "r": 10, "t": 60, "b": 10},
        **kw,
    )
    return fig


def _volume_cigvis(
    vol: np.ndarray,
    cmap: str,
    clim: tuple[float, float],
    **kw: Any,
) -> None:
    """The single cigvis rendering path (opens a GUI window)."""
    try:
        import cigvis
    except ImportError as exc:  # pragma: no cover - optional dep
        raise ImportError(_MISSING_CIGVIS) from exc

    # SWIT stores (nz, ny, nx); cigvis expects (n1, n2, n3) = (x, y, z).
    vol_c = np.ascontiguousarray(np.transpose(vol, (2, 1, 0)))
    nodes = cigvis.create_slices(vol_c, cmap=cmap.lower(), clim=list(clim))
    nodes += cigvis.create_colorbar_from_nodes(nodes, "value")
    cigvis.plot3D(
        [nodes],
        grid=(1, 1),
        share=True,
        size=tuple(kw.pop("size", (1000, 800))),
        savename=kw.pop("savename", None),
    )
    return None
