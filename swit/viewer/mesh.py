"""Mesh family: spectral-element mesh inspection (2-D quads, 3-D hexes).

One entry point, :func:`mesh`, for the spectral-element meshes built by
:mod:`swit.physics.deepsem` (:class:`~swit.physics.deepsem.mesh.SpectralMesh2D`
/ :class:`~swit.physics.deepsem.mesh.SpectralMesh3D`). It renders the element
skeleton, GLL nodes, per-element region/material coloring, and free-surface vs
absorbing boundary highlighting, on a depth-down, grid-proportional frame — 2-D
in a cartesian panel, 3-D in an interactive scene (rotate / zoom / pan for free,
with the shared-camera recipe of :func:`swit.viewer.sync.link_3d`).

Like every viewer family it returns a ``go.Figure`` and never shows it; plotly
loads lazily. The one convention set is honoured: ``mesh(m, space=None, *,
titles, theme, cmap, clim, pclip, ...)``, with the image-domain
``cmap``/``clim``/``pclip`` meaningful only when a scalar colors the elements.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

from swit.viewer import sync as _sync
from swit.viewer._style import (
    DEFAULT_PCLIP,
    FAMILY_CMAPS,
    _clim,
    _go,
    _resolve_cmap,
    _to_numpy,
    apply_theme,
)

if TYPE_CHECKING:  # pragma: no cover - typing only
    import plotly.graph_objects as go

__all__ = ["mesh"]

# -- reference-element topology (corner indexing of element_corners) ---------
#: Quadrilateral corner edges (into the 4 element corners).
_QUAD_EDGES: tuple[tuple[int, int], ...] = ((0, 1), (1, 2), (2, 3), (3, 0))
#: Hexahedron faces as corner-index quads (into the 8 element corners). The
#: per-face corner tuples match the mesh's ``_FACES`` table; the order here is
#: the viewer's own (zeta-, zeta+, xi-, xi+, eta-, eta+), not the mesh's.
_HEX_FACES: tuple[tuple[int, int, int, int], ...] = (
    (0, 1, 2, 3),
    (4, 5, 6, 7),
    (0, 3, 7, 4),
    (1, 2, 6, 5),
    (0, 1, 5, 4),
    (3, 2, 6, 7),
)

#: Colors for boundary-condition highlighting.
_FREE_SURFACE_COLOR = "#d62728"  # red   — traction-free (natural BC)
_ABSORBING_COLOR = "#1f77b4"  # blue  — absorbing sides/bottom
#: Neutral element-edge / face colors.
_EDGE_COLOR = "#555555"
_FACE_COLOR = "#8ecae6"

#: Qualitative palette for discrete regions/materials.
_REGION_PALETTE = (
    "#4C72B0",
    "#DD8452",
    "#55A868",
    "#C44E52",
    "#8172B3",
    "#937860",
    "#DA8BC3",
    "#8C8C8C",
    "#CCB974",
    "#64B5CD",
)


# ===========================================================================
# public entry point
# ===========================================================================
def mesh(
    mesh: Any,
    space: Any = None,
    *,
    values: Any = None,
    regions: Any = None,
    field: str | None = None,
    show_elements: bool = True,
    show_nodes: bool = False,
    show_boundary: bool = True,
    titles: Any = None,
    theme: str | None = None,
    cmap: str | None = None,
    clim: tuple[float, float] | None = None,
    pclip: float = DEFAULT_PCLIP,
    symmetric: bool | None = None,
    colorbar: bool = True,
    **kw: Any,
) -> go.Figure:
    """Visualize a spectral-element mesh (2-D quads or 3-D hexes).

    Parameters
    ----------
    mesh : SpectralMesh2D or SpectralMesh3D
        The mesh to draw (dimension is inferred from ``element_corners``).
    space : ModelSpace, optional
        Model grid used only to sample a field for element coloring when
        ``values`` is a grid-shaped array (see ``values``).
    values : array-like, optional
        Continuous per-element scalar for material/region coloring, either
        one value per element ``(n_elements,)`` or a full model field on the
        grid — ``space.spatial_shape`` ``(nz, nx)`` / ``(nz, ny, nx)`` (then
        ``space`` is required and the field is sampled at element centres). A
        4-D model tensor ``(nfields, ...)`` is accepted with ``field=`` (or a
        singleton field axis).
    regions : array-like of int, optional
        Discrete region/material id per element ``(n_elements,)`` — drawn with
        categorical colors and a legend. Mutually exclusive with ``values``.
    field : str, optional
        Field name to select from a multi-field model tensor passed as
        ``values``.
    show_elements : bool, optional
        Draw the element boundaries (the mesh skeleton). Default ``True``.
    show_nodes : bool, optional
        Scatter the GLL nodes. Default ``False`` (dense on high-degree meshes;
        capped by ``max_nodes``).
    show_boundary : bool, optional
        Highlight the exterior boundary, split into the free surface
        (traction-free, red) and the absorbing sides/bottom (blue). Default
        ``True``. In 3-D this applies only when the elements are *not* colored
        by ``values``/``regions`` (which take the skin faces themselves); a
        2-D plot always overlays it as colored edges.
    titles : str, optional
        Figure title.
    theme : str, optional
        ``"light"`` (default), ``"dark"``, or a plotly template name.
    cmap : str, optional
        Colorscale for continuous ``values`` (default ``Viridis``; ``"Name_r"``
        reverses).
    clim : (float, float), optional
        Explicit color limits for continuous ``values``.
    pclip : float, optional
        Percentile clip for continuous ``values`` (default 99.0).
    symmetric : bool, optional
        Force continuous color limits centred on zero (``True``) or a two-tail
        clip (``False``); ``None`` (default) keeps the automatic choice — the
        right default for a signed anomaly coloring the elements.
    colorbar : bool, optional
        Draw the colorbar for continuous ``values`` (default ``True``); no
        effect on discrete ``regions``, which use a legend.
    **kw
        ``n_levels`` (continuous color bands, default 16), ``colorbar_title``,
        ``opacity`` (3-D face opacity, default 1.0; lower it to see inside),
        ``node_size``,
        ``max_nodes`` (node-scatter cap, default 20000), ``edge_width``,
        ``show_wireframe`` (3-D exterior edges, default ``True``),
        ``width``/``height``, remaining plotly layout keys.

    Returns
    -------
    go.Figure
        The figure (never shown).

    Examples
    --------
    >>> fig = mesh(m2d)                                   # doctest: +SKIP
    >>> fig = mesh(m2d, space, values=vp, cmap="Viridis") # doctest: +SKIP
    >>> fig = mesh(m3d, regions=layer_id, show_nodes=False)  # doctest: +SKIP
    """
    if values is not None and regions is not None:
        raise ValueError(
            "pass either values (continuous) or regions (discrete), not both"
        )

    corners = np.asarray(mesh.element_corners, dtype=float)
    if corners.ndim != 3:
        raise ValueError(
            "mesh.element_corners must be (n_elements, n_corners, dim); "
            f"got shape {corners.shape}"
        )
    ne, _ncorner, dim = corners.shape
    if dim not in (2, 3):
        raise ValueError(f"mesh dimension must be 2 or 3, got {dim}")
    if ne == 0:
        raise ValueError("mesh has no elements to draw")
    if titles is not None and not isinstance(titles, str):
        raise ValueError("mesh titles must be a string (the figure title)")

    vals, discrete, labels = _resolve_colors(
        mesh, corners, values, regions, field, space, ne
    )

    # pop the family's own options so only genuine plotly layout keys remain
    opt = {
        "n_levels": int(kw.pop("n_levels", 16)),
        "colorbar_title": kw.pop("colorbar_title", ""),
        "colorbar": bool(colorbar),
        "symmetric": symmetric,
        "opacity": float(kw.pop("opacity", 1.0)),
        "node_size": kw.pop("node_size", None),
        "max_nodes": int(kw.pop("max_nodes", 20000)),
        "edge_width": float(kw.pop("edge_width", 0.6)),
        "show_wireframe": bool(kw.pop("show_wireframe", True)),
    }
    width = kw.pop("width", 760)
    height = kw.pop("height", 560)

    builder = _mesh_2d if dim == 2 else _mesh_3d
    fig = builder(
        mesh,
        corners,
        vals,
        discrete,
        labels,
        show_elements=show_elements,
        show_nodes=show_nodes,
        show_boundary=show_boundary,
        cmap=cmap,
        clim=clim,
        pclip=pclip,
        opt=opt,
    )

    apply_theme(fig, theme)
    layout: dict[str, Any] = {
        "title": titles,
        "width": width,
        "height": height,
        "margin": {"l": 60, "r": 20, "t": 60, "b": 55},
        "legend": {"itemsizing": "constant"},
    }
    fig.update_layout(**{**layout, **kw})
    return fig


# ===========================================================================
# color resolution (per-element scalar / region id)
# ===========================================================================
def _resolve_colors(mesh, corners, values, regions, field, space, ne):
    """Return ``(per_element_values | None, is_discrete, labels | None)``."""
    if regions is not None:
        ids = _to_numpy(regions).ravel()
        if ids.shape[0] != ne:
            raise ValueError(f"regions has {ids.shape[0]} entries for {ne} elements")
        uniq = np.unique(ids)
        labels = [f"region {int(u)}" for u in uniq]
        return ids, True, (uniq, labels)

    if values is None:
        return None, False, None

    arr = _to_numpy(values).astype(float)
    if arr.ndim >= 2:
        arr = _sample_field_at_centroids(mesh, corners, arr, space, field)
    arr = arr.ravel()
    if arr.shape[0] != ne:
        raise ValueError(
            f"values reduced to {arr.shape[0]} entries for {ne} elements; pass "
            "one value per element or a grid field with space="
        )
    return arr, False, None


def _sample_field_at_centroids(mesh, corners, arr, space, field):
    """Sample a grid field at element centroids -> ``(n_elements,)``.

    Nearest-cell sampling on the regular ``ModelSpace`` grid; mesh coords are
    ``(x, z)`` / ``(x, y, z)`` while the grid axes are ``(z, x)`` / ``(z, y, x)``.
    """
    if space is None:
        raise ValueError(
            "coloring by a grid field needs space= (the ModelSpace the field lives on)"
        )
    dim = corners.shape[2]
    # peel a leading field axis if present
    fields = list(getattr(space, "fields", ()) or ())
    if arr.ndim == dim + 1:
        if fields and arr.shape[0] == len(fields):
            idx = fields.index(field) if field else 0
            if field is None and len(fields) > 1:
                raise ValueError(
                    f"model has fields {fields}; pass field= to select one"
                )
            arr = arr[idx]
        elif arr.shape[0] == 1:
            arr = arr[0]
        else:
            raise ValueError(f"cannot map leading axis of shape {arr.shape} to fields")
    if arr.ndim != dim:
        raise ValueError(
            f"field must be {dim}-D ({tuple(space.spatial_shape)}), "
            f"got shape {arr.shape}"
        )
    if tuple(arr.shape) != tuple(space.spatial_shape):
        raise ValueError(
            f"field shape {tuple(arr.shape)} does not match the model space "
            f"{tuple(space.spatial_shape)} (expected z-major (nz, [ny,] nx))"
        )
    cent = corners.mean(axis=1)  # (ne, dim) as (x,[y,]z)
    if dim == 2:
        ix = _grid_index(cent[:, 0], space.ox, space.dx, space.nx)
        iz = _grid_index(cent[:, 1], space.oz, space.dz, space.nz)
        return arr[iz, ix]
    ix = _grid_index(cent[:, 0], space.ox, space.dx, space.nx)
    iy = _grid_index(cent[:, 1], space.oy, space.dy, space.ny)
    iz = _grid_index(cent[:, 2], space.oz, space.dz, space.nz)
    return arr[iz, iy, ix]


def _grid_index(coord, origin, spacing, n):
    idx = np.round((np.asarray(coord) - float(origin)) / float(spacing))
    return np.clip(idx, 0, int(n) - 1).astype(np.int64)


# ===========================================================================
# geometry helpers
# ===========================================================================
def _key_tol(corners):
    span = float(np.max(np.ptp(corners.reshape(-1, corners.shape[2]), axis=0)))
    return max(span, 1.0) * 1.0e-7


def _nan_segments(a, b):
    """Interleave endpoint arrays ``a``/``b`` ``(n, dim)`` into NaN-separated
    polyline coordinate columns (one array per axis)."""
    n, dim = a.shape
    out = []
    for d in range(dim):
        col = np.full((n, 3), np.nan)
        col[:, 0] = a[:, d]
        col[:, 1] = b[:, d]
        out.append(col.ravel())
    return out


def _edge_endpoints(corners, edges):
    """All element edges as endpoint arrays ``(a, b)`` each ``(n_edges, dim)``."""
    a = np.concatenate([corners[:, i, :] for i, _ in edges], axis=0)
    b = np.concatenate([corners[:, j, :] for _, j in edges], axis=0)
    return a, b


def _boundary_facets_2d(corners, tol):
    """Exterior quad edges as ``(endpoints, owner_element)``; edges touched by a
    single element are the boundary."""
    counts: dict[tuple, list] = {}
    for e in range(corners.shape[0]):
        for i, j in _QUAD_EDGES:
            pa, pb = corners[e, i], corners[e, j]
            ka = tuple(np.round(pa / tol).astype(np.int64))
            kb = tuple(np.round(pb / tol).astype(np.int64))
            key = tuple(sorted((ka, kb)))
            counts.setdefault(key, []).append((pa, pb, e))
    return [v[0] for v in counts.values() if len(v) == 1]


def _boundary_faces_3d(corners, tol):
    """Exterior hex faces as ``(4x3 corner array, owner_element)``."""
    counts: dict[tuple, list] = {}
    for e in range(corners.shape[0]):
        for f in _HEX_FACES:
            quad = corners[e][list(f)]
            keys = tuple(
                tuple(np.round(quad[k] / tol).astype(np.int64)) for k in range(4)
            )
            key = tuple(sorted(keys))
            counts.setdefault(key, []).append((quad, e))
    return [v[0] for v in counts.values() if len(v) == 1]


def _is_free_surface(normal, dim):
    """A boundary facet whose outward normal points *up* (``z`` decreasing) is
    the traction-free free surface; z is the last axis, positive downward."""
    return normal[dim - 1] < -1.0e-8


def _outward_normal_2d(pa, pb, centroid):
    edge = pb - pa
    length = float(np.hypot(edge[0], edge[1]))
    if length == 0.0:
        return np.array([0.0, 0.0])
    n = np.array([edge[1], -edge[0]]) / length
    mid = 0.5 * (pa + pb)
    return -n if n @ (mid - centroid) < 0.0 else n


def _outward_normal_3d(quad, centroid):
    # Newell's method: the area-weighted average normal of the (possibly
    # non-planar, bilinear) boundary face. This matches the mesh's own
    # area-integrated face normal and is robust to corner ordering and to
    # face warping — a single-corner cross product (cross(q1-q0, q3-q0))
    # samples only one corner and can carry the wrong z-sign on a warped
    # topographic face, misclassifying free-surface vs absorbing.
    n = np.zeros(3)
    for k in range(4):
        a, b = quad[k], quad[(k + 1) % 4]
        n[0] += (a[1] - b[1]) * (a[2] + b[2])
        n[1] += (a[2] - b[2]) * (a[0] + b[0])
        n[2] += (a[0] - b[0]) * (a[1] + b[1])
    norm = float(np.linalg.norm(n))
    if norm == 0.0:
        return np.zeros(3)
    n = n / norm
    mid = quad.mean(axis=0)
    return -n if n @ (mid - centroid) < 0.0 else n


# ===========================================================================
# 2-D renderer
# ===========================================================================
def _mesh_2d(
    mesh,
    corners,
    vals,
    discrete,
    labels,
    *,
    show_elements,
    show_nodes,
    show_boundary,
    cmap,
    clim,
    pclip,
    opt,
):
    go = _go()
    corners = corners[:, :, :2]
    fig = go.Figure()

    if vals is not None:
        _fills_2d(go, fig, corners, vals, discrete, labels, cmap, clim, pclip, opt)

    if show_elements:
        a, b = _edge_endpoints(corners, _QUAD_EDGES)
        xs, ys = _nan_segments(a, b)
        fig.add_trace(
            go.Scatter(
                x=xs,
                y=ys,
                mode="lines",
                line={"color": _EDGE_COLOR, "width": opt["edge_width"]},
                hoverinfo="skip",
                showlegend=False,
                name="elements",
            )
        )

    if show_boundary:
        _boundary_2d(go, fig, corners)

    if show_nodes:
        _nodes(go, fig, mesh, dim=2, opt=opt)

    xmin, xmax, zmin, zmax = mesh.extent
    fig.update_xaxes(title_text="x (m)", range=[xmin, xmax])
    fig.update_yaxes(title_text="z (m)", range=[zmax, zmin])  # depth downward
    _sync.link_2d(fig, aspect=1.0)  # isometric lock
    return fig


def _fills_2d(go, fig, corners, vals, discrete, labels, cmap, clim, pclip, opt):
    """Filled element polygons, batched by color for scalability (one trace per
    region / per color band, each many NaN-separated polygons)."""
    if discrete:
        uniq, names = labels
        for k, uid in enumerate(uniq):
            sel = np.nonzero(vals == uid)[0]
            xs, ys = _polygon_path(corners[sel])
            fig.add_trace(
                go.Scatter(
                    x=xs,
                    y=ys,
                    mode="lines",
                    fill="toself",
                    fillcolor=_REGION_PALETTE[k % len(_REGION_PALETTE)],
                    line={"width": 0},
                    name=names[k],
                    legendgroup=names[k],
                    hoverinfo="name",
                )
            )
        return

    cs_name, reverse = _resolve_cmap(cmap, FAMILY_CMAPS["model"])
    vmin, vmax = _clim(vals, clim, pclip, symmetric=opt["symmetric"])
    n_levels = opt["n_levels"]
    edges = np.linspace(vmin, vmax, n_levels + 1)
    frac = (np.arange(n_levels) + 0.5) / n_levels
    colors = _sample_colorscale(cs_name, frac, reverse)
    bins = np.clip(np.digitize(vals, edges) - 1, 0, n_levels - 1)
    for lvl in range(n_levels):
        sel = np.nonzero(bins == lvl)[0]
        if sel.size == 0:
            continue
        xs, ys = _polygon_path(corners[sel])
        fig.add_trace(
            go.Scatter(
                x=xs,
                y=ys,
                mode="lines",
                fill="toself",
                fillcolor=colors[lvl],
                line={"width": 0},
                hoverinfo="skip",
                showlegend=False,
            )
        )
    # a hidden marker trace carries the continuous colorbar
    fig.add_trace(
        go.Scatter(
            x=[None],
            y=[None],
            mode="markers",
            marker={
                "colorscale": cs_name,
                "reversescale": reverse,
                "cmin": vmin,
                "cmax": vmax,
                "color": [vmin],
                "showscale": opt["colorbar"],
                "colorbar": {
                    "title": opt["colorbar_title"],
                    "thickness": 15,
                    "len": 0.8,
                },
            },
            hoverinfo="skip",
            showlegend=False,
        )
    )


def _polygon_path(polys):
    """NaN-separated closed-loop path for filled polygons ``(m, nc, 2)``."""
    m, nc, _ = polys.shape
    ring = np.concatenate([polys, polys[:, :1, :]], axis=1)  # close the loop
    xs = np.full((m, nc + 2), np.nan)
    ys = np.full((m, nc + 2), np.nan)
    xs[:, : nc + 1] = ring[:, :, 0]
    ys[:, : nc + 1] = ring[:, :, 1]
    return xs.ravel(), ys.ravel()


def _boundary_2d(go, fig, corners):
    facets = _boundary_facets_2d(corners, _key_tol(corners))
    free_a, free_b, abs_a, abs_b = [], [], [], []
    for pa, pb, e in facets:
        n = _outward_normal_2d(pa, pb, corners[e].mean(axis=0))
        (free_a if _is_free_surface(n, 2) else abs_a).append(pa)
        (free_b if _is_free_surface(n, 2) else abs_b).append(pb)
    for a, b, color, name in (
        (free_a, free_b, _FREE_SURFACE_COLOR, "free surface"),
        (abs_a, abs_b, _ABSORBING_COLOR, "absorbing"),
    ):
        if not a:
            continue
        xs, ys = _nan_segments(np.asarray(a), np.asarray(b))
        fig.add_trace(
            go.Scatter(
                x=xs,
                y=ys,
                mode="lines",
                line={"color": color, "width": 2.4},
                name=name,
                legendgroup=name,
                hoverinfo="name",
            )
        )


# ===========================================================================
# 3-D renderer
# ===========================================================================
def _mesh_3d(
    mesh,
    corners,
    vals,
    discrete,
    labels,
    *,
    show_elements,
    show_nodes,
    show_boundary,
    cmap,
    clim,
    pclip,
    opt,
):
    go = _go()
    fig = go.Figure()
    tol = _key_tol(corners)
    faces = _boundary_faces_3d(corners, tol)  # only the visible skin

    _faces_3d(
        go,
        fig,
        faces,
        vals,
        discrete,
        labels,
        corners,
        show_boundary,
        cmap,
        clim,
        pclip,
        opt,
    )

    if show_elements and opt["show_wireframe"]:
        _wireframe_3d(go, fig, faces, opt["edge_width"])

    if show_nodes:
        _nodes(go, fig, mesh, dim=3, opt=opt)

    xmin, xmax, ymin, ymax, zmin, zmax = mesh.extent
    spans = np.array([xmax - xmin, ymax - ymin, zmax - zmin])
    spans = np.where(spans > 0, spans, 1.0)
    s = spans / spans.max()
    fig.update_layout(
        scene={
            "xaxis": {"title": "x (m)", "range": [xmin, xmax]},
            "yaxis": {"title": "y (m)", "range": [ymin, ymax]},
            "zaxis": {"title": "z (m)", "range": [zmax, zmin]},  # depth downward
            "aspectmode": "manual",
            "aspectratio": {"x": float(s[0]), "y": float(s[1]), "z": float(s[2])},
        }
    )
    _sync.link_3d(fig)  # shared camera + rotate
    return fig


def _faces_3d(
    go,
    fig,
    faces,
    vals,
    discrete,
    labels,
    corners,
    show_boundary,
    cmap,
    clim,
    pclip,
    opt,
):
    """Exterior faces as one triangulated ``Mesh3d`` (per-face color)."""
    X, Y, Z, I, J, K = [], [], [], [], [], []
    tri_elem = []
    v = 0
    for quad, e in faces:
        X.extend(quad[:, 0])
        Y.extend(quad[:, 1])
        Z.extend(quad[:, 2])
        I.extend([v, v])
        J.extend([v + 1, v + 2])
        K.extend([v + 2, v + 3])
        tri_elem.extend([e, e])
        v += 4
    tri_elem = np.asarray(tri_elem)
    opacity = opt["opacity"]
    common = {
        "x": X,
        "y": Y,
        "z": Z,
        "i": I,
        "j": J,
        "k": K,
        "flatshading": True,
        "opacity": opacity,
        "hoverinfo": "skip",
    }

    if vals is None and show_boundary:
        # color the skin by boundary condition
        fc, legend = _bc_facecolors(faces, corners)
        fig.add_trace(go.Mesh3d(facecolor=fc, name="boundary", **common))
        _legend_proxies_3d(go, fig, legend)
        return
    if vals is None:
        fig.add_trace(go.Mesh3d(color=_FACE_COLOR, **common))
        return

    if discrete:
        uniq, names = labels
        cmap_of = {
            int(u): _REGION_PALETTE[k % len(_REGION_PALETTE)]
            for k, u in enumerate(uniq)
        }
        fc = [cmap_of[int(vals[e])] for e in tri_elem]
        fig.add_trace(go.Mesh3d(facecolor=fc, name="regions", **common))
        # only the regions actually present on the drawn exterior skin get a
        # legend swatch — interior-only regions are invisible here
        present = {int(vals[e]) for e in tri_elem}
        _legend_proxies_3d(
            go,
            fig,
            [
                (names[k], cmap_of[int(u)])
                for k, u in enumerate(uniq)
                if int(u) in present
            ],
        )
        return

    cs_name, reverse = _resolve_cmap(cmap, FAMILY_CMAPS["model"])
    vmin, vmax = _clim(vals, clim, pclip, symmetric=opt["symmetric"])
    fig.add_trace(
        go.Mesh3d(
            intensity=vals[tri_elem],
            intensitymode="cell",
            colorscale=cs_name,
            reversescale=reverse,
            cmin=vmin,
            cmax=vmax,
            colorbar={"title": opt["colorbar_title"], "thickness": 15, "len": 0.8},
            showscale=opt["colorbar"],
            **common,
        )
    )


def _bc_facecolors(faces, corners):
    colors = []
    has_free = has_abs = False
    for quad, e in faces:
        n = _outward_normal_3d(quad, corners[e].mean(axis=0))
        if _is_free_surface(n, 3):
            colors.extend([_FREE_SURFACE_COLOR] * 2)
            has_free = True
        else:
            colors.extend([_ABSORBING_COLOR] * 2)
            has_abs = True
    legend = []
    if has_free:
        legend.append(("free surface", _FREE_SURFACE_COLOR))
    if has_abs:
        legend.append(("absorbing", _ABSORBING_COLOR))
    return colors, legend


def _wireframe_3d(go, fig, faces, edge_width=1.5):
    """Perimeter edges of the exterior faces (the visible mesh skin)."""
    xs, ys, zs = [], [], []
    for quad, _e in faces:
        for k in range(4):
            p, q = quad[k], quad[(k + 1) % 4]
            xs.extend([p[0], q[0], np.nan])
            ys.extend([p[1], q[1], np.nan])
            zs.extend([p[2], q[2], np.nan])
    fig.add_trace(
        go.Scatter3d(
            x=xs,
            y=ys,
            z=zs,
            mode="lines",
            line={"color": _EDGE_COLOR, "width": edge_width},
            hoverinfo="skip",
            showlegend=False,
        )
    )


def _legend_proxies_3d(go, fig, entries):
    """Invisible Scatter3d markers so a Mesh3d gets legend swatches."""
    for name, color in entries:
        fig.add_trace(
            go.Scatter3d(
                x=[None],
                y=[None],
                z=[None],
                mode="markers",
                marker={"size": 8, "color": color},
                name=name,
            )
        )


# ===========================================================================
# shared
# ===========================================================================
def _nodes(go, fig, mesh, *, dim, opt):
    coords = np.asarray(mesh.coords, dtype=float)
    cap = opt["max_nodes"]
    if coords.shape[0] > cap:
        step = -(-coords.shape[0] // cap)  # ceil division
        coords = coords[::step]
    size = opt["node_size"] or (2.0 if dim == 2 else 1.5)
    marker = {"size": size, "color": "#222222"}
    if dim == 2:
        fig.add_trace(
            go.Scatter(
                x=coords[:, 0],
                y=coords[:, 1],
                mode="markers",
                marker=marker,
                name="GLL nodes",
                hoverinfo="skip",
                showlegend=False,
            )
        )
    else:
        fig.add_trace(
            go.Scatter3d(
                x=coords[:, 0],
                y=coords[:, 1],
                z=coords[:, 2],
                mode="markers",
                marker=marker,
                name="GLL nodes",
                hoverinfo="skip",
                showlegend=False,
            )
        )


def _sample_colorscale(name, fractions, reverse):
    """Sample a named plotly colorscale at ``fractions`` -> list of rgb strings."""
    import plotly.colors as pc

    fr = [(1.0 - float(f)) if reverse else float(f) for f in fractions]
    try:
        return pc.sample_colorscale(name, fr)
    except Exception:  # pragma: no cover
        return pc.sample_colorscale("Viridis", fr)
