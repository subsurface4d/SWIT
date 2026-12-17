r"""Unstructured mesh generation for the spectral-element backends.

Builds quadrilateral (2-D) and hexahedral (3-D) meshes for the common
subsurface geometry — a box with regular sides and bottom and an optional
irregular top (topography) — with **spatially varying element size** driven by
a :class:`MeshSizeField`. Because the SEM's tensor-product GLL basis needs
quads/hexes (not triangles/tets), the generators guarantee those:

- :func:`box_mesh_2d` meshes the polygon under the size field with gmsh and
  recombines the triangles into quadrilaterals.
- :func:`box_mesh_3d` meshes the horizontal footprint into quads (lateral size
  control) and extrudes it vertically into hexahedra with graded layers (depth
  size control) and a deformed top (topography). Full unstructured all-hex
  meshing is unreliable in gmsh; footprint-plus-extrude is robust for this
  geometry.

The size field, the vertical layering, and the extrusion are plain NumPy;
``gmsh``/``pygmsh`` are imported lazily and only where a genuinely unstructured
lateral mesh is built.

Extensibility: a new geometry is a new generator function that produces
``(vertices, connectivity)`` and hands it to
:meth:`~swit.physics.deepsem.mesh.SpectralMesh2D.from_quads` /
:meth:`~swit.physics.deepsem.mesh.SpectralMesh3D.from_hex`; the size field and
extrusion helpers here are reusable building blocks.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from swit.physics.deepsem.mesh import SpectralMesh2D, SpectralMesh3D

__all__ = [
    "MeshSizeField",
    "box_mesh_2d",
    "box_mesh_3d",
    "extrude_footprint",
    "layer_fractions",
]


def _require(module: str):
    try:
        return __import__(module)
    except ImportError as exc:  # pragma: no cover - trivial
        raise ImportError(
            f"mesh generation needs '{module}', an optional dependency: "
            f"install it with `pip install swit-suite[more]` or `pip install {module}`."
        ) from exc


# ---------------------------------------------------------------------------
# Spatially varying element-size field
# ---------------------------------------------------------------------------
class MeshSizeField:
    """Target element size as a function of physical position.

    Wraps a callable ``f(*coords) -> size`` with ``coords`` the physical
    position — ``(x, z)`` in 2-D and ``(x, y, z)`` in 3-D, with ``z`` (depth,
    downward positive) always last. The generators query it to set the local
    element edge length; smaller values give finer elements.

    Build one with the constructors below, or wrap any callable directly.
    """

    def __init__(self, func: Callable[..., float], *, name: str = "custom"):
        self._func = func
        self.name = name

    def __call__(self, *coords: float) -> float:
        return float(self._func(*coords))

    # -- constructors ---------------------------------------------------
    @classmethod
    def uniform(cls, size: float) -> MeshSizeField:
        """Constant element size everywhere."""
        size = float(size)
        return cls(lambda *c: size, name=f"uniform({size:g})")

    @classmethod
    def graded_by_depth(
        cls,
        size_top: float,
        size_bottom: float,
        z_top: float,
        z_bottom: float,
        *,
        power: float = 1.0,
    ) -> MeshSizeField:
        """Size interpolated with depth: ``size_top`` at ``z_top`` growing to
        ``size_bottom`` at ``z_bottom`` as ``t**power`` (``t`` the fractional
        depth). The classic "fine near the surface, coarse at depth" control."""
        st, sb = float(size_top), float(size_bottom)
        z0, z1 = float(z_top), float(z_bottom)
        p = float(power)

        def f(*c):
            z = c[-1]
            t = np.clip((z - z0) / (z1 - z0 + 1e-30), 0.0, 1.0) ** p
            return st + (sb - st) * t

        return cls(f, name="graded_by_depth")

    @classmethod
    def from_grid(
        cls,
        sizes: np.ndarray,
        axes: tuple[np.ndarray, ...],
    ) -> MeshSizeField:
        """Interpolate a gridded size field. ``sizes`` has one axis per entry of
        ``axes`` (each a 1-D coordinate vector, in ``(x, [y,] z)`` order);
        positions outside the grid clamp to the nearest border value."""
        from scipy.interpolate import RegularGridInterpolator

        grid = tuple(np.asarray(a, float) for a in axes)
        interp = RegularGridInterpolator(
            grid,
            np.asarray(sizes, float),
            method="linear",
            bounds_error=False,
            fill_value=None,
        )
        lo = np.array([a.min() for a in grid])
        hi = np.array([a.max() for a in grid])

        def f(*c):
            p = np.clip(np.asarray(c, float), lo, hi)  # clamp to the grid box
            return float(interp(np.atleast_2d(p))[0])

        return cls(f, name="from_grid")

    @classmethod
    def from_velocity(
        cls,
        vp: np.ndarray,
        axes: tuple[np.ndarray, ...],
        *,
        f_max: float,
        elements_per_wavelength: float = 1.0,
        min_size: float | None = None,
        max_size: float | None = None,
    ) -> MeshSizeField:
        r"""Resolution-driven size from a velocity model: the local element size
        is the shortest local wavelength divided by ``elements_per_wavelength``,

        .. math:: h(\mathbf{x}) = \frac{v_p(\mathbf{x})}{f_{\max}\,
                  (\text{elements per wavelength})},

        so the mesh is automatically finer in slow (short-wavelength) material.
        For degree-4 GLL, ``elements_per_wavelength`` near 1 resolves the field
        well (five nodes per element); raise it for higher accuracy. Sizes are
        clamped to ``[min_size, max_size]`` when given.
        """
        vp = np.asarray(vp, float)
        h = vp / (float(f_max) * float(elements_per_wavelength))
        if min_size is not None:
            h = np.maximum(h, float(min_size))
        if max_size is not None:
            h = np.minimum(h, float(max_size))
        return cls.from_grid(h, axes)


# ---------------------------------------------------------------------------
# Vertical layering + extrusion (pure NumPy; the 3-D robustness path)
# ---------------------------------------------------------------------------
def layer_fractions(
    size_field: MeshSizeField,
    z_top: float,
    z_bottom: float,
    xy_ref: tuple[float, ...] = (0.0, 0.0),
    *,
    max_layers: int = 4096,
) -> np.ndarray:
    """Fractional layer boundaries ``[0, ..., 1]`` in depth whose spacing follows
    ``size_field`` down a reference column.

    Walks from ``z_top`` to ``z_bottom`` stepping by the local size, then
    normalizes to ``[0, 1]``; every column later reuses these fractions (scaled
    to its own top/bottom), giving a conforming, depth-graded extrusion.
    """
    z0, z1 = float(z_top), float(z_bottom)
    zs = [z0]
    z = z0
    for _ in range(int(max_layers)):
        h = max(size_field(*xy_ref, z), (z1 - z0) * 1e-4)
        z = min(z + h, z1)
        zs.append(z)
        if z >= z1:
            break
    else:
        raise ValueError(
            f"layer_fractions: size field too fine — reached max_layers="
            f"{max_layers} before z_bottom={z1}. Coarsen the size field or "
            f"raise max_layers."
        )
    # merge a degenerate thin final remainder into the last full layer
    if len(zs) >= 3 and (zs[-1] - zs[-2]) < 0.5 * (zs[-2] - zs[-3]):
        zs.pop(-2)
    zs = np.array(zs)
    return (zs - z0) / (z1 - z0 + 1e-30)


def extrude_footprint(
    foot_xy: np.ndarray,
    foot_quads: np.ndarray,
    fracs: np.ndarray,
    z_bottom: float,
    *,
    topography: Callable | None = None,
    z_top: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Extrude a quad footprint into hexahedra.

    Parameters
    ----------
    foot_xy : ndarray, shape (M, 2)
        Footprint node coordinates ``(x, y)``.
    foot_quads : ndarray, shape (Q, 4)
        Footprint quad connectivity (node indices).
    fracs : ndarray, shape (L + 1,)
        Fractional depths ``0 = surface`` ... ``1 = bottom`` (see
        :func:`layer_fractions`).
    z_bottom : float
        Flat bottom depth.
    topography : callable, optional
        ``topography(x, y) -> surface z`` (downward positive; a hill is a
        *smaller* z). Flat top at ``z_top`` when omitted.

    Returns
    -------
    vertices : ndarray, shape ((L+1)*M, 3)
    hexes : ndarray, shape (Q*L, 8)
    """
    foot_xy = np.asarray(foot_xy, float)
    foot_quads = np.asarray(foot_quads, np.int64)
    fracs = np.asarray(fracs, float)
    M = foot_xy.shape[0]
    L = fracs.size - 1
    x, y = foot_xy[:, 0], foot_xy[:, 1]
    ztop = (
        np.asarray(topography(x, y), float)
        if topography is not None
        else np.full(M, float(z_top))
    )
    # node (layer l, footprint i) -> global id l*M + i; z = ztop + frac*(zb - ztop)
    Z = ztop[None, :] + fracs[:, None] * (float(z_bottom) - ztop[None, :])  # (L+1, M)
    verts = np.empty(((L + 1) * M, 3))
    verts[:, 0] = np.tile(x, L + 1)
    verts[:, 1] = np.tile(y, L + 1)
    verts[:, 2] = Z.reshape(-1)
    # each hex joins footprint quad (a,b,c,d) on layer l (ids l*M + quad) to the
    # same quad on layer l+1 (ids (l+1)*M + quad); node id = layer*M + footprint.
    layer_off = (np.arange(L) * M)[:, None, None]  # (L, 1, 1)
    lo = layer_off + foot_quads[None]  # (L, Q, 4)
    hexes = np.concatenate([lo, lo + M], axis=2).reshape(L * foot_quads.shape[0], 8)
    return verts, hexes


# ---------------------------------------------------------------------------
# gmsh polygon -> recombined quads (shared by the 2-D mesh and the 3-D footprint)
# ---------------------------------------------------------------------------
def _recombined_quad_mesh(
    boundary: list,
    size_callback: Callable,
) -> tuple[np.ndarray, np.ndarray]:
    """Mesh a polygon under a size callback and recombine triangles to quads.

    Returns ``(points_xy (n, 2), quads (nq, 4))``; raises if recombination
    produced no quadrilaterals.
    """
    pygmsh = _require("pygmsh")
    gmsh = _require("gmsh")
    _OPTS = (
        "Mesh.Algorithm",
        "Mesh.RecombineAll",
        "Mesh.RecombinationAlgorithm",
        "Mesh.SubdivisionAlgorithm",
    )
    with pygmsh.geo.Geometry() as geom:
        poly = geom.add_polygon(boundary)
        geom.set_mesh_size_callback(size_callback)
        # Save/restore the global gmsh options so this call does not leak
        # settings into other gmsh users in the same session.
        saved = {k: gmsh.option.getNumber(k) for k in _OPTS}
        try:
            # Frontal-Delaunay-for-quads mesher + Blossom recombination is the
            # robust all-quad recipe. The "full-quad" recombiner (algorithm 2/3)
            # instead needs an even boundary-segment count and fails with "1D
            # mesh cannot be divided by 2" on irregular (e.g. topographic)
            # polygons.
            gmsh.option.setNumber("Mesh.Algorithm", 8)  # Frontal-Delaunay quads
            gmsh.option.setNumber("Mesh.RecombineAll", 1)
            gmsh.option.setNumber("Mesh.RecombinationAlgorithm", 1)  # Blossom
            geom.set_recombined_surfaces([poly.surface])
            mesh = geom.generate_mesh(dim=2)
            leftover = _cells(mesh, "triangle")
            if leftover is not None and len(leftover):
                # Blossom is a maximum-weight *perfect* matching over the
                # triangle-adjacency graph: with an odd triangle count, or a
                # graph admitting no perfect matching (routine under a strongly
                # graded size field, near-certain against a many-segment
                # topographic polyline), it leaves triangles behind. The
                # subdivision recombiner splits every remaining triangle into
                # three quads globally and conformingly, so it always yields an
                # all-quad mesh — at the price of a somewhat less regular one,
                # which is why it is the fallback and not the default.
                gmsh.option.setNumber("Mesh.SubdivisionAlgorithm", 1)
                gmsh.model.mesh.clear()
                mesh = geom.generate_mesh(dim=2)
        finally:
            for k, v in saved.items():
                gmsh.option.setNumber(k, v)
    quads = _cells(mesh, "quad")
    if quads is None or len(quads) == 0:
        raise RuntimeError(
            "gmsh produced no quadrilaterals (recombination failed); try a "
            "smoother size field or a coarser mesh."
        )
    tris = _cells(mesh, "triangle")
    if tris is not None and len(tris):
        raise RuntimeError(
            f"gmsh left {len(tris)} unrecombined triangle(s); the tensor-product "
            "GLL basis needs an all-quad mesh. Smooth the size field or relax the "
            "surface sampling so recombination completes."
        )
    return mesh.points[:, :2], quads


# ---------------------------------------------------------------------------
# 2-D generator (gmsh polygon -> recombined quads)
# ---------------------------------------------------------------------------
def box_mesh_2d(
    *,
    width: float,
    depth: float,
    degree: int,
    size_field: MeshSizeField,
    topography: Callable[[np.ndarray], np.ndarray] | None = None,
    ox: float = 0.0,
    oz: float = 0.0,
    n_surface: int | None = None,
) -> SpectralMesh2D:
    """Quadrilateral mesh of ``[ox, ox+width] x [oz, oz+depth]`` (``x``, ``z``
    down) with regular sides/bottom and an optional irregular top.

    ``topography(x) -> surface z`` sets the top edge (downward positive; flat top
    at ``oz`` when omitted). ``size_field`` controls local element size. gmsh
    meshes the polygon and recombines to quads.

    The polyline through the surface samples *is* the model boundary — gmsh
    meshes exactly that polygon — so anything shorter than the local sample
    spacing is gone from the geometry. The samples are therefore placed
    adaptively, walking left to right by the size field's own local value at
    the surface, which keeps them in step with the elements gmsh will build
    against them. A uniform count derived from one central probe (the previous
    behaviour) silently flattens relief wherever the field is finer than at the
    centre — exactly the laterally varying case ``MeshSizeField.from_velocity``
    produces. Pass an integer ``n_surface`` to force uniform sampling instead.
    """
    x0, x1 = float(ox), float(ox + width)
    z_bot = float(oz + depth)
    if topography is None:
        boundary = [[x0, z_bot], [x1, z_bot], [x1, float(oz)], [x0, float(oz)]]
    else:

        def _z_at(x: float) -> float:
            return float(np.asarray(topography(np.array([x])), float)[0])

        if n_surface is None:
            # march along the surface, stepping by the *local* surface element
            # size (a tall hill sits above oz, and a depth-graded field would
            # otherwise mis-size the sampling)
            xs_list = [x0]
            while xs_list[-1] < x1:
                xk = xs_list[-1]
                step = float(size_field(xk, _z_at(xk)))
                if not np.isfinite(step) or step <= 0.0:
                    raise ValueError(
                        f"size_field returned {step!r} at x={xk!r}; the "
                        "surface sampling needs a positive, finite element size"
                    )
                xs_list.append(min(xk + step, x1))
                if len(xs_list) > 1_000_000:  # runaway guard
                    raise ValueError(
                        "surface sampling did not terminate; the size field is "
                        "far finer than the model width"
                    )
            xs = np.array(
                xs_list if len(xs_list) >= 4 else list(np.linspace(x0, x1, 4))
            )
        else:
            xs = np.linspace(x0, x1, int(n_surface))
        zt = np.asarray(topography(xs), float)
        if np.any(zt >= z_bot):
            raise ValueError(
                "topography reaches or passes the model bottom "
                f"(max surface z {float(zt.max()):.4g} >= z_bot {z_bot:.4g}); "
                "the boundary polygon would self-intersect"
            )
        top = [[float(xs[k]), float(zt[k])] for k in range(xs.size - 1, -1, -1)]
        boundary = [[x0, z_bot], [x1, z_bot], *top]

    # gmsh 2-D lives in the XY plane, so physical z is gmsh's y. The trailing
    # *_ absorbs the `lc` argument gmsh >= 4.9 appends: without it the callback
    # raises inside a ctypes trampoline, which gmsh swallows — it then meshes
    # uniformly, silently ignoring the size field.
    points, quads = _recombined_quad_mesh(
        boundary, lambda dim, tag, x, y, z, *_: size_field(x, y)
    )
    return SpectralMesh2D.from_quads(points, quads, degree)


# ---------------------------------------------------------------------------
# 3-D generator (gmsh footprint quads -> vertical extrusion to hexes)
# ---------------------------------------------------------------------------
def box_mesh_3d(
    *,
    width: float,
    breadth: float,
    depth: float,
    degree: int,
    size_field: MeshSizeField,
    topography: Callable[[np.ndarray, np.ndarray], np.ndarray] | None = None,
    ox: float = 0.0,
    oy: float = 0.0,
    oz: float = 0.0,
    layers: np.ndarray | None = None,
) -> SpectralMesh3D:
    """Hexahedral mesh of the box ``[ox,ox+width] x [oy,oy+breadth] x
    [oz,oz+depth]`` with regular sides/bottom and an optional irregular top.

    The horizontal footprint is meshed into quads by gmsh (lateral size from
    ``size_field`` evaluated at the surface); the footprint is extruded to the
    flat bottom through graded layers (depth size from ``size_field``, or the
    explicit fractional boundaries ``layers``), with the top deformed to
    ``topography(x, y) -> surface z``.
    """
    foot_xy, foot_quads = _footprint_quads(
        width, breadth, size_field, ox, oy, oz, topography
    )
    if layers is None:
        xc, yc = ox + width / 2.0, oy + breadth / 2.0
        z_top_ref = (
            float(topography(np.array([xc]), np.array([yc]))[0])
            if topography is not None
            else float(oz)
        )
        layers = layer_fractions(size_field, z_top_ref, oz + depth, (xc, yc))
    verts, hexes = extrude_footprint(
        foot_xy,
        foot_quads,
        layers,
        oz + depth,
        topography=topography,
        z_top=oz,
    )
    return SpectralMesh3D.from_hex(verts, hexes, degree)


def _footprint_quads(width, breadth, size_field, ox, oy, oz, topography):
    """gmsh 2-D quad mesh of the horizontal footprint rectangle."""
    x0, x1 = float(ox), float(ox + width)
    y0, y1 = float(oy), float(oy + breadth)

    def zsurf(x, y):
        if topography is None:
            return float(oz)
        return float(np.asarray(topography(np.array([x]), np.array([y])))[0])

    boundary = [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]
    # trailing *_: see the note in box_mesh_2d on the gmsh >= 4.9 callback arity
    return _recombined_quad_mesh(
        boundary, lambda dim, tag, x, y, z, *_: size_field(x, y, zsurf(x, y))
    )


def _cells(mesh, kind: str):
    """Connectivity of *every* cell block of type ``kind`` in a meshio mesh.

    All matching blocks are concatenated, not just the first: meshio keeps one
    block per gmsh entity / physical group, so returning block zero would both
    truncate the mesh and let the leftover-triangle guard in
    :func:`_recombined_quad_mesh` read an empty first ``triangle`` block while
    later blocks still hold real triangles.
    """
    blocks = [
        np.asarray(block.data, np.int64)
        for block in getattr(mesh, "cells", [])
        if getattr(block, "type", None) == kind
    ]
    return np.concatenate(blocks, axis=0) if blocks else None
