r"""Spectral-element meshes: quadrilateral (2-D) and hexahedral (3-D).

:class:`SpectralMesh2D` and :class:`SpectralMesh3D` each own the GLL basis, the
global node table (``coords`` / ``ibool``), the per-node curvilinear metric
terms that map the reference element to physical space, the diagonal-mass
geometry factor, and the tagged free-surface nodes. Because every node carries
the full inverse Jacobian, straight-sided elements of arbitrary shape —
including meshes with surface topography — run through the same element kernels
as a regular box.

Build a mesh with :meth:`structured` (a rectangular box over a model extent) or
import an unstructured mesh (:meth:`from_quads` / :meth:`from_hex` /
:meth:`from_meshio`) — topographic meshes come from the generators in
:mod:`~swit.physics.deepsem.meshgen` (gmsh/pygmsh) through these import paths.
Coordinates are ``(x, z)`` in 2-D and ``(x, y, z)`` in 3-D, ``z`` increasing
downward; the propagator maps acquisition ``(z, [y,] x)`` columns onto this.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from swit.physics.deepsem.element import (
    HEX_CORNER_SIGNS,
    gll_basis,
    lagrange_interpolants,
    order_hex,
    order_quad,
    q4_shape,
    q4_shape_deriv,
    q8_shape,
    q8_shape_deriv,
)

__all__ = [
    "MeshQualityReport",
    "PointLocation",
    "SpectralMesh2D",
    "SpectralMesh3D",
]


# ---------------------------------------------------------------------------
# Tolerance-based node merging (shared by from_quads / from_hex)
# ---------------------------------------------------------------------------
def _merge_gll_points(points: np.ndarray, tol: float) -> tuple[np.ndarray, np.ndarray]:
    """Merge coincident GLL points into global nodes: ``points (M, d)`` ->
    ``(coords (n_nodes, d), ids (M,))``.

    Plain rounded-key hashing (``round(coord / tol)``) is *bin quantisation*,
    not a tolerance test: two floating-point realizations of the same physical
    node — computed from two adjacent elements' corner sets — can straddle a
    bin boundary, split into two global nodes, and leave a zero-width crack in
    the mesh that fails silently (a spurious internal free surface). Here the
    fast bin pass (vectorised ``np.unique`` on quantised keys) is followed by
    a KD-tree sweep that unions occupied bins whose representative points sit
    within ``tol`` of each other, so the merge honours the true Euclidean
    tolerance regardless of bin boundaries.
    """
    points = np.asarray(points, dtype=np.float64)
    keys = np.floor(points / float(tol)).astype(np.int64)
    _, first, inverse = np.unique(keys, axis=0, return_index=True, return_inverse=True)
    reps = points[first]  # representative per occupied bin
    inverse = inverse.reshape(-1)
    try:
        from scipy.spatial import cKDTree

        pairs = cKDTree(reps).query_pairs(r=float(tol), output_type="ndarray")
    except ImportError:  # pragma: no cover - scipy ships with swit
        pairs = np.zeros((0, 2), dtype=np.int64)  # bin-level merge only
    parent = np.arange(reps.shape[0])

    def find(a: int) -> int:
        while parent[a] != a:
            parent[a] = parent[parent[a]]  # path halving
            a = parent[a]
        return a

    for a, b in pairs:
        ra, rb = find(int(a)), find(int(b))
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)
    roots = np.fromiter(
        (find(i) for i in range(parent.size)), dtype=np.int64, count=parent.size
    )
    uniq_roots, compact = np.unique(roots, return_inverse=True)
    return reps[uniq_roots], compact[inverse]


def _check_mesh_conformity(coords: np.ndarray, hits: dict, what: str) -> None:
    """Refuse defective meshes at build time instead of failing silently.

    ``hits`` maps a facet (edge/face) key — the sorted tuple of its corner
    global node ids — to the list of elements touching it. Two defects are
    detected: a facet shared by more than two elements (duplicated/overlapping
    elements), and two *distinct* boundary facets at the same physical
    location (a zero-width crack, e.g. from unmerged duplicate nodes in an
    imported mesh). Both couple elements incorrectly and would otherwise
    surface only as subtly wrong wavefields. Note: a *split-facet* hanging
    node (a T-junction where a long edge faces two short ones) has distinct
    facet keys on either side and is not detected here — conforming input is
    still the importer's responsibility.
    """
    span = float(np.max(np.ptp(coords, axis=0)))
    tol = max(span, 1.0) * 1.0e-9
    seen: dict[tuple, tuple] = {}
    for key, hlist in hits.items():
        if len(hlist) > 2:
            raise ValueError(
                f"nonconforming mesh: {what} with corner nodes {key} is shared "
                f"by {len(hlist)} elements (duplicated/overlapping elements); "
                f"the tensor-product SEM requires a conforming mesh"
            )
        if len(hlist) == 1:
            geo = tuple(sorted(tuple(round(c / tol) for c in coords[g]) for g in key))
            prev = seen.get(geo)
            if prev is not None and prev != key:
                raise ValueError(
                    f"cracked mesh: boundary {what}s with corner nodes {prev} "
                    f"and {key} coincide geometrically but use different "
                    f"global nodes — coincident nodes were not merged (raise "
                    f"the merge tolerance `tol`, or fix the imported mesh)"
                )
            seen[geo] = key


class SpectralMesh2D:
    """Continuous GLL spectral-element mesh of straight-sided quads.

    Attributes
    ----------
    degree : int
        GLL polynomial degree; each element carries ``(degree+1)**2`` nodes.
    nodes, weights, deriv : ndarray
        1-D GLL nodes, quadrature weights, and the nodal derivative matrix.
    coords : ndarray, shape (n_nodes, 2)
        Global node coordinates ``(x, z)`` (z increasing downward).
    ibool : ndarray, shape (n_elements, degree+1, degree+1)
        Global node id of each element-local node ``[i_xi, j_eta]``.
    xix, etax, xiz, etaz : ndarray, shape (n_elements, degree+1, degree+1)
        Inverse-Jacobian metric terms (``d xi/dx`` etc.) at every node.
    weight_jac : ndarray
        GLL quadrature weight times ``|J|`` at every node.
    mass_geometry : ndarray, shape (n_nodes,)
        Assembled diagonal-mass geometry factor (the physical mass adds
        the nodal density).
    free_surface_nodes : ndarray
        Global ids on the free surface (diagnostic).

    Notes
    -----
    Only straight-sided quadrilaterals are supported (bilinear geometry
    with GLL solution nodes); smooth topography is approximated by
    refining the surface elements. Build a mesh with one of the
    classmethods rather than the raw constructor.
    """

    def __init__(
        self,
        degree: int,
        coords: np.ndarray,
        ibool: np.ndarray,
        element_corners: np.ndarray,
        *,
        structured_shape: tuple[int, int] | None = None,
        structured_node_ids: np.ndarray | None = None,
    ):
        self.degree = int(degree)
        self.nodes, self.weights, self.deriv = gll_basis(self.degree)
        self.p1 = self.degree + 1
        self.coords = np.asarray(coords, dtype=np.float64)
        self.ibool = np.asarray(ibool, dtype=np.int64)
        self.element_corners = np.asarray(element_corners, dtype=np.float64)
        if self.coords.ndim != 2 or self.coords.shape[1] != 2:
            raise ValueError("coords must have shape (n_nodes, 2)")
        if self.ibool.ndim != 3 or self.ibool.shape[1:] != (self.p1, self.p1):
            raise ValueError(
                f"ibool must have shape (n_elements, {self.p1}, {self.p1})"
            )
        self.n_nodes = self.coords.shape[0]
        self.n_elements = self.ibool.shape[0]
        # structured-grid metadata (node ids on the (nx, nz) lattice); unused
        # inside deepsem itself, kept for regular-grid post-processing/plotting
        self.structured_shape = structured_shape
        self.structured_node_ids = structured_node_ids

        self._build_geometry()
        self._build_boundary()

    # ------------------------------------------------------------------
    # Constructors
    # ------------------------------------------------------------------
    @classmethod
    def structured(
        cls,
        *,
        degree: int,
        nx_elements: int,
        nz_elements: int,
        width: float,
        depth: float,
        ox: float = 0.0,
        oz: float = 0.0,
    ) -> SpectralMesh2D:
        """Rectangular box mesh over ``[ox, ox+width] x [oz, oz+depth]``."""
        degree = int(degree)
        nx_el, nz_el = int(nx_elements), int(nz_elements)
        if nx_el < 1 or nz_el < 1:
            raise ValueError("element counts must be positive")
        nodes, _, _ = gll_basis(degree)
        p1 = degree + 1
        nx_nodes = nx_el * degree + 1
        nz_nodes = nz_el * degree + 1
        dx_e = float(width) / nx_el
        dz_e = float(depth) / nz_el
        node_ids = np.arange(nx_nodes * nz_nodes, dtype=np.int64).reshape(
            nx_nodes, nz_nodes
        )
        node_x = np.zeros((nx_nodes, nz_nodes))
        node_z = np.zeros((nx_nodes, nz_nodes))
        local_x = 0.5 * dx_e * (nodes + 1.0)
        local_z = 0.5 * dz_e * (nodes + 1.0)
        ibool = np.empty((nx_el * nz_el, p1, p1), dtype=np.int64)
        corners = np.empty((nx_el * nz_el, 4, 2), dtype=np.float64)
        e = 0
        for ex in range(nx_el):
            for ez in range(nz_el):
                sx = slice(ex * degree, ex * degree + p1)
                sz = slice(ez * degree, ez * degree + p1)
                node_x[sx, sz] = ox + ex * dx_e + local_x[:, None]
                node_z[sx, sz] = oz + ez * dz_e + local_z[None, :]
                ibool[e] = node_ids[sx, sz]
                x0, x1 = ox + ex * dx_e, ox + (ex + 1) * dx_e
                z0, z1 = oz + ez * dz_e, oz + (ez + 1) * dz_e
                corners[e] = [[x0, z0], [x1, z0], [x1, z1], [x0, z1]]
                e += 1
        coords = np.column_stack((node_x.reshape(-1), node_z.reshape(-1)))
        return cls(
            degree,
            coords,
            ibool,
            corners,
            structured_shape=(nx_nodes, nz_nodes),
            structured_node_ids=node_ids,
        )

    @classmethod
    def from_quads(
        cls,
        vertices: np.ndarray,
        quads: np.ndarray,
        degree: int,
        *,
        tol: float | None = None,
    ) -> SpectralMesh2D:
        """Build from straight-sided quads: ``vertices (nv, 2+)``,
        ``quads (nq, 4)`` corner indices.

        Nodes shared between elements are merged by rounded coordinate, so
        the mesh is continuous. Only the first two coordinate columns are
        used (``x, z``).
        """
        vertices = np.asarray(vertices, dtype=np.float64)
        quads = np.asarray(quads, dtype=np.int64)
        if vertices.ndim != 2 or vertices.shape[1] < 2:
            raise ValueError("vertices must have shape (n_vertices, >=2)")
        if quads.ndim != 2 or quads.shape[1] != 4:
            raise ValueError("quads must have shape (n_elements, 4)")
        xz = vertices[:, :2]
        span = float(np.max(np.ptp(xz, axis=0)))
        tol = float(tol) if tol is not None else max(span, 1.0) * 1.0e-10

        nodes, _, _ = gll_basis(degree)
        p1 = degree + 1
        ne = quads.shape[0]
        corners = np.empty((ne, 4, 2), dtype=np.float64)
        for e, quad in enumerate(quads):
            corners[e] = order_quad(xz[quad])
        # all GLL points of all elements in one contraction: N (p1^2, 4)
        N = np.stack([q4_shape(xi, eta) for xi in nodes for eta in nodes])
        points = np.einsum("na,eac->enc", N, corners).reshape(-1, 2)
        coords, ids = _merge_gll_points(points, tol)
        ibool = ids.reshape(ne, p1, p1)
        return cls(
            degree,
            coords,
            ibool,
            corners,
        )

    @classmethod
    def from_meshio(
        cls,
        mesh: Any,
        degree: int,
    ) -> SpectralMesh2D:
        """Build from a ``meshio`` mesh (e.g. ``pygmsh.generate_mesh()`` or
        ``meshio.read('mesh.msh')``).

        The mesh must contain at least one ``"quad"`` cell block; triangles are
        not supported (the tensor-product GLL basis requires quadrilaterals —
        generate the mesh with recombination enabled).

        *Every* quad block is taken, not just the first. ``meshio`` does not
        merge cells of one type across gmsh entities or physical groups, so a
        ``.msh`` with two physical surfaces arrives as two ``quad`` blocks;
        reading only the first would silently drop the rest of the model. That
        failure is invisible downstream — the truncated mesh builds, has a
        positive mass vector, and passes the conformity check (the retained
        region is internally conforming) — while the discarded region's
        interface becomes a spurious internal free surface.
        """
        points = np.asarray(mesh.points, dtype=np.float64)
        blocks = [
            np.asarray(block.data, dtype=np.int64)
            for block in getattr(mesh, "cells", [])
            if getattr(block, "type", None) == "quad"
        ]
        if not blocks:
            raise ValueError(
                "meshio mesh has no 'quad' cell block; SEM requires "
                "quadrilateral elements (recombine the mesh into quads)"
            )
        return cls.from_quads(
            points[:, :2],
            np.concatenate(blocks, axis=0),
            degree,
        )

    # ------------------------------------------------------------------
    # Geometry
    # ------------------------------------------------------------------
    def _build_geometry(self) -> None:
        """Curvilinear metrics and diagonal-mass geometry at every node."""
        p1, w = self.p1, self.weights
        corners = self.element_corners  # (n_elem, 4, 2)
        cx, cz = corners[:, :, 0], corners[:, :, 1]
        self.xix = np.empty((self.n_elements, p1, p1))
        self.etax = np.empty_like(self.xix)
        self.xiz = np.empty_like(self.xix)
        self.etaz = np.empty_like(self.xix)
        self.weight_jac = np.empty_like(self.xix)
        for i, xi in enumerate(self.nodes):
            for j, eta in enumerate(self.nodes):
                d_dxi, d_deta = q4_shape_deriv(xi, eta)
                x_xi = cx @ d_dxi
                x_eta = cx @ d_deta
                z_xi = cz @ d_dxi
                z_eta = cz @ d_deta
                jac = x_xi * z_eta - x_eta * z_xi  # (n_elem,)
                if np.any(jac <= 0.0):
                    raise ValueError(
                        "SpectralMesh2D: non-positive Jacobian — check element "
                        "orientation / for degenerate (folded) elements"
                    )
                self.xix[:, i, j] = z_eta / jac
                self.etax[:, i, j] = -z_xi / jac
                self.xiz[:, i, j] = -x_eta / jac
                self.etaz[:, i, j] = x_xi / jac
                self.weight_jac[:, i, j] = w[i] * w[j] * jac
        self.mass_geometry = np.zeros(self.n_nodes)
        np.add.at(
            self.mass_geometry, self.ibool.reshape(-1), self.weight_jac.reshape(-1)
        )

    # ------------------------------------------------------------------
    # Boundary tagging (free surface)
    # ------------------------------------------------------------------
    def _build_boundary(self) -> None:
        deg = self.degree
        # Each element edge, keyed by its two (sorted) corner global ids.
        # local slices: (node ids along the edge, its two corner locals)
        edges = {
            "W": ((slice(None), 0, slice(None)), (0, 0), (0, deg)),
            "E": ((slice(None), deg, slice(None)), (deg, 0), (deg, deg)),
            "S": ((slice(None), slice(None), 0), (0, 0), (deg, 0)),
            "N": ((slice(None), slice(None), deg), (0, deg), (deg, deg)),
        }
        edge_hits: dict[tuple[int, int], list] = {}
        for e in range(self.n_elements):
            for _tag, (sl, ca, cb) in edges.items():
                node_ids = self.ibool[e][sl[1], sl[2]]
                gca = int(self.ibool[e, ca[0], ca[1]])
                gcb = int(self.ibool[e, cb[0], cb[1]])
                key = (min(gca, gcb), max(gca, gcb))
                edge_hits.setdefault(key, []).append((e, node_ids, gca, gcb))

        # conformity: an edge shared by >2 elements (duplicated elements), or
        # two *distinct* boundary edges at the same physical location (a
        # zero-width crack from a failed node merge), would fail silently as
        # wrong physics — refuse to build such a mesh.
        _check_mesh_conformity(self.coords, edge_hits, "edge")

        free_nodes: list[np.ndarray] = []
        boundary_nodes: list[np.ndarray] = []
        for hits in edge_hits.values():
            if len(hits) != 1:
                continue  # interior edge (shared by two elements)
            e, node_ids, gca, gcb = hits[0]
            boundary_nodes.append(node_ids)
            a = self.coords[gca]
            b = self.coords[gcb]
            edge_vec = b - a
            length = float(np.hypot(*edge_vec))
            if length == 0.0:
                continue
            centroid = self.element_corners[e].mean(axis=0)
            mid = 0.5 * (a + b)
            # outward normal: perpendicular to the edge, away from centroid
            normal = np.array([edge_vec[1], -edge_vec[0]]) / length
            if normal @ (mid - centroid) < 0.0:
                normal = -normal
            # an upward-facing boundary edge is the free surface (natural,
            # traction-free BC; no operator). Every other boundary edge is a
            # side/bottom the absorbing sponge handles geometrically.
            if normal[1] < -1.0e-8:
                free_nodes.append(node_ids)
        self.free_surface_nodes = (
            np.unique(np.concatenate(free_nodes))
            if free_nodes
            else np.zeros(0, dtype=np.int64)
        )
        self.boundary_nodes = (
            np.unique(np.concatenate(boundary_nodes))
            if boundary_nodes
            else np.zeros(0, dtype=np.int64)
        )

    # ------------------------------------------------------------------
    # Queries
    # ------------------------------------------------------------------
    def nearest_nodes(self, points: np.ndarray) -> np.ndarray:
        """Global ids of the nodes nearest each row of ``points`` ``(m, 2)``.

        Batched KD-tree query (built once and cached) — O((m + n) log n)
        instead of the O(m n) brute-force scan, which matters for dense
        receiver arrays on large meshes.
        """
        return _nearest_nodes(self, points)

    def nearest_node(self, x: float, z: float) -> int:
        """Global id of the node nearest ``(x, z)``."""
        return int(self.nearest_nodes(np.array([[x, z]], dtype=np.float64))[0])

    def locate_points(self, points: np.ndarray) -> PointLocation:
        """Locate physical points ``(m, 2)`` in the mesh.

        Returns a :class:`PointLocation` giving the owning element and the
        reference coordinate inside it, which together let a source or
        receiver be interpolated instead of snapped to the nearest GLL node.
        Points outside the mesh are projected onto the nearest element and
        reported through ``inside``/``distance`` rather than raising.
        """
        return _locate_points(self, points, 2)

    def interpolation_weights(
        self, points: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, PointLocation]:
        """Lagrange interpolation stencil for physical points ``(m, 2)``.

        Returns ``(node_ids, weights, location)`` where ``node_ids`` and
        ``weights`` are both ``(m, (degree+1)**2)``: the global ids of the
        owning element's nodes and the tensor-product Lagrange weights
        ``l_i(xi) l_j(eta)`` there. Each row of ``weights`` sums to one.
        """
        return _interpolation_weights(self, points, 2)

    def inverse_jacobian(self, elements: np.ndarray, ref: np.ndarray) -> np.ndarray:
        """``(m, 2, 2)`` metric ``d(xi, eta)/d(x, z)`` at arbitrary reference
        coordinates — the off-node counterpart of the tabulated ``xix``/etc."""
        return _inverse_jacobian(self, elements, ref, 2)

    def min_gll_spacing(self) -> float:
        """Smallest physical distance between adjacent GLL nodes over all
        elements (the length scale that sets the explicit CFL limit)."""
        return _min_gll_spacing(self, 2)

    # ------------------------------------------------------------------
    # Persistence (geometry/metrics are derived, so only the defining
    # arrays are stored; everything else is rebuilt on load)
    # ------------------------------------------------------------------
    _SAVE_KIND = "SpectralMesh2D"

    def save(self, path) -> None:
        """Persist the mesh to a compressed ``.npz`` (construction of large
        unstructured meshes is expensive; build once, reuse)."""
        np.savez_compressed(
            path,
            kind=np.array(self._SAVE_KIND),
            degree=np.array(self.degree),
            coords=self.coords,
            ibool=self.ibool,
            element_corners=self.element_corners,
        )

    @classmethod
    def load(cls, path) -> SpectralMesh2D:
        """Rebuild a mesh saved with :meth:`save`."""
        with np.load(path, allow_pickle=False) as z:
            kind = str(z["kind"])
            if kind != cls._SAVE_KIND:
                raise ValueError(f"{path!r} holds a {kind}, not {cls._SAVE_KIND}")
            return cls(int(z["degree"]), z["coords"], z["ibool"], z["element_corners"])

    @property
    def extent(self) -> tuple[float, float, float, float]:
        """``(xmin, xmax, zmin, zmax)`` bounding box of the mesh nodes."""
        x, z = self.coords[:, 0], self.coords[:, 1]
        return float(x.min()), float(x.max()), float(z.min()), float(z.max())

    def check_quality(
        self,
        *,
        velocity: Any = None,
        f_max: float | None = None,
        courant: float = 0.3,
        jacobian_floor: float = 0.1,
        aspect_warn: float = 10.0,
        resolution_target: float = 1.0,
    ) -> MeshQualityReport:
        """Inspect this mesh's element health before modeling.

        Returns a :class:`MeshQualityReport` with the scaled Jacobian, aspect
        ratio, and smallest GLL node spacing of every element, and — when
        ``velocity`` (a scalar or one P-wave speed per node) and ``f_max`` (Hz)
        are supplied — the stable time step and the resolution in elements per
        shortest wavelength. See :class:`MeshQualityReport` for the tunables.
        """
        return _mesh_quality(
            self,
            velocity=velocity,
            f_max=f_max,
            courant=courant,
            jacobian_floor=jacobian_floor,
            aspect_warn=aspect_warn,
            resolution_target=resolution_target,
        )

    def __repr__(self) -> str:
        return (
            f"SpectralMesh2D(degree={self.degree}, n_elements={self.n_elements}, "
            f"n_nodes={self.n_nodes})"
        )


# Face table: for each of the 6 hex faces, the fixed local axis/position and
# the four geometry-corner indices (into the 8 HEX_CORNER_SIGNS corners) in
# (s-, t-), (s+, t-), (s+, t+), (s-, t+) order, where (s, t) are the two free
# local axes. Used for both node-grid slicing and the bilinear surface metric.
_FACES = {
    "xi-": (0, 0, (0, 3, 7, 4)),  # fixed xi at index 0
    "xi+": (0, -1, (1, 2, 6, 5)),  # fixed xi at last index
    "eta-": (1, 0, (0, 1, 5, 4)),
    "eta+": (1, -1, (3, 2, 6, 7)),
    "zeta-": (2, 0, (0, 1, 2, 3)),
    "zeta+": (2, -1, (4, 5, 6, 7)),
}


class SpectralMesh3D:
    """Continuous GLL spectral-element mesh of straight-sided hexahedra.

    Attributes
    ----------
    degree : int
        GLL polynomial degree; each element carries ``(degree+1)**3`` nodes.
    nodes, weights, deriv : ndarray
        1-D GLL nodes, weights, and the nodal derivative matrix.
    coords : ndarray, shape (n_nodes, 3)
        Global node coordinates ``(x, y, z)`` (``z`` increasing downward).
    ibool : ndarray, shape (n_elements, p1, p1, p1)
        Global node id of each element-local node ``[i_xi, j_eta, k_zeta]``.
    xix, xiy, xiz, etax, etay, etaz, zetax, zetay, zetaz : ndarray
        Inverse-Jacobian metric terms at every node, shape ``(E, p1, p1, p1)``.
    weight_jac : ndarray
        GLL quadrature weight times ``|J|`` at every node.
    mass_geometry : ndarray, shape (n_nodes,)
        Assembled diagonal-mass geometry factor (physical mass adds density).
    free_surface_nodes, boundary_nodes : ndarray
        Global ids on the free surface / any boundary (diagnostic).
    """

    def __init__(
        self,
        degree: int,
        coords: np.ndarray,
        ibool: np.ndarray,
        element_corners: np.ndarray,
        *,
        structured_shape: tuple[int, int, int] | None = None,
        structured_node_ids: np.ndarray | None = None,
    ):
        self.degree = int(degree)
        self.nodes, self.weights, self.deriv = gll_basis(self.degree)
        self.p1 = self.degree + 1
        self.coords = np.asarray(coords, dtype=np.float64)
        self.ibool = np.asarray(ibool, dtype=np.int64)
        self.element_corners = np.asarray(element_corners, dtype=np.float64)
        if self.coords.ndim != 2 or self.coords.shape[1] != 3:
            raise ValueError("coords must have shape (n_nodes, 3)")
        p1 = self.p1
        if self.ibool.ndim != 4 or self.ibool.shape[1:] != (p1, p1, p1):
            raise ValueError(f"ibool must have shape (n_elements, {p1}, {p1}, {p1})")
        if self.element_corners.shape[1:] != (8, 3):
            raise ValueError("element_corners must have shape (n_elements, 8, 3)")
        self.n_nodes = self.coords.shape[0]
        self.n_elements = self.ibool.shape[0]
        # structured-grid metadata (node ids on the (nx, ny, nz) lattice);
        # unused inside deepsem itself, kept for regular-grid post-processing
        self.structured_shape = structured_shape
        self.structured_node_ids = structured_node_ids

        self._build_geometry()
        self._build_boundary()

    # ------------------------------------------------------------------
    # Constructors
    # ------------------------------------------------------------------
    @classmethod
    def structured(
        cls,
        *,
        degree: int,
        nx_elements: int,
        ny_elements: int,
        nz_elements: int,
        width: float,
        breadth: float,
        depth: float,
        ox: float = 0.0,
        oy: float = 0.0,
        oz: float = 0.0,
    ) -> SpectralMesh3D:
        """Rectangular box over ``[ox, ox+width] x [oy, oy+breadth] x
        [oz, oz+depth]`` (``x``, ``y``, ``z``-down).

        Topographic meshes are built by the :mod:`~swit.physics.deepsem.meshgen`
        generators (footprint + :func:`~swit.physics.deepsem.meshgen.extrude_footprint`
        into :meth:`from_hex`), which keep node coordinates consistent with the
        trilinear element geometry.
        """
        degree = int(degree)
        nx, ny, nz = int(nx_elements), int(ny_elements), int(nz_elements)
        if min(nx, ny, nz) < 1:
            raise ValueError("element counts must be positive")
        nodes, _, _ = gll_basis(degree)
        p1 = degree + 1
        nxn, nyn, nzn = nx * degree + 1, ny * degree + 1, nz * degree + 1
        dxe, dye, dze = width / nx, breadth / ny, depth / nz
        gid = np.arange(nxn * nyn * nzn, dtype=np.int64).reshape(nxn, nyn, nzn)
        lx = 0.5 * dxe * (nodes + 1.0)
        ly = 0.5 * dye * (nodes + 1.0)
        lz = 0.5 * dze * (nodes + 1.0)
        X = np.zeros((nxn, nyn, nzn))
        Y = np.zeros_like(X)
        Z = np.zeros_like(X)
        ne = nx * ny * nz
        ibool = np.empty((ne, p1, p1, p1), dtype=np.int64)
        corners = np.empty((ne, 8, 3), dtype=np.float64)
        signs = HEX_CORNER_SIGNS
        e = 0
        for ex in range(nx):
            for ey in range(ny):
                for ez in range(nz):
                    sx = slice(ex * degree, ex * degree + p1)
                    sy = slice(ey * degree, ey * degree + p1)
                    sz = slice(ez * degree, ez * degree + p1)
                    X[sx, sy, sz] = (ox + ex * dxe + lx)[:, None, None]
                    Y[sx, sy, sz] = (oy + ey * dye + ly)[None, :, None]
                    Z[sx, sy, sz] = (oz + ez * dze + lz)[None, None, :]
                    ibool[e] = gid[sx, sy, sz]
                    x0, y0, z0 = ox + ex * dxe, oy + ey * dye, oz + ez * dze
                    x1, y1, z1 = x0 + dxe, y0 + dye, z0 + dze
                    for c, (a, b, cc) in enumerate(signs):
                        corners[e, c] = [
                            x1 if a > 0 else x0,
                            y1 if b > 0 else y0,
                            z1 if cc > 0 else z0,
                        ]
                    e += 1

        coords = np.column_stack((X.reshape(-1), Y.reshape(-1), Z.reshape(-1)))
        return cls(
            degree,
            coords,
            ibool,
            corners,
            structured_shape=(nxn, nyn, nzn),
            structured_node_ids=gid,
        )

    @classmethod
    def from_hex(
        cls,
        vertices: np.ndarray,
        hexes: np.ndarray,
        degree: int,
        *,
        tol: float | None = None,
    ) -> SpectralMesh3D:
        """Build from straight-sided hexahedra: ``vertices (nv, 3+)``,
        ``hexes (nh, 8)`` corner indices.

        Nodes shared between elements are merged by rounded coordinate, so the
        mesh is continuous. Only the first three coordinate columns are used.
        Corner winding is normalized (:func:`order_hex`) so each element has a
        positive Jacobian regardless of the generator's ordering convention.
        """
        vertices = np.asarray(vertices, dtype=np.float64)
        hexes = np.asarray(hexes, dtype=np.int64)
        if vertices.ndim != 2 or vertices.shape[1] < 3:
            raise ValueError("vertices must have shape (n_vertices, >=3)")
        if hexes.ndim != 2 or hexes.shape[1] != 8:
            raise ValueError("hexes must have shape (n_elements, 8)")
        xyz = vertices[:, :3]
        span = float(np.max(np.ptp(xyz, axis=0)))
        tol = float(tol) if tol is not None else max(span, 1.0) * 1.0e-10

        nodes, _, _ = gll_basis(degree)
        p1 = degree + 1
        ne = hexes.shape[0]
        corners = np.empty((ne, 8, 3), dtype=np.float64)
        for e, hx in enumerate(hexes):
            corners[e] = order_hex(xyz[hx])
        # all GLL points of all elements in one contraction: N (p1^3, 8)
        N = np.stack(
            [q8_shape(xi, eta, zeta) for xi in nodes for eta in nodes for zeta in nodes]
        )
        points = np.einsum("na,eac->enc", N, corners).reshape(-1, 3)
        coords, ids = _merge_gll_points(points, tol)
        ibool = ids.reshape(ne, p1, p1, p1)
        return cls(
            degree,
            coords,
            ibool,
            corners,
        )

    @classmethod
    def from_meshio(
        cls,
        mesh: Any,
        degree: int,
    ) -> SpectralMesh3D:
        """Build from a ``meshio`` mesh (e.g. ``pygmsh.generate_mesh()`` or
        ``meshio.read('mesh.msh')``).

        The mesh must contain at least one ``"hexahedron"`` cell block;
        tetrahedra are not supported (the tensor-product GLL basis requires
        hexahedra — generate the mesh with recombination / transfinite volumes
        so gmsh emits hexes).

        As in the 2-D case, *every* hexahedron block is taken: ``meshio`` emits
        one block per gmsh entity / physical group, so keeping only the first
        would silently model a fraction of the domain with a spurious internal
        free surface where the dropped elements used to be.
        """
        points = np.asarray(mesh.points, dtype=np.float64)
        blocks = [
            np.asarray(block.data, dtype=np.int64)
            for block in getattr(mesh, "cells", [])
            if getattr(block, "type", None) == "hexahedron"
        ]
        if not blocks:
            raise ValueError(
                "meshio mesh has no 'hexahedron' cell block; SEM requires "
                "hexahedral elements (recombine the mesh into hexes)"
            )
        return cls.from_hex(
            points[:, :3],
            np.concatenate(blocks, axis=0),
            degree,
        )

    # ------------------------------------------------------------------
    # Geometry
    # ------------------------------------------------------------------
    def _build_geometry(self) -> None:
        """Curvilinear metrics and diagonal-mass geometry at every node."""
        p1, w = self.p1, self.weights
        ne = self.n_elements
        cx = self.element_corners[:, :, 0]
        cy = self.element_corners[:, :, 1]
        cz = self.element_corners[:, :, 2]
        shp = (ne, p1, p1, p1)
        self.xix = np.empty(shp)
        self.xiy = np.empty(shp)
        self.xiz = np.empty(shp)
        self.etax = np.empty(shp)
        self.etay = np.empty(shp)
        self.etaz = np.empty(shp)
        self.zetax = np.empty(shp)
        self.zetay = np.empty(shp)
        self.zetaz = np.empty(shp)
        self.weight_jac = np.empty(shp)
        for i, xi in enumerate(self.nodes):
            for j, eta in enumerate(self.nodes):
                for k, zeta in enumerate(self.nodes):
                    dxi, deta, dzeta = q8_shape_deriv(xi, eta, zeta)
                    J = np.empty((ne, 3, 3))
                    J[:, 0, 0] = cx @ dxi
                    J[:, 0, 1] = cx @ deta
                    J[:, 0, 2] = cx @ dzeta
                    J[:, 1, 0] = cy @ dxi
                    J[:, 1, 1] = cy @ deta
                    J[:, 1, 2] = cy @ dzeta
                    J[:, 2, 0] = cz @ dxi
                    J[:, 2, 1] = cz @ deta
                    J[:, 2, 2] = cz @ dzeta
                    detJ = np.linalg.det(J)
                    if np.any(detJ <= 0.0):
                        raise ValueError(
                            "SpectralMesh3D: non-positive Jacobian — check "
                            "element orientation / for degenerate (folded) "
                            "or badly deformed elements"
                        )
                    Jinv = np.linalg.inv(J)  # Jinv[a, b] = d(ref_a)/d(x_b)
                    self.xix[:, i, j, k] = Jinv[:, 0, 0]
                    self.xiy[:, i, j, k] = Jinv[:, 0, 1]
                    self.xiz[:, i, j, k] = Jinv[:, 0, 2]
                    self.etax[:, i, j, k] = Jinv[:, 1, 0]
                    self.etay[:, i, j, k] = Jinv[:, 1, 1]
                    self.etaz[:, i, j, k] = Jinv[:, 1, 2]
                    self.zetax[:, i, j, k] = Jinv[:, 2, 0]
                    self.zetay[:, i, j, k] = Jinv[:, 2, 1]
                    self.zetaz[:, i, j, k] = Jinv[:, 2, 2]
                    self.weight_jac[:, i, j, k] = w[i] * w[j] * w[k] * detJ
        self.mass_geometry = np.zeros(self.n_nodes)
        np.add.at(
            self.mass_geometry, self.ibool.reshape(-1), self.weight_jac.reshape(-1)
        )

    # ------------------------------------------------------------------
    # Boundary tagging (free surface)
    # ------------------------------------------------------------------
    def _face_node_ids(self, e: int, axis: int, pos: int) -> np.ndarray:
        """(p1, p1) global node ids on face ``(axis, pos)`` of element ``e``."""
        loc = self.ibool[e]
        if axis == 0:
            return loc[pos, :, :]
        if axis == 1:
            return loc[:, pos, :]
        return loc[:, :, pos]

    def _build_boundary(self) -> None:
        deg = self.degree
        # Enumerate every element face, keyed by its 4 (sorted) corner gids.
        # A face hit by one element is a boundary face; by two, interior.
        face_hits: dict[tuple[int, ...], list] = {}
        for e in range(self.n_elements):
            for _name, (axis, posref, corner_idx) in _FACES.items():
                pos = 0 if posref == 0 else deg
                node_ids = self._face_node_ids(e, axis, pos)
                # global ids of the 4 geometry corners of this face
                cg = tuple(int(g) for g in self._corner_gids(e, corner_idx))
                key = tuple(sorted(cg))
                face_hits.setdefault(key, []).append(
                    (e, axis, pos, corner_idx, node_ids)
                )

        # conformity: >2 elements on a face (duplicated elements) or two
        # distinct boundary faces at the same location (zero-width crack from
        # unmerged nodes) would fail silently as wrong physics.
        _check_mesh_conformity(self.coords, face_hits, "face")

        free_nodes: list[np.ndarray] = []
        boundary_nodes: list[np.ndarray] = []
        for hits in face_hits.values():
            if len(hits) != 1:
                continue  # interior face shared by two elements
            e, axis, pos, corner_idx, node_ids = hits[0]
            boundary_nodes.append(node_ids.reshape(-1))
            face_corners = self.element_corners[e][list(corner_idx)]  # (4, 3)
            elem_centroid = self.element_corners[e].mean(axis=0)
            face_center = face_corners.mean(axis=0)
            outward = face_center - elem_centroid
            _, normal = self._face_surface(face_corners, outward)
            # an upward-facing boundary face is the free surface (natural,
            # traction-free BC; no operator). Every other boundary face is a
            # side/bottom the absorbing sponge handles geometrically.
            if normal[2] < -1.0e-8:
                free_nodes.append(node_ids.reshape(-1))
        self.free_surface_nodes = (
            np.unique(np.concatenate(free_nodes))
            if free_nodes
            else np.zeros(0, dtype=np.int64)
        )
        self.boundary_nodes = (
            np.unique(np.concatenate(boundary_nodes))
            if boundary_nodes
            else np.zeros(0, dtype=np.int64)
        )

    def _corner_gids(self, e: int, corner_idx: tuple[int, ...]) -> np.ndarray:
        """Global node ids of the given geometry corners of element ``e``."""
        deg = self.degree
        loc = self.ibool[e]
        table = {
            0: loc[0, 0, 0],
            1: loc[deg, 0, 0],
            2: loc[deg, deg, 0],
            3: loc[0, deg, 0],
            4: loc[0, 0, deg],
            5: loc[deg, 0, deg],
            6: loc[deg, deg, deg],
            7: loc[0, deg, deg],
        }
        return np.array([table[c] for c in corner_idx], dtype=np.int64)

    def _face_surface(
        self, face_corners: np.ndarray, outward: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """GLL surface weights ``(p1, p1)`` and the outward unit normal on a
        bilinear face given its 4 corners (in Q4 (s,t) order)."""
        p1, w, nodes = self.p1, self.weights, self.nodes
        surf_w = np.empty((p1, p1))
        nsum = np.zeros(3)
        for a, s in enumerate(nodes):
            for b, t in enumerate(nodes):
                ds, dt = q4_shape_deriv(s, t)
                tang_s = ds @ face_corners  # (3,)
                tang_t = dt @ face_corners
                nvec = np.cross(tang_s, tang_t)
                area = float(np.linalg.norm(nvec))
                surf_w[a, b] = w[a] * w[b] * area
                nsum += nvec
        normal = nsum / (np.linalg.norm(nsum) + 1e-300)
        if normal @ outward < 0.0:
            normal = -normal
        return surf_w, normal

    # ------------------------------------------------------------------
    # Queries
    # ------------------------------------------------------------------
    def nearest_nodes(self, points: np.ndarray) -> np.ndarray:
        """Global ids of the nodes nearest each row of ``points`` ``(m, 3)``.

        Batched KD-tree query (built once and cached) — O((m + n) log n)
        instead of the O(m n) brute-force scan, which matters for dense
        receiver arrays on large meshes.
        """
        return _nearest_nodes(self, points)

    def nearest_node(self, x: float, y: float, z: float) -> int:
        """Global id of the node nearest ``(x, y, z)``."""
        return int(self.nearest_nodes(np.array([[x, y, z]], dtype=np.float64))[0])

    def locate_points(self, points: np.ndarray) -> PointLocation:
        """Locate physical points ``(m, 3)`` in the mesh.

        Returns a :class:`PointLocation` giving the owning element and the
        reference coordinate inside it, which together let a source or
        receiver be interpolated instead of snapped to the nearest GLL node.
        Points outside the mesh are projected onto the nearest element and
        reported through ``inside``/``distance`` rather than raising.
        """
        return _locate_points(self, points, 3)

    def interpolation_weights(
        self, points: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, PointLocation]:
        """Lagrange interpolation stencil for physical points ``(m, 3)``.

        Returns ``(node_ids, weights, location)``, both arrays
        ``(m, (degree+1)**3)``: the global ids of the owning element's nodes
        and the tensor-product Lagrange weights ``l_i(xi) l_j(eta) l_k(zeta)``
        there. Each row of ``weights`` sums to one.
        """
        return _interpolation_weights(self, points, 3)

    def inverse_jacobian(self, elements: np.ndarray, ref: np.ndarray) -> np.ndarray:
        """``(m, 3, 3)`` metric ``d(xi, eta, zeta)/d(x, y, z)`` at arbitrary
        reference coordinates — the off-node counterpart of the tabulated
        ``xix``/etc."""
        return _inverse_jacobian(self, elements, ref, 3)

    def min_gll_spacing(self) -> float:
        """Smallest physical distance between adjacent GLL nodes over all
        elements (the length scale that sets the explicit CFL limit)."""
        return _min_gll_spacing(self, 3)

    # ------------------------------------------------------------------
    # Persistence (geometry/metrics are derived, so only the defining
    # arrays are stored; everything else is rebuilt on load)
    # ------------------------------------------------------------------
    _SAVE_KIND = "SpectralMesh3D"

    def save(self, path) -> None:
        """Persist the mesh to a compressed ``.npz`` (construction of large
        unstructured meshes is expensive; build once, reuse)."""
        np.savez_compressed(
            path,
            kind=np.array(self._SAVE_KIND),
            degree=np.array(self.degree),
            coords=self.coords,
            ibool=self.ibool,
            element_corners=self.element_corners,
        )

    @classmethod
    def load(cls, path) -> SpectralMesh3D:
        """Rebuild a mesh saved with :meth:`save`."""
        with np.load(path, allow_pickle=False) as z:
            kind = str(z["kind"])
            if kind != cls._SAVE_KIND:
                raise ValueError(f"{path!r} holds a {kind}, not {cls._SAVE_KIND}")
            return cls(int(z["degree"]), z["coords"], z["ibool"], z["element_corners"])

    @property
    def extent(self) -> tuple[float, float, float, float, float, float]:
        """``(xmin, xmax, ymin, ymax, zmin, zmax)`` bounding box."""
        x, y, z = self.coords[:, 0], self.coords[:, 1], self.coords[:, 2]
        return (
            float(x.min()),
            float(x.max()),
            float(y.min()),
            float(y.max()),
            float(z.min()),
            float(z.max()),
        )

    def check_quality(
        self,
        *,
        velocity: Any = None,
        f_max: float | None = None,
        courant: float = 0.3,
        jacobian_floor: float = 0.1,
        aspect_warn: float = 10.0,
        resolution_target: float = 1.0,
    ) -> MeshQualityReport:
        """Inspect this mesh's element health before modeling.

        Returns a :class:`MeshQualityReport` with the scaled Jacobian, aspect
        ratio, and smallest GLL node spacing of every element, and — when
        ``velocity`` (a scalar or one P-wave speed per node) and ``f_max`` (Hz)
        are supplied — the stable time step and the resolution in elements per
        shortest wavelength. See :class:`MeshQualityReport` for the tunables.
        """
        return _mesh_quality(
            self,
            velocity=velocity,
            f_max=f_max,
            courant=courant,
            jacobian_floor=jacobian_floor,
            aspect_warn=aspect_warn,
            resolution_target=resolution_target,
        )

    def __repr__(self) -> str:
        return (
            f"SpectralMesh3D(degree={self.degree}, "
            f"n_elements={self.n_elements}, n_nodes={self.n_nodes})"
        )


# ---------------------------------------------------------------------------
# Mesh health check (used by SpectralMesh2D/3D.check_quality)
# ---------------------------------------------------------------------------
# Reference-corner sign patterns and edges for the geometry corners.
_QUAD_CORNER_SIGNS = np.array([(-1, -1), (1, -1), (1, 1), (-1, 1)], dtype=float)
_QUAD_EDGES = [(0, 1), (1, 2), (2, 3), (3, 0)]
_HEX_EDGES = [
    (0, 1),
    (1, 2),
    (2, 3),
    (3, 0),  # bottom face
    (4, 5),
    (5, 6),
    (6, 7),
    (7, 4),  # top face
    (0, 4),
    (1, 5),
    (2, 6),
    (3, 7),  # verticals
]


@dataclass
class MeshQualityReport:
    """Element-health summary produced by ``SpectralMesh2D/3D.check_quality``.

    Geometric fields are always populated; the stability and resolution fields
    are ``None`` unless a velocity was supplied to the check.
    """

    dim: int
    degree: int
    n_elements: int
    n_nodes: int

    # -- shape quality --------------------------------------------------
    min_scaled_jacobian: float
    worst_jacobian_element: int
    max_aspect_ratio: float
    worst_aspect_element: int

    # -- length scales --------------------------------------------------
    min_gll_spacing: float
    min_edge_length: float
    max_edge_length: float

    # -- stability & resolution (require a velocity) --------------------
    vp_min: float | None = None
    vp_max: float | None = None
    f_max: float | None = None
    courant: float = 0.3
    stable_dt: float | None = None
    min_elements_per_wavelength: float | None = None

    # -- thresholds & findings -----------------------------------------
    jacobian_floor: float = 0.1
    resolution_target: float = 1.0
    warnings: list[str] = field(default_factory=list)

    # ------------------------------------------------------------------
    def is_degenerate(self, floor: float | None = None) -> bool:
        """True if the worst element's scaled Jacobian is at or below ``floor``
        (defaults to the report's :attr:`jacobian_floor`)."""
        floor = self.jacobian_floor if floor is None else float(floor)
        return self.min_scaled_jacobian <= floor

    def raise_if_degenerate(self, floor: float | None = None) -> MeshQualityReport:
        """Raise :class:`ValueError` when the mesh has a degenerate element,
        otherwise return ``self`` so the call can be chained."""
        if self.is_degenerate(floor):
            raise ValueError(
                f"mesh has a degenerate element: min scaled Jacobian "
                f"{self.min_scaled_jacobian:.3g} at element "
                f"{self.worst_jacobian_element} (floor "
                f"{self.jacobian_floor if floor is None else floor:.3g})"
            )
        return self

    def suggested_dt(
        self, vp_max: float | None = None, courant: float | None = None
    ) -> float:
        """Largest stable explicit time step ``courant * min_gll_spacing /
        vp_max``. ``vp_max``/``courant`` fall back to the values from the check.
        """
        vmax = self.vp_max if vp_max is None else float(vp_max)
        if vmax is None:
            raise ValueError(
                "suggested_dt needs a maximum velocity; pass vp_max or run "
                "check_quality with a velocity"
            )
        cour = self.courant if courant is None else float(courant)
        return cour * self.min_gll_spacing / vmax

    def summary(self) -> str:
        """A multi-line human-readable summary of the report."""
        kind = f"{self.dim}-D"
        lines = [
            f"Mesh quality — {kind}, degree {self.degree}, "
            f"{self.n_elements} elements, {self.n_nodes} nodes",
            f"  scaled Jacobian : min {self.min_scaled_jacobian:.3f} "
            f"(element {self.worst_jacobian_element})",
            f"  aspect ratio    : max {self.max_aspect_ratio:.2f} "
            f"(element {self.worst_aspect_element})",
            f"  edge length     : {self.min_edge_length:.3g} .. "
            f"{self.max_edge_length:.3g} m",
            f"  min GLL spacing : {self.min_gll_spacing:.3g} m",
        ]
        if self.stable_dt is not None:
            lines.append(
                f"  velocity        : {self.vp_min:.4g} .. {self.vp_max:.4g} m/s"
            )
            lines.append(
                f"  stable dt       : {self.stable_dt:.3e} s (Courant {self.courant:g})"
            )
        if self.min_elements_per_wavelength is not None:
            lines.append(
                f"  resolution      : {self.min_elements_per_wavelength:.2f} "
                f"elements / shortest wavelength (f_max {self.f_max:g} Hz)"
            )
        if self.warnings:
            lines.append("  warnings:")
            lines.extend(f"    - {w}" for w in self.warnings)
        else:
            lines.append("  no issues found")
        return "\n".join(lines)

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        return (
            f"MeshQualityReport(dim={self.dim}, n_elements={self.n_elements}, "
            f"min_scaled_jacobian={self.min_scaled_jacobian:.3f}, "
            f"max_aspect_ratio={self.max_aspect_ratio:.2f})"
        )


def _scaled_jacobians(corners: np.ndarray, dim: int) -> np.ndarray:
    """Per-element minimum scaled Jacobian over the geometry corners.

    The scaled Jacobian at a corner is ``det(J)`` divided by the product of the
    reference-tangent lengths, so a rectangle/box scores 1 and a flattened or
    sheared element scores toward 0.
    """
    E = corners.shape[0]
    if dim == 2:
        signs, deriv = _QUAD_CORNER_SIGNS, q4_shape_deriv
    else:
        signs, deriv = HEX_CORNER_SIGNS, q8_shape_deriv
    out = np.full(E, np.inf)
    for c in signs:
        d = deriv(*c)  # tuple of (ncorner,) arrays
        cols = [corners.transpose(0, 2, 1) @ dc for dc in d]  # each (E, dim)
        J = np.stack(cols, axis=-1)  # (E, dim, dim)
        det = np.linalg.det(J)
        norms = np.ones(E)
        for col in cols:
            norms = norms * np.linalg.norm(col, axis=1)
        scaled = det / np.where(norms > 0, norms, np.inf)
        out = np.minimum(out, scaled)
    return out


def _edge_lengths(corners: np.ndarray, dim: int) -> np.ndarray:
    """Per-element ``(E, n_edges)`` edge lengths."""
    edges = _QUAD_EDGES if dim == 2 else _HEX_EDGES
    lens = np.empty((corners.shape[0], len(edges)))
    for k, (a, b) in enumerate(edges):
        lens[:, k] = np.linalg.norm(corners[:, a] - corners[:, b], axis=1)
    return lens


def _nearest_nodes(mesh: Any, points: np.ndarray) -> np.ndarray:
    """Batched nearest-node lookup with a cached KD-tree (brute-force
    fallback when scipy is unavailable)."""
    pts = np.atleast_2d(np.asarray(points, dtype=np.float64))
    if pts.shape[1] != mesh.coords.shape[1]:
        raise ValueError(
            f"points must have shape (m, {mesh.coords.shape[1]}), got {pts.shape}"
        )
    try:
        from scipy.spatial import cKDTree
    except ImportError:  # pragma: no cover - scipy ships with swit
        d2 = ((mesh.coords[None, :, :] - pts[:, None, :]) ** 2).sum(axis=-1)
        return np.argmin(d2, axis=1).astype(np.int64)
    tree = getattr(mesh, "_kdtree", None)
    if tree is None:
        tree = cKDTree(mesh.coords)
        mesh._kdtree = tree
    return np.asarray(tree.query(pts)[1], dtype=np.int64).reshape(-1)


# ---------------------------------------------------------------------------
# Point location: physical point -> (element, reference coordinate)
# ---------------------------------------------------------------------------
#: Reference coordinates are accepted as "inside" out to this slack. It absorbs
#: the roundoff of a point placed *exactly* on an element boundary (the common
#: case: acquisition geometry laid out on the same lattice as the mesh), which
#: would otherwise be reported as outside and trigger a spurious warning.
_REF_TOL = 1.0e-9


@dataclass
class PointLocation:
    """Where each query point sits in the mesh, from ``locate_points``.

    Attributes
    ----------
    element : ndarray, shape (m,)
        Index of the owning element. For a point on a shared face/edge/corner
        the lowest-numbered adjacent element wins — an arbitrary but
        *deterministic* choice (residuals are snapped before the tie-break so
        floating-point noise cannot decide it), and a harmless one: the basis
        is continuous across element boundaries, so every candidate yields the
        same interpolated value, and picking exactly one avoids double-counting
        an injected source.
    ref : ndarray, shape (m, dim)
        Reference coordinate inside that element, clamped to ``[-1, 1]``.
    distance : ndarray, shape (m,)
        Physical residual between the query point and the located point: zero
        (to rounding) for points inside the mesh, the projection distance for
        points outside it. For an outside point this is the distance to the
        *reference-clamped* image, which is the true closest boundary point for
        an affine element and very near it otherwise — it is a diagnostic, not
        an exact point-to-surface distance.
    inside : ndarray of bool, shape (m,)
        Whether the point really lies within an element. Decided from
        ``distance``, not from ``ref`` alone: see :func:`_newton_invert`.

    Notes
    -----
    Candidate elements come from the few nearest GLL nodes, which provably
    covers every point inside a conforming mesh. A point far *outside* the mesh
    may therefore be projected onto a near-optimal rather than the globally
    nearest boundary element; it is still reported with ``inside=False`` and
    its distance. Points just outside (the practical case — a receiver above
    topography) are projected optimally.
    """

    element: np.ndarray
    ref: np.ndarray
    distance: np.ndarray
    inside: np.ndarray

    def __len__(self) -> int:
        return int(self.element.size)


def _corner_signs(dim: int) -> np.ndarray:
    return _QUAD_CORNER_SIGNS if dim == 2 else HEX_CORNER_SIGNS


def _shape_batch(ref: np.ndarray, dim: int) -> np.ndarray:
    """Multilinear (Q4/Q8) shape functions at ``ref`` ``(P, dim)`` -> ``(P, nc)``."""
    signs = _corner_signs(dim)
    scale = 0.25 if dim == 2 else 0.125
    return scale * np.prod(1.0 + signs[None, :, :] * ref[:, None, :], axis=2)


def _shape_deriv_batch(ref: np.ndarray, dim: int) -> np.ndarray:
    """Reference derivatives of the shape functions -> ``(P, nc, dim)``."""
    signs = _corner_signs(dim)
    scale = 0.25 if dim == 2 else 0.125
    fac = 1.0 + signs[None, :, :] * ref[:, None, :]  # (P, nc, dim)
    out = np.empty_like(fac)
    for a in range(dim):
        others = [b for b in range(dim) if b != a]
        prod = np.ones_like(fac[:, :, 0])
        for b in others:
            prod = prod * fac[:, :, b]
        out[:, :, a] = scale * signs[None, :, a] * prod
    return out


def _node_element_map(mesh: Any) -> tuple[np.ndarray, np.ndarray]:
    """CSR-style ``(indptr, elements)`` map from a global node to the elements
    that touch it, built once and cached on the mesh."""
    cached = getattr(mesh, "_node_elem_map", None)
    if cached is not None:
        return cached
    flat = mesh.ibool.reshape(mesh.n_elements, -1)
    node_ids = flat.reshape(-1)
    elem_ids = np.repeat(np.arange(mesh.n_elements, dtype=np.int64), flat.shape[1])
    order = np.argsort(node_ids, kind="stable")
    sorted_nodes = node_ids[order]
    sorted_elems = elem_ids[order]
    indptr = np.searchsorted(
        sorted_nodes, np.arange(mesh.n_nodes + 1, dtype=np.int64)
    ).astype(np.int64)
    mesh._node_elem_map = (indptr, sorted_elems)
    return mesh._node_elem_map


def _newton_invert(
    corners: np.ndarray,
    target: np.ndarray,
    dim: int,
    *,
    max_iter: int = 24,
    tol: float = 1.0e-13,
) -> np.ndarray:
    r"""Invert the isoparametric map $x = \sum_a N_a(\xi) x_a$ for $\xi$.

    Batched Newton over ``(P,)`` (element corners, target point) pairs, started
    at the element centre. For an affine element (a parallelogram/parallelepiped
    — every element of a ``structured`` mesh) the map is linear and this
    converges in a single step; a general straight-sided quad/hex needs a
    handful. Reference coordinates are held to ``[-3, 3]`` during the iteration
    so a query point far outside the element cannot send the iterate off to
    infinity.

    Convergence is **not** guaranteed for a target outside the element: the
    clip can turn divergence into a stable limit cycle, and such a cycle can
    pass through ``[-1, 1]^dim``. A returned iterate is therefore not evidence
    that the point lies in the element — :func:`_locate_points` must (and does)
    decide containment from the *physical residual*, never from the reference
    coordinate alone.
    """
    P = corners.shape[0]
    ref = np.zeros((P, dim), dtype=np.float64)
    if P == 0:
        return ref
    active = np.ones(P, dtype=bool)
    for _ in range(max_iter):
        idx = np.flatnonzero(active)
        if idx.size == 0:
            break
        r = ref[idx]
        shape = _shape_batch(r, dim)  # (p, nc)
        dshape = _shape_deriv_batch(r, dim)  # (p, nc, dim)
        x = np.einsum("pc,pcd->pd", shape, corners[idx])
        jac = np.einsum("pca,pcd->pda", dshape, corners[idx])
        resid = target[idx] - x
        # Solve per row, never batch-wide: np.linalg.solve raises for the whole
        # batch if any single member is singular, and a stacked lstsq fallback
        # would return one delta and broadcast it over unrelated rows. The
        # elements themselves have a positive Jacobian everywhere inside, but
        # the clip can park an iterate on a degenerate *extrapolated* locus
        # (e.g. eta = -3 of a trapezoid whose top edge is twice its bottom),
        # so singular rows are reachable and must be isolated.
        delta = np.zeros_like(resid)
        good = np.abs(np.linalg.det(jac)) > 0.0
        if good.any():
            delta[good] = np.linalg.solve(jac[good], resid[good][..., None])[..., 0]
        for t in np.flatnonzero(~good):  # rare
            delta[t] = np.linalg.lstsq(jac[t], resid[t], rcond=None)[0]
        delta = np.nan_to_num(delta, nan=0.0, posinf=0.0, neginf=0.0)
        ref[idx] = np.clip(r + delta, -3.0, 3.0)
        active[idx] = np.abs(delta).max(axis=1) > tol
    return ref


def _locate_points(
    mesh: Any,
    points: np.ndarray,
    dim: int,
    *,
    n_candidates: int = 8,
) -> PointLocation:
    """Locate physical points in the mesh (see :meth:`locate_points`)."""
    pts = np.atleast_2d(np.asarray(points, dtype=np.float64))
    if pts.ndim != 2 or pts.shape[1] != dim:
        raise ValueError(f"points must have shape (m, {dim}), got {pts.shape}")
    if not np.all(np.isfinite(pts)):
        bad = int(np.flatnonzero(~np.isfinite(pts).all(axis=1))[0])
        raise ValueError(
            f"point {bad} has a non-finite coordinate {pts[bad].tolist()}; "
            f"check the source/receiver geometry"
        )
    m = pts.shape[0]
    if m == 0:
        return PointLocation(
            np.zeros(0, np.int64),
            np.zeros((0, dim)),
            np.zeros(0),
            np.zeros(0, bool),
        )

    # Candidate elements: those touching any of the few nearest GLL nodes. The
    # GLL nodes tile every element densely, so the element containing a point
    # is essentially always among them; querying several nodes (not just one)
    # covers strongly graded meshes, where the nearest node can belong to a
    # small neighbour rather than the large element the point falls in.
    k = int(min(max(1, n_candidates), mesh.n_nodes))
    try:
        from scipy.spatial import cKDTree
    except ImportError:  # pragma: no cover - scipy ships
        d2 = ((mesh.coords[None, :, :] - pts[:, None, :]) ** 2).sum(axis=-1)
        near = np.argsort(d2, axis=1)[:, :k]
    else:
        tree = getattr(mesh, "_kdtree", None)
        if tree is None:
            tree = cKDTree(mesh.coords)
            mesh._kdtree = tree
        near = np.atleast_2d(tree.query(pts, k=k)[1]).reshape(m, k)

    # Gather the candidate (point, element) pairs without a Python loop over
    # points: a per-point loop costs ~40 us/point, which is minutes of
    # construction time for a survey with a million source/receiver positions.
    indptr, node_elems = _node_element_map(mesh)
    flat = near.reshape(-1)
    counts = (indptr[flat + 1] - indptr[flat]).astype(np.int64)  # (m*k,)
    total = int(counts.sum())
    starts = indptr[flat]
    # ragged concatenation of node_elems[start:start+count] for every entry
    offsets = np.zeros(counts.size, dtype=np.int64)
    np.cumsum(counts[:-1], out=offsets[1:])
    take = np.repeat(starts - offsets, counts) + np.arange(total, dtype=np.int64)
    el_of = node_elems[take]
    pt_of = np.repeat(np.arange(m, dtype=np.int64), counts.reshape(m, k).sum(1))
    # drop the duplicates an element picks up from several of the k nodes
    order0 = np.lexsort((el_of, pt_of))
    pt_of, el_of = pt_of[order0], el_of[order0]
    keep = np.empty(pt_of.size, dtype=bool)
    keep[0] = True
    np.not_equal(el_of[1:], el_of[:-1], out=keep[1:])
    keep[1:] |= pt_of[1:] != pt_of[:-1]
    pt_of, el_of = pt_of[keep], el_of[keep]

    # Cheap exact pre-filter before the Newton solve: a straight-sided
    # (multi-linear) element is contained in the convex hull of its corners,
    # hence in their bounding box, so a point inside the element is *always*
    # inside the box and discarding box-misses cannot lose the true owner.
    # Points that miss every box (genuinely outside the mesh) keep their full
    # candidate list so they can still be projected.
    box = mesh.element_corners[el_of]
    lo, hi = box.min(axis=1), box.max(axis=1)
    pad = 1.0e-9 * np.maximum(hi - lo, 1.0)
    in_box = np.all((pts[pt_of] >= lo - pad) & (pts[pt_of] <= hi + pad), axis=1)
    has_box = np.zeros(m, dtype=bool)
    has_box[pt_of[in_box]] = True
    survive = in_box | ~has_box[pt_of]
    pt_of, el_of = pt_of[survive], el_of[survive]

    # Every global node belongs to at least one element, so every point has at
    # least one candidate — unless the mesh carries orphan ``coords`` rows that
    # no element references. Guard it: without this the searchsorted below
    # would hand a point its *neighbour's* location (or run off the end).
    if np.bincount(pt_of, minlength=m).min() == 0:
        raise ValueError(
            "point location found no candidate element for at least one "
            "point — the mesh has nodes that belong to no element"
        )

    ref = _newton_invert(mesh.element_corners[el_of], pts[pt_of], dim)
    ref_clamped = np.clip(ref, -1.0, 1.0)
    # Physical residual at the clamped reference point: zero when the point
    # really is in this element, the projection distance when it is not.
    xc = np.einsum(
        "pc,pcd->pd", _shape_batch(ref_clamped, dim), mesh.element_corners[el_of]
    )
    dist = np.linalg.norm(pts[pt_of] - xc, axis=1)

    # Containment is decided by the residual, *not* by the reference coordinate
    # alone: Newton need not converge for a target outside the element, and its
    # clipped iterate can land back inside [-1, 1] with a large residual. Both
    # conditions together are what make the ranking below sound.
    span = float(np.max(np.ptp(mesh.coords, axis=0))) if mesh.n_nodes else 1.0
    tol_phys = 1.0e-9 * max(span, 1.0)
    is_in = np.all(np.abs(ref) <= 1.0 + _REF_TOL, axis=1) & (dist <= tol_phys)

    # Rank candidates per point by residual — an element that truly contains
    # the point scores zero, so containment needs no separate sort key. Near-
    # zero residuals are snapped so that candidates sharing a face tie exactly
    # and the lowest element index breaks the tie deterministically (they are
    # equivalent: the reference coordinate is exactly +-1 on the shared axis,
    # so the off-face weights vanish and both give the same interpolant).
    dist_key = np.where(dist <= tol_phys, 0.0, dist)
    order = np.lexsort((el_of, dist_key, pt_of))
    first = np.searchsorted(pt_of[order], np.arange(m))
    pick = order[first]

    return PointLocation(
        element=el_of[pick],
        ref=ref_clamped[pick],
        distance=dist[pick],
        inside=is_in[pick],
    )


def _inverse_jacobian(
    mesh: Any, elements: np.ndarray, ref: np.ndarray, dim: int
) -> np.ndarray:
    r"""``(m, dim, dim)`` inverse Jacobian ``out[p, a, d] = d xi_a / d x_d`` at
    arbitrary reference coordinates.

    The metric arrays the propagator carries are tabulated *at the GLL nodes*;
    a moment-tensor source placed between nodes needs the metric at its own
    reference coordinate, which for a straight-sided (bilinear/trilinear) but
    non-affine element is not the same thing.
    """
    corners = mesh.element_corners[np.asarray(elements, dtype=np.int64)]
    dshape = _shape_deriv_batch(np.asarray(ref, dtype=np.float64), dim)
    jac = np.einsum("pca,pcd->pda", dshape, corners)  # d x_d / d xi_a
    return np.linalg.inv(jac)


def _interpolation_weights(
    mesh: Any, points: np.ndarray, dim: int
) -> tuple[np.ndarray, np.ndarray, PointLocation]:
    """Node ids and Lagrange weights for each point (see
    :meth:`interpolation_weights`)."""
    loc = _locate_points(mesh, points, dim)
    m = len(loc)
    axes = [lagrange_interpolants(mesh.nodes, loc.ref[:, a]) for a in range(dim)]
    # tensor product in ibool's local-axis order (xi, eta[, zeta]); the
    # explicit reshape (rather than [:, None, :]) keeps the new axis in the
    # right slot for dim == 3
    weights = axes[0]
    for a in range(1, dim):
        weights = weights[..., None] * axes[a].reshape((m,) + (1,) * a + (-1,))
    weights = weights.reshape(m, -1)
    idx = mesh.ibool[loc.element].reshape(m, -1)
    return idx.astype(np.int64), weights, loc


def _min_gll_spacing(mesh: Any, dim: int) -> float:
    """Smallest physical distance between adjacent GLL nodes over all elements.

    Walks each element's node grid along every reference axis and measures the
    gap between neighbouring nodes; the global minimum sets the CFL limit.
    """
    coords = mesh.coords
    ibool = mesh.ibool  # (E, p1, p1[, p1])
    best = np.inf
    for ax in range(1, dim + 1):  # ibool axis 0 is the element index
        lo = np.take(ibool, np.arange(ibool.shape[ax] - 1), axis=ax)
        hi = np.take(ibool, np.arange(1, ibool.shape[ax]), axis=ax)
        d = np.linalg.norm(coords[lo.reshape(-1)] - coords[hi.reshape(-1)], axis=1)
        if d.size:
            best = min(best, float(d.min()))
    return best


def _node_velocity(mesh: Any, velocity: Any) -> np.ndarray | None:
    """Coerce ``velocity`` to a per-node array, or ``None``."""
    if velocity is None:
        return None
    arr = np.asarray(velocity, dtype=float)
    if arr.ndim == 0:
        return np.full(mesh.n_nodes, float(arr))
    if arr.shape[0] != mesh.n_nodes:
        raise ValueError(
            f"velocity must be a scalar or an array of one value per mesh node "
            f"({mesh.n_nodes}); got shape {arr.shape}"
        )
    return arr.reshape(-1)


def _mesh_quality(
    mesh: Any,
    *,
    velocity: Any = None,
    f_max: float | None = None,
    courant: float = 0.3,
    jacobian_floor: float = 0.1,
    aspect_warn: float = 10.0,
    resolution_target: float = 1.0,
) -> MeshQualityReport:
    """Compute a :class:`MeshQualityReport` for ``mesh`` (never mutates it)."""
    dim = int(mesh.coords.shape[1])
    corners = np.asarray(mesh.element_corners, dtype=float)

    scaled = _scaled_jacobians(corners, dim)
    ij = int(np.argmin(scaled))
    edge_lens = _edge_lengths(corners, dim)
    aspect = edge_lens.max(axis=1) / np.where(
        edge_lens.min(axis=1) > 0, edge_lens.min(axis=1), np.inf
    )
    ia = int(np.argmax(aspect))
    min_spacing = _min_gll_spacing(mesh, dim)

    report = MeshQualityReport(
        dim=dim,
        degree=int(mesh.degree),
        n_elements=int(mesh.n_elements),
        n_nodes=int(mesh.n_nodes),
        min_scaled_jacobian=float(scaled[ij]),
        worst_jacobian_element=ij,
        max_aspect_ratio=float(aspect[ia]),
        worst_aspect_element=ia,
        min_gll_spacing=min_spacing,
        min_edge_length=float(edge_lens.min()),
        max_edge_length=float(edge_lens.max()),
        courant=float(courant),
        jacobian_floor=float(jacobian_floor),
        resolution_target=float(resolution_target),
    )

    vp = _node_velocity(mesh, velocity)
    if vp is not None:
        report.vp_min = float(vp.min())
        report.vp_max = float(vp.max())
        report.stable_dt = report.suggested_dt()
        if f_max is not None and f_max > 0:
            report.f_max = float(f_max)
            # Per-element pairing: the slowest material *inside* each element
            # against that element's own longest edge. A global-extremes
            # pairing (global min wavelength / global max edge) wrongly flags
            # graded meshes whose coarse elements deliberately sit in fast
            # material — exactly what MeshSizeField.from_velocity produces.
            node_axes = tuple(range(1, mesh.ibool.ndim))
            vp_e = vp[mesh.ibool].min(axis=node_axes)  # (E,)
            lambda_e = vp_e / float(f_max)
            report.min_elements_per_wavelength = float(
                (lambda_e / edge_lens.max(axis=1)).min()
            )

    if report.is_degenerate():
        report.warnings.append(
            f"degenerate element {ij}: scaled Jacobian "
            f"{report.min_scaled_jacobian:.3g} <= floor {jacobian_floor:g}"
        )
    elif report.min_scaled_jacobian < 3.0 * jacobian_floor:
        report.warnings.append(
            f"element {ij} is strongly distorted (scaled Jacobian "
            f"{report.min_scaled_jacobian:.3g})"
        )
    if report.max_aspect_ratio > aspect_warn:
        report.warnings.append(
            f"element {ia} is over-stretched (aspect ratio "
            f"{report.max_aspect_ratio:.1f} > {aspect_warn:g})"
        )
    if (
        report.min_elements_per_wavelength is not None
        and report.min_elements_per_wavelength < resolution_target
    ):
        report.warnings.append(
            f"under-resolved: {report.min_elements_per_wavelength:.2f} elements "
            f"per shortest wavelength < target {resolution_target:g} "
            f"(coarsen f_max or refine the mesh)"
        )
    return report
