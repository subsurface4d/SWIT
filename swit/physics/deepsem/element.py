r"""Reference-element discretization: the GLL solution basis and the
isoparametric geometry shape functions.

Two closely-related building blocks live here, both pure
NumPy (float64) with no ``torch`` or ``swit`` imports so they import and unit-test
in isolation.

- the **solution basis** :func:`gll_basis` — the 1-D Gauss-Lobatto-Legendre
  nodes, quadrature weights, and nodal derivative matrix. Collocating the
  solution nodes with GLL quadrature is what renders the SEM mass matrix
  diagonal.
- the **geometry basis** — the bilinear ``Q4`` (quadrilateral) and trilinear
  ``Q8`` (hexahedron) shape functions and their reference derivatives, plus the
  corner-ordering helpers. The meshes contract these against element corners to
  build the curvilinear metric terms (the inverse Jacobian) and the ``|J|``
  quadrature factor.

The spectral-element meshes and propagators build on these primitives.
"""

from __future__ import annotations

import numpy as np

__all__ = [
    "HEX_CORNER_SIGNS",
    "gll_basis",
    "lagrange_derivatives",
    "lagrange_interpolants",
    "order_hex",
    "order_quad",
    "q4_shape",
    "q4_shape_deriv",
    "q8_shape",
    "q8_shape_deriv",
]


# ---------------------------------------------------------------------------
# Solution basis: Gauss-Lobatto-Legendre (GLL)
# ---------------------------------------------------------------------------
def gll_basis(degree: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    r"""GLL nodes, quadrature weights, and the nodal derivative matrix.

    The degree-$N$ GLL nodes are the endpoints $\pm 1$ plus the roots of
    $P_N'(\xi)$; the weights are $w_i = 2 / (N (N+1) P_N(\xi_i)^2)$.
    The nodal derivative matrix ``deriv[i, j] = l_j'(\xi_i)`` differentiates
    a nodal function: ``(deriv @ u)[i]`` is the derivative at node ``i``.

    Parameters
    ----------
    degree : int
        Polynomial degree $N \ge 1$; the basis has ``degree + 1`` nodes.

    Returns
    -------
    nodes, weights, deriv : ndarray
        1-D GLL nodes ``(N+1,)``, quadrature weights ``(N+1,)``, and the
        nodal derivative matrix ``(N+1, N+1)`` — all float64.
    """
    degree = int(degree)
    if degree < 1:
        raise ValueError("degree must be at least one")
    if degree == 1:
        nodes = np.array([-1.0, 1.0])
        weights = np.array([1.0, 1.0])
    else:
        legendre = np.polynomial.legendre.Legendre.basis(degree)
        interior = np.sort(legendre.deriv().roots())
        nodes = np.concatenate(([-1.0], interior, [1.0])).astype(np.float64)
        weights = 2.0 / (degree * (degree + 1) * legendre(nodes) ** 2)

    n = nodes.size
    bary = np.ones(n)
    for j in range(n):
        for k in range(n):
            if j != k:
                bary[j] /= nodes[j] - nodes[k]
    deriv = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            if i != j:
                deriv[i, j] = bary[j] / bary[i] / (nodes[i] - nodes[j])
        deriv[i, i] = -np.sum(deriv[i])
    return nodes, weights.astype(np.float64), deriv


# ---------------------------------------------------------------------------
# Off-node evaluation of the solution basis
# ---------------------------------------------------------------------------
def lagrange_interpolants(nodes: np.ndarray, xi: np.ndarray) -> np.ndarray:
    r"""Nodal Lagrange basis $\ell_j(\xi)$ evaluated away from the nodes.

    This is what lets a source or receiver sit at an arbitrary point rather
    than being snapped to a GLL node: the interpolant
    $u(\xi) = \sum_j u_j \ell_j(\xi)$ is exact for any polynomial of degree
    $\le N$, and the weights $\ell_j$ form a partition of unity
    ($\sum_j \ell_j \equiv 1$) at *every* $\xi$ — including $\pm 1$ — so a
    point clamped onto an element boundary still injects (or records) the
    full amplitude.

    Evaluated as the plain product form
    $\ell_j(\xi) = \prod_{k \ne j} (\xi - \xi_k) / (\xi_j - \xi_k)$ rather
    than the barycentric quotient, which is exact (no $0/0$ guard) when
    ``xi`` lands on a node — the case that must reduce bit-for-bit to
    nearest-node behaviour.

    Parameters
    ----------
    nodes : ndarray, shape (n,)
        The 1-D GLL nodes from :func:`gll_basis`.
    xi : array_like
        Reference coordinates, any shape; flattened to ``(m,)``.

    Returns
    -------
    ndarray, shape (m, n)
        ``out[p, j] = l_j(xi[p])``.
    """
    nodes = np.asarray(nodes, dtype=np.float64).reshape(-1)
    x = np.atleast_1d(np.asarray(xi, dtype=np.float64)).reshape(-1)
    n = nodes.size
    num = np.ones((x.size, n), dtype=np.float64)
    for k in range(n):
        keep = np.arange(n) != k
        num[:, keep] *= x[:, None] - nodes[k]
    den = np.ones(n, dtype=np.float64)
    for j in range(n):
        for k in range(n):
            if j != k:
                den[j] *= nodes[j] - nodes[k]
    return num / den


def lagrange_derivatives(nodes: np.ndarray, xi: np.ndarray) -> np.ndarray:
    r"""Derivatives $\ell_j'(\xi)$ of the nodal Lagrange basis.

    Needed by the moment-tensor source, whose weak-form nodal force is
    $f_i(a) = M_{ij}\, \partial \phi_a / \partial x_j$ evaluated at the
    source point. At a node this reproduces the corresponding row of the
    ``deriv`` matrix from :func:`gll_basis`.

    Uses the log-derivative sum
    $\ell_j' = \sum_{m \ne j} \frac{1}{\xi_j - \xi_m}
    \prod_{k \ne j, m} \frac{\xi - \xi_k}{\xi_j - \xi_k}$, which — unlike
    differentiating the barycentric form — stays finite when ``xi`` sits
    exactly on a node.

    Returns
    -------
    ndarray, shape (m, n)
        ``out[p, j] = l_j'(xi[p])``.
    """
    nodes = np.asarray(nodes, dtype=np.float64).reshape(-1)
    x = np.atleast_1d(np.asarray(xi, dtype=np.float64)).reshape(-1)
    n = nodes.size
    out = np.zeros((x.size, n), dtype=np.float64)
    if n == 1:
        return out
    for j in range(n):
        for m in range(n):
            if m == j:
                continue
            term = np.full(x.size, 1.0 / (nodes[j] - nodes[m]))
            for k in range(n):
                if k in (j, m):
                    continue
                term = term * (x - nodes[k]) / (nodes[j] - nodes[k])
            out[:, j] += term
    return out


# ---------------------------------------------------------------------------
# Bilinear Q4 quadrilateral shape functions
# ---------------------------------------------------------------------------
def q4_shape(xi: float, eta: float) -> np.ndarray:
    """Bilinear quad shape functions at reference coordinate ``(xi, eta)``."""
    return 0.25 * np.array(
        [
            (1.0 - xi) * (1.0 - eta),
            (1.0 + xi) * (1.0 - eta),
            (1.0 + xi) * (1.0 + eta),
            (1.0 - xi) * (1.0 + eta),
        ]
    )


def q4_shape_deriv(xi: float, eta: float) -> tuple[np.ndarray, np.ndarray]:
    """Reference derivatives of the bilinear quad shape functions."""
    d_dxi = 0.25 * np.array([-(1.0 - eta), (1.0 - eta), (1.0 + eta), -(1.0 + eta)])
    d_deta = 0.25 * np.array([-(1.0 - xi), -(1.0 + xi), (1.0 + xi), (1.0 - xi)])
    return d_dxi, d_deta


def _quad_center_jacobian(corner: np.ndarray) -> float:
    """Determinant of the isoparametric Jacobian at the quad center."""
    dxi, deta = q4_shape_deriv(0.0, 0.0)
    return float(
        (dxi @ corner[:, 0]) * (deta @ corner[:, 1])
        - (deta @ corner[:, 0]) * (dxi @ corner[:, 1])
    )


def order_quad(corner: np.ndarray) -> np.ndarray:
    """Return the four corners in a positive-Jacobian winding.

    Mirrors :func:`order_hex`: a valid input ordering (positive center
    Jacobian) is trusted and returned unchanged, and a reversed winding is
    fixed by reversing it. Only then does the routine reconstruct the ordering
    geometrically by angle about the centroid — that fallback assumes the quad
    is star-shaped about its centroid, and can scramble mildly non-convex
    quads (which e.g. Blossom recombination emits on rough topographic
    boundaries) whose provided connectivity was already correct.
    """
    corner = np.asarray(corner, dtype=np.float64)
    if corner.shape != (4, 2):
        raise ValueError("order_quad expects 4 corners of shape (4, 2)")

    # 1. trust a valid input ordering.
    if _quad_center_jacobian(corner) > 0.0:
        return corner
    # 2. a reversed winding is fixed by reversing it.
    flipped = corner[::-1]
    if _quad_center_jacobian(flipped) > 0.0:
        return flipped

    # 3. otherwise reconstruct the ordering from geometry (star-shaped case).
    center = corner.mean(axis=0)
    angles = np.arctan2(corner[:, 1] - center[1], corner[:, 0] - center[0])
    ordered = corner[np.argsort(angles)]
    if _quad_center_jacobian(ordered) < 0.0:
        ordered = ordered[[0, 3, 2, 1]]
    return ordered


# ---------------------------------------------------------------------------
# Trilinear Q8 hexahedron shape functions
# ---------------------------------------------------------------------------
#: Reference-corner sign pattern ``(xi, eta, zeta)`` for the 8 hex corners,
#: in the canonical VTK/gmsh hexahedron ordering (bottom face CCW, then top
#: face CCW). Local axes: xi->x-ish, eta->y-ish, zeta->z-ish.
HEX_CORNER_SIGNS: np.ndarray = np.array(
    [
        (-1, -1, -1),
        (1, -1, -1),
        (1, 1, -1),
        (-1, 1, -1),
        (-1, -1, 1),
        (1, -1, 1),
        (1, 1, 1),
        (-1, 1, 1),
    ],
    dtype=np.float64,
)


def q8_shape(xi: float, eta: float, zeta: float) -> np.ndarray:
    r"""Trilinear hex shape functions ``N_a = 1/8 (1+xi_a xi)(1+eta_a eta)
    (1+zeta_a zeta)`` at ``(xi, eta, zeta)`` (8,)."""
    a, b, c = HEX_CORNER_SIGNS[:, 0], HEX_CORNER_SIGNS[:, 1], HEX_CORNER_SIGNS[:, 2]
    return 0.125 * (1.0 + a * xi) * (1.0 + b * eta) * (1.0 + c * zeta)


def q8_shape_deriv(
    xi: float, eta: float, zeta: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Reference derivatives ``(dN/dxi, dN/deta, dN/dzeta)`` of the trilinear
    hex shape functions, each shape ``(8,)``."""
    a, b, c = HEX_CORNER_SIGNS[:, 0], HEX_CORNER_SIGNS[:, 1], HEX_CORNER_SIGNS[:, 2]
    d_dxi = 0.125 * a * (1.0 + b * eta) * (1.0 + c * zeta)
    d_deta = 0.125 * (1.0 + a * xi) * b * (1.0 + c * zeta)
    d_dzeta = 0.125 * (1.0 + a * xi) * (1.0 + b * eta) * c
    return d_dxi, d_deta, d_dzeta


def _hex_center_jacobian(corner: np.ndarray) -> float:
    """Determinant of the isoparametric Jacobian at the hex center."""
    dxi, deta, dzeta = q8_shape_deriv(0.0, 0.0, 0.0)
    return float(
        np.linalg.det(
            np.stack([corner.T @ dxi, corner.T @ deta, corner.T @ dzeta], axis=1)
        )
    )


def order_hex(corner: np.ndarray) -> np.ndarray:
    """Return the 8 hex corners in a right-handed (positive-Jacobian) order.

    A well-formed hexahedron already in VTK ordering (bottom face CCW, then the
    matching top face) is returned unchanged; a globally inverted element is
    repaired by swapping its two faces. Only when neither the given ordering nor
    its face-swap is right-handed does the routine reconstruct the ordering from
    geometry: corners are split into a lower and an upper group by ``z``, each
    sorted counter-clockwise in the ``(x, y)`` plane about its centroid.

    Trusting a valid input ordering first is what lets extruded topographic
    meshes survive: when the surface relief across an element exceeds the local
    layer thickness, a purely ``z``-based split would interleave surface and
    subsurface corners and fold the element, whereas the connectivity-provided
    ordering is already correct.
    """
    corner = np.asarray(corner, dtype=np.float64)
    if corner.shape != (8, 3):
        raise ValueError("order_hex expects 8 corners of shape (8, 3)")

    # 1. trust a valid input ordering (VTK/gmsh convention, or an extrusion's
    #    layer-face ordering) when it is already right-handed.
    if _hex_center_jacobian(corner) > 0.0:
        return corner
    # 2. a globally inverted element is fixed by swapping the two faces.
    swapped = np.concatenate([corner[4:], corner[:4]], axis=0)
    if _hex_center_jacobian(swapped) > 0.0:
        return swapped

    # 3. otherwise reconstruct the ordering from geometry.
    z = corner[:, 2]
    order_z = np.argsort(z)
    lower = corner[order_z[:4]]
    upper = corner[order_z[4:]]

    def ccw(face: np.ndarray) -> np.ndarray:
        c = face.mean(axis=0)
        ang = np.arctan2(face[:, 1] - c[1], face[:, 0] - c[0])
        return face[np.argsort(ang)]

    ordered = np.concatenate([ccw(lower), ccw(upper)], axis=0)
    if _hex_center_jacobian(ordered) < 0.0:
        ordered = np.concatenate([ordered[4:], ordered[:4]], axis=0)
    return ordered
