r"""Closed-form vertical-gravity kernels and sensitivity assembly.

The forward problem of gravimetry is *linear*: the vertical attraction
recorded at a station is a superposition of the contributions of every mass
element, so on a regular grid of constant-density cells it is a matrix-vector
product ``g = S rho``. This module builds that **sensitivity matrix** ``S``
(shape ``(nstation, ncell)``, units m/s^2 per kg/m^3) once, analytically, from
the survey geometry alone — it does not depend on ``rho`` — so every forward
evaluation and every adjoint is a single (batched) matmul.

Two closed forms, dispatched on the model's dimensionality exactly as the
eikonal solver dispatches its Godunov cascade:

- **3-D** — the vertical attraction of a right rectangular prism of unit density
  (Nagy 1966; the stable corrected form of Plouff 1976),

  .. math::
      g_z = G \sum_{i,j,k} \mu_{ijk}\left[
          x_i \ln(y_j + r) + y_j \ln(x_i + r)
          - z_k \operatorname{atan2}(x_i y_j,\; z_k r)\right],

  with corners taken relative to the station, :math:`\mu_{ijk}=(-1)^{i+j+k}`
  and :math:`r=\sqrt{x_i^2+y_j^2+z_k^2}`.

- **2-D** — the same body taken infinite along strike (the :math:`y` integral of
  :math:`1/r^3` is done analytically, giving the ``2 dz/(dx^2+dz^2)`` kernel),

  .. math::
      g_z = 2G \sum_{i,j} (-1)^{i+j}\left[
          z_j \operatorname{atan2}(x_i, z_j) + \tfrac12 x_i \ln(x_i^2+z_j^2)\right].

Conventions
-----------
- ``z`` is depth, **positive down** (the SWIT model convention), and ``g_z`` is
  the **downward** attraction: positive for positive density below the station.
- SI throughout: density in kg/m^3, output in m/s^2. One mGal is
  :data:`MGAL_PER_SI`\ :sup:`-1` m/s^2; :data:`MGAL_PER_SI` converts SI -> mGal.
- Cells are **node-centred**: the model coefficient at grid node ``i`` is the
  constant density of a prism of size ``d`` centred on that node. Columns of
  ``S`` follow the model's C-order flatten of the spatial grid — ``(nz, nx)`` in
  2-D, ``(nz, ny, nx)`` in 3-D — so ``S @ rho.reshape(-1)`` is well posed.

The whole module is closed-form numpy (float64): survey coordinates are
UTM-scale and must not adopt the compute dtype, and the analytic kernel is exact
per cell, so there is no iteration to tape and nothing to converge. The
propagator casts the assembled matrix to the working device/dtype once.
"""

from __future__ import annotations

import numpy as np

__all__ = [
    "G_NEWTON",
    "MGAL_PER_SI",
    "geom_factor_2d",
    "geom_factor_3d",
    "sensitivity_matrix",
]

#: Newtonian constant of gravitation (CODATA), m^3 kg^-1 s^-2.
G_NEWTON: float = 6.674_30e-11

#: Multiply an SI acceleration (m/s^2) by this to get milligal (mGal).
MGAL_PER_SI: float = 1.0e5

#: Floor for logarithm/denominator arguments, guarding the degenerate case of a
#: station sitting exactly on a cell corner. Physical stations lie outside every
#: cell, where each argument is safely positive, so this never bites in practice.
_TINY: float = 1.0e-30


def geom_factor_3d(xr: np.ndarray, yr: np.ndarray, zr: np.ndarray) -> np.ndarray:
    """Prism geometric factor (the bracket of the 3-D formula, sans ``G``).

    Parameters
    ----------
    xr, yr, zr : ndarray, shape ``(..., 2)``
        The two corner coordinates along each axis, **relative to the station**
        (meters). Broadcasting is over the leading dimensions.

    Returns
    -------
    ndarray
        Shape ``(...)``; multiply by :data:`G_NEWTON` for m/s^2 per unit density.
    """
    total = np.zeros(
        np.broadcast_shapes(xr.shape[:-1], yr.shape[:-1], zr.shape[:-1]),
        dtype=np.float64,
    )
    for i in range(2):
        for j in range(2):
            for k in range(2):
                mu = -1.0 if (i + j + k) % 2 else 1.0
                x, y, z = xr[..., i], yr[..., j], zr[..., k]
                r = np.sqrt(x * x + y * y + z * z)
                term = (
                    x * np.log(np.maximum(y + r, _TINY))
                    + y * np.log(np.maximum(x + r, _TINY))
                    - z * np.arctan(x * y / np.where(z * r == 0.0, _TINY, z * r))
                )
                total = total + mu * term
    return total


def geom_factor_2d(xr: np.ndarray, zr: np.ndarray) -> np.ndarray:
    """Infinite-strike prism geometric factor (bracket of the 2-D formula).

    Parameters
    ----------
    xr, zr : ndarray, shape ``(..., 2)``
        Corner coordinates along ``x`` and ``z`` relative to the station (m).

    Returns
    -------
    ndarray
        Shape ``(...)``; multiply by :data:`G_NEWTON` for m/s^2 per unit density.
        The factor of two from the strike integral is already included.
    """
    total = np.zeros(
        np.broadcast_shapes(xr.shape[:-1], zr.shape[:-1]), dtype=np.float64
    )
    for i in range(2):
        for j in range(2):
            s = -1.0 if (i + j) % 2 else 1.0
            x, z = xr[..., i], zr[..., j]
            H = z * np.arctan(x / np.where(z == 0.0, _TINY, z)) + 0.5 * x * np.log(
                np.maximum(x * x + z * z, _TINY)
            )
            total = total + s * H
    return 2.0 * total


def _cell_centres(
    n: tuple[int, ...], d: tuple[float, ...], o: tuple[float, ...]
) -> np.ndarray:
    """Node/cell-centre coordinates, C-order flattened to ``(ncell, ndim)``.

    Column order matches the coordinate convention ``(z, x)`` in 2-D and
    ``(z, y, x)`` in 3-D, i.e. the model's own axis order.
    """
    axes = [
        oi + np.arange(ni, dtype=np.float64) * di
        for ni, di, oi in zip(n, d, o, strict=True)
    ]
    grids = np.meshgrid(*axes, indexing="ij")
    return np.stack([g.reshape(-1) for g in grids], axis=1)


def sensitivity_matrix(
    station_coord: np.ndarray,
    n: tuple[int, ...],
    d: tuple[float, ...],
    o: tuple[float, ...],
    *,
    station_chunk: int = 4096,
) -> np.ndarray:
    r"""Assemble the dense sensitivity matrix ``S`` (m/s^2 per kg/m^3).

    Parameters
    ----------
    station_coord : ndarray, shape ``(nstation, ndim)``
        Observation points, columns ``(z, x)`` in 2-D or ``(z, y, x)`` in 3-D
        (meters, ``z`` down). Points should lie outside the model cells.
    n, d, o : tuple of int / float / float
        Grid points, spacing, and origin per spatial axis (the model's ``n``,
        ``d``, ``o``).
    station_chunk : int, optional
        Number of stations processed per block, bounding the transient
        ``(chunk, ncell)`` working set. Default 4096.

    Returns
    -------
    ndarray, shape ``(nstation, ncell)``
        ``S`` with ``ncell = prod(n)`` columns in the model's C-order.
        ``g = S @ rho.reshape(-1)`` is the vertical gravity in m/s^2, and
        ``S.T @ residual`` the adjoint back onto the density grid.

    Raises
    ------
    ValueError
        If ``station_coord`` is not ``(nstation, ndim)`` with ``ndim`` matching
        the grid, or the grid is not 2-D/3-D.
    """
    ndim = len(n)
    if ndim not in (2, 3):
        raise ValueError(f"gravity supports 2-D/3-D grids, got {ndim}-D")
    stn = np.asarray(station_coord, dtype=np.float64)
    if stn.ndim != 2 or stn.shape[1] != ndim:
        raise ValueError(
            f"station_coord must be (nstation, {ndim}) for a {ndim}-D grid, "
            f"got shape {stn.shape}"
        )
    centres = _cell_centres(n, d, o)  # (ncell, ndim)
    half = 0.5 * np.asarray(d, dtype=np.float64)  # (ndim,)
    ncell = centres.shape[0]
    nstn = stn.shape[0]
    out = np.empty((nstn, ncell), dtype=np.float64)

    # Per-axis corner coordinates of every cell: (ncell, 2). Column order is the
    # coordinate order (z, [y,] x); index 0 is the low face, 1 the high face.
    corners = [
        np.stack([centres[:, a] - half[a], centres[:, a] + half[a]], axis=1)
        for a in range(ndim)
    ]

    for s0 in range(0, nstn, station_chunk):
        sl = slice(s0, min(s0 + station_chunk, nstn))
        st = stn[sl]  # (b, ndim)
        # (b, 1, 2) - (b, 1, 1): corners relative to each station in the block.
        rel = [corners[a][None, :, :] - st[:, a][:, None, None] for a in range(ndim)]
        if ndim == 2:
            g = geom_factor_2d(rel[1], rel[0])  # (z, x) -> xr=rel[1], zr=rel[0]
        else:
            g = geom_factor_3d(rel[2], rel[1], rel[0])  # (z, y, x) -> x,y,z
        out[sl] = G_NEWTON * g
    return out
