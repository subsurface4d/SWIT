r"""Multilinear point stencils: the one set of weights used in both directions.

A traveltime is read out of the grid by (bi/tri)linear interpolation, and the
adjoint source term is the transpose of that read — the same $2^d$ corner
weights, splatted instead of gathered. Building the stencil **once** and using
it both ways is what makes the adjoint identity hold to round-off; interpolating
on the way out but binning with ``int(x/dx)`` on the way back (a common
shortcut) silently breaks it.

Nothing here needs to know about the adjoint explicitly: :func:`gather_points`
is differentiable in the field, so autograd produces the splat itself.

Two flavours, differing only in when the stencil is built:
:func:`multilinear_stencil` precomputes corner indices and weights in float64
numpy for points fixed at construction (sources, receivers), while
:func:`sample_fractional` builds them on the fly in torch for positions that
only exist during a computation (ray heads walking down a gradient). Survey
coordinates are UTM-scale, so the construction-time path never adopts the
compute dtype.
"""

from __future__ import annotations

import itertools
from collections.abc import Sequence

import numpy as np
import torch

__all__ = [
    "check_inside",
    "flat_strides",
    "fractional_index",
    "gather_points",
    "multilinear_stencil",
    "sample_fractional",
]


def flat_strides(n: Sequence[int]) -> list[int]:
    """C-order strides that flatten a ``(n[0], ..., n[dim-1])`` grid index.

    The single definition of the layout every gather in this backend assumes:
    ``flat = sum(idx[k] * strides[k])``.
    """
    strides = [1] * len(n)
    for k in range(len(n) - 2, -1, -1):
        strides[k] = strides[k + 1] * int(n[k + 1])
    return strides


def fractional_index(
    coords: np.ndarray,
    origin: Sequence[float],
    spacing: Sequence[float],
) -> np.ndarray:
    """Physical coordinates -> fractional grid indices, float64.

    Parameters
    ----------
    coords : ndarray, shape (..., dim)
        Physical coordinates in meters, columns ordered as the model's spatial
        axes (``(z, x)`` in 2-D, ``(z, y, x)`` in 3-D).
    origin, spacing : sequence of float
        Grid origin and spacing per spatial axis.

    Returns
    -------
    ndarray
        Fractional indices, same shape as ``coords``.
    """
    return (
        np.asarray(coords, dtype=np.float64) - np.asarray(origin, dtype=np.float64)
    ) / np.asarray(spacing, dtype=np.float64)


def check_inside(
    name: str,
    frac: np.ndarray,
    n: Sequence[int],
    *,
    tol: float = 1.0e-6,
) -> None:
    """Raise if any fractional index falls outside ``[0, n-1]``.

    Points must lie inside the grid: the solver has no notion of a halo, and a
    receiver clamped to the boundary would silently record the wrong arrival.
    """
    for k, nk in enumerate(n):
        col = frac[..., k]
        if np.any(col < -tol) or np.any(col > nk - 1 + tol):
            raise ValueError(
                f"{name} fall outside the model grid along spatial axis {k}: "
                f"fractional index range [{float(np.min(col)):.3f}, "
                f"{float(np.max(col)):.3f}] is not within [0, {nk - 1}]."
            )


def multilinear_stencil(
    frac: np.ndarray,
    n: Sequence[int],
) -> tuple[np.ndarray, np.ndarray]:
    r"""Corner indices and weights of the multilinear stencil at ``frac``.

    Parameters
    ----------
    frac : ndarray, shape (..., dim)
        Fractional grid indices (see :func:`fractional_index`).
    n : sequence of int
        Grid points per spatial axis.

    Returns
    -------
    idx : ndarray of int64, shape (..., 2**dim)
        Flat (C-order) node indices of the $2^d$ surrounding nodes.
    w : ndarray of float64, shape (..., 2**dim)
        Interpolation weights, summing to 1 along the last axis.

    Notes
    -----
    The base cell is clamped to ``[0, n_k - 2]`` so a point exactly on the far
    boundary interpolates within the last cell with weight 1 on the boundary
    node, rather than indexing past the end.
    """
    frac = np.asarray(frac, dtype=np.float64)
    dim = frac.shape[-1]
    if len(n) != dim:
        raise ValueError(f"frac has {dim} columns but n has {len(n)} entries")
    if any(int(nk) < 2 for nk in n):
        raise ValueError(f"every grid axis needs at least 2 nodes, got {tuple(n)}")

    base = np.floor(frac).astype(np.int64)
    for k, nk in enumerate(n):
        np.clip(base[..., k], 0, int(nk) - 2, out=base[..., k])
    t = np.clip(frac - base, 0.0, 1.0)

    strides = flat_strides(n)
    corners = list(itertools.product((0, 1), repeat=dim))
    idx = np.zeros((*frac.shape[:-1], len(corners)), dtype=np.int64)
    w = np.ones((*frac.shape[:-1], len(corners)), dtype=np.float64)
    for c, bits in enumerate(corners):
        for k, bit in enumerate(bits):
            idx[..., c] += (base[..., k] + bit) * strides[k]
            w[..., c] *= t[..., k] if bit else (1.0 - t[..., k])
    return idx, w


def gather_points(
    field: torch.Tensor,
    idx: torch.Tensor,
    w: torch.Tensor,
) -> torch.Tensor:
    """Sample ``field`` at the stencil points — differentiable in ``field``.

    Parameters
    ----------
    field : torch.Tensor
        Batched grid field ``(nbatch, *n)``.
    idx : torch.Tensor
        Flat node indices, ``(npts, K)`` (shared across the batch) or
        ``(nbatch, npts, K)`` (per-batch, e.g. per-shot receiver spreads).
    w : torch.Tensor
        Matching weights; cast to ``field.dtype`` internally.

    Returns
    -------
    torch.Tensor
        Sampled values ``(nbatch, npts)``.
    """
    nbatch = field.shape[0]
    flat = field.reshape(nbatch, -1)
    if idx.ndim == 2:
        npts, k = idx.shape
        vals = flat.index_select(1, idx.reshape(-1)).view(nbatch, npts, k)
        weights = w.to(field.dtype).unsqueeze(0)
    elif idx.ndim == 3:
        if idx.shape[0] != nbatch:
            raise ValueError(
                f"per-batch stencil has {idx.shape[0]} rows but the field has "
                f"{nbatch} batch entries"
            )
        _, npts, k = idx.shape
        vals = torch.gather(flat, 1, idx.reshape(nbatch, -1)).view(nbatch, npts, k)
        weights = w.to(field.dtype)
    else:
        raise ValueError(f"idx must be 2-D or 3-D, got {idx.ndim}-D")
    return (vals * weights).sum(-1)


def sample_fractional(
    field: torch.Tensor,
    frac: torch.Tensor,
) -> torch.Tensor:
    """Multilinear sample of ``field`` at *runtime* fractional indices.

    Differentiable in ``field`` and in ``frac``. See the module docstring for
    how this differs from :func:`multilinear_stencil`.

    Parameters
    ----------
    field : torch.Tensor
        Batched grid field ``(nbatch, *n)``.
    frac : torch.Tensor
        Fractional grid indices ``(nbatch, npts, dim)``. Positions outside the
        grid are clamped to the boundary cell.

    Returns
    -------
    torch.Tensor
        Sampled values ``(nbatch, npts)``.
    """
    nbatch = field.shape[0]
    n = tuple(field.shape[1:])
    dim = len(n)
    if frac.shape[-1] != dim:
        raise ValueError(f"frac has {frac.shape[-1]} columns but the field is {dim}-D")
    flat = field.reshape(nbatch, -1)

    # Built without in-place writes so the expression stays safe for a ``frac``
    # that carries grad (ray-head positions do).
    base = torch.stack(
        [frac[..., k].detach().floor().clamp(0, nk - 2) for k, nk in enumerate(n)],
        dim=-1,
    )
    t = (frac - base).clamp(0.0, 1.0)
    base = base.long()
    strides = flat_strides(n)

    out = torch.zeros(frac.shape[:-1], dtype=field.dtype, device=field.device)
    for bits in itertools.product((0, 1), repeat=dim):
        lin = torch.zeros_like(base[..., 0])
        wgt = torch.ones_like(t[..., 0])
        for k, bit in enumerate(bits):
            lin = lin + (base[..., k] + bit) * strides[k]
            wgt = wgt * (t[..., k] if bit else 1.0 - t[..., k])
        out = out + wgt * torch.gather(flat, 1, lin)
    return out
