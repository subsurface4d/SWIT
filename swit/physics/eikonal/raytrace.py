r"""Ray back-tracing on a converged traveltime field — QC and visualization.

Characteristics of the eikonal equation are parallel to $\nabla T$, so a first
arrival is recovered by marching from the receiver *against* the gradient until
the source is reached. That gives ray paths to overlay on a velocity model, and
the per-cell ray lengths that classical (linearized) traveltime tomography
assembles into its $G$ matrix.

This is **not** how inversion gradients are computed. Those come from the
implicitly differentiated adjoint in
:mod:`~swit.physics.eikonal.solver`, which needs no ray tracing, has no
ray-stall failure mode, and produces the full banana-shaped sensitivity kernel
rather than a single infinitesimal ray. Everything here runs under ``no_grad``
and exists for looking at.

Batched over shots and receivers: all rays march together and a head that has
arrived freezes in place, so the cost is set by the longest ray rather than by
their sum.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import torch

from swit.physics.eikonal.interp import flat_strides, sample_fractional

__all__ = ["backtrace_rays", "ray_cell_lengths"]


def _gradient_fields(T: torch.Tensor, h: Sequence[float]) -> list[torch.Tensor]:
    r"""Central-difference $\nabla T$ per axis, one-sided at the boundaries."""
    dim = T.ndim - 1
    grads = []
    for k in range(dim):
        d = k + 1
        n = T.shape[d]
        lo = torch.cat((T.narrow(d, 0, 1), T.narrow(d, 0, n - 1)), dim=d)
        hi = torch.cat((T.narrow(d, 1, n - 1), T.narrow(d, n - 1, 1)), dim=d)
        # 2h in the interior, h on the two boundary slices
        span = torch.full((n,), 2.0 * float(h[k]), dtype=T.dtype, device=T.device)
        span[0] = float(h[k])
        span[-1] = float(h[k])
        shape = [1] * (dim + 1)
        shape[d] = n
        grads.append((hi - lo) / span.view(shape))
    return grads


@torch.no_grad()
def backtrace_rays(
    T: torch.Tensor,
    h: Sequence[float],
    src_pos: torch.Tensor,
    rec_pos: torch.Tensor,
    *,
    step_frac: float = 0.5,
    max_steps: int | None = None,
    capture_radius: float | None = None,
) -> list[list[np.ndarray]]:
    r"""Back-trace first-arrival rays from receivers to sources.

    Parameters
    ----------
    T : torch.Tensor
        Converged traveltime field(s) ``(nsrc, *n)`` — e.g. from
        :meth:`~swit.physics.eikonal.base._EikonalPropagatorBase.traveltime_field`.
    h : sequence of float
        Grid spacing per spatial axis, in meters.
    src_pos : torch.Tensor
        Source positions ``(nsrc, dim)`` in **origin-relative** meters (the
        convention of ``SolverConfig.src_pos``: node ``i`` on axis ``k`` sits
        at ``i * h[k]``).
    rec_pos : torch.Tensor
        Receiver positions ``(nrec, dim)`` or ``(nsrc, nrec, dim)``, same
        convention.
    step_frac : float, optional
        March step as a fraction of the smallest grid spacing. Default 0.5.
    max_steps : int, optional
        Cap on marching steps. Default: enough to cross twice the grid
        diagonal.
    capture_radius : float, optional
        Distance from the source at which a ray counts as arrived. Default:
        one cell diagonal.

    Returns
    -------
    list of list of ndarray
        ``rays[isrc][irec]`` is an ``(nstep, dim)`` float64 array of
        origin-relative coordinates ordered receiver -> source, with the exact
        source position appended for rays that arrived.

    Notes
    -----
    A ray that exhausts ``max_steps``, or that stops advancing against a grid
    face (possible in a shadow zone where the discrete gradient degenerates),
    is returned truncated rather than allowed to wander.
    """
    dim = T.ndim - 1
    nsrc = T.shape[0]
    step = float(step_frac) * min(float(v) for v in h)
    if capture_radius is None:
        capture_radius = float(np.sqrt(sum(float(v) ** 2 for v in h)))
    if max_steps is None:
        diag = float(
            np.sqrt(
                sum(
                    (float(hk) * int(nk)) ** 2
                    for hk, nk in zip(h, T.shape[1:], strict=True)
                )
            )
        )
        max_steps = int(2.0 * diag / step) + 2

    device, dtype = T.device, T.dtype
    hv = torch.as_tensor([float(v) for v in h], device=device, dtype=dtype)
    upper = (
        torch.as_tensor([int(v) for v in T.shape[1:]], device=device, dtype=dtype) - 1.0
    ) * hv
    lower = torch.zeros_like(upper)
    grads = _gradient_fields(T, h)

    rec = rec_pos.to(device=device, dtype=dtype)
    if rec.ndim == 2:
        rec = rec.unsqueeze(0).expand(nsrc, -1, -1)
    nrec = rec.shape[1]
    src = src_pos.to(device=device, dtype=dtype).unsqueeze(1)  # (nsrc, 1, dim)

    pos = rec.contiguous().clone()
    alive = torch.ones((nsrc, nrec), dtype=torch.bool, device=device)
    arrived = torch.zeros_like(alive)
    taken = torch.zeros((nsrc, nrec), dtype=torch.long, device=device)
    track = [pos.clone()]

    for _ in range(max_steps):
        to_src = src - pos
        dist = to_src.norm(dim=-1)
        hit = alive & (dist <= capture_radius)
        arrived |= hit
        alive &= ~hit
        if not bool(alive.any()):
            break

        g = torch.stack(
            [sample_fractional(grads[k], pos / hv) for k in range(dim)], dim=-1
        )
        gnorm = g.norm(dim=-1, keepdim=True)
        # A degenerate gradient (local extremum, or a plateau in a shadow
        # zone) falls back to stepping straight at the source — the correct
        # limit just outside the seeded ball.
        direction = torch.where(
            gnorm > 1.0e-30,
            -g / gnorm.clamp_min(1.0e-30),
            to_src / dist.clamp_min(1.0e-30).unsqueeze(-1),
        )
        new = torch.clamp(pos + step * direction, min=lower, max=upper)
        alive &= (new - pos).norm(dim=-1) > 0.1 * step  # stalled -> stop
        pos = torch.where(alive.unsqueeze(-1), new, pos)
        taken += alive.long()
        track.append(pos.clone())

    path = torch.stack(track, dim=0).cpu().numpy()  # (nstep, nsrc, nrec, dim)
    taken_np = taken.cpu().numpy()
    arrived_np = arrived.cpu().numpy()
    src_np = src.squeeze(1).cpu().numpy()

    rays: list[list[np.ndarray]] = []
    for i in range(nsrc):
        per_src = []
        for j in range(nrec):
            pts = path[: taken_np[i, j] + 1, i, j, :].astype(np.float64)
            if arrived_np[i, j]:
                pts = np.concatenate([pts, src_np[i][None]], axis=0)
            per_src.append(pts)
        rays.append(per_src)
    return rays


def ray_cell_lengths(
    ray: np.ndarray,
    h: Sequence[float],
    n: Sequence[int],
) -> tuple[np.ndarray, np.ndarray]:
    r"""Per-cell path lengths of one ray — a row of the classical $G$ matrix.

    Parameters
    ----------
    ray : ndarray, shape (nstep, dim)
        Origin-relative ray coordinates from :func:`backtrace_rays`.
    h, n : sequence
        Grid spacing and size.

    Returns
    -------
    idx : ndarray of int64, shape (nseg,)
        Flat (C-order) index of the cell each segment falls in, evaluated at
        the segment midpoint.
    length : ndarray of float64, shape (nseg,)
        Segment lengths in meters. Duplicate ``idx`` entries are deliberately
        *not* merged — ``scipy.sparse.coo_matrix`` sums them for you.

    Examples
    --------
    >>> import scipy.sparse as sp                              # doctest: +SKIP
    >>> rows, cols, vals = [], [], []                          # doctest: +SKIP
    >>> for r, ray in enumerate(flat_rays):                    # doctest: +SKIP
    ...     c, v = ray_cell_lengths(ray, h, n)
    ...     rows += [r] * len(c); cols += list(c); vals += list(v)
    >>> G = sp.coo_matrix((vals, (rows, cols)),                # doctest: +SKIP
    ...                   shape=(len(flat_rays), int(np.prod(n)))).tocsr()
    """
    ray = np.asarray(ray, dtype=np.float64)
    if ray.shape[0] < 2:
        return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.float64)
    dim = ray.shape[1]
    mid = 0.5 * (ray[1:] + ray[:-1])
    length = np.linalg.norm(ray[1:] - ray[:-1], axis=1)

    strides = flat_strides(n)
    idx = np.zeros(mid.shape[0], dtype=np.int64)
    for k in range(dim):
        cell = np.clip((mid[:, k] / float(h[k])).astype(np.int64), 0, int(n[k]) - 1)
        idx += cell * strides[k]
    return idx, length
