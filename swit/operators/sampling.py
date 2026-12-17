"""Sampling operators: pad/crop, restriction/injection, grid resampling.

Contents (well/trace extraction, optimization-grid ↔ physics-grid
transfer, windowing):

- :class:`Pad` — grow axes by zeros or edge-replicated samples, with
  coordinate-honest range metadata (origins shift by ``-before * d``).
- :class:`Crop` — shrink axes; the inverse geometry of :class:`Pad` and
  the adjoint of a zero :class:`Pad` with the same widths.
- :class:`Restriction` — gather along one axis (``index_select``);
  :class:`Injection` — the adjoint scatter as a first-class operator.
- :class:`GridResample` — bi/trilinear transfer between regular grids
  sharing axis names (coarse optimization grid → fine physics grid).

All operators here are linear and pass the dot-product test. None
accepts a :class:`~swit.core.spaces.ProductSpace`: per-axis geometry is
meaningless on the flat concatenation — apply per part through
``swit.operators.structure.BlockDiagonal`` instead.
"""

from __future__ import annotations

import copy
import math
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from swit.core.spaces import Axis, ProductSpace, VectorSpace
from swit.operators.base import Operator

__all__ = ["Crop", "GridResample", "Injection", "Pad", "Restriction"]

#: One per-axis pad width: symmetric ``int`` or ``(before, after)`` pair.
_Width = int | tuple[int, int]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _replace_axes(
    space: VectorSpace, axes: Sequence[Axis], label: str
) -> VectorSpace:
    """New space of the same class with replaced axes.

    Mirrors ``VectorSpace.subset``: a shallow copy keeps the subclass and
    its auxiliary metadata (``fields``, ``components``), so grid accessors
    reflect the new axes. Padding/cropping a *categorical* axis (fields,
    components) leaves that auxiliary metadata stale — same caveat as
    ``subset`` — so prefer geometric axes.
    """
    if isinstance(space, ProductSpace):
        raise TypeError(
            f"[{space.label}] axis-wise sampling on a ProductSpace is "
            "undefined; apply the operator per part via "
            "swit.operators.structure.BlockDiagonal"
        )
    new = copy.copy(space)
    new._axes = tuple(axes)
    new.label = label
    return new


def _normalize_width(
    space: VectorSpace, width: Mapping[str, _Width] | Sequence[_Width]
) -> tuple[tuple[int, int], ...]:
    """Normalize ``width`` to one ``(before, after)`` pair per axis."""

    def pair(v: _Width, where: str) -> tuple[int, int]:
        if isinstance(v, tuple | list):
            if len(v) != 2:
                raise ValueError(
                    f"[{space.label}] width for {where} must be an int or a "
                    f"(before, after) pair, got length-{len(v)} sequence"
                )
            b, a = int(v[0]), int(v[1])
        else:
            b = a = int(v)
        if b < 0 or a < 0:
            raise ValueError(
                f"[{space.label}] pad widths must be >= 0, got ({b}, {a}) "
                f"for {where}"
            )
        return b, a

    if isinstance(width, Mapping):
        out = [(0, 0)] * space.ndim
        for name, v in width.items():
            out[space.axis_index(name)] = pair(v, f"axis {name!r}")
        return tuple(out)
    if isinstance(width, Sequence) and not isinstance(width, str | bytes):
        if len(width) != space.ndim:
            raise ValueError(
                f"[{space.label}] width sequence must align to the "
                f"{space.ndim} axes, got {len(width)} entries"
            )
        return tuple(pair(v, f"axis {i}") for i, v in enumerate(width))
    raise TypeError(
        f"[{space.label}] width must be a dict by axis name or a sequence "
        f"aligned to the axes, got {type(width).__name__}"
    )


def _pad_seq(widths: Sequence[tuple[int, int]]) -> tuple[int, ...]:
    """``torch.nn.functional.pad`` argument (last axis first)."""
    seq: list[int] = []
    for b, a in reversed(list(widths)):
        seq += [b, a]
    return tuple(seq)


def _resolve_dim(space: VectorSpace, axis: int | str) -> int:
    """Dimension index from an axis name or (possibly negative) position."""
    if isinstance(axis, str):
        return space.axis_index(axis)
    dim = int(axis)
    if dim < 0:
        dim += space.ndim
    if not 0 <= dim < space.ndim:
        raise ValueError(
            f"[{space.label}] axis {axis} out of bounds for shape {space.shape}"
        )
    return dim


# ---------------------------------------------------------------------------
# Pad / Crop
# ---------------------------------------------------------------------------
class Pad(Operator):
    """Pad every axis by per-axis ``(before, after)`` widths.

    Parameters
    ----------
    space : VectorSpace
        Domain. The range grows each ``Axis`` by ``before + after`` samples
        and shifts its origin by ``-before * d`` (coordinate honesty; the
        origin is untouched on categorical axes where ``d`` is ``None``).
    width : dict or sequence
        Per-axis widths: ``{"z": (8, 8), "x": 4}`` (by axis name; axes not
        named get ``(0, 0)``) or a sequence aligned to the axes with one
        entry per axis — an ``int`` means symmetric ``(w, w)``.
    mode : {"constant", "replicate"}, optional
        ``"constant"`` pads zeros (default); ``"replicate"`` repeats edge
        samples (absorbing-boundary model extension).
    label : str, optional
        Operator label.

    Notes
    -----
    Both modes are linear (replicate padding is a clamped gather).
    :class:`Crop` with the same widths inverts the geometry:
    ``Crop(Pad(s, w).range, w) @ Pad(s, w)`` is the identity on ``s``,
    and ``Pad(s, w, "constant").T`` equals ``Crop(Pad(s, w).range, w)``
    as a map. The classes stay independent — no ``Pad.inverse()`` — so
    each declares its own spaces explicitly.

    Examples
    --------
    >>> P = Pad(model_space, {"z": (10, 10), "x": (10, 10)})
    >>> m_ext = P(m)          # grown grid, origin shifted by -10 * d
    """

    linearity = "linear"

    def __init__(
        self,
        space: VectorSpace,
        width: Mapping[str, _Width] | Sequence[_Width],
        mode: str = "constant",
        label: str | None = None,
    ):
        if mode not in ("constant", "replicate"):
            raise ValueError(
                f'Pad mode must be "constant" or "replicate", got {mode!r}'
            )
        widths = _normalize_width(space, width)
        axes = [
            Axis(
                ax.name,
                ax.n + b + a,
                ax.d,
                ax.o if ax.d is None else ax.o - b * ax.d,
                ax.unit,
            )
            for ax, (b, a) in zip(space.axes, widths, strict=True)
        ]
        rng = _replace_axes(space, axes, f"{space.label}|padded")
        super().__init__(space, rng, label or f"pad({space.label})")
        self.width = widths
        self.mode = mode
        self._pad = _pad_seq(widths)

    def forward(self, x: torch.Tensor, **kwargs: Any) -> torch.Tensor:
        """Pad ``x`` on every axis (vectorized; any number of dims)."""
        if self.mode == "constant":
            return F.pad(x, self._pad, mode="constant", value=0.0)
        y = x
        for dim, (b, a) in enumerate(self.width):
            if b == 0 and a == 0:
                continue
            n = y.shape[dim]
            idx = torch.arange(-b, n + a, device=y.device).clamp_(0, n - 1)
            y = y.index_select(dim, idx)
        return y

    def _adjoint(self, y: torch.Tensor) -> torch.Tensor | None:
        """Hand-written adjoint of zero padding: crop the interior.

        Replicate mode returns ``None`` (edge sums come from autograd).
        """
        if self.mode != "constant":
            return None
        for dim, (b, a) in enumerate(self.width):
            if b or a:
                y = y.narrow(dim, b, self.domain.shape[dim])
        # narrow() yields a view of the caller's tensor; hand out a fresh
        # tensor so in-place edits of the result cannot corrupt the input.
        return y.clone()


class Crop(Operator):
    """Crop per-axis ``(before, after)`` widths off every axis.

    The inverse geometry of :class:`Pad`: ``Crop(space_padded, width)``
    maps the padded space back onto the interior grid (axis origins shift
    by ``+before * d``), so ``Crop(Pad(s, w).range, w) @ Pad(s, w)`` is
    the identity on ``s``. Its adjoint embeds by zero padding — ``Crop``
    is the adjoint of the zero :class:`Pad` with the same widths.

    Parameters
    ----------
    space : VectorSpace
        Domain (the larger, e.g. padded, space).
    width : dict or sequence
        Per-axis widths in the same format as :class:`Pad`.
    label : str, optional
        Operator label.

    Raises
    ------
    ValueError
        If ``before + after`` exceeds an axis length.
    """

    linearity = "linear"

    def __init__(
        self,
        space: VectorSpace,
        width: Mapping[str, _Width] | Sequence[_Width],
        label: str | None = None,
    ):
        widths = _normalize_width(space, width)
        axes = []
        for ax, (b, a) in zip(space.axes, widths, strict=True):
            if b + a > ax.n:
                raise ValueError(
                    f"[{space.label}] cannot crop {(b, a)} from axis "
                    f"{ax.name!r} of length {ax.n}"
                )
            axes.append(
                Axis(
                    ax.name,
                    ax.n - b - a,
                    ax.d,
                    ax.o if ax.d is None else ax.o + b * ax.d,
                    ax.unit,
                )
            )
        rng = _replace_axes(space, axes, f"{space.label}|cropped")
        super().__init__(space, rng, label or f"crop({space.label})")
        self.width = widths
        self._pad = _pad_seq(widths)

    def forward(self, x: torch.Tensor, **kwargs: Any) -> torch.Tensor:
        """Narrow ``x`` to the interior window on every axis.

        Returns a fresh tensor (never a view of ``x``), so in-place edits
        of the result cannot corrupt the caller's input.
        """
        y = x
        for dim, (b, a) in enumerate(self.width):
            if b or a:
                y = y.narrow(dim, b, self.range.shape[dim])
        return y.clone()

    def _adjoint(self, y: torch.Tensor) -> torch.Tensor:
        """Adjoint: embed into the larger space with zeros around."""
        return F.pad(y, self._pad, mode="constant", value=0.0)


# ---------------------------------------------------------------------------
# Restriction / Injection
# ---------------------------------------------------------------------------
def _as_index(space: VectorSpace, indices, dim: int) -> torch.Tensor:
    """Validate and convert ``indices`` to a 1-D long tensor."""
    if isinstance(indices, torch.Tensor) and indices.is_floating_point():
        raise TypeError(
            f"[{space.label}] indices must be integers, got {indices.dtype}"
        )
    # Reject boolean masks before the long() conversion silently turns
    # them into gather indices 0/1.
    if (
        (isinstance(indices, torch.Tensor) and indices.dtype == torch.bool)
        or (isinstance(indices, np.ndarray) and indices.dtype == np.bool_)
        or (
            isinstance(indices, list | tuple)
            and any(isinstance(i, bool) for i in indices)
        )
    ):
        raise TypeError(
            f"[{space.label}] boolean masks are not supported; pass integer "
            "indices (e.g. mask.nonzero())"
        )
    idx = torch.as_tensor(indices, dtype=torch.long)
    if idx.ndim != 1:
        raise ValueError(
            f"[{space.label}] indices must be 1-D, got shape {tuple(idx.shape)}"
        )
    n = space.shape[dim]
    if idx.numel() and (int(idx.min()) < 0 or int(idx.max()) >= n):
        raise ValueError(
            f"[{space.label}] indices out of bounds for axis of length {n}: "
            f"min {int(idx.min())}, max {int(idx.max())}"
        )
    return idx


class Restriction(Operator):
    """Gather ``indices`` along one axis (``index_select``).

    Parameters
    ----------
    space : VectorSpace
        Domain.
    indices : sequence of int or torch.Tensor
        1-D integer indices into the axis (0-based, in bounds; repetitions
        are legal — see Notes).
    axis : int or str, optional
        Axis to sample, by position or ``Axis`` name (default 0).
    label : str, optional
        Operator label.

    Notes
    -----
    The range is ``space.subset(indices, dim)`` — an irregular selection
    (the axis loses ``d``/``o``). The hand-written adjoint scatters into
    zeros with ``index_add``, which *accumulates* on repeated indices —
    exactly the adjoint of the repeated gather, so the pair passes the
    dot-product test for any index multiset. ``Restriction(s, i, ax).T``
    behaves identically to :class:`Injection` ``(s, i, ax)``.

    Examples
    --------
    >>> R = Restriction(data_space, [0, 5, 9], axis="rec")
    >>> d_sub = R(d)          # three receivers extracted
    """

    linearity = "linear"

    def __init__(
        self,
        space: VectorSpace,
        indices: Sequence[int] | torch.Tensor,
        axis: int | str = 0,
        label: str | None = None,
    ):
        if isinstance(space, ProductSpace):
            raise TypeError(
                "Restriction on a ProductSpace is undefined; restrict per "
                "part via swit.operators.structure.BlockDiagonal"
            )
        dim = _resolve_dim(space, axis)
        idx = _as_index(space, indices, dim)
        rng = space.subset(idx, dim=dim)
        name = space.axes[dim].name
        super().__init__(space, rng, label or f"restriction({name})")
        self.dim = dim
        self.register_buffer("indices", idx)

    def forward(self, x: torch.Tensor, **kwargs: Any) -> torch.Tensor:
        """Gather the indexed hyperslabs."""
        return x.index_select(self.dim, self.indices.to(x.device))

    def _adjoint(self, y: torch.Tensor) -> torch.Tensor:
        """Scatter back into zeros (repeated indices accumulate)."""
        z = y.new_zeros(self.domain.shape)
        return z.index_add(self.dim, self.indices.to(y.device), y)


class Injection(Operator):
    """Scatter a subset back into the full space — the adjoint of
    :class:`Restriction` as a first-class operator.

    Parameters
    ----------
    space_full : VectorSpace
        Range (the full space). The domain is
        ``space_full.subset(indices, dim)``.
    indices : sequence of int or torch.Tensor
        1-D integer indices into the axis (0-based, in bounds).
    axis : int or str, optional
        Axis to scatter along, by position or ``Axis`` name (default 0).
    label : str, optional
        Operator label.

    Notes
    -----
    Forward scatters onto zeros with ``index_add`` (repeated indices
    accumulate); the adjoint gathers with ``index_select``. By
    construction ``Injection(s, i, ax)`` equals
    ``Restriction(s, i, ax).T`` and vice versa.
    """

    linearity = "linear"

    def __init__(
        self,
        space_full: VectorSpace,
        indices: Sequence[int] | torch.Tensor,
        axis: int | str = 0,
        label: str | None = None,
    ):
        if isinstance(space_full, ProductSpace):
            raise TypeError(
                "Injection on a ProductSpace is undefined; inject per part "
                "via swit.operators.structure.BlockDiagonal"
            )
        dim = _resolve_dim(space_full, axis)
        idx = _as_index(space_full, indices, dim)
        dom = space_full.subset(idx, dim=dim)
        name = space_full.axes[dim].name
        super().__init__(dom, space_full, label or f"injection({name})")
        self.dim = dim
        self.register_buffer("indices", idx)

    def forward(self, x: torch.Tensor, **kwargs: Any) -> torch.Tensor:
        """Scatter ``x`` into zeros of the full space."""
        z = x.new_zeros(self.range.shape)
        return z.index_add(self.dim, self.indices.to(x.device), x)

    def _adjoint(self, y: torch.Tensor) -> torch.Tensor:
        """Adjoint: gather the indexed hyperslabs."""
        return y.index_select(self.dim, self.indices.to(y.device))


# ---------------------------------------------------------------------------
# GridResample
# ---------------------------------------------------------------------------
def _close(a: float, b: float) -> bool:
    return math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-9)


class GridResample(Operator):
    """Bi/trilinear resampling between two regular grids (linear).

    Transfers fields between spaces sharing axis names and a leading
    categorical (field) axis — the coarse-optimization-grid → fine
    physics-grid map (``ModelSpace -> ModelSpace``; wrapped by
    ``swit.models.grid.GridMap``). 2-D and 3-D spatial grids.

    Parameters
    ----------
    src_space : VectorSpace
        Domain: ``(field, z, [y,] x)`` with regular spatial axes
        (``Axis.d`` set).
    dst_space : VectorSpace
        Range: same axis names and field-axis length, its own regular
        grid.
    label : str, optional
        Operator label.

    Notes
    -----
    Three regimes, chosen at construction:

    - grids identical (n, d, o per spatial axis) → **identity
      pass-through**: ``forward`` returns its input unchanged;
    - origins and extents coincide (and every axis has > 1 sample) →
      ``torch.nn.functional.interpolate`` (bilinear/trilinear,
      ``align_corners=True``);
    - otherwise → normalized sampling coordinates built from ``Axis``
      ``o/d/n`` of both spaces and ``torch.nn.functional.grid_sample``
      (``align_corners=True``, ``padding_mode="border"`` — destination
      points outside the source extent clamp to the edge, so constants
      stay constant).

    The leading field axis rides through as channels; it must match in
    name and length between the spaces. Real spaces only.

    Examples
    --------
    >>> coarse = ModelSpace(n=(51, 101), d=(40.0, 40.0))
    >>> fine = ModelSpace(n=(201, 401), d=(10.0, 10.0))
    >>> G = GridResample(coarse, fine)
    >>> m_fine = G(m_coarse)
    """

    linearity = "linear"

    def __init__(
        self,
        src_space: VectorSpace,
        dst_space: VectorSpace,
        label: str | None = None,
    ):
        for name, sp in (("src_space", src_space), ("dst_space", dst_space)):
            if not isinstance(sp, VectorSpace) or isinstance(sp, ProductSpace):
                raise TypeError(
                    f"{name} must be a non-product VectorSpace, got "
                    f"{type(sp).__name__}"
                )
            if sp.kind != "real":
                raise ValueError(
                    f"GridResample supports real spaces only; {name} is "
                    f"kind={sp.kind!r}"
                )
        if src_space.ndim != dst_space.ndim or src_space.ndim not in (3, 4):
            raise ValueError(
                "GridResample expects (field, z, [y,] x) spaces of equal "
                f"ndim 3 or 4, got {src_space.shape} -> {dst_space.shape}"
            )
        fs, fd = src_space.axes[0], dst_space.axes[0]
        if fs.name != fd.name or fs.n != fd.n:
            raise ValueError(
                f"field axis must match between spaces: {fs.name!r}:{fs.n} "
                f"vs {fd.name!r}:{fd.n}"
            )
        for a, b in zip(src_space.axes[1:], dst_space.axes[1:], strict=True):
            if a.name != b.name:
                raise ValueError(
                    f"spatial axis names must match: {a.name!r} vs {b.name!r}"
                )
            if a.d is None or b.d is None:
                raise ValueError(
                    f"axis {a.name!r} must be regular (Axis.d set) in both "
                    "spaces"
                )
            if a.n < 1 or b.n < 1:
                raise ValueError(f"axis {a.name!r} must have n >= 1")
        super().__init__(
            src_space,
            dst_space,
            label or f"resample({src_space.label}->{dst_space.label})",
        )
        src_sp, dst_sp = src_space.axes[1:], dst_space.axes[1:]
        self._size = tuple(ax.n for ax in dst_sp)
        if all(
            a.n == b.n and _close(a.d, b.d) and _close(a.o, b.o)
            for a, b in zip(src_sp, dst_sp, strict=True)
        ):
            self._mode = "identity"
        elif all(
            a.n > 1 and b.n > 1 for a, b in zip(src_sp, dst_sp, strict=True)
        ) and all(
            _close(a.o, b.o) and _close(a.extent[1], b.extent[1])
            for a, b in zip(src_sp, dst_sp, strict=True)
        ):
            self._mode = "interpolate"
        else:
            self._mode = "grid_sample"
        # Plain attribute, not a buffer: the float64 sampling coordinates
        # must not be down-cast by module.to(dtype) round trips; forward
        # casts (and caches) a copy per (device, dtype) instead.
        self._grid = (
            self._build_grid(src_sp, dst_sp)
            if self._mode == "grid_sample"
            else None
        )
        self._grid_cast: torch.Tensor | None = None

    @staticmethod
    def _build_grid(
        src_sp: Sequence[Axis], dst_sp: Sequence[Axis]
    ) -> torch.Tensor:
        """Normalized dst-sample coordinates in the src frame (float64).

        ``align_corners=True`` convention: -1 ↔ first sample, +1 ↔ last.
        Channel order is last-spatial-axis first, as ``grid_sample``
        requires (x, [y,] z for our z-first axes).
        """
        us = []
        for a, b in zip(src_sp, dst_sp, strict=True):
            frac = (torch.from_numpy(b.coords) - a.o) / a.d  # src index
            us.append(2.0 * frac / max(a.n - 1, 1) - 1.0)
        mesh = torch.meshgrid(*us, indexing="ij")
        return torch.stack(tuple(reversed(mesh)), dim=-1).unsqueeze(0)

    def forward(self, x: torch.Tensor, **kwargs: Any) -> torch.Tensor:
        """Resample onto the destination grid (a copy when grids match).

        The matching-grids case returns ``x.clone()`` — never ``x``
        itself — so in-place edits of the result cannot corrupt the
        caller's tensor.
        """
        if self._mode == "identity":
            return x.clone()
        xb = x.unsqueeze(0)  # (1, nfields, *spatial): fields as channels
        if self._mode == "interpolate":
            mode = "bilinear" if len(self._size) == 2 else "trilinear"
            yb = F.interpolate(
                xb, size=self._size, mode=mode, align_corners=True
            )
        else:
            grid = self._grid_cast
            if (
                grid is None
                or grid.device != x.device
                or grid.dtype != x.dtype
            ):
                grid = self._grid.to(device=x.device, dtype=x.dtype)
                self._grid_cast = grid
            yb = F.grid_sample(
                xb,
                grid,
                mode="bilinear",  # trilinear on 3-D inputs
                padding_mode="border",
                align_corners=True,
            )
        return yb.squeeze(0)
