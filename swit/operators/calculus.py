"""Differential and integral calculus operators.

Finite-difference building blocks for regularization (Tikhonov-1/2, TV,
smoothing constraints) and signal integration (DAS strain-rate ↔ strain):
:class:`FirstDerivative`, :class:`SecondDerivative`, :class:`Gradient`,
:class:`Divergence`, :class:`Laplacian`, and :class:`Integration`.

Conventions shared by every operator in this module:

- **Spacing** comes from the space's :class:`~swit.core.spaces.Axis`
  metadata: an axis with ``d=None`` (categorical or irregular) uses a unit
  spacing of ``1.0``, so derivatives degrade gracefully to sample-index
  differences.
- All operators are **exactly linear** (``linearity = "linear"``); adjoints
  are available via autograd, and boundary handling is chosen so linearity
  is never broken (no data-dependent branching).
- Forwards are vectorized with tensor index arithmetic (``narrow``/``cat``);
  there are no Python loops over grid points, only over the handful of
  differentiated axes.
- **Sign convention:** ``Divergence`` is the *negative* adjoint counterpart
  of ``Gradient`` (divergence theorem):
  $\\langle \\nabla u, v\\rangle = -\\langle u, \\nabla\\cdot v\\rangle$ up to
  boundary rows. See :class:`Divergence` for the discrete caveat.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import torch
from torch import nn

from swit.core.spaces import Axis, VectorSpace
from swit.operators.base import Operator

__all__ = [
    "Divergence",
    "FirstDerivative",
    "Gradient",
    "Integration",
    "Laplacian",
    "SecondDerivative",
]

_SCHEMES = ("central", "forward", "backward")


def _resolve_axis(space: VectorSpace, axis: str | int) -> int:
    """Dimension index of ``axis`` given by name (str) or index (int).

    Parameters
    ----------
    space : VectorSpace
        Space whose axes are searched.
    axis : str or int
        Axis name (looked up in ``space.axes``) or dimension index
        (negative indices allowed).

    Returns
    -------
    int
        Normalized dimension index in ``[0, space.ndim)``.

    Raises
    ------
    KeyError
        If a name is not found among the space's axes.
    IndexError
        If an integer index is out of bounds.
    """
    if isinstance(axis, str):
        return space.axis_index(axis)
    dim = int(axis)
    if dim < 0:
        dim += space.ndim
    if not 0 <= dim < space.ndim:
        raise IndexError(
            f"[{space.label}] axis index {axis} out of bounds for "
            f"{space.ndim}-D space"
        )
    return dim


def _default_axes(space: VectorSpace) -> tuple[int, ...]:
    """Default differentiation axes: spatial axes for a ModelSpace, else all.

    A ``ModelSpace`` is recognized structurally through its
    ``spatial_axes`` attribute so this module needs no import of the
    concrete class; the field axis (categorical) is excluded.
    """
    spatial = getattr(space, "spatial_axes", None)
    if spatial is not None:
        return tuple(space.axis_index(ax.name) for ax in spatial)
    return tuple(range(space.ndim))


def _resolve_axes(
    space: VectorSpace, axes: Sequence[str | int] | None
) -> tuple[int, ...]:
    """Normalize an ``axes`` argument to unique dimension indices.

    ``None`` selects the default set (see :func:`_default_axes`).
    """
    if axes is None:
        return _default_axes(space)
    dims = tuple(_resolve_axis(space, ax) for ax in axes)
    if len(set(dims)) != len(dims):
        raise ValueError(f"[{space.label}] duplicate axes in {axes!r}")
    if not dims:
        raise ValueError(f"[{space.label}] axes must be non-empty")
    return dims


class FirstDerivative(Operator):
    """First derivative along one axis by finite differences.

    Central differences in the interior with one-sided differences at the
    boundary rows (``scheme="central"``), or one-sided differences
    throughout (``"forward"``/``"backward"``). All stencils are divided by
    the axis spacing ``Axis.d`` (``1.0`` when the axis has ``d=None``).

    Parameters
    ----------
    space : VectorSpace
        Domain and range (the derivative preserves the space).
    axis : str or int
        Axis to differentiate, by name or dimension index.
    scheme : {"central", "forward", "backward"}, optional
        Stencil (default ``"central"``):

        - ``central``: ``(x[i+1] - x[i-1]) / (2d)`` in the interior;
          forward/backward one-sided (first-order) at the first/last row.
        - ``forward``: ``(x[i+1] - x[i]) / d``; the last row falls back to
          the backward difference so the operator stays square.
        - ``backward``: ``(x[i] - x[i-1]) / d``; the first row falls back
          to the forward difference.

    Raises
    ------
    ValueError
        If ``scheme`` is unknown or the axis has fewer than 2 samples.

    Notes
    -----
    Implemented with ``Tensor.narrow`` + ``torch.cat`` (index arithmetic,
    no Python loops over elements) so the forward is graph-friendly and
    exactly linear; the adjoint comes from autograd.
    """

    linearity = "linear"

    def __init__(
        self, space: VectorSpace, axis: str | int, scheme: str = "central"
    ):
        if scheme not in _SCHEMES:
            raise ValueError(
                f"scheme must be one of {_SCHEMES}, got {scheme!r}"
            )
        dim = _resolve_axis(space, axis)
        ax = space.axes[dim]
        if ax.n < 2:
            raise ValueError(
                f"[{space.label}] FirstDerivative needs n >= 2 along "
                f"{ax.name!r}, got n={ax.n}"
            )
        super().__init__(space, space, label=f"d/d{ax.name}")
        self.dim = dim
        self.scheme = scheme
        self.spacing = 1.0 if ax.d is None else float(ax.d)

    def forward(self, x: torch.Tensor, **kwargs: Any) -> torch.Tensor:
        """Differentiate ``x`` along the configured axis.

        Parameters
        ----------
        x : torch.Tensor
            Element of ``domain``.
        **kwargs
            Ignored (accepted for interface compatibility).

        Returns
        -------
        torch.Tensor
            Derivative, same shape as ``x``.
        """
        dim, d, n = self.dim, self.spacing, x.shape[self.dim]
        diff = (x.narrow(dim, 1, n - 1) - x.narrow(dim, 0, n - 1)) / d
        if self.scheme == "forward":
            # rows 0..n-2 forward; last row backward (one-sided fallback)
            return torch.cat([diff, diff.narrow(dim, n - 2, 1)], dim=dim)
        if self.scheme == "backward":
            # rows 1..n-1 backward; first row forward (one-sided fallback)
            return torch.cat([diff.narrow(dim, 0, 1), diff], dim=dim)
        interior = (x.narrow(dim, 2, n - 2) - x.narrow(dim, 0, n - 2)) / (2 * d)
        first = diff.narrow(dim, 0, 1)  # forward one-sided at row 0
        last = diff.narrow(dim, n - 2, 1)  # backward one-sided at row n-1
        return torch.cat([first, interior, last], dim=dim)


class SecondDerivative(Operator):
    """Second derivative along one axis (3-point stencil).

    Interior rows use the standard ``(x[i-1] - 2 x[i] + x[i+1]) / d^2``
    stencil; the first and last rows are **zero**.

    Parameters
    ----------
    space : VectorSpace
        Domain and range.
    axis : str or int
        Axis to differentiate, by name or dimension index.

    Raises
    ------
    ValueError
        If the axis has fewer than 3 samples.

    Notes
    -----
    Boundary choice: zero rows rather than one-sided second-order
    stencils. Zero rows keep the operator exactly linear and
    symmetric-looking and avoid amplifying boundary noise in Tikhonov-2
    regularization; the cost is that
    the two boundary rows carry no curvature information.
    """

    linearity = "linear"

    def __init__(self, space: VectorSpace, axis: str | int):
        dim = _resolve_axis(space, axis)
        ax = space.axes[dim]
        if ax.n < 3:
            raise ValueError(
                f"[{space.label}] SecondDerivative needs n >= 3 along "
                f"{ax.name!r}, got n={ax.n}"
            )
        super().__init__(space, space, label=f"d²/d{ax.name}²")
        self.dim = dim
        self.spacing = 1.0 if ax.d is None else float(ax.d)

    def forward(self, x: torch.Tensor, **kwargs: Any) -> torch.Tensor:
        """Apply the 3-point second-difference stencil along the axis.

        Parameters
        ----------
        x : torch.Tensor
            Element of ``domain``.
        **kwargs
            Ignored.

        Returns
        -------
        torch.Tensor
            Second derivative; boundary rows are zero.
        """
        dim, n = self.dim, x.shape[self.dim]
        left = x.narrow(dim, 0, n - 2)
        center = x.narrow(dim, 1, n - 2)
        right = x.narrow(dim, 2, n - 2)
        interior = (left - 2.0 * center + right) / self.spacing**2
        zero = torch.zeros_like(x.narrow(dim, 0, 1))
        return torch.cat([zero, interior, zero], dim=dim)


class Gradient(Operator):
    """Stacked first derivatives over several axes (discrete $\\nabla$).

    Applies :class:`FirstDerivative` along each requested axis and stacks
    the results along a **new leading dimension** (slot ``i`` holds the
    derivative along ``axes[i]``).

    Parameters
    ----------
    space : VectorSpace
        Domain.
    axes : sequence of str or int, optional
        Axes to differentiate. Default: the spatial axes
        (``"z", "x"`` or ``"z", "y", "x"``) for a ``ModelSpace``, else
        all axes.
    scheme : {"central", "forward", "backward"}, optional
        Stencil forwarded to each :class:`FirstDerivative` (default
        ``"central"``).

    Notes
    -----
    ``range = VectorSpace(axes=[Axis("grad", naxes), *space.axes],
    kind=space.kind, label=f"grad({space.label})")`` — same shape as the
    domain plus the leading gradient-slot axis.
    """

    linearity = "linear"

    def __init__(
        self,
        space: VectorSpace,
        axes: Sequence[str | int] | None = None,
        scheme: str = "central",
    ):
        dims = _resolve_axes(space, axes)
        range_space = VectorSpace(
            axes=[Axis("grad", len(dims)), *space.axes],
            kind=space.kind,
            label=f"grad({space.label})",
        )
        super().__init__(space, range_space, label=f"grad({space.label})")
        self.dims = dims
        self._derivs = nn.ModuleList(
            [FirstDerivative(space, dim, scheme=scheme) for dim in dims]
        )

    def forward(self, x: torch.Tensor, **kwargs: Any) -> torch.Tensor:
        """Stack per-axis derivatives along a new leading dimension.

        Parameters
        ----------
        x : torch.Tensor
            Element of ``domain``.
        **kwargs
            Ignored.

        Returns
        -------
        torch.Tensor
            Shape ``(len(axes), *domain.shape)``.
        """
        return torch.stack([d.forward(x) for d in self._derivs], dim=0)


class Divergence(Operator):
    """Discrete divergence: sum of first derivatives over gradient slots.

    Maps a stacked vector field ``y`` (an element of ``Gradient.range``)
    to $\\sum_i \\partial_i y[i]$ — an independent forward, not literally
    ``-Gradient.T``.

    Parameters
    ----------
    space : VectorSpace
        Range (the scalar-field space); the domain is the matching
        gradient space ``Gradient(space, axes).range``.
    axes : sequence of str or int, optional
        Axes matching the gradient slots (same default as
        :class:`Gradient`).
    scheme : {"central", "forward", "backward"}, optional
        Stencil for each slot derivative (default ``"central"``).

    Notes
    -----
    **Sign convention.** In the continuum the divergence theorem gives
    $\\langle \\nabla u, v\\rangle = -\\langle u, \\nabla\\cdot v\\rangle$
    for compactly supported fields, i.e.
    ``Divergence = -(Gradient.T)``. Discretely this identity holds only
    *up to boundary rows*: the one-sided boundary stencils of
    :class:`FirstDerivative` break exact skew-adjointness near the edges,
    so this class does **not** claim ``Divergence == -Gradient.T``
    exactly. It is an exactly linear operator in its own right and its
    autograd adjoint (hence its dot-product test) is exact by
    construction.
    """

    linearity = "linear"

    def __init__(
        self,
        space: VectorSpace,
        axes: Sequence[str | int] | None = None,
        scheme: str = "central",
    ):
        dims = _resolve_axes(space, axes)
        domain = VectorSpace(
            axes=[Axis("grad", len(dims)), *space.axes],
            kind=space.kind,
            label=f"grad({space.label})",
        )
        super().__init__(domain, space, label=f"div({space.label})")
        self.dims = dims
        # Slot i is differentiated along space-axis dims[i]; each operator
        # acts on a tensor of the *unstacked* space shape.
        self._derivs = nn.ModuleList(
            [FirstDerivative(space, dim, scheme=scheme) for dim in dims]
        )

    def forward(self, x: torch.Tensor, **kwargs: Any) -> torch.Tensor:
        """Sum per-slot derivatives: $\\sum_i \\partial_i x[i]$.

        Parameters
        ----------
        x : torch.Tensor
            Stacked field of shape ``(len(axes), *range.shape)``.
        **kwargs
            Ignored.

        Returns
        -------
        torch.Tensor
            Element of ``range`` (the scalar-field space).
        """
        parts = [d.forward(x.select(0, i)) for i, d in enumerate(self._derivs)]
        return torch.stack(parts, dim=0).sum(dim=0)


class Laplacian(Operator):
    """Discrete Laplacian: sum of :class:`SecondDerivative` over axes.

    Parameters
    ----------
    space : VectorSpace
        Domain and range.
    axes : sequence of str or int, optional
        Axes to include (same default as :class:`Gradient`: spatial axes
        for a ``ModelSpace``, else all axes).

    Notes
    -----
    Each per-axis term zeroes *its own* boundary rows (see
    :class:`SecondDerivative`), so the fully interior region carries the
    complete stencil while edge rows only accumulate the terms for which
    they are interior.
    """

    linearity = "linear"

    def __init__(
        self, space: VectorSpace, axes: Sequence[str | int] | None = None
    ):
        dims = _resolve_axes(space, axes)
        super().__init__(space, space, label=f"laplacian({space.label})")
        self.dims = dims
        self._derivs = nn.ModuleList(
            [SecondDerivative(space, dim) for dim in dims]
        )

    def forward(self, x: torch.Tensor, **kwargs: Any) -> torch.Tensor:
        """Sum second derivatives over the configured axes.

        Parameters
        ----------
        x : torch.Tensor
            Element of ``domain``.
        **kwargs
            Ignored.

        Returns
        -------
        torch.Tensor
            Laplacian, same shape as ``x``.
        """
        parts = [d.forward(x) for d in self._derivs]
        return torch.stack(parts, dim=0).sum(dim=0)


class Integration(Operator):
    """Causal running integral along one axis (cumulative sum $\\times$ spacing).

    $y[i] = d \\sum_{j \\le i} x[j]$ — the inclusive ``torch.cumsum`` scaled
    by the axis spacing (rectangle-rule running integral). The primary
    use is DAS strain-rate ↔ strain conversion along time.

    Parameters
    ----------
    space : VectorSpace
        Domain and range.
    axis : str or int
        Axis to integrate along, by name or dimension index.

    Notes
    -----
    - The adjoint is the *reversed* cumulative sum $\\times$ spacing; it comes
      from autograd (no hand-written adjoint needed — ``cumsum`` has an
      exact, cheap backward).
    - Discrete inverse pairing: with the inclusive sum, the **backward**
      difference recovers the input exactly on rows $i \\ge 1$
      (``(y[i] - y[i-1])/d = x[i]``), while the **forward** difference
      recovers it advanced by one sample (``x[i+1]``) — identity to first
      order in ``d`` for smooth signals.
    """

    linearity = "linear"

    def __init__(self, space: VectorSpace, axis: str | int):
        dim = _resolve_axis(space, axis)
        ax = space.axes[dim]
        super().__init__(space, space, label=f"∫d{ax.name}")
        self.dim = dim
        self.spacing = 1.0 if ax.d is None else float(ax.d)

    def forward(self, x: torch.Tensor, **kwargs: Any) -> torch.Tensor:
        """Cumulatively sum ``x`` along the axis and scale by the spacing.

        Parameters
        ----------
        x : torch.Tensor
            Element of ``domain``.
        **kwargs
            Ignored.

        Returns
        -------
        torch.Tensor
            Running integral, same shape as ``x``.
        """
        return torch.cumsum(x, dim=self.dim) * self.spacing
