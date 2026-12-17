"""Grid map: optimization-grid → physics-grid resampling.

:class:`GridMap` transfers a multi-field model between two regular grids —
the coarse optimization grid the inversion updates and the fine physics
grid the propagators consume. The interpolation itself lives in
:class:`swit.operators.sampling.GridResample`; this map wraps it, adds the
``ModelSpace`` field bookkeeping, and is an identity pass-through when the
two grids match.
"""

from __future__ import annotations

from typing import Any

import torch

from swit.core import runtime
from swit.core.spaces import ModelSpace
from swit.models.base import Map
from swit.operators.sampling import GridResample

__all__ = ["GridMap"]


class GridMap(Map):
    """Resample a multi-field model from one regular grid onto another.

    Applies bi/trilinear interpolation independently across all field
    channels (linear map). The heavy lifting is delegated to the wrapped
    :class:`~swit.operators.sampling.GridResample` operator — including
    the identity pass-through when the grids coincide and the
    coordinate-honest handling of differing origins/extents.

    Parameters
    ----------
    domain : ModelSpace
        Optimization-grid space ``(nfields, nz, [ny,] nx)``.
    range : ModelSpace
        Physics-grid space with the same fields, its own regular grid.
    label : str, optional
        Descriptive name (default ``"GridMap"``).

    Attributes
    ----------
    resample : GridResample
        The wrapped resampling operator (single source of the numerics).
    needs_resampling : bool
        ``False`` when the grids match exactly and :meth:`forward`
        returns its input unchanged.

    Raises
    ------
    ValueError
        If the field sets differ between ``domain`` and ``range`` — a
        grid transfer moves fields between grids, it never renames or
        reorders them.

    Examples
    --------
    >>> coarse = ModelSpace(n=(51, 101), d=(40.0, 40.0))
    >>> fine = ModelSpace(n=(201, 401), d=(10.0, 10.0))
    >>> G = GridMap(coarse, fine)
    >>> m_fine = G(m_coarse)
    """

    linearity = "linear"

    def __init__(
        self,
        domain: ModelSpace,
        range: ModelSpace,
        label: str | None = None,
    ):
        if not isinstance(domain, ModelSpace):
            raise TypeError(
                f"GridMap domain must be a ModelSpace, got {type(domain).__name__}"
            )
        if not isinstance(range, ModelSpace):
            raise TypeError(
                f"GridMap range must be a ModelSpace, got {type(range).__name__}"
            )
        if domain.fields != range.fields:
            raise ValueError(
                f"GridMap fields must match between grids: domain "
                f"{domain.fields} vs range {range.fields} (use "
                f"ModelSpace.with_fields to align them)"
            )
        super().__init__(domain, range, label=label or "GridMap")
        # The interpolation numerics (and the identity / interpolate /
        # grid_sample regime choice) live in GridResample.
        self.resample = GridResample(domain, range, label=f"{self.label}.resample")
        self.needs_resampling = self.resample._mode != "identity"
        if self.needs_resampling:
            runtime.logger.debug(
                "GridMap: resampling %d field(s) from %s to %s",
                domain.nfields,
                domain.spatial_shape,
                range.spatial_shape,
            )

    def forward(self, m: torch.Tensor, **kwargs: Any) -> torch.Tensor:
        """Map ``m`` onto the physics grid (identity when grids match).

        Parameters
        ----------
        m : torch.Tensor
            Parameter tensor of shape ``(nfields, nz, [ny,] nx)`` on the
            optimization grid.
        **kwargs
            Ignored.

        Returns
        -------
        torch.Tensor
            Model on the physics grid; the field dimension is preserved.
        """
        # Direct forward: this map's __call__ already validated against
        # the identical spaces, so skip the wrapped operator's re-check.
        return self.resample.forward(m)
