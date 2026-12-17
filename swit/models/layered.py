"""Layered map: a 1-D layer stack → the laterally invariant physics grid.

:class:`LayeredMap` takes a ``(nfields, nlayer)`` stack of per-layer values
over fixed layer thicknesses and paints it onto a gridded
:class:`~swit.core.spaces.ModelSpace`, constant along every lateral axis.
Its domain is the same ``(field, layer)`` layout that
:class:`~swit.physics.DispersionPropagator` consumes, so one parameter vector
can drive a 1-D dispersion solve *and* a 2-D/3-D wave-equation propagator —
the shape a surface-wave workflow needs to compare the two on equal terms.

The map is linear: each depth sample is a fixed convex combination of the
layer values (an indicator by default, a linear ramp of width ``taper``
across each interface when requested), and the lateral axes are a broadcast.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch

from swit.core import runtime
from swit.core.spaces import Axis, ModelSpace, VectorSpace
from swit.models.base import Map

__all__ = ["LayeredMap"]


class LayeredMap(Map):
    r"""Paint a ``(nfields, nlayer)`` layer stack onto a lateral-invariant grid.

    The depth axis of ``range`` is partitioned into ``nlayer`` layers from
    the top of the grid downward; the last layer is the half-space and
    extends to the bottom of the grid.  Every depth sample receives the
    value of the layer it falls in (or, with ``taper > 0``, a linear blend
    of the two layers adjacent to a nearby interface), and the result is
    broadcast along ``x`` (and ``y`` in 3-D).

    Parameters
    ----------
    range : ModelSpace
        Physics grid ``(nfields, nz, [ny,] nx)``.  Its ``fields`` fix the
        row order of the layer stack.
    thickness : array_like
        Layer thicknesses ``(nlayer,)`` in meters.  The last entry is the
        half-space; its value is ignored and may be zero — the same
        convention as :class:`~swit.physics.DispersionPropagator`.
    taper : float, optional
        Width in meters of a linear ramp centred on each interface
        (default ``0.0`` — sharp indicator layers).  A ramp softens the
        staircase a finite-difference grid otherwise sees and must not
        exceed the thinnest finite layer, so the ramps never overlap.
    label : str, optional
        Descriptive name (default ``"LayeredMap"``).

    Attributes
    ----------
    thickness : torch.Tensor
        The ``(nlayer,)`` thickness buffer.
    weights : torch.Tensor
        The ``(nz, nlayer)`` partition-of-unity matrix ``W``; every row sums
        to one.
    interfaces : np.ndarray
        Depths of the ``nlayer - 1`` interfaces, measured from the top of
        the grid.

    Raises
    ------
    TypeError
        If ``range`` is not a :class:`~swit.core.spaces.ModelSpace`.
    ValueError
        On a non-1-D or non-positive thickness vector, a taper wider than
        the thinnest layer, or an irregular depth axis.

    Notes
    -----
    Interfaces deeper than the grid are still accepted — the layers below
    the grid simply never appear — but a warning is logged, because those
    layer values then carry exactly zero gradient.

    Examples
    --------
    >>> space = ModelSpace(n=(40, 100), d=(1.0, 1.0), fields=["vp", "vs", "ro"])
    >>> M = LayeredMap(space, thickness=[5.0, 10.0, 0.0])
    >>> m = torch.tensor([[400.0, 800.0, 1500.0],
    ...                   [200.0, 400.0, 700.0],
    ...                   [1700.0, 1900.0, 2100.0]])
    >>> M(m).shape
    (3, 40, 100)
    """

    linearity = "linear"

    def __init__(
        self,
        range: ModelSpace,
        thickness,
        *,
        taper: float = 0.0,
        label: str | None = None,
    ):
        if not isinstance(range, ModelSpace):
            raise TypeError(
                f"LayeredMap range must be a ModelSpace, got {type(range).__name__}"
            )
        th = np.atleast_1d(np.asarray(thickness, dtype=np.float64))
        if th.ndim != 1 or th.size < 1:
            raise ValueError(
                f"thickness must be a 1-D array of at least one layer, got "
                f"shape {th.shape}"
            )
        if not np.all(np.isfinite(th)):
            raise ValueError("thickness must contain only finite values")
        if th.size > 1 and np.any(th[:-1] <= 0.0):
            raise ValueError(
                "layer thicknesses must be positive (only the last entry, the "
                "half-space, may be zero)"
            )
        if th[-1] < 0.0:
            raise ValueError("half-space thickness must be non-negative")
        taper = float(taper)
        if taper < 0.0:
            raise ValueError(f"taper must be non-negative, got {taper}")
        if th.size > 1 and taper > float(th[:-1].min()):
            raise ValueError(
                f"taper ({taper} m) must not exceed the thinnest finite layer "
                f"({float(th[:-1].min())} m), or the interface ramps overlap"
            )
        if range.dz is None:
            raise ValueError("LayeredMap requires a regular depth axis (dz is None)")

        nlayer = int(th.size)
        domain = VectorSpace(
            axes=[Axis("field", range.nfields), Axis("layer", nlayer)],
            label=f"LayeredModel {tuple(range.fields)}",
        )
        super().__init__(domain, range, label=label or "LayeredMap")

        # Interfaces measured from the top of the grid; the half-space is
        # everything below the last one.
        z = np.asarray(range.z, dtype=np.float64) - float(range.z[0])
        interfaces = np.cumsum(th[:-1])
        self.interfaces = interfaces
        self.taper = taper
        weights = self._partition(z, interfaces, taper)

        depth_extent = float(z[-1])
        if interfaces.size and interfaces[-1] >= depth_extent:
            hidden = int(np.sum(interfaces >= depth_extent))
            runtime.logger.warning(
                "[%s] %d layer interface(s) lie at or below the grid bottom "
                "(%.1f m); the %d deepest layer value(s) never appear on the "
                "grid and carry zero gradient",
                self.label,
                hidden,
                depth_extent,
                hidden,
            )

        dt_, dev = runtime.get_dtype(), runtime.get_device()
        self.register_buffer("thickness", torch.as_tensor(th, dtype=dt_, device=dev))
        self.register_buffer("weights", torch.as_tensor(weights, dtype=dt_, device=dev))
        runtime.logger.info(
            "Initialized %s | fields: %s | nlayer: %d | interfaces (m): %s | "
            "taper: %g m",
            self.label,
            tuple(range.fields),
            nlayer,
            np.array2string(interfaces, precision=1, separator=", "),
            taper,
        )

    # ------------------------------------------------------------------
    @staticmethod
    def _partition(z: np.ndarray, interfaces: np.ndarray, taper: float) -> np.ndarray:
        """Row-stochastic ``(nz, nlayer)`` depth-to-layer weights.

        Layer ``l`` is ``1`` between its two interfaces and ``0`` outside;
        with a taper each interface becomes a linear ramp of that width,
        so the two layers it separates blend across it and every row still
        sums to one.
        """
        nlayer = interfaces.size + 1
        # step_l(z): 0 above interface l, 1 below (ramped when taper > 0)
        steps = np.empty((z.size, interfaces.size))
        for j, zi in enumerate(interfaces):
            if taper > 0.0:
                steps[:, j] = np.clip((z - zi) / taper + 0.5, 0.0, 1.0)
            else:
                steps[:, j] = (z >= zi).astype(np.float64)
        w = np.empty((z.size, nlayer))
        below = np.ones(z.size)
        for layer in range(nlayer - 1):
            w[:, layer] = below - steps[:, layer]
            below = steps[:, layer]
        w[:, nlayer - 1] = below
        return w

    @property
    def nlayer(self) -> int:
        """Number of layers, half-space included."""
        return int(self.thickness.numel())

    # ------------------------------------------------------------------
    def forward(self, m: torch.Tensor, **kwargs: Any) -> torch.Tensor:
        """Paint the layer stack onto the grid.

        Parameters
        ----------
        m : torch.Tensor
            Layer stack ``(nfields, nlayer)``, rows in ``range.fields`` order.
        **kwargs
            Ignored.

        Returns
        -------
        torch.Tensor
            Model ``(nfields, nz, [ny,] nx)``, constant along the lateral axes.
        """
        w = self.weights.to(device=m.device, dtype=m.dtype)
        profile = torch.einsum("fl,zl->fz", m, w)  # (nfields, nz)
        lateral = self.range.spatial_ndim - 1
        shape = (*profile.shape, *([1] * lateral))
        return profile.reshape(shape).expand(self.range.shape).contiguous()

    def _adjoint(self, y: torch.Tensor) -> torch.Tensor:
        """Hand-written adjoint: sum laterally, then ``Wᵀ`` along depth."""
        lateral_dims = tuple(range(2, y.dim()))
        profile = y.sum(dim=lateral_dims) if lateral_dims else y  # (nfields, nz)
        w = self.weights.to(device=y.device, dtype=y.dtype)
        return torch.einsum("fz,zl->fl", profile, w)

    def profile(self, m: torch.Tensor) -> torch.Tensor:
        """The 1-D depth profile ``(nfields, nz)`` the grid is painted with."""
        w = self.weights.to(device=m.device, dtype=m.dtype)
        return torch.einsum("fl,zl->fz", m, w)

    def extra_repr(self) -> str:
        return (
            f"fields={tuple(self.range.fields)}, nlayer={self.nlayer}, "
            f"taper={self.taper}"
        )
