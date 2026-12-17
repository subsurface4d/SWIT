"""Parametric level sets (PaLS) for bodies with arbitrary topology.

The implicit boundary is the zero contour of

.. math:: \\phi(x; w) = \\sum_{i=1}^{M} w_i\\,
    \\psi\\!\\left(\\|x - \\xi_i\\| / \\sigma\\right),
    \\qquad \\psi(r) = (1-r)_+^4 (4r + 1)

a Wendland :math:`C^2` compactly supported radial basis expansion on a
fixed coarse lattice of nodes :math:`\\xi_i`. **Only the weights are
inverted**, so :math:`\\phi` is linear in the parameters and the whole
nonlinearity of the map is the smeared Heaviside — which keeps the
Jacobian well conditioned and makes the shape gradient
:math:`(P_{in}-P_{out})\\,\\delta_\\varepsilon(\\phi)\\,\\psi_i` an
interface-localized, analytically clean object.

Why this formulation rather than the obvious alternatives:

- A **star-shaped polar radius** ``r = R(theta)`` is single-valued in
  ``theta`` and therefore cannot represent an overhang. An allochthonous
  salt canopy overhanging its own feeder is exactly the geometry that
  makes salt imaging hard, so this is disqualifying.
- A **dense signed-distance field** has full topological freedom but one
  unknown per cell, needs periodic reinitialization, and puts gradient
  only in a narrow band — unusable for the variational and MCMC
  workflows this module exists to serve.
- **PaLS** gets topology changes for free (the zero contour of a sum of
  bumps splits and merges with no reparameterization, so a detached salt
  stock can simply appear), and its dimension is set by the node count,
  typically 50-200.

References
----------
Aghasi, A., Kilmer, M., & Miller, E. L. (2011). Parametric level set
methods for inverse problems. SIAM Journal on Imaging Sciences, 4(2),
618-650.

Kadu, A., van Leeuwen, T., & Mulder, W. A. (2017). Salt reconstruction
in full-waveform inversion with a parametric level-set method. IEEE
Transactions on Computational Imaging, 3(2), 305-315.
"""

from __future__ import annotations

from typing import Any

import torch

from swit.core import runtime
from swit.core.spaces import ModelSpace, VectorSpace
from swit.models.geologic.base import UNITS, GeoMap, RockUnit

__all__ = ["LevelSetMap"]


def _wendland(r: torch.Tensor) -> torch.Tensor:
    """Wendland C2 compactly supported RBF ``(1-r)_+^4 (4r+1)``."""
    t = (1.0 - r).clamp_min(0.0)
    return t**4 * (4.0 * r + 1.0)


class _PaLSBase(GeoMap):
    """Shared node lattice and basis matrix for the level-set maps."""

    def __init__(
        self,
        domain: VectorSpace,
        range: ModelSpace,
        *,
        n_nodes: tuple[int, ...] = (8, 12),
        sigma_factor: float = 2.0,
        n_levelsets: int = 1,
        transition: float | None = None,
        label: str | None = None,
    ):
        # Level-set inversion wants a wider band than forward model
        # building: the smeared Dirac is the shape gradient, so the band
        # is the reach of the update. ~3 cells is the usual compromise.
        dmin = float(min(di for di in range.d if di is not None))
        super().__init__(
            domain,
            range,
            transition=3.0 * dmin if transition is None else transition,
            label=label,
        )
        if len(n_nodes) != range.spatial_ndim:
            raise ValueError(
                f"[{self.label}] n_nodes must have {range.spatial_ndim} "
                f"entries, got {len(n_nodes)}"
            )
        self.n_nodes = tuple(int(n) for n in n_nodes)
        self.n_levelsets = int(n_levelsets)
        self.n_rbf = 1
        for n in self.n_nodes:
            self.n_rbf *= n

        expected = self.n_rbf * self.n_levelsets
        if domain.size != expected:
            raise ValueError(
                f"[{self.label}] requires {expected} parameters "
                f"({self.n_rbf} weights x {self.n_levelsets} level sets), "
                f"got {domain.size}"
            )

        kw = {"dtype": runtime.get_dtype(), "device": runtime.get_device()}
        axes = (
            [self.grid_z, self.grid_y, self.grid_x]
            if self.is_3d
            else [self.grid_z, self.grid_x]
        )
        # Node lattice: interior-spaced so no node sits on the boundary.
        node_axes, spacings = [], []
        for axis, n in zip(axes, self.n_nodes, strict=True):
            lo, hi = float(axis.min()), float(axis.max())
            step = (hi - lo) / max(n, 1)
            node_axes.append(torch.linspace(lo + 0.5 * step, hi - 0.5 * step, n, **kw))
            spacings.append(step)
        mesh = torch.meshgrid(*node_axes, indexing="ij")
        nodes = torch.stack([g.reshape(-1) for g in mesh], dim=1)
        self.register_buffer("nodes", nodes)

        self.sigma = float(sigma_factor) * max(spacings)

        # Basis matrix (n_grid, n_rbf). Wendland is compactly supported,
        # so most entries are zero; kept dense for a simple autograd path
        # (a 200x400 grid with 96 nodes is ~60 MB in float64).
        coords = torch.stack([a.reshape(-1) for a in axes], dim=1)
        dist = torch.cdist(coords, nodes) / self.sigma
        self.register_buffer("basis", _wendland(dist))
        runtime.logger.debug(
            "%s: %d RBF nodes, sigma=%.1f m, basis %s",
            self.label,
            self.n_rbf,
            self.sigma,
            tuple(self.basis.shape),
        )

    def phi(self, m: torch.Tensor, which: int = 0) -> torch.Tensor:
        """Level-set field ``(B, *spatial)`` for level set ``which``.

        Exposed because the *field* is the thing worth plotting and,
        after a Bayesian run, ``H(phi)`` averaged over posterior samples
        is a probability-of-body map — arguably the most useful product
        of a level-set inversion.
        """
        m, _ = self._as_batch(m)
        w = m.reshape(m.shape[0], self.n_levelsets, self.n_rbf)[:, which]
        flat = w @ self.basis.t()
        return flat.reshape((-1, *self.spatial_shape))

    def perimeter(self, m: torch.Tensor, which: int = 0) -> torch.Tensor:
        r"""Smeared boundary length :math:`\int \delta_\varepsilon(\phi)
        |\nabla\phi|`.

        The natural level-set regularizer (curve shortening); pass it to
        ``Problem(regularizer=...)`` or use it as a log-prior term.
        """
        phi = self.phi(m, which)
        # Spacing in metres, so the perimeter is a length and its weight
        # does not depend on the grid (and z/x combine correctly when
        # dz != dx).
        spacing = [d for d in self.range.d if d is not None]
        grads = torch.gradient(phi, spacing=spacing, dim=tuple(range(1, phi.dim())))
        norm = torch.sqrt(sum(g**2 for g in grads) + 1e-12)
        return (self.dirac(phi) * norm).sum()


class LevelSetMap(_PaLSBase):
    """Two-phase parametric level set: a body embedded in a host.

    Parameters
    ----------
    domain : VectorSpace
        ``prod(n_nodes)`` RBF weights.
    range : ModelSpace
        Output grid, 1 or 3 fields.
    unit_in, unit_out : RockUnit or str, optional
        Body and host rock (default ``"salt"`` in ``"shale"``). Strings
        are looked up in :data:`~swit.models.geologic.base.UNITS`.
    n_nodes : tuple of int, optional
        RBF lattice, ``(nz, nx)`` in 2-D (default ``(8, 12)`` = 96
        unknowns).
    sigma_factor : float, optional
        RBF width as a multiple of node spacing (default 2.0, the
        Aghasi et al. recommendation — enough overlap that the expansion
        is smooth, little enough that the basis stays local).
    transition : float, optional
        Interface half-width in metres (default 3 cells; see
        :class:`~swit.models.geologic.base.GeoMap`).

    Examples
    --------
    >>> space = ModelSpace(n=(120, 240), d=(20.0, 20.0), fields=["vp"])
    >>> pspace = VectorSpace(axes=[Axis("w", 96)])
    >>> M = LevelSetMap(pspace, space, unit_in="salt", unit_out="shale")
    >>> vp = M(M.reference_parameters())
    """

    def __init__(
        self,
        domain: VectorSpace,
        range: ModelSpace,
        *,
        unit_in: RockUnit | str = "salt",
        unit_out: RockUnit | str = "shale",
        n_nodes: tuple[int, ...] = (8, 12),
        sigma_factor: float = 2.0,
        transition: float | None = None,
        label: str | None = None,
    ):
        super().__init__(
            domain,
            range,
            n_nodes=n_nodes,
            sigma_factor=sigma_factor,
            n_levelsets=1,
            transition=transition,
            label=label or "LevelSet",
        )
        self.unit_in = UNITS[unit_in] if isinstance(unit_in, str) else unit_in
        self.unit_out = UNITS[unit_out] if isinstance(unit_out, str) else unit_out

    def forward(self, m: torch.Tensor, **kwargs: Any) -> torch.Tensor:
        """Map RBF weights to the property grid."""
        _, batched = self._as_batch(m)
        h = self.step(self.phi(m))
        weights = torch.stack([h, 1.0 - h], dim=1)
        return self._assemble(weights, [self.unit_in, self.unit_out], batched)

    def reference_parameters(self) -> torch.Tensor:
        """Weights giving a single compact body in the upper-middle grid.

        Node weights fall off linearly with distance from a seed point,
        so ``phi > 0`` in a roughly circular region of radius ``R``.
        """
        extent = self._extent()
        centre = torch.tensor(
            [0.45 * extent[-1], *[0.5 * e for e in extent[:-1]][::-1]],
            dtype=self.nodes.dtype,
            device=self.nodes.device,
        )
        # nodes are ordered (z, [y,] x); centre built to match.
        centre = centre[: self.nodes.shape[1]]
        radius = 0.22 * min(extent)
        d = (self.nodes - centre).pow(2).sum(dim=1).sqrt()
        w = (1.0 - d / radius).clamp(-1.0, 1.0)
        return w.reshape(-1).to(runtime.get_dtype())
