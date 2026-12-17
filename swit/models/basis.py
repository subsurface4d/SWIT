"""Reduced-DOF basis maps: RBF, tensor B-spline, DCT.

Localized (:class:`RBFMap`), piecewise-smooth (:class:`BSplineMap`), and
spectral (:class:`DCTMap`) expansions of the model vector ``m``. These
maps regularize the inversion by reducing the number of degrees of
freedom while maintaining physical realism. All three are **linear** —
each is a (tensor-product) matrix applied to the coefficients — and are
verified by the dot-product test.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
from scipy.interpolate import BSpline

from swit.core import runtime
from swit.core.spaces import ModelSpace, VectorSpace
from swit.models.base import Map

__all__ = ["BSplineMap", "DCTMap", "RBFMap"]


class RBFMap(Map):
    r"""Radial-basis-function map: node weights → physical grid.

    Represents each field as a weighted sum of localized kernels,

    .. math:: M(\mathbf{x}) = \sum_i w_i\,
        \phi\!\left(\|\mathbf{x} - \mathbf{x}_i\| / \sigma_i\right),

    which is effective for target-oriented FWI where updates are
    restricted to specific geographic nodes. Per-node widths are adaptive:
    the nearest-neighbor distance scaled by the ``sigma`` overlap ratio.

    Parameters
    ----------
    domain : VectorSpace
        Parameter space of shape ``(nfields, n_nodes)``.
    range : ModelSpace
        Physical grid space ``(nfields, nz, [ny,] nx)``.
    nodes : torch.Tensor or array-like
        RBF center coordinates of shape ``(n_nodes, spatial_ndim)`` in
        meters, ordered ``(x, z)`` in 2-D and ``(x, y, z)`` in 3-D
        (grid coordinates are origin-agnostic: ``index * d``).
    sigma : float, optional
        Overlap ratio scaling the adaptive per-node width (default 1.0).
    rbf_type : {"gaussian", "multiquadric", "linear"}, optional
        Kernel type (default ``"gaussian"``).
    label : str, optional
        Descriptive name (default ``"RBF (<rbf_type>)"``).

    Raises
    ------
    ValueError
        On node/grid dimension mismatch, node-count mismatch with the
        domain, field-count mismatch, or fewer than two nodes.
    NotImplementedError
        For an unknown ``rbf_type``.
    """

    linearity = "linear"

    def __init__(
        self,
        domain: VectorSpace,
        range: ModelSpace,
        nodes: torch.Tensor,
        sigma: float = 1.0,
        rbf_type: str = "gaussian",
        label: str | None = None,
    ):
        super().__init__(domain, range, label=label or f"RBF ({rbf_type})")

        self.nfields = range.nfields
        self.spatial_shape = range.spatial_shape

        # -- physical grid coordinates (N_grid, D) ---------------------
        self.grid_coords = self._build_grid_coords(range)

        # -- nodes on the runtime device/dtype --------------------------
        if not torch.is_tensor(nodes):
            nodes = torch.tensor(
                nodes, dtype=runtime.get_dtype(), device=runtime.get_device()
            )
        else:
            nodes = nodes.to(dtype=runtime.get_dtype(), device=runtime.get_device())
        self.nodes = nodes

        # -- consistency checks -----------------------------------------
        if self.nodes.ndim != 2 or self.nodes.shape[0] < 2:
            raise ValueError(
                f"nodes must be (n_nodes >= 2, D), got "
                f"{tuple(self.nodes.shape)} (adaptive sigma needs a "
                "nearest neighbor)"
            )
        if self.nodes.shape[1] != self.grid_coords.shape[1]:
            raise ValueError(
                f"Dimension mismatch: Nodes are {self.nodes.shape[1]}D, "
                f"but Grid is {self.grid_coords.shape[1]}D."
            )
        if domain.shape[-1] != nodes.shape[0]:
            raise ValueError(
                f"Domain last dim ({domain.shape[-1]}) != N_nodes ({nodes.shape[0]})"
            )
        if domain.shape[0] != range.shape[0]:
            raise ValueError(
                f"Number of fields mismatch: Domain {domain.shape[0]} "
                f"vs Range {range.shape[0]}"
            )

        # -- adaptive sigma and basis matrix -----------------------------
        self.sigma = self._compute_adaptive_sigma(self.nodes, overlap_ratio=sigma)
        runtime.logger.debug(
            "RBF adaptive sigma: min=%.3f max=%.3f",
            self.sigma.min().item(),
            self.sigma.max().item(),
        )
        self._build_basis_matrix(rbf_type)
        runtime.logger.debug(
            "RBF basis matrix registered: %s (grid_points x nodes)",
            tuple(self.basis_matrix.shape),
        )

    @staticmethod
    def _build_grid_coords(space: ModelSpace) -> torch.Tensor:
        """Grid coordinates ``(N_grid, D)`` on the runtime device/dtype.

        Coordinates are ``index * d`` per axis (origin-agnostic),
        stacked ``(x, z)`` in 2-D and ``(x, y, z)`` in 3-D to match
        the ``nodes`` convention.
        """
        dtype, device = runtime.get_dtype(), runtime.get_device()
        if space.spatial_ndim == 3:
            x = torch.arange(space.nx, dtype=dtype, device=device) * space.dx
            y = torch.arange(space.ny, dtype=dtype, device=device) * space.dy
            z = torch.arange(space.nz, dtype=dtype, device=device) * space.dz
            zz, yy, xx = torch.meshgrid(z, y, x, indexing="ij")
            coords = torch.stack([xx.flatten(), yy.flatten(), zz.flatten()], dim=1)
        else:
            x = torch.arange(space.nx, dtype=dtype, device=device) * space.dx
            z = torch.arange(space.nz, dtype=dtype, device=device) * space.dz
            zz, xx = torch.meshgrid(z, x, indexing="ij")
            coords = torch.stack([xx.flatten(), zz.flatten()], dim=1)
        return coords

    @staticmethod
    def _compute_adaptive_sigma(
        nodes: torch.Tensor, overlap_ratio: float
    ) -> torch.Tensor:
        """Per-node sigma: nearest-neighbor distance $\\times$ overlap ratio."""
        dists = torch.cdist(nodes, nodes)
        values, _ = dists.topk(k=2, dim=1, largest=False)
        return values[:, 1] * overlap_ratio

    def _build_basis_matrix(self, rbf_type: str) -> None:
        """Register the basis matrix ``Phi`` of shape (N_grid, N_nodes)."""
        dists = torch.cdist(self.grid_coords, self.nodes)
        if rbf_type == "gaussian":
            # sigma broadcasting: (N_grid, N_nodes) / (N_nodes,)
            phi = torch.exp(-(dists.pow(2)) / (self.sigma.pow(2)))
        elif rbf_type == "multiquadric":
            phi = torch.sqrt(1 + (dists / self.sigma).pow(2))
        elif rbf_type == "linear":
            phi = dists
        else:
            raise NotImplementedError(f"Type {rbf_type} unknown")
        self.register_buffer("basis_matrix", phi)

    def forward(self, m: torch.Tensor, **kwargs: Any) -> torch.Tensor:
        """Map RBF weights to the physical grid.

        Parameters
        ----------
        m : torch.Tensor
            Node weights of shape ``(nfields, n_nodes)``.
        **kwargs
            Ignored.

        Returns
        -------
        torch.Tensor
            Physical grid of shape ``(nfields, nz, [ny,] nx)``.
        """
        m_flat = torch.matmul(m, self.basis_matrix.t())
        out_shape = m.shape[:-1] + self.spatial_shape
        return m_flat.view(out_shape)


class _SeparableBasisMap(Map):
    """Shared plumbing for separable tensor-product basis maps.

    Subclasses build per-axis inverse-basis buffers ``basis_z``,
    ``basis_x`` and (3-D) ``basis_y``; :meth:`forward` applies the
    tensor-product contraction mapping coefficients to the grid. The only
    difference between concrete maps (B-spline, DCT) is how those per-axis
    bases are constructed, so the contraction lives here once.
    """

    linearity = "linear"

    def __init__(
        self,
        domain: VectorSpace,
        range: ModelSpace,
        label: str | None = None,
    ):
        super().__init__(domain, range, label=label)
        self.nfields = range.nfields
        if domain.ndim != range.ndim:
            raise ValueError(
                f"Domain ndim ({domain.ndim}) != Range ndim ({range.ndim})"
            )
        self.is_3d = range.spatial_ndim == 3

    def forward(self, m: torch.Tensor, **kwargs: Any) -> torch.Tensor:
        """Map coefficients to the physical grid by tensor-product contraction.

        Parameters
        ----------
        m : torch.Tensor
            Coefficients of shape ``(nfields, kz, [ky,] kx)``.
        **kwargs
            Ignored.

        Returns
        -------
        torch.Tensor
            Physical grid of shape ``(nfields, nz, [ny,] nx)``.
        """
        m = m.unsqueeze(0)
        # Einstein summation over the coefficient axes (i/k/j) -> grid
        # axes (z/y/x); b: batch, c: fields.
        if self.is_3d:
            out = torch.einsum(
                "bcikj, zi, yk, xj -> bczyx",
                m,
                self.basis_z,
                self.basis_y,
                self.basis_x,
            )
        else:
            out = torch.einsum("bcij, zi, xj -> bczx", m, self.basis_z, self.basis_x)
        return out.squeeze(0)


class BSplineMap(_SeparableBasisMap):
    r"""Tensor-product B-spline map: control points → physical grid.

    Maps a coarse grid of control points to the fine physical grid
    through per-axis polynomial bases (clamped uniform knots), giving
    :math:`C^{k-1}` continuity — inherent smoothness regularization.

    Parameters
    ----------
    domain : VectorSpace
        Control-point space ``(nfields, mz, [my,] mx)``.
    range : ModelSpace
        Physical grid space ``(nfields, nz, [ny,] nx)``.
    degree : int, optional
        Spline polynomial degree (default 3, cubic).
    label : str, optional
        Descriptive name (default ``"BSpline (<degree>)"``).

    Raises
    ------
    ValueError
        If domain/range dimensionality differs, or an axis has fewer
        control points than ``degree + 1``.
    """

    def __init__(
        self,
        domain: VectorSpace,
        range: ModelSpace,
        degree: int = 3,
        label: str | None = None,
    ):
        super().__init__(domain, range, label=label or f"BSpline ({degree})")

        self.degree = degree
        runtime.logger.debug(
            "Building B-Spline basis: control %s -> grid %s",
            domain.shape[1:],
            range.shape[1:],
        )

        # -- 1-D basis matrix per axis (z, x, [y]) -----------------------
        self._build_axis_basis(
            n_control=domain.shape[1],
            n_grid=range.nz,
            d=range.dz,
            o=range.oz,
            axis_name="Z",
        )
        self._build_axis_basis(
            n_control=domain.shape[-1],
            n_grid=range.nx,
            d=range.dx,
            o=range.ox,
            axis_name="X",
        )
        if self.is_3d:
            self._build_axis_basis(
                n_control=domain.shape[2],
                n_grid=range.ny,
                d=range.dy,
                o=range.oy,
                axis_name="Y",
            )

    def _build_axis_basis(
        self, n_control: int, n_grid: int, d: float, o: float, axis_name: str
    ) -> None:
        """Register a (n_grid, n_control) B-spline basis for one axis."""
        if n_control <= self.degree:
            raise ValueError(
                f"{axis_name}-axis control points ({n_control}) must be "
                f"> degree ({self.degree})."
            )
        # Physical coordinates for this axis (CPU: scipy interop below).
        coords = o + torch.arange(n_grid, dtype=runtime.get_dtype()) * d

        # Clamped knot vector spanning the axis extent.
        c_min, c_max = coords.min().item(), coords.max().item()
        num_knots = n_control + self.degree + 1
        knots_inner = np.linspace(c_min, c_max, num_knots - 2 * self.degree)
        knots = np.concatenate(
            (
                np.full(self.degree, c_min),
                knots_inner,
                np.full(self.degree, c_max),
            )
        )

        # Basis matrix (n_grid, n_control): one unit-coefficient spline
        # per column, evaluated on the grid (float32 staging).
        basis_np = np.zeros((n_grid, n_control), dtype=np.float32)
        coords_np = coords.numpy()
        for j in range(n_control):
            c = np.zeros(n_control)
            c[j] = 1.0
            spline = BSpline(knots, c, self.degree)
            basis_np[:, j] = spline(coords_np)

        tensor = torch.tensor(
            basis_np, dtype=runtime.get_dtype(), device=runtime.get_device()
        )
        self.register_buffer(f"basis_{axis_name.lower()}", tensor)


class DCTMap(_SeparableBasisMap):
    r"""Spectral map via the (inverse) orthonormal DCT-II basis.

    Represents the model in the wavenumber domain: keeping only
    low-order coefficients recovers the background trend while excluding
    high-wavenumber noise. The inverse DCT-II basis is

    .. math:: B[n, k] = s_k \cos\!\left(\frac{\pi (n + 0.5)\, k}{N}\right),

    with orthonormal scaling :math:`s_0 = 1/\sqrt{N}`,
    :math:`s_{k>0} = \sqrt{2/N}` — so the (truncated) basis has
    orthonormal columns and preserves the coefficient norm (Parseval).

    Parameters
    ----------
    domain : VectorSpace
        Spectral coefficient space ``(nfields, kz, [ky,] kx)``.
    range : ModelSpace
        Physical grid space ``(nfields, nz, [ny,] nx)``.
    label : str, optional
        Descriptive name (default ``"DCT (Spectral)"``).

    Raises
    ------
    ValueError
        If domain/range dimensionality differs, or an axis requests more
        coefficients than grid points.
    """

    def __init__(
        self,
        domain: VectorSpace,
        range: ModelSpace,
        label: str | None = None,
    ):
        super().__init__(domain, range, label=label or "DCT (Spectral)")

        compression = np.prod(range.spatial_shape) / np.prod(domain.shape[1:])
        runtime.logger.debug(
            "Initialized DCT map. Spectral compression: %.2fx", compression
        )

        # -- 1-D inverse-DCT basis per axis (z, x, [y]) ------------------
        self._build_dct_basis(n_coeffs=domain.shape[1], n_grid=range.nz, axis_name="Z")
        self._build_dct_basis(n_coeffs=domain.shape[-1], n_grid=range.nx, axis_name="X")
        if self.is_3d:
            self._build_dct_basis(
                n_coeffs=domain.shape[2], n_grid=range.ny, axis_name="Y"
            )

    def _build_dct_basis(self, n_coeffs: int, n_grid: int, axis_name: str) -> None:
        """Register the orthonormal inverse DCT-II basis for one axis.

        ``B[n, k] = scale * cos(pi * (n + 0.5) * k / N)``.
        """
        if n_coeffs > n_grid:
            raise ValueError(
                f"{axis_name}-axis coeffs ({n_coeffs}) cannot exceed grid "
                f"size ({n_grid})."
            )
        dtype, device = runtime.get_dtype(), runtime.get_device()
        n = torch.arange(n_grid, dtype=dtype, device=device)
        k = torch.arange(n_coeffs, dtype=dtype, device=device)

        arg = (np.pi * (n.unsqueeze(1) + 0.5) * k.unsqueeze(0)) / n_grid
        basis = torch.cos(arg)

        # Orthonormal DCT-II scaling: k=0 -> 1/sqrt(N); k>0 -> sqrt(2/N).
        norm_factor = torch.ones(n_coeffs, dtype=dtype, device=device) * (
            np.sqrt(2.0 / n_grid)
        )
        norm_factor[0] = 1.0 / np.sqrt(n_grid)
        basis = basis * norm_factor.unsqueeze(0)

        self.register_buffer(f"basis_{axis_name.lower()}", basis)
