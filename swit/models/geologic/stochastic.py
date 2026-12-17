"""Stochastic heterogeneity and soft tessellation.

:class:`VonKarmanMap` is the right primitive for "the rock is not
uniform": a band-limited random field with a von Karman (Matern) power
spectrum, the standard statistical model for small-scale crustal
heterogeneity. :class:`VoronoiMap` is retained for the cases it does fit
— fault-block mosaics, plutonic terranes — but a Poisson-Voronoi foam
resembles no sedimentary or crustal fabric and should not be the default
answer to heterogeneous geology.

The important design point in :class:`VonKarmanMap` is the
factorization: the white-noise realization is a frozen **buffer**, and
the differentiable unknowns are the *statistics* — standard deviation,
horizontal and vertical correlation lengths, Hurst exponent. You invert
for the texture, not for the speckle. That is both the well-posed
question and the one worth asking.

References
----------
Holliger, K., & Levander, A. R. (1992). A stochastic view of lower
crustal fabric based on evidence from the Ivrea Zone. Geophysical
Research Letters, 19(11), 1153-1156.

Sato, H., Fehler, M. C., & Maeda, T. (2012). Seismic Wave Propagation
and Scattering in the Heterogeneous Earth (2nd ed.). Springer.
"""

from __future__ import annotations

import math
from typing import Any

import torch

from swit.core import runtime
from swit.core.spaces import ModelSpace, VectorSpace
from swit.models.geologic.base import UNITS, GeoMap, RockUnit

__all__ = ["VonKarmanMap", "VoronoiMap"]


class VonKarmanMap(GeoMap):
    r"""Band-limited stochastic velocity field with a von Karman spectrum.

    .. math:: P(\mathbf{k}) \propto
        \left(1 + a_x^2 k_x^2 + a_z^2 k_z^2\right)^{-(\nu + E/2)}

    with ``E`` the spatial dimension and :math:`\nu` the Hurst exponent
    (0 = rough, 1 = smooth). Anisotropic correlation lengths with
    :math:`a_x \gg a_z` produce the layered fabric of a sedimentary
    section; :math:`a_x \approx a_z` produces isotropic crustal
    scattering.

    Synthesized spectrally from a **fixed** white-noise buffer, so the
    realization never changes and the map is a deterministic,
    differentiable function of the four statistical parameters. Use it
    as a texture added to a structural model — which is exactly what
    makes a machine-learning training set non-degenerate.

    Parameters
    ----------
    domain : VectorSpace
        6 parameters: ``[v0, dv_dz, sigma, a_x, a_z, nu]`` — background
        velocity (m/s), vertical gradient ((m/s)/m), heterogeneity
        standard deviation (m/s), horizontal and vertical correlation
        lengths (m), and Hurst exponent.
    range : ModelSpace
        Output grid (2-D).
    seed : int, optional
        Seed for the frozen noise realization (default 0).
    """

    N_PARAMS = 6

    def __init__(
        self,
        domain: VectorSpace,
        range: ModelSpace,
        *,
        seed: int = 0,
        unit: RockUnit | str = "sediment",
        transition: float | None = None,
        label: str | None = None,
    ):
        super().__init__(
            domain, range, transition=transition, label=label or "VonKarman"
        )
        if self.is_3d:
            raise NotImplementedError(f"[{self.label}] is 2-D for now")
        self.unit = UNITS[unit] if isinstance(unit, str) else unit

        gen = torch.Generator(device="cpu").manual_seed(int(seed))
        noise = torch.randn(self.spatial_shape, generator=gen, dtype=torch.float64)
        self.register_buffer(
            "noise", noise.to(runtime.get_dtype()).to(runtime.get_device())
        )

        nz, nx = self.spatial_shape
        dz, dx = (float(v) for v in self.range.d[-2:])
        kw = {"dtype": runtime.get_dtype(), "device": runtime.get_device()}
        kz = 2.0 * math.pi * torch.fft.fftfreq(nz, d=dz, **kw)
        kx = 2.0 * math.pi * torch.fft.rfftfreq(nx, d=dx, **kw)
        self.register_buffer("kz2", (kz**2).reshape(-1, 1))
        self.register_buffer("kx2", (kx**2).reshape(1, -1))

    def texture(self, m: torch.Tensor) -> torch.Tensor:
        """Unit-variance stochastic field ``(B, nz, nx)``."""
        m, _ = self._as_batch(m)
        a_x = m[:, 3].reshape(-1, 1, 1).clamp_min(1e-3)
        a_z = m[:, 4].reshape(-1, 1, 1).clamp_min(1e-3)
        nu = m[:, 5].reshape(-1, 1, 1).clamp(0.05, 2.0)

        k2 = a_x**2 * self.kx2 + a_z**2 * self.kz2
        power = (1.0 + k2) ** (-(nu + 1.0))  # E = 2 -> nu + E/2
        spec = torch.fft.rfft2(self.noise) * torch.sqrt(power)
        field = torch.fft.irfft2(spec, s=self.spatial_shape)
        std = field.flatten(1).std(dim=1).reshape(-1, 1, 1).clamp_min(1e-12)
        return field / std

    def forward(self, m: torch.Tensor, **kwargs: Any) -> torch.Tensor:
        """Background trend plus the scaled stochastic texture."""
        m, batched = self._as_batch(m)
        v0 = m[:, 0].reshape(-1, 1, 1)
        grad = m[:, 1].reshape(-1, 1, 1)
        sigma = m[:, 2].reshape(-1, 1, 1)

        vp = v0 + grad * self.grid_z + sigma * self.texture(m)
        vp = vp.clamp_min(100.0)
        ratio = vp / self.unit.vp
        out = (
            torch.stack(
                [vp, self.unit.vs * ratio, self.unit.rho * ratio**0.25],
                dim=1,
            )
            if self.range.nfields == 3
            else vp.unsqueeze(1)
        )
        return out if batched else out.squeeze(0)

    def reference_parameters(self) -> torch.Tensor:
        """Sedimentary fabric: 10:1 aspect, 5% heterogeneity."""
        x_max, z_max = self._extent()
        # Scale the trend to the grid: a fixed 0.6 (m/s)/m gradient gives
        # 61 km/s at the base of a lithospheric model.
        return self._param_tensor(
            [2000.0, 2500.0 / max(z_max, 1.0), 120.0, 0.10 * x_max, 0.01 * z_max, 0.3]
        )


class VoronoiMap(GeoMap):
    """Differentiable (soft) Voronoi tessellation.

    Retained for fault-block mosaics and plutonic terranes, where a
    tessellation is the right idea. It is *not* a good model of
    sedimentary or crustal fabric — for that use
    :class:`VonKarmanMap`.

    Compared with the previous implementation, cells are composited
    through the effective-medium mixing of
    :func:`~swit.models.geologic.base.mix_units` rather than by averaging
    velocities, so a boundary cell no longer holds a rock that does not
    exist.

    Parameters
    ----------
    domain : VectorSpace
        ``3 * n_seeds`` parameters, flattened ``[x, z, v]`` per seed.
    range : ModelSpace
        Output grid.
    n_seeds : int, optional
        Number of cells (default 10).
    sharpness : float, optional
        Soft-max steepness (default 100.0); large values approach a hard
        tessellation.
    """

    def __init__(
        self,
        domain: VectorSpace,
        range: ModelSpace,
        n_seeds: int = 10,
        sharpness: float = 100.0,
        *,
        unit: RockUnit | str = "sandstone",
        transition: float | None = None,
        label: str | None = None,
    ):
        super().__init__(domain, range, transition=transition, label=label or "Voronoi")
        self.n_seeds = int(n_seeds)
        self.sharpness = float(sharpness)
        self.unit = UNITS[unit] if isinstance(unit, str) else unit
        if domain.size != 3 * self.n_seeds:
            raise ValueError(
                f"[{self.label}] requires {3 * self.n_seeds} parameters "
                f"(3 per seed), got {domain.size}"
            )
        extent = self._extent()
        self.register_buffer(
            "area_scale",
            torch.tensor(
                sum(e**2 for e in extent) + 1e-6,
                dtype=runtime.get_dtype(),
                device=runtime.get_device(),
            ),
        )

    def forward(self, m: torch.Tensor, **kwargs: Any) -> torch.Tensor:
        """Soft-Voronoi property grid."""
        m, batched = self._as_batch(m)
        seeds = m.reshape(m.shape[0], self.n_seeds, 3)
        sx = seeds[:, :, 0].reshape(-1, self.n_seeds, 1, 1)
        sz = seeds[:, :, 1].reshape(-1, self.n_seeds, 1, 1)
        sv = seeds[:, :, 2].reshape(-1, self.n_seeds, 1, 1)

        d2 = (self.grid_x - sx) ** 2 + (self.grid_z - sz) ** 2
        weights = torch.softmax(-self.sharpness * d2 / self.area_scale, dim=1)

        # Seed velocities are free parameters; x**0.25 below has an
        # infinite (then NaN) backward for x <= 0.
        vp = sv.expand_as(weights).clamp_min(1.0)
        ratio = vp / self.unit.vp
        return self._assemble(
            weights,
            [self.unit] * self.n_seeds,
            batched,
            vp_override=vp,
            vs_override=self.unit.vs * ratio,
            rho_override=self.unit.rho * ratio**0.25,
        )

    def reference_parameters(self) -> torch.Tensor:
        """Seeds on a jittered lattice — deterministic, unlike a raw draw.

        The previous implementation drew seed positions from an unseeded
        ``torch.rand``, so the Jacobian test ran at a different point on
        every call.
        """
        x_max, z_max = self._extent()
        gen = torch.Generator(device="cpu").manual_seed(0)
        u = torch.rand(self.n_seeds, 3, generator=gen, dtype=torch.float64)
        vals: list[float] = []
        for i in range(self.n_seeds):
            vals += [
                float(u[i, 0]) * x_max,
                float(u[i, 1]) * z_max,
                2000.0 + 2500.0 * float(u[i, 2]),
            ]
        return self._param_tensor(vals)
