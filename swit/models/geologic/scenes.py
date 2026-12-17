"""Geological scenes assembled from events.

Each class is a thin recipe over :mod:`swit.models.geologic.events`: a
frame warp, then a material rule. Parameter counts are deliberately
small (16-30) so that variational inference and MCMC are affordable and
every parameter is something a geologist would name.
"""

from __future__ import annotations

import math
from typing import Any

import torch

from swit.core.spaces import ModelSpace, VectorSpace
from swit.models.geologic.base import UNITS, GeoMap, RockUnit
from swit.models.geologic.events import (
    athy_porosity,
    fold_warp,
    hashin_shtrikman,
    listric_fault_warp,
    soft_union,
)

__all__ = [
    "FaultMap",
    "MagmaMap",
    "SedimentaryBasinMap",
    "SubductionMap",
]

#: Pore-fluid velocity used by the Wyllie time-average law (m/s, brine).
_V_FLUID = 1500.0


def _layer_weights(
    z_ref: torch.Tensor, horizons: list[torch.Tensor], eps: float
) -> torch.Tensor:
    """Partition of unity over ``len(horizons) + 1`` layers.

    ``horizons`` are depths in reference space, strictly increasing by
    construction. Built as nested complements so the weights sum to one
    exactly, with no gaps and no double counting.
    """
    from swit.models.geologic.base import smooth_step

    weights, remaining = [], torch.ones_like(z_ref)
    for h in horizons:
        below = smooth_step(z_ref - h, eps)
        weights.append(remaining * (1.0 - below))
        remaining = remaining * below
    weights.append(remaining)
    return torch.stack(weights, dim=1)


class SedimentaryBasinMap(GeoMap):
    """Compacting layered basin, folded, with an optional unconformity.

    Three changes from a stack of independently perturbed horizons:

    **Horizons cannot cross, structurally.** Layers are parameterized by
    ``log`` thickness, so thickness is positive by construction and
    horizon depth is a cumulative sum. Sorting interfaces by mean depth
    (the previous approach) does not prevent crossing — lateral
    perturbations still let horizon *i* dip below horizon *i+1* — and it
    puts a kink in the Jacobian at every order swap.

    **Differential compaction.** Athy's law drives both thickness and
    velocity, which is what produces drape and onlap over basement highs
    — the most recognisable geometry in a basin section — from two
    parameters.

    **Coherent folding.** A fold warps the frame before deposition, so
    every layer folds together.

    Parameters
    ----------
    domain : VectorSpace
        ``2 * n_layers + 6`` parameters:

        - ``0 .. n-1``       layer **matrix** velocities (m/s); the
          in-situ velocity is Wyllie's time average of matrix and pore
          fluid at the layer's own burial depth
        - ``n .. 2n-1``      ``log`` layer thickness (log-metres)
        - ``2n``             fold amplitude (m)
        - ``2n+1``           fold wavelength (m)
        - ``2n+2``           fold phase (rad)
        - ``2n+3``           fold depth decay (m)
        - ``2n+4``           surface porosity ``phi0`` in [0, 1)
        - ``2n+5``           compaction depth scale ``z_c`` (m)
    range : ModelSpace
        Output grid, 1 or 3 fields.
    n_layers : int, optional
        Number of layers including the basement (default 4).
    """

    def __init__(
        self,
        domain: VectorSpace,
        range: ModelSpace,
        n_layers: int = 4,
        *,
        unit: RockUnit | str = "sediment",
        transition: float | None = None,
        label: str | None = None,
    ):
        super().__init__(
            domain,
            range,
            transition=transition,
            label=label or "SedimentaryBasin",
        )
        self.n_layers = int(n_layers)
        self.n_params = 2 * self.n_layers + 6
        if domain.size != self.n_params:
            raise ValueError(
                f"[{self.label}] requires {self.n_params} parameters "
                f"({self.n_layers} velocities + {self.n_layers} log "
                f"thicknesses + 6 structural), got {domain.size}"
            )
        self.unit = UNITS[unit] if isinstance(unit, str) else unit

    def forward(self, m: torch.Tensor, **kwargs: Any) -> torch.Tensor:
        """Deposit, compact, fold."""
        m, batched = self._as_batch(m)
        n = self.n_layers
        v0 = m[:, :n]
        log_h = m[:, n : 2 * n]
        amp, lam, phase, decay = (self._bcast(m[:, 2 * n + i]) for i in range(4))
        phi0 = self._bcast(m[:, 2 * n + 4]).clamp(0.0, 0.85)
        z_c = self._bcast(m[:, 2 * n + 5])

        gx, gz = self.grid_x, self.grid_z
        z_ref = fold_warp(gx, gz, amp, lam, phase, decay)

        # Horizon depths: cumulative compacted thickness. Positivity is
        # structural (exp of a free parameter), so no crossing is
        # possible whatever the optimizer does.
        thick = torch.exp(log_h.clamp(-5.0, 12.0))
        horizons, z_top = [], torch.zeros_like(self._bcast(m[:, 0]))
        for i in range(n - 1):
            h_i = self._bcast(thick[:, i]) * (1.0 - athy_porosity(z_top, phi0, z_c))
            z_top = z_top + h_i
            horizons.append(z_top)

        weights = _layer_weights(z_ref, horizons, self.transition)

        # Velocity follows burial through Wyllie's time-average law,
        #     1/v = phi/v_fluid + (1 - phi)/v_matrix,
        # so the layer parameters are *matrix* velocities and the rock
        # slows down where it is porous. (Dividing a velocity by
        # ``1 - phi`` gets the sign backwards: it makes shallow,
        # high-porosity rock the fastest in the model.)
        depth = z_ref.unsqueeze(1).clamp_min(0.0)
        por = athy_porosity(depth, phi0.unsqueeze(1), z_c.unsqueeze(1))
        v_matrix = v0.reshape((-1, n) + (1,) * len(self.spatial_shape))
        v_layer = 1.0 / (por / _V_FLUID + (1.0 - por) / v_matrix.clamp_min(1.0))
        ratio = v_layer / self.unit.vp
        vs = self.unit.vs * ratio
        rho = self.unit.rho * ratio**0.25

        return self._assemble(
            weights,
            [self.unit] * n,
            batched,
            vp_override=v_layer,
            vs_override=vs,
            rho_override=rho,
        )

    def reference_parameters(self) -> torch.Tensor:
        """Layers thickening downward over the depth extent, gentle fold."""
        _, z_max = self._extent()[-2:] if self.is_3d else self._extent()
        n = self.n_layers
        h = z_max / (n + 0.5)
        vals = [2600.0 + 500.0 * i for i in range(n)]  # matrix velocities
        vals += [math.log(h)] * n
        vals += [0.04 * z_max, 0.9 * self._extent()[0], 0.0, 0.7 * z_max]
        vals += [0.45, 0.6 * z_max]
        return self._param_tensor(vals)


class FaultMap(GeoMap):
    """Layered section cut by a listric normal fault.

    The fault is a **displacement field applied to the coordinate
    frame**, not a velocity anomaly painted along a plane. Every horizon
    deposited before the fault event is offset, with reverse drag, with
    slip tapering to zero at both tips. A fault that does not displace
    stratigraphy is missing the only part of a fault that seismic data
    actually sees, which is what the previous damage-zone-only
    implementation left out.

    A damage zone is retained on top of the offset: a velocity reduction
    of ``dv_damage`` within ``w_damage`` of the fault surface, scaled by
    the local slip so it dies out at the tips with the displacement
    (Savage & Brodsky 2011).

    Parameters
    ----------
    domain : VectorSpace
        ``n_layers + 9`` parameters:

        - ``0 .. n-1``  layer velocities (m/s), top to basement
        - ``n``         fault upper-tip ``x`` (m)
        - ``n+1``       fault upper-tip ``z`` (m)
        - ``n+2``       dip at the tip (degrees from horizontal)
        - ``n+3``       fault length along dip (m)
        - ``n+4``       maximum throw (m); positive = normal
        - ``n+5``       listric curvature ``kappa`` (1/m); 0 = planar
        - ``n+6``       displacement decay normal to the fault (m) —
          a substantial fraction of the fault length, not a damage
          width; see :func:`~swit.models.geologic.events.fault_slip`
        - ``n+7``       damage-zone width (m)
        - ``n+8``       damage velocity reduction (m/s, negative)
    range : ModelSpace
        Output grid.
    n_layers : int, optional
        Number of layers including basement (default 4).
    """

    def __init__(
        self,
        domain: VectorSpace,
        range: ModelSpace,
        n_layers: int = 4,
        *,
        unit: RockUnit | str = "sediment",
        transition: float | None = None,
        label: str | None = None,
    ):
        super().__init__(domain, range, transition=transition, label=label or "Fault")
        self.n_layers = int(n_layers)
        self.n_params = self.n_layers + 9
        if domain.size != self.n_params:
            raise ValueError(
                f"[{self.label}] requires {self.n_params} parameters "
                f"({self.n_layers} velocities + 9 fault), got {domain.size}"
            )
        self.unit = UNITS[unit] if isinstance(unit, str) else unit

    def forward(self, m: torch.Tensor, **kwargs: Any) -> torch.Tensor:
        """Deposit flat layers, then displace across the fault."""
        m, batched = self._as_batch(m)
        n = self.n_layers
        v = m[:, :n]
        xc, zc, dip, length, throw, kappa, decay, w_dam, dv_dam = (
            self._bcast(m[:, n + i]) for i in range(9)
        )

        # Pre-fault horizons are flat, so only the warped z matters.
        _, z_ref, slip = listric_fault_warp(
            self.grid_x,
            self.grid_z,
            xc,
            zc,
            dip,
            length,
            throw,
            kappa,
            decay,
            self.transition,
        )

        # Pre-fault stratigraphy: evenly spaced flat horizons.
        z_max = self._extent()[-1]
        step = z_max / (n + 0.5)
        horizons = [torch.full_like(z_ref, (i + 1) * step) for i in range(n - 1)]
        weights = _layer_weights(z_ref, horizons, self.transition)

        v_layer = v.reshape((-1, n) + (1,) * len(self.spatial_shape))
        v_layer = v_layer.expand_as(weights).clone()

        # Damage zone: keyed to the slip field, so it tapers out with the
        # displacement instead of running the full plane at full strength.
        _, eta = _fault_eta(self.grid_x, self.grid_z, xc, zc, dip, kappa)
        damage = torch.exp(-(eta**2) / (2.0 * w_dam.clamp_min(1e-6) ** 2))
        # slip follows the sign of throw; a reverse fault (throw < 0)
        # would otherwise clamp to zero and lose its damage zone.
        rel = (slip.abs() / throw.abs().clamp_min(1e-6)).clamp(0.0, 1.0)
        v_layer = v_layer + (dv_dam * damage * rel).unsqueeze(1)

        # dv_dam is documented negative and the layer velocities are
        # free, so v_layer can go non-positive; ratio**0.25 has an
        # infinite backward at 0 and a NaN one below it.
        ratio = v_layer.clamp_min(1.0) / self.unit.vp
        return self._assemble(
            weights,
            [self.unit] * n,
            batched,
            vp_override=v_layer,
            vs_override=self.unit.vs * ratio,
            rho_override=self.unit.rho * ratio**0.25,
        )

    def reference_parameters(self) -> torch.Tensor:
        """Listric normal fault at mid-model, 65 deg at the tip, ~3% throw."""
        x_max, z_max = self._extent()[0], self._extent()[-1]
        n = self.n_layers
        length = 0.9 * z_max
        vals = [1600.0 + 400.0 * i for i in range(n)]
        vals += [
            0.45 * x_max,  # xc
            0.0,  # zc (breaks the surface)
            65.0,  # dip
            length,  # L
            0.03 * length,  # throw: Kim & Sanderson D ~ 0.03 L
            1.2 / max(length, 1.0),  # curvature -> flattens with depth
            0.50 * length,  # displacement decay (NOT a drag width)
            0.03 * z_max,  # damage width
            -250.0,  # damage dv
        ]
        return self._param_tensor(vals)


def _fault_eta(gx, gz, xc, zc, dip, kappa):
    """Convenience wrapper returning the fault frame (see events)."""
    from swit.models.geologic.events import fault_frame

    return fault_frame(gx, gz, xc, zc, dip, kappa)


class MagmaMap(GeoMap):
    """Crystal-mush magmatic system: reservoir, sill and inclined dyke.

    Two departures from a Gaussian blob with a fixed velocity drop.

    **Geometry.** Three elements — an ellipsoidal reservoir, a
    horizontal sill at a level of neutral buoyancy, and an inclined,
    finite, tapering dyke — combined with a smooth union. A vertical
    Gaussian feeder cannot make an inclined dyke or a sill, and a rotated
    ellipse cannot make a laccolith.

    **Physics.** The geometry produces a *melt fraction* field, and
    velocities follow from a two-phase effective medium between the
    Hashin-Shtrikman bounds. The modern picture of a magmatic system is
    a vertically extensive crystal mush rather than a liquid-filled
    cavity (Cashman, Sparks & Blundy 2017), and the melt *distribution*
    matters as much as its amount: a few percent in grain-boundary films
    collapses Vs while barely touching Vp; the same melt in isolated
    pockets does almost nothing. Vp/Vs is the discriminant, and
    ``melt_geometry`` is exactly the sort of genuinely unknown quantity
    that should get a posterior rather than a fixed value.

    Parameters
    ----------
    domain : VectorSpace
        13 parameters:

        - ``0, 1``   reservoir centre ``x, z`` (m)
        - ``2, 3``   reservoir semi-axes ``Rx, Rz`` (m)
        - ``4``      reservoir rotation (degrees)
        - ``5, 6``   sill centre ``z`` and half-length (m)
        - ``7``      sill thickness (m)
        - ``8``      dyke dip (degrees from horizontal)
        - ``9``      dyke half-width (m)
        - ``10``     peak melt fraction in [0, 1]
        - ``11``     melt geometry in [0, 1] (0 = films, 1 = pockets)
        - ``12``     host-rock Vp (m/s); Vs and density follow the unit
    range : ModelSpace
        Output grid. Use 3 fields — the whole point is Vp/Vs.
    """

    N_PARAMS = 13

    def __init__(
        self,
        domain: VectorSpace,
        range: ModelSpace,
        *,
        host: RockUnit | str = "basalt",
        melt: RockUnit | str = "melt",
        transition: float | None = None,
        label: str | None = None,
    ):
        super().__init__(domain, range, transition=transition, label=label or "Magma")
        self.host = UNITS[host] if isinstance(host, str) else host
        self.melt = UNITS[melt] if isinstance(melt, str) else melt

    def _melt_field(self, m: torch.Tensor) -> torch.Tensor:
        """Melt-fraction field ``(B, *spatial)`` from the geometry."""
        p = [self._bcast(m[:, i]) for i in range(13)]
        (
            xc,
            zc,
            rx,
            rz,
            rot,
            sill_z,
            sill_l,
            sill_h,
            dyke_dip,
            dyke_w,
            f_max,
            _geom,
            _vp,
        ) = p

        gx, gz = self.grid_x, self.grid_z
        dx, dz = gx - xc, gz - zc

        # --- reservoir: rotated super-ellipse (boxier than a Gaussian)
        ang = torch.deg2rad(rot)
        xr = dx * torch.cos(ang) + dz * torch.sin(ang)
        zr = -dx * torch.sin(ang) + dz * torch.cos(ang)
        r2 = (xr / rx.clamp_min(1e-6)) ** 2 + (zr / rz.clamp_min(1e-6)) ** 2
        reservoir = torch.exp(-0.5 * r2.clamp_min(0.0) ** 1.5)

        # --- sill: flat, wide, thin; a laccolith/sill in one element
        sill = torch.exp(
            -0.5 * ((gz - sill_z) / sill_h.clamp_min(1e-6)) ** 2
        ) * torch.exp(-0.5 * ((gx - xc) / sill_l.clamp_min(1e-6)) ** 6)

        # --- dyke: inclined, finite, tapering downward from the reservoir
        dang = torch.deg2rad(dyke_dip)
        along = dx * torch.cos(dang) + dz * torch.sin(dang)
        perp = -dx * torch.sin(dang) + dz * torch.cos(dang)
        dyke = torch.exp(-0.5 * (perp / dyke_w.clamp_min(1e-6)) ** 2) * torch.sigmoid(
            along / (0.5 * rz.clamp_min(1e-6))
        )

        shape = soft_union([reservoir, sill, dyke])
        return (f_max.clamp(0.0, 1.0) * shape).clamp(0.0, 1.0)

    def forward(self, m: torch.Tensor, **kwargs: Any) -> torch.Tensor:
        """Build the melt-fraction field and convert it to velocities."""
        m, batched = self._as_batch(m)
        melt_f = self._melt_field(m)
        geom = self._bcast(m[:, 11])
        vp_host = self._bcast(m[:, 12])

        # --- two-phase rock physics
        ratio = vp_host / self.host.vp
        vs_host = self.host.vs * ratio
        rho_host = self.host.rho * ratio**0.25
        mu_s = rho_host * vs_host**2
        k_s = rho_host * vp_host**2 - 4.0 / 3.0 * mu_s
        k_f = self.melt.rho * self.melt.vp**2

        k_eff, mu_eff = hashin_shtrikman(k_s, mu_s, k_f, melt_f, geom.expand_as(melt_f))
        rho_eff = (1.0 - melt_f) * rho_host + melt_f * self.melt.rho
        # Not clamp_min(0.0): d(sqrt)/dx is +inf at exactly 0, which the
        # HS+ branch reaches at melt fraction 1.
        vp = torch.sqrt(((k_eff + 4.0 / 3.0 * mu_eff) / rho_eff).clamp_min(1e-12))
        vs = torch.sqrt((mu_eff / rho_eff).clamp_min(1e-12))

        out = (
            torch.stack([vp, vs, rho_eff], dim=1)
            if self.range.nfields == 3
            else vp.unsqueeze(1)
        )
        return out if batched else out.squeeze(0)

    def melt_fraction(self, m: torch.Tensor) -> torch.Tensor:
        """Melt-fraction field — the quantity worth posterior-averaging.

        Averaging this over posterior samples gives a spatial map of
        expected melt with credible intervals, which is the product a
        volcano observatory can act on.
        """
        m, batched = self._as_batch(m)
        out = self._melt_field(m)
        return out if batched else out.squeeze(0)

    def reference_parameters(self) -> torch.Tensor:
        """Mid-crustal reservoir with a sill above and a dyke below."""
        x_max, z_max = self._extent()[0], self._extent()[-1]
        return self._param_tensor(
            [
                0.5 * x_max,
                0.55 * z_max,  # reservoir centre
                0.18 * x_max,
                0.10 * z_max,  # semi-axes
                10.0,  # rotation
                0.30 * z_max,
                0.22 * x_max,  # sill z, half-length
                0.02 * z_max,  # sill thickness
                80.0,  # dyke dip
                0.015 * x_max,  # dyke half-width
                0.15,  # peak melt fraction
                0.35,  # melt geometry
                self.host.vp,  # host Vp
            ]
        )


class SubductionMap(GeoMap):
    """Subduction zone: slab, prism, hydrated wedge, arc.

    The slab interface uses a **prescribed dip profile** that steepens
    from the trench and asymptotes,

    ``theta(s) = theta_max (1 - exp(-s / lambda))``,

    integrated along the grid's own ``x`` axis with a cumulative sum —
    exact to O(dx^2), differentiable, and single-valued for any dip below
    90 degrees, which covers every lithospheric-scale 2-D section. A
    parabolic interface (the previous choice) has a dip that grows
    without bound and makes its ``theta`` parameter the dip at the slab
    *tip* rather than the dip of the slab.

    Nine units, chosen because they are what subduction imaging is
    actually about: water with real trench bathymetry, a **subducting
    sediment channel**, oceanic crust, slab mantle, an **accretionary
    prism** with a critical-taper geometry (Davis, Suppe & Dahlen 1983),
    continental crust over a dipping Moho, a **serpentinized forearc
    mantle wedge** (low Vp, high Vp/Vs — the hydration signature), the
    hot mantle wedge, and the asthenosphere.

    Parameters
    ----------
    domain : VectorSpace
        16 parameters:

        - ``0``   trench ``x`` (m)
        - ``1``   trench depth (m)
        - ``2``   maximum slab dip (degrees)
        - ``3``   dip-ramp length scale ``lambda`` (m)
        - ``4``   subducting sediment thickness (m)
        - ``5``   oceanic crust thickness (m)
        - ``6``   slab mantle-lithosphere thickness (m)
        - ``7``   incoming-plate seafloor depth (m)
        - ``8``   prism surface slope (degrees)
        - ``9``   prism toe-to-backstop length (m)
        - ``10``  continental Moho depth at the backstop (m)
        - ``11``  continental Moho dip (degrees, positive = deepening
          landward)
        - ``12``  serpentinized wedge fraction in [0, 1]
        - ``13``  wedge corner ``x`` offset from the trench (m)
        - ``14``  arc half-width (m)
        - ``15``  arc slab-depth trigger (m)
    range : ModelSpace
        Output grid.
    """

    N_PARAMS = 16
    #: Unit order of the assembled weight stack.
    UNIT_NAMES = (
        "water",
        "sediment",
        "oceanic_crust",
        "peridotite",
        "sediment",
        "continental_crust",
        "serpentinite",
        "asthenosphere",
        "basalt",
    )

    def __init__(
        self,
        domain: VectorSpace,
        range: ModelSpace,
        *,
        transition: float | None = None,
        label: str | None = None,
    ):
        super().__init__(
            domain, range, transition=transition, label=label or "Subduction"
        )
        if self.is_3d:
            raise NotImplementedError(
                f"[{self.label}] is 2-D; the dip integration is along x"
            )
        self.units = [UNITS[n] for n in self.UNIT_NAMES]

    def _slab_top(self, m: torch.Tensor) -> torch.Tensor:
        """Slab interface depth ``z_s(x)``, shape ``(B, 1, nx)``."""
        x_trench = m[:, 0].reshape(-1, 1)
        z_trench = m[:, 1].reshape(-1, 1)
        theta_max = torch.deg2rad(m[:, 2].reshape(-1, 1))
        lam = m[:, 3].reshape(-1, 1).clamp_min(1.0)

        x = self.grid_x[0].reshape(1, -1)  # (1, nx)
        s = (x - x_trench).clamp_min(0.0)  # arclength proxy
        theta = theta_max * (1.0 - torch.exp(-s / lam))
        dx = float(self.range.d[-1])
        # Integrate tan(theta) along x. cumsum is exact for a Riemann sum
        # and fully differentiable; the trapezoid correction is O(dx^2).
        seaward = (x > x_trench).to(theta.dtype)
        z = (
            z_trench
            + torch.cumsum(torch.tan(theta.clamp(max=1.5)) * seaward, dim=1) * dx
        )
        return z.unsqueeze(1), theta.unsqueeze(1)

    def forward(self, m: torch.Tensor, **kwargs: Any) -> torch.Tensor:
        """Assemble the nine units."""
        m, batched = self._as_batch(m)
        eps = self.transition
        gx = self.grid_x.unsqueeze(0)
        gz = self.grid_z.unsqueeze(0)
        z_slab, theta = self._slab_top(m)
        cos_t = torch.cos(theta)

        x_tr = self._bcast(m[:, 0])
        h_sed, h_oc, h_ml = (self._bcast(m[:, 4 + i]) for i in range(3))
        z_sea = self._bcast(m[:, 7])
        # kept for the documented layout; the taper now follows from
        # the seafloor and the decollement (see w_prism below)
        _prism_slope = torch.deg2rad(self._bcast(m[:, 8]))
        prism_len = self._bcast(m[:, 9])
        moho_z = self._bcast(m[:, 10])
        moho_dip = torch.deg2rad(self._bcast(m[:, 11]))
        serp_frac = self._bcast(m[:, 12]).clamp(0.0, 1.0)
        corner_dx = self._bcast(m[:, 13])
        arc_w = self._bcast(m[:, 14])
        arc_trigger = self._bcast(m[:, 15])

        from swit.models.geologic.base import smooth_step as H

        # --- ocean floor first: the slab interface is pinned to the
        # seafloor seaward of the trench, otherwise the band between the
        # shallowing bathymetry and the flat z_slab belongs to no unit
        # and renormalization silently fills it with water (which put the
        # incoming plate's seafloor ~2 km too deep).
        bathy = z_sea + (self._bcast(m[:, 1]) - z_sea) * torch.exp(
            -((gx - x_tr) ** 2) / (2.0 * (0.35 * prism_len).clamp_min(1.0) ** 2)
        )
        z_slab = torch.where(gx < x_tr, bathy, z_slab)

        # --- perpendicular distance below the slab interface
        d_perp = (gz - z_slab) * cos_t
        below = H(d_perp, eps)

        # Every sub-slab unit is gated by `below`. Without that gate the
        # identity H(d - h) <= H(d) only holds when the layer is thicker
        # than the transition band, and the subducting sediment channel
        # deliberately is not -- the weights then summed to 1.04.
        w_sed_slab = below * (1.0 - H(d_perp - h_sed, eps))
        w_oc = below * (
            H(d_perp - h_sed, eps) - H(d_perp - h_sed - h_oc, eps)
        ).clamp_min(0.0)
        w_slab_mantle = below * (
            H(d_perp - h_sed - h_oc, eps) - H(d_perp - h_sed - h_oc - h_ml, eps)
        ).clamp_min(0.0)
        w_asth_deep = below * H(d_perp - h_sed - h_oc - h_ml, eps)

        above = 1.0 - below

        # --- ocean column above the seafloor
        w_water = above * (1.0 - H(gz - bathy, eps))
        solid_above = above * H(gz - bathy, eps)

        # --- accretionary prism: critical taper landward of the trench
        # The prism top *is* the seafloor and its base *is* the
        # decollement, so the Davis-Suppe-Dahlen taper is already implied
        # by the two surfaces. Gating additionally on the surface slope
        # cut out a wedge up to 3 km thick immediately below the seafloor
        # that then belonged to no unit at all.
        in_prism = H(gx - x_tr, eps) * (1.0 - H(gx - x_tr - prism_len, eps))
        w_prism = solid_above * in_prism

        # --- overriding plate landward of the prism
        landward = H(gx - x_tr - prism_len, eps)
        moho = moho_z + torch.tan(moho_dip) * (gx - x_tr - prism_len)
        w_cc = solid_above * landward * (1.0 - H(gz - moho, eps))

        # --- mantle wedge: serpentinized in the forearc corner, hot beyond
        wedge = solid_above * landward * H(gz - moho, eps)
        corner = 1.0 - H(gx - x_tr - corner_dx, eps)
        w_serp = wedge * (serp_frac * corner)
        w_wedge = wedge * (1.0 - serp_frac * corner)

        # --- volcanic arc where the slab reaches the trigger depth
        arc_x = _first_crossing_x(
            self.grid_x[0],
            z_slab,
            arc_trigger,
            width=0.02 * float(self.grid_z.max()),
        )
        w_arc = (
            solid_above
            * landward
            * torch.exp(-((gx - arc_x) ** 2) / (2.0 * arc_w.clamp_min(1.0) ** 2))
            * (1.0 - H(gz - moho, eps))
        )
        w_cc = (w_cc - w_arc).clamp_min(0.0)

        weights = torch.stack(
            [
                w_water,
                w_sed_slab,
                w_oc,
                w_slab_mantle,
                w_prism,
                w_cc,
                w_serp,
                w_asth_deep + w_wedge,
                w_arc,
            ],
            dim=1,
        )
        return self._assemble(weights, self.units, batched)

    def reference_parameters(self) -> torch.Tensor:
        """A margin ~200 km wide and ~80 km deep, scaled to the grid."""
        x_max, z_max = self._extent()
        return self._param_tensor(
            [
                0.18 * x_max,  # trench x
                0.075 * z_max,  # trench depth
                45.0,  # max slab dip
                0.25 * x_max,  # dip ramp
                0.010 * z_max,  # subducting sediment
                0.085 * z_max,  # oceanic crust (~7 km of 80)
                0.50 * z_max,  # slab mantle lithosphere
                0.055 * z_max,  # incoming seafloor depth
                4.0,  # prism surface slope (critical taper)
                0.22 * x_max,  # prism length
                0.38 * z_max,  # continental Moho depth
                5.0,  # Moho dip
                0.6,  # serpentinized fraction
                0.40 * x_max,  # forearc corner width
                0.06 * x_max,  # arc half-width
                0.55 * z_max,  # arc trigger slab depth
            ]
        )


def _first_crossing_x(
    x_axis: torch.Tensor,
    z_slab: torch.Tensor,
    target: torch.Tensor,
    width: float = 1.0e3,
) -> torch.Tensor:
    """Soft ``x`` where the slab first reaches ``target`` depth.

    A hard ``argmin`` would break the gradient; a softmin over the depth
    misfit keeps the arc position differentiable with respect to slab
    dip, which is exactly the coupling a subduction inversion should be
    able to exploit.
    """
    z = z_slab.reshape(z_slab.shape[0], -1)
    # `width` is tied to the grid by the caller: a hard-coded temperature
    # is sharp on a lithospheric grid and near-uniform on a crustal one,
    # which would put the arc at mean(x) regardless of slab dip.
    scale = max(width, 1.0) ** 2
    w = torch.softmax(-((z - target.reshape(-1, 1)) ** 2) / scale, dim=1)
    return (w * x_axis.reshape(1, -1)).sum(dim=1).reshape(-1, 1, 1)
