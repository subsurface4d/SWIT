"""Foundations for the geological maps: units, interfaces, mixing.

Three things live here, and every geological map is built out of them.

**Rock units.** A :class:`RockUnit` carries its own elastic properties
(and optionally Thomsen and attenuation parameters). Properties travel
with the *unit*, never with the map, so sea water is a fluid with
``vs = 0`` and ``rho = 1000`` rather than whatever a global
velocity-density relation happens to return for 1500 m/s.

**Smooth interfaces.** :func:`smooth_step` is the Chan-Vese compactly
supported smeared Heaviside, and :func:`smooth_delta` its derivative.
The transition width is a **length in metres**, defaulting to
``1.5 * min(d)``, so a boundary is always about one and a half cells
wide whatever the grid spacing or the model size. A logistic sigmoid is
never exactly 0 or 1, which leaks every unit into every other unit
across the whole model; the compact form does not, and its derivative
is exactly localized on the interface — the property that makes
level-set inversion well conditioned.

**Mixing.** :func:`mix_units` composites units through an effective
medium instead of averaging velocities. Density is additive, the P-wave
modulus follows Reuss (the Backus average at normal incidence) and the
shear modulus follows Voigt-Reuss-Hill. Linear velocity averaging --
what a naive ``sum(w_i * v_i)`` does -- invents rock that does not
exist: a cell that is half salt (4500 m/s) and half a 2500 m/s shale
comes out at 3500 m/s instead of the correct 3130 m/s, a 12% error
applied at every boundary of every model.

References
----------
Chan, T. F., & Vese, L. A. (2001). Active contours without edges. IEEE
Transactions on Image Processing, 10(2), 266-277.

Backus, G. E. (1962). Long-wave elastic anisotropy produced by
horizontal layering. Journal of Geophysical Research, 67(11), 4427-4440.

Mavko, G., Mukerji, T., & Dvorkin, J. (2020). The Rock Physics Handbook
(3rd ed.). Cambridge University Press.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Any

import torch

from swit.core import runtime
from swit.core.spaces import ModelSpace, VectorSpace
from swit.models.base import Map

__all__ = [
    "UNITS",
    "GeoMap",
    "RockUnit",
    "mix_units",
    "smooth_delta",
    "smooth_step",
]

#: Relative floor for guarded divisions, matching ``models.constitutive``.
_EPS = 1.0e-9


# ---------------------------------------------------------------------------
# Rock units
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class RockUnit:
    """Elastic (and optionally anisotropic/attenuating) rock properties.

    Velocities are in m/s, density in kg/m^3. ``dvp_dz`` is a linear
    compaction gradient in (m/s)/m applied as ``vp(z) = vp + dvp_dz * z``;
    ``vs`` and ``rho`` follow proportionally so the Vp/Vs ratio and the
    velocity-density trend of the unit are preserved with depth.

    Parameters
    ----------
    name : str
        Human-readable label, used in plots and logs.
    vp, vs, rho : float
        P velocity, S velocity, density at zero depth. ``vs = 0`` marks a
        fluid (water, melt) and is handled exactly by :func:`mix_units`.
    qp, qs : float, optional
        Quality factors; default ``1e9``, the "no attenuation" sentinel
        used by :mod:`swit.physics.deepsem.viscoelastic` and reachable
        from ``1/Q = 0`` through
        :class:`~swit.models.constitutive.InvQMap`.
    epsilon, delta : float, optional
        Thomsen parameters for units with an intrinsic fabric (shale).
        Consumed by the Thomsen-parameterized propagators.
    dvp_dz : float, optional
        Compaction gradient in (m/s)/m (default 0, i.e. a uniform unit).

    Examples
    --------
    >>> shale = UNITS["shale"]
    >>> shale.vp, shale.vs, shale.rho
    (3000.0, 1500.0, 2400.0)
    >>> deep = shale.at_depth(1500.0)      # compacted 1.5 km down
    """

    name: str
    vp: float
    vs: float
    rho: float
    qp: float = 1.0e9
    qs: float = 1.0e9
    epsilon: float = 0.0
    delta: float = 0.0
    dvp_dz: float = 0.0

    def at_depth(self, z: float) -> RockUnit:
        """Copy of the unit compacted to depth ``z`` (metres).

        ``vp`` follows the linear gradient; ``vs`` and ``rho`` scale so
        the unit's Vp/Vs ratio and Gardner-like trend are preserved.
        """
        if self.dvp_dz == 0.0:
            return self
        vp = self.vp + self.dvp_dz * float(z)
        ratio = vp / self.vp
        return replace(self, vp=vp, vs=self.vs * ratio, rho=self.rho * ratio**0.25)


def _u(name: str, vp: float, vs: float, rho: float, **kw: Any) -> RockUnit:
    return RockUnit(name=name, vp=vp, vs=vs, rho=rho, **kw)


#: Calibrated rock units. Values are round-number literature centroids
#: (Mavko et al., Rock Physics Handbook; standard crustal compilations),
#: intended as physically sane defaults rather than site-specific data.
UNITS: dict[str, RockUnit] = {
    # --- fluids ------------------------------------------------------
    "water": _u("water", 1500.0, 0.0, 1000.0),
    "melt": _u("melt", 2500.0, 0.0, 2500.0, qp=30.0, qs=10.0),
    # --- near surface and clastics -----------------------------------
    "soil": _u("soil", 600.0, 200.0, 1700.0, qp=30.0, qs=15.0, dvp_dz=1.2),
    "sediment": _u("sediment", 1700.0, 400.0, 1900.0, qp=60.0, qs=30.0, dvp_dz=0.8),
    "shale": _u(
        "shale",
        3000.0,
        1500.0,
        2400.0,
        qp=80.0,
        qs=40.0,
        epsilon=0.15,
        delta=0.05,
        dvp_dz=0.5,
    ),
    "sandstone": _u("sandstone", 3500.0, 2100.0, 2350.0, qp=100.0, qs=60.0, dvp_dz=0.4),
    "limestone": _u("limestone", 5000.0, 2800.0, 2600.0, qp=150.0, qs=90.0),
    # --- evaporites and igneous --------------------------------------
    "salt": _u("salt", 4500.0, 2600.0, 2160.0, qp=200.0, qs=120.0),
    "basalt": _u("basalt", 5500.0, 3100.0, 2900.0),
    "granite": _u("granite", 5800.0, 3300.0, 2650.0),
    "gabbro": _u("gabbro", 7000.0, 3900.0, 3000.0),
    # --- crust and mantle --------------------------------------------
    "continental_crust": _u("continental_crust", 6200.0, 3600.0, 2750.0),
    "oceanic_crust": _u("oceanic_crust", 6800.0, 3800.0, 2950.0),
    "peridotite": _u("peridotite", 8100.0, 4500.0, 3300.0),
    # Serpentinized forearc mantle: the diagnostic signature is a low Vp
    # with a *high* Vp/Vs (~2.0), not simply a slow mantle.
    "serpentinite": _u("serpentinite", 6000.0, 3000.0, 2700.0, qp=100.0, qs=50.0),
    "asthenosphere": _u("asthenosphere", 7900.0, 4300.0, 3300.0, qp=80.0, qs=40.0),
}


# ---------------------------------------------------------------------------
# Smooth interfaces
# ---------------------------------------------------------------------------
def smooth_step(phi: torch.Tensor, eps: float) -> torch.Tensor:
    r"""Compactly supported smeared Heaviside (Chan-Vese).

    .. math::
        H_\varepsilon(\phi) = \begin{cases}
        0 & \phi < -\varepsilon \\
        \tfrac12\left(1 + \tfrac{\phi}{\varepsilon}
            + \tfrac{1}{\pi}\sin\tfrac{\pi\phi}{\varepsilon}\right)
            & |\phi| \le \varepsilon \\
        1 & \phi > \varepsilon \end{cases}

    Exactly 0 and 1 outside the band, unlike a logistic sigmoid, so a
    unit contributes nothing at all beyond its own boundary.

    Parameters
    ----------
    phi : torch.Tensor
        Signed distance (or any signed level-set function), in metres.
    eps : float
        Half-width of the transition band, in metres.

    Returns
    -------
    torch.Tensor
        Values in ``[0, 1]``.
    """
    t = (phi / eps).clamp(-1.0, 1.0)
    # The final clamp is not cosmetic: sin(pi) evaluates to -1.2e-16 in
    # floating point, so the analytic expression returns about -2e-17
    # rather than 0 outside the band. That would give every unit a
    # faintly negative weight everywhere, which a harmonic average in
    # mix_units turns into a sign error rather than a rounding error.
    return (0.5 * (1.0 + t + torch.sin(math.pi * t) / math.pi)).clamp(0.0, 1.0)


def smooth_delta(phi: torch.Tensor, eps: float) -> torch.Tensor:
    r"""Derivative of :func:`smooth_step`, the smeared Dirac.

    .. math:: \delta_\varepsilon(\phi) =
        \frac{1 + \cos(\pi\phi/\varepsilon)}{2\varepsilon},
        \quad |\phi| \le \varepsilon

    Zero outside the band. This is the shape gradient: it is what makes
    the sensitivity of a level-set model live exactly on its interface.
    """
    inside = (phi.abs() <= eps).to(phi.dtype)
    return inside * (1.0 + torch.cos(math.pi * phi / eps)) / (2.0 * eps)


# ---------------------------------------------------------------------------
# Effective-medium mixing
# ---------------------------------------------------------------------------
def _safe_div(num: torch.Tensor, den: torch.Tensor) -> torch.Tensor:
    """Divide with a detached, genuinely *relative* floor.

    The floor must scale with the denominator's own magnitude. An
    absolute floor is catastrophic here: ``mix_units`` divides by a
    reciprocal modulus of order ``1e-11 Pa^-1``, so a floor of ``1e-9``
    exceeds every element of the field and replaces the whole harmonic
    average with the floor itself -- pure salt then comes out at 680 m/s
    instead of 4500. The backstop is the smallest normal float rather
    than 1, so the floor cannot underflow to zero either.
    """
    scale = den.detach().abs().amax()
    floor = (_EPS * scale).clamp_min(torch.finfo(den.dtype).tiny)
    return num / torch.maximum(den, floor)


def mix_units(
    weights: torch.Tensor,
    vp: torch.Tensor,
    vs: torch.Tensor,
    rho: torch.Tensor,
    unit_dim: int = 1,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    r"""Composite units through an effective medium, not a velocity average.

    Density is additive (mass is). The P-wave modulus :math:`M=\rho v_p^2`
    follows the **Reuss** average, which is the Backus result for a
    sub-wavelength laminate at normal incidence:

    .. math:: \rho = \sum_i w_i \rho_i, \qquad
        \frac{1}{M} = \sum_i \frac{w_i}{M_i}, \qquad
        v_p = \sqrt{M/\rho}

    The shear modulus :math:`\mu = \rho v_s^2` follows
    **Voigt-Reuss-Hill** (the mean of the arithmetic and harmonic
    averages). Pure Reuss would drive :math:`\mu` to zero in any cell
    containing a trace of fluid, which is the correct lower bound but too
    aggressive for a one-cell numerical transition; VRH keeps a
    fluid-solid contact fluid-like without making a 1% water fraction
    collapse the shear modulus.

    Parameters
    ----------
    weights : torch.Tensor
        Partition of unity over units, shape ``(B, n_units, *spatial)``.
        Should sum to 1 along ``unit_dim``; it is renormalized here so
        callers need not be exact.
    vp, vs, rho : torch.Tensor
        Per-unit property fields, broadcastable to ``weights`` — either
        constants of shape ``(1, n_units, 1, ...)`` or full fields where
        a unit's properties vary in space.
    unit_dim : int, optional
        Axis holding the units (default 1, the layout every map here
        uses).

    Returns
    -------
    (vp, vs, rho) : tuple of torch.Tensor
        Effective properties with ``unit_dim`` contracted.
    """
    w = weights / weights.sum(dim=unit_dim, keepdim=True).clamp_min(_EPS)

    rho_eff = (w * rho).sum(dim=unit_dim)

    # P-wave modulus: Reuss (= Backus at normal incidence).
    m_mod = rho * vp**2
    inv_m = (w * _safe_div(torch.ones_like(m_mod), m_mod)).sum(dim=unit_dim)
    m_eff = _safe_div(torch.ones_like(inv_m), inv_m)

    # Shear modulus: Voigt-Reuss-Hill. A fluid unit has mu = 0, which
    # drives the Reuss branch to (numerically) zero as it should.
    mu = rho * vs**2
    mu_voigt = (w * mu).sum(dim=unit_dim)
    inv_mu = (w * _safe_div(torch.ones_like(mu), mu)).sum(dim=unit_dim)
    mu_reuss = _safe_div(torch.ones_like(inv_mu), inv_mu)
    mu_eff = 0.5 * (mu_voigt + mu_reuss)

    # clamp_min(0.0) would stop a NaN value but not an infinite
    # gradient: d(sqrt)/dx is +inf at exactly 0 and clamp passes
    # the gradient through at its boundary. A small positive
    # floor makes the clamped branch flat instead.
    vp_eff = torch.sqrt(_safe_div(m_eff, rho_eff).clamp_min(1e-12))
    vs_eff = torch.sqrt(_safe_div(mu_eff, rho_eff).clamp_min(1e-12))
    return vp_eff, vs_eff, rho_eff


# ---------------------------------------------------------------------------
# Base map
# ---------------------------------------------------------------------------
class GeoMap(Map):
    """Base class for the geological maps.

    Provides the coordinate buffers (2-D or 3-D), the grid-tied interface
    width, and the assembly of a stack of unit weights into the range's
    field layout.

    Parameters
    ----------
    domain : VectorSpace
        Flat parameter space.
    range : ModelSpace
        Output grid, 1 field (``vp``) or 3 fields (``vp, vs, rho``).
    transition : float, optional
        Interface half-width in **metres**. Defaults to ``1.5 * min(d)``,
        about one and a half cells. Widen it (3-4 cells) for inversion,
        where the smeared Dirac is the shape gradient and a wider band
        means a longer reach; keep it narrow for forward model building,
        where a wide band invents a gradational contact.
    label : str, optional
        Descriptive name.

    Raises
    ------
    NotImplementedError
        If ``range`` is not 2-D or 3-D in space.
    ValueError
        If ``range`` has neither 1 nor 3 fields.

    Notes
    -----
    ``forward`` accepts a single parameter vector of shape
    ``(n_params,)`` and returns ``(nfields, *spatial)``, or a batch of
    shape ``(B, n_params)`` and returns ``(B, nfields, *spatial)`` —
    batch always leading, so ensemble and SVGD use is well defined.
    """

    linearity = "nonlinear"
    #: Fixed parameter count validated in ``__init__``; ``None`` for maps
    #: whose size depends on constructor arguments.
    N_PARAMS: int | None = None

    def __init__(
        self,
        domain: VectorSpace,
        range: ModelSpace,
        *,
        transition: float | None = None,
        label: str | None = None,
    ):
        super().__init__(domain=domain, range=range, label=label)

        if range.spatial_ndim not in (2, 3):
            raise NotImplementedError(
                f"[{self.label}] GeoMap supports 2-D and 3-D grids, got "
                f"{range.spatial_ndim}-D"
            )
        if range.nfields not in (1, 3):
            raise ValueError(
                f"[{self.label}] range must have either 1 (acoustic) or 3 "
                f"(elastic) fields, got {range.nfields}"
            )

        kw = {"dtype": runtime.get_dtype(), "device": runtime.get_device()}
        self.is_3d = range.spatial_ndim == 3
        if self.is_3d:
            gz, gy, gx = torch.meshgrid(
                torch.as_tensor(range.z, **kw),
                torch.as_tensor(range.y, **kw),
                torch.as_tensor(range.x, **kw),
                indexing="ij",
            )
            self.register_buffer("grid_y", gy.contiguous())
        else:
            gz, gx = torch.meshgrid(
                torch.as_tensor(range.z, **kw),
                torch.as_tensor(range.x, **kw),
                indexing="ij",
            )
        self.register_buffer("grid_z", gz.contiguous())
        self.register_buffer("grid_x", gx.contiguous())

        # Interface half-width in metres, tied to the grid.
        dmin = float(min(di for di in range.d if di is not None))
        self.transition = 1.5 * dmin if transition is None else float(transition)
        if self.transition <= 0.0:
            raise ValueError(
                f"[{self.label}] transition must be positive, got {self.transition}"
            )

        if self.N_PARAMS is not None and domain.size != self.N_PARAMS:
            raise ValueError(
                f"[{self.label}] requires {self.N_PARAMS} parameters, got {domain.size}"
            )

    # ------------------------------------------------------------------
    # Helpers used by every subclass
    # ------------------------------------------------------------------
    @property
    def spatial_shape(self) -> tuple[int, ...]:
        """Spatial shape of the output grid."""
        return tuple(self.grid_z.shape)

    def step(self, phi: torch.Tensor) -> torch.Tensor:
        """Smeared Heaviside at this map's interface width."""
        return smooth_step(phi, self.transition)

    def dirac(self, phi: torch.Tensor) -> torch.Tensor:
        """Smeared Dirac at this map's interface width."""
        return smooth_delta(phi, self.transition)

    def _as_batch(self, m: torch.Tensor) -> tuple[torch.Tensor, bool]:
        """Normalize input to ``(B, n_params)``; report if it was batched."""
        if m.dim() == 1:
            return m.unsqueeze(0), False
        return m.reshape(m.shape[0], -1), True

    def _bcast(self, p: torch.Tensor) -> torch.Tensor:
        """Reshape a ``(B,)`` parameter column to broadcast over the grid."""
        return p.reshape((-1,) + (1,) * len(self.spatial_shape))

    def _assemble(
        self,
        weights: torch.Tensor,
        units: list[RockUnit],
        batched: bool,
        vp_override: torch.Tensor | None = None,
        vs_override: torch.Tensor | None = None,
        rho_override: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Mix unit weights into the range's fields.

        Parameters
        ----------
        weights : torch.Tensor
            ``(B, n_units, *spatial)`` partition of unity.
        units : list of RockUnit
            One per unit axis entry, in order.
        batched : bool
            Whether the caller's input carried a batch dimension.
        vp_override, vs_override, rho_override : torch.Tensor, optional
            Per-unit property fields ``(B, n_units, *spatial)`` replacing
            the constants from ``units`` — used where a unit's properties
            vary in space (compaction gradients, melt fraction).

        Returns
        -------
        torch.Tensor
            ``(nfields, *spatial)`` or ``(B, nfields, *spatial)``.
        """
        shape = (1, len(units)) + (1,) * len(self.spatial_shape)
        kw = {"dtype": weights.dtype, "device": weights.device}
        vp = (
            vp_override
            if vp_override is not None
            else torch.tensor([u.vp for u in units], **kw).reshape(shape)
        )
        vs = (
            vs_override
            if vs_override is not None
            else torch.tensor([u.vs for u in units], **kw).reshape(shape)
        )
        rho = (
            rho_override
            if rho_override is not None
            else torch.tensor([u.rho for u in units], **kw).reshape(shape)
        )

        vp_e, vs_e, rho_e = mix_units(weights, vp, vs, rho)

        if self.range.nfields == 3:
            out = torch.stack([vp_e, vs_e, rho_e], dim=1)
        else:
            out = vp_e.unsqueeze(1)
        return out if batched else out.squeeze(0)

    # ------------------------------------------------------------------
    # Jacobian test at a physical point
    # ------------------------------------------------------------------
    def reference_parameters(self) -> torch.Tensor:
        """A physically plausible parameter vector on the map's grid."""
        raise NotImplementedError(
            f"[{self.label}] subclasses provide reference_parameters()"
        )

    def dot_product_test(
        self,
        m0: torch.Tensor | None = None,
        *,
        rtol: float = 1e-5,
        scale: float = 1.0,
        seed: int | None = None,
        verbose: bool = False,
    ) -> bool:
        """Jacobian dot-product test, defaulting to a physical point."""
        if seed is not None:
            torch.manual_seed(seed)
        if m0 is None:
            m0 = self.reference_parameters()
        return super().dot_product_test(
            m0, rtol=rtol, scale=scale, seed=seed, verbose=verbose
        )

    def _extent(self) -> tuple[float, ...]:
        """Grid extent ``(x_max, z_max)`` (2-D) or ``(x, y, z)`` (3-D)."""
        if self.is_3d:
            return (
                float(self.grid_x.max()),
                float(self.grid_y.max()),
                float(self.grid_z.max()),
            )
        return float(self.grid_x.max()), float(self.grid_z.max())

    def _param_tensor(self, values: list[float]) -> torch.Tensor:
        """Parameter vector on the runtime device/dtype."""
        return torch.tensor(
            values, dtype=runtime.get_dtype(), device=runtime.get_device()
        )
