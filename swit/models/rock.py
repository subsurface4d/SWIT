"""Rock-physics maps and models: Gassmann, Hertz-Mindlin, Batzle-Wang, Brie.

Differentiable rock physics. The CO2 chain maps a saturation field to
elastic-property perturbations (Gassmann fluid substitution with Brie
mixing and Span & Wagner CO2 properties), so autograd flows from seismic
misfits back to CO2 saturation — the missing link for coupled monitoring
inversion. The :class:`HertzMindlin` model provides granular
contact-theory dry-frame moduli (soft-sand) plus Gassmann substitution
for unconsolidated media. Units are stated on each class (the Gassmann CO2
map: GPa / kg/m^3 / m/s; :class:`HertzMindlin`: SI — Pa / kg/m^3 / m/s).

The Batzle-Wang and EOS-table implementations were adapted from Yohanes
Nuwara's carbon-capture-and-storage library
(github.com/yohanesnuwara/carbon-capture-and-storage); the CO2 table is
sampled from the Span & Wagner (1996) equation of state.
"""

from __future__ import annotations

import functools
import importlib.resources
import math
from dataclasses import dataclass
from typing import Any, ClassVar

import numpy as np
import torch

from swit.core import runtime
from swit.core.spaces import ModelSpace
from swit.models.base import Map

__all__ = [
    "BatzleWangBrine",
    "BrieMixing",
    "CO2RockPhysicsMap",
    "GassmannFluidSubstitution",
    "HertzMindlin",
]

#: Package-data file with the Span & Wagner (1996) CO2 EOS samples
#: (columns: temperature [K], pressure [Pa], density [g/cc], sound
#: speed [m/s]).
_EOS_RESOURCE = "rock_eostable.npy"


# ---------------------------------------------------------------------------
# Formula kernels (single implementation, torch-native)
# ---------------------------------------------------------------------------
def _brie(Kw, Kgas, Sw, e):
    """Brie fluid-mixing law ``Kf = (Kw - Kgas) * Sw**e + Kgas``."""
    Kf = (Kw - Kgas) * Sw**e + Kgas
    return Kf


def _gassmann_sat(K_dry, K_min, phi, Kf):
    """Gassmann saturated bulk modulus in GPa."""
    term = phi / Kf + (1.0 - phi) / K_min - (K_dry / (K_min**2))
    Ksat = K_dry + ((1.0 - K_dry / K_min) ** 2) / term
    return Ksat


def _vp_vs_from_moduli_rho(K, G, rho):
    """Velocities [m/s] from moduli [GPa] and density [kg/m^3]."""
    # Convert GPa to Pa
    K_pa = K * 1e9
    G_pa = G * 1e9
    vp = ((K_pa + 4.0 / 3.0 * G_pa) / rho) ** 0.5
    vs = (G_pa / rho) ** 0.5
    return vp, vs


# ---------------------------------------------------------------------------
# Batzle-Wang (1991) fluid relations (float math)
# ---------------------------------------------------------------------------
def _brine_density(temp, Pp_baseline, salinity):
    """Batzle-Wang brine density in g/cc."""
    rhow = 1 + (0.000001) * (
        (-80 * temp)
        - (3.3 * (temp**2))
        + (0.00175 * (temp**3))
        + (489 * Pp_baseline)
        - (2 * temp * Pp_baseline)
        + (0.016 * (temp**2) * Pp_baseline)
        - ((0.000013) * (temp**3) * Pp_baseline)
        - (0.333 * (Pp_baseline**2))
        - (0.002 * temp * (Pp_baseline**2))
    )
    rhobrine = (
        rhow
        + (0.668 * salinity)
        + (0.44 * salinity**2)
        + (
            (1e-6)
            * salinity
            * (
                (300 * Pp_baseline)
                - (2400 * Pp_baseline * salinity)
                + (
                    temp
                    * (
                        80
                        + (3 * temp)
                        - (3300 * salinity)
                        - (13 * Pp_baseline)
                        + (47 * Pp_baseline * salinity)
                    )
                )
            )
        )
    )
    return rhobrine


def _brine_bulk_modulus(temp, Pp_baseline, salinity, rhobrine):
    """Batzle-Wang brine bulk modulus in GPa."""
    vw1 = 1402.85 * (temp**0) * (Pp_baseline**0)
    vw2 = 4.871 * (temp**1) * (Pp_baseline**0)
    vw3 = -0.04783 * (temp**2) * (Pp_baseline**0)
    vw4 = (1.487e-04) * (temp**3) * (Pp_baseline**0)
    vw5 = (-2.197e-07) * (temp**4) * (Pp_baseline**0)
    vw6 = 1.524 * (temp**0) * (Pp_baseline**1)
    vw7 = -0.0111 * (temp**1) * (Pp_baseline**1)
    vw8 = (2.747e-04) * (temp**2) * (Pp_baseline**1)
    vw9 = (-6.503e-07) * (temp**3) * (Pp_baseline * 1)
    vw10 = (7.987e-10) * (temp**4) * (Pp_baseline**1)
    vw11 = (3.437e-03) * (temp**0) * (Pp_baseline**2)
    vw12 = (1.739e-04) * (temp**1) * (Pp_baseline**2)
    vw13 = (-2.135e-06) * (temp**2) * (Pp_baseline**2)
    vw14 = (-1.455e-08) * (temp**3) * (Pp_baseline**2)
    vw15 = (5.23e-11) * (temp**4) * (Pp_baseline**2)
    vw16 = (-1.197e-05) * (temp**0) * (Pp_baseline**3)
    vw17 = (-1.628e-06) * (temp**1) * (Pp_baseline**3)
    vw18 = (1.237e-08) * (temp**2) * (Pp_baseline**3)
    vw19 = (1.327e-10) * (temp**3) * (Pp_baseline**3)
    vw20 = (-4.614e-13) * (temp**4) * (Pp_baseline**3)
    vw = [
        vw1,
        vw2,
        vw3,
        vw4,
        vw5,
        vw6,
        vw7,
        vw8,
        vw9,
        vw10,
        vw11,
        vw12,
        vw13,
        vw14,
        vw15,
        vw16,
        vw17,
        vw18,
        vw19,
        vw20,
    ]
    vwsum = sum(vw)
    vbrine = (
        vwsum
        + (
            salinity
            * (
                1170
                - (9.6 * temp)
                + (0.055 * (temp**2))
                - ((8.5e-05) * (temp**3))
                + (2.6 * Pp_baseline)
                - (0.0029 * temp * Pp_baseline)
                - (0.0476 * (Pp_baseline**2))
            )
        )
        + ((salinity**1.5) * (780 - (10 * Pp_baseline) + (0.16 * (Pp_baseline**2))))
        - (1820 * (salinity**2))
    )
    Kbrine = rhobrine * (vbrine**2) * (0.000001)  # in GPa
    return Kbrine


# ---------------------------------------------------------------------------
# Span & Wagner (1996) CO2 EOS table (package data via importlib.resources)
# ---------------------------------------------------------------------------
@functools.lru_cache(maxsize=1)
def _load_eos_table() -> np.ndarray:
    """Load the CO2 EOS table shipped as ``swit.models`` package data.

    Returns
    -------
    np.ndarray
        Array of shape ``(nrows, 4)`` with columns temperature [K],
        pressure [Pa], density [g/cc], sound speed [m/s].

    Raises
    ------
    FileNotFoundError
        If the package-data file is missing (broken installation).
    """
    resource = importlib.resources.files("swit.models").joinpath(_EOS_RESOURCE)
    try:
        with importlib.resources.as_file(resource) as path:
            return np.load(path)
    except FileNotFoundError as exc:  # pragma: no cover — packaging bug
        raise FileNotFoundError(
            f"CO2 EOS table {_EOS_RESOURCE!r} not found in swit.models "
            "package data — reinstall swit (pip install --force-reinstall "
            "swit)"
        ) from exc


def _co2_eos_lookup(Pp_post: float, temp: float) -> tuple[float, float, float]:
    """CO2 density, bulk modulus, and sound speed from the EOS table.

    The pressure is rounded to the nearest 5 MPa
    table node and properties are linearly interpolated between the two
    neighboring nodes; the temperature is rounded to the nearest Kelvin
    (converted with ``temp + 273``).

    Parameters
    ----------
    Pp_post : float
        Pressure in MPa (table nodes: 5-100 MPa).
    temp : float
        Temperature in deg C (table: 273-573 K).

    Returns
    -------
    tuple of float
        ``(rhoCO2 [g/cc], KCO2 [GPa], velCO2 [m/s])``.

    Raises
    ------
    ValueError
        If the requested conditions fall outside the table.
    """
    table = _load_eos_table()

    # convert temperature to kelvin (constant: 273, not 273.15)
    temp = temp + 273
    # normalize pressure: round to the nearest multiple of 5 MPa
    Pp_rounded = round(Pp_post / 5) * 5
    # normalize temperature: round to the nearest Kelvin
    temp_rounded = round(temp / 1) * 1
    # rows at the normalized temperature
    findtemp = table[table[:, 0] == temp_rounded]

    def _row(pressure_pa: float) -> np.ndarray:
        sel = findtemp[findtemp[:, 1] == pressure_pa]
        if sel.shape[0] == 0:
            raise ValueError(
                f"CO2 EOS lookup outside the Span & Wagner table: "
                f"pressure {Pp_post} MPa, temperature {temp_rounded} K "
                f"(table covers 5-100 MPa in 5 MPa steps, 273-573 K)"
            )
        return sel[0]

    if Pp_post < Pp_rounded:
        Pp_rounded_low = (Pp_rounded - 5) * 1e06
        Pp_rounded = Pp_rounded * 1e06
        Pp_post = Pp_post * 1e06

        row_low = _row(Pp_rounded_low)
        row_mid = _row(Pp_rounded)

        rho_rounded_low, rho_rounded = row_low[2], row_mid[2]
        rhoCO2 = (
            ((Pp_post - Pp_rounded_low) * (rho_rounded - rho_rounded_low))
            / (Pp_rounded - Pp_rounded_low)
        ) + rho_rounded_low

        vel_rounded_low, vel_rounded = row_low[3], row_mid[3]
        velCO2 = (
            ((Pp_post - Pp_rounded_low) * (vel_rounded - vel_rounded_low))
            / (Pp_rounded - Pp_rounded_low)
        ) + vel_rounded_low
        KCO2 = (rhoCO2 * (velCO2**2)) / 1e06

    elif Pp_post > Pp_rounded:
        Pp_rounded_high = (Pp_rounded + 5) * 1e06
        Pp_rounded = Pp_rounded * 1e06
        Pp_post = Pp_post * 1e06

        row_high = _row(Pp_rounded_high)
        row_mid = _row(Pp_rounded)

        rho_rounded_high, rho_rounded = row_high[2], row_mid[2]
        rhoCO2 = (
            ((Pp_post - Pp_rounded) * (rho_rounded_high - rho_rounded))
            / (Pp_rounded_high - Pp_rounded)
        ) + rho_rounded

        vel_rounded_high, vel_rounded = row_high[3], row_mid[3]
        velCO2 = (
            ((Pp_post - Pp_rounded) * (vel_rounded_high - vel_rounded))
            / (Pp_rounded_high - Pp_rounded)
        ) + vel_rounded
        KCO2 = (rhoCO2 * (velCO2**2)) / 1e06

    else:  # Pp_post == Pp_rounded
        Pp_post = Pp_post * 1e06
        row_exact = _row(Pp_post)
        rhoCO2 = row_exact[2]
        velCO2 = row_exact[3]
        KCO2 = (rhoCO2 * (velCO2**2)) / 1e06

    return float(rhoCO2), float(KCO2), float(velCO2)


# ---------------------------------------------------------------------------
# Small fluid-property classes
# ---------------------------------------------------------------------------
class BrieMixing:
    """Brie empirical fluid-mixing law ``Kf = (Kw - Kg) * Sw**e + Kg``.

    Interpolates between patchy saturation (``e = 1``, Voigt-like upper
    bound: gentle velocity decline) and fine-scale uniform mixing
    (``e ~ 40``, approaching the Reuss/Wood bound: sharp early decline).

    Parameters
    ----------
    exponent : float, optional
        Brie exponent ``e`` (default 2).

    Examples
    --------
    >>> mix = BrieMixing(exponent=2)
    >>> kf = mix(2.5, 0.08, sw)     # brine/CO2 effective fluid modulus
    """

    def __init__(self, exponent: float = 2.0):
        self.exponent = float(exponent)

    def __call__(
        self,
        k_brine: torch.Tensor | float,
        k_gas: torch.Tensor | float,
        sw: torch.Tensor | float,
    ) -> torch.Tensor | float:
        """Effective fluid bulk modulus for water saturation ``sw``.

        Parameters
        ----------
        k_brine : torch.Tensor or float
            Bulk modulus of the liquid (brine) phase.
        k_gas : torch.Tensor or float
            Bulk modulus of the gas phase.
        sw : torch.Tensor or float
            Water saturation in ``[0, 1]`` (differentiable in torch).

        Returns
        -------
        torch.Tensor or float
            Effective fluid bulk modulus ``Kf``.
        """
        return _brie(k_brine, k_gas, sw, self.exponent)

    def __repr__(self) -> str:
        return f"BrieMixing(exponent={self.exponent})"


class BatzleWangBrine:
    """Batzle-Wang (1991) brine acoustic properties at given conditions.

    Evaluates the Batzle-Wang brine density and bulk-modulus relations
    once at construction; the results are plain floats.

    Parameters
    ----------
    temperature : float
        Temperature in deg C.
    pressure : float
        Pore pressure in MPa.
    salinity : float
        Salinity as an NaCl weight fraction (e.g. 0.05 for 50 000 ppm).

    Attributes
    ----------
    density : float
        Brine density in g/cc.
    bulk_modulus : float
        Brine bulk modulus in GPa.

    Examples
    --------
    >>> brine = BatzleWangBrine(temperature=60.0, pressure=20.0,
    ...                         salinity=0.05)
    >>> brine.density, brine.bulk_modulus
    (1.026..., 2.728...)
    """

    def __init__(self, temperature: float, pressure: float, salinity: float):
        self.temperature = float(temperature)
        self.pressure = float(pressure)
        self.salinity = float(salinity)
        self.density = float(
            _brine_density(self.temperature, self.pressure, self.salinity)
        )
        self.bulk_modulus = float(
            _brine_bulk_modulus(
                self.temperature, self.pressure, self.salinity, self.density
            )
        )

    def __repr__(self) -> str:
        return (
            f"BatzleWangBrine(temperature={self.temperature}, "
            f"pressure={self.pressure}, salinity={self.salinity}, "
            f"density={self.density:.6g}, "
            f"bulk_modulus={self.bulk_modulus:.6g})"
        )


# ---------------------------------------------------------------------------
# Hertz-Mindlin granular rock physics (soft-sand frame + Gassmann)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class HertzMindlin:
    r"""Hertz-Mindlin granular dry frame with soft-sand and Gassmann.

    Differentiable elastic rock physics for unconsolidated granular media.
    Hertz-Mindlin contact theory gives the dry-frame moduli of a random
    dense pack of identical spheres at the critical porosity; the
    soft-sand (modified Hashin-Shtrikman lower-bound) interpolation
    extends them to any porosity below critical; and Gassmann substitutes
    the pore fluid. Everything is pure torch, so autograd flows from
    velocities back to effective pressure, porosity, and fluid saturation.

    Units are SI throughout: moduli and pressures in Pa, densities in
    kg/m^3, velocities in m/s.

    Parameters
    ----------
    critical_phi : float, optional
        Critical porosity of the granular pack (default 0.40).
    coordination_number : float, optional
        Mean number of grain-to-grain contacts (default 8.0).
    k_mineral, mu_mineral : float, optional
        Mineral (grain) bulk and shear moduli in Pa (defaults: quartz,
        36 GPa and 44 GPa).
    ro_grain : float, optional
        Grain density in kg/m^3 (default 2650, quartz).

    Examples
    --------
    >>> rp = HertzMindlin()
    >>> k_dry, mu_dry = rp.soft_sand_frame(phi=0.3, pressure=1.0e6)
    >>> k_fl = rp.fluid_bulk_modulus(saturation=0.8)
    >>> k_sat = rp.gassmann_bulk_modulus(k_dry, phi=0.3, fluid_bulk=k_fl)
    >>> vp, vs = rp.velocities_from_moduli(k_sat, mu_dry, density=2100.0)
    """

    #: Porosity clamp bounds and effective-pressure clamp bounds (Pa), plus
    #: the water/air phase moduli (Pa) used by :meth:`fluid_bulk_modulus`.
    MIN_PHI: ClassVar[float] = 0.02
    MAX_PHI: ClassVar[float] = 0.40
    MIN_PRESSURE: ClassVar[float] = 2.0e4
    MAX_PRESSURE: ClassVar[float] = 5.0e6
    K_WATER: ClassVar[float] = 2.2e9
    K_AIR: ClassVar[float] = 1.42e5

    critical_phi: float = 0.40
    coordination_number: float = 8.0
    k_mineral: float = 36.0e9
    mu_mineral: float = 44.0e9
    ro_grain: float = 2650.0

    def __post_init__(self) -> None:
        if not self.MIN_PHI < self.critical_phi < 1.0:
            raise ValueError(
                f"critical_phi must be in ({self.MIN_PHI}, 1), got {self.critical_phi}"
            )
        if self.coordination_number <= 0.0:
            raise ValueError("coordination_number must be positive")
        if self.k_mineral <= 0.0:
            raise ValueError("k_mineral must be positive")
        if self.mu_mineral <= 0.0:
            raise ValueError("mu_mineral must be positive")
        if self.ro_grain <= 0.0:
            raise ValueError("ro_grain must be positive")

    @staticmethod
    def _as_tensor(value: Any, like: torch.Tensor | None = None) -> torch.Tensor:
        """Torch conversion; matches ``like``'s dtype/device when given."""
        if like is None:
            if isinstance(value, torch.Tensor):
                return value
            return torch.as_tensor(
                value, dtype=runtime.get_dtype(), device=runtime.get_device()
            )
        if isinstance(value, torch.Tensor):
            return value.to(dtype=like.dtype, device=like.device)
        return torch.as_tensor(value, dtype=like.dtype, device=like.device)

    def hertz_mindlin_frame(
        self, pressure: torch.Tensor | float
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Hertz-Mindlin dry-frame moduli at the critical porosity.

        Parameters
        ----------
        pressure : torch.Tensor or float
            Effective (confining) pressure in Pa, clamped to
            ``[MIN_PRESSURE, MAX_PRESSURE]``.

        Returns
        -------
        tuple of torch.Tensor
            ``(K_HM, mu_HM)`` dry-frame bulk and shear moduli in Pa.
        """
        pressure = torch.clamp(
            self._as_tensor(pressure), self.MIN_PRESSURE, self.MAX_PRESSURE
        )
        poisson = (3.0 * self.k_mineral - 2.0 * self.mu_mineral) / (
            2.0 * (3.0 * self.k_mineral + self.mu_mineral)
        )
        common = (
            self.coordination_number**2
            * (1.0 - self.critical_phi) ** 2
            * self.mu_mineral**2
            * pressure
        )
        k_hm = (common / (18.0 * math.pi**2 * (1.0 - poisson) ** 2)) ** (1.0 / 3.0)
        mu_hm = ((5.0 - 4.0 * poisson) / (5.0 * (2.0 - poisson))) * (
            3.0 * common / (2.0 * math.pi**2 * (1.0 - poisson) ** 2)
        ) ** (1.0 / 3.0)
        return k_hm, mu_hm

    def soft_sand_frame(
        self, phi: torch.Tensor | float, pressure: torch.Tensor | float
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Soft-sand dry-frame moduli at porosity ``phi`` and ``pressure``.

        The modified Hashin-Shtrikman lower bound connecting the
        Hertz-Mindlin end member (at ``critical_phi``) to the solid
        mineral (at zero porosity).

        Parameters
        ----------
        phi : torch.Tensor or float
            Porosity (clamped to ``[MIN_PHI, MAX_PHI]``); must not exceed
            ``critical_phi``.
        pressure : torch.Tensor or float
            Effective pressure in Pa.

        Returns
        -------
        tuple of torch.Tensor
            ``(K_dry, mu_dry)`` dry-frame moduli in Pa.

        Raises
        ------
        ValueError
            If any porosity exceeds ``critical_phi``.
        """
        pressure = self._as_tensor(pressure)
        phi = torch.clamp(self._as_tensor(phi, pressure), self.MIN_PHI, self.MAX_PHI)
        if torch.any(phi > self.critical_phi):
            raise ValueError("soft-sand model requires phi <= critical_phi")
        k_hm, mu_hm = self.hertz_mindlin_frame(pressure)
        phi_ratio = phi / self.critical_phi

        k_dry = (
            1.0
            / (
                phi_ratio / (k_hm + 4.0 * mu_hm / 3.0)
                + (1.0 - phi_ratio) / (self.k_mineral + 4.0 * mu_hm / 3.0)
            )
            - 4.0 * mu_hm / 3.0
        )

        zeta = mu_hm / 6.0 * (9.0 * k_hm + 8.0 * mu_hm) / (k_hm + 2.0 * mu_hm)
        mu_dry = (
            1.0
            / (
                phi_ratio / (mu_hm + zeta)
                + (1.0 - phi_ratio) / (self.mu_mineral + zeta)
            )
            - zeta
        )
        return k_dry, mu_dry

    def fluid_bulk_modulus(
        self,
        saturation: torch.Tensor | float,
        k_liquid: torch.Tensor | float | None = None,
        k_gas: torch.Tensor | float | None = None,
    ) -> torch.Tensor:
        """Wood's-bound effective fluid bulk modulus for a two-phase fluid.

        Parameters
        ----------
        saturation : torch.Tensor or float
            Liquid-phase saturation in ``[0, 1]``.
        k_liquid, k_gas : torch.Tensor or float, optional
            Phase bulk moduli in Pa (defaults: water ``K_WATER`` and air
            ``K_AIR``).

        Returns
        -------
        torch.Tensor
            Effective fluid bulk modulus ``Kf`` in Pa (Reuss/Wood
            average).
        """
        saturation = torch.clamp(self._as_tensor(saturation), 0.0, 1.0)
        k_liquid = self.K_WATER if k_liquid is None else k_liquid
        k_gas = self.K_AIR if k_gas is None else k_gas
        k_liquid = self._as_tensor(k_liquid, saturation)
        k_gas = self._as_tensor(k_gas, saturation)
        return 1.0 / (saturation / k_liquid + (1.0 - saturation) / k_gas)

    def gassmann_bulk_modulus(
        self,
        dry_bulk: torch.Tensor | float,
        phi: torch.Tensor | float,
        fluid_bulk: torch.Tensor | float,
    ) -> torch.Tensor:
        """Gassmann-substituted saturated bulk modulus.

        Parameters
        ----------
        dry_bulk : torch.Tensor or float
            Dry-frame bulk modulus in Pa (``0 < dry_bulk < k_mineral``).
        phi : torch.Tensor or float
            Porosity (clamped to ``[MIN_PHI, MAX_PHI]``).
        fluid_bulk : torch.Tensor or float
            Pore-fluid bulk modulus in Pa.

        Returns
        -------
        torch.Tensor
            Saturated bulk modulus ``K_sat`` in Pa (shear is unchanged).

        Raises
        ------
        ValueError
            If ``dry_bulk`` or ``fluid_bulk`` is unphysical or the
            Gassmann denominator is non-positive.
        """
        dry_bulk = self._as_tensor(dry_bulk)
        phi = torch.clamp(self._as_tensor(phi, dry_bulk), self.MIN_PHI, self.MAX_PHI)
        fluid_bulk = self._as_tensor(fluid_bulk, dry_bulk)
        if torch.any((dry_bulk <= 0.0) | (dry_bulk >= self.k_mineral)):
            raise ValueError("Gassmann requires 0 < dry_bulk < k_mineral")
        if torch.any(fluid_bulk <= 0.0):
            raise ValueError("Gassmann requires positive fluid_bulk")

        frame_term = 1.0 - dry_bulk / self.k_mineral
        denominator = (
            phi / fluid_bulk
            + (1.0 - phi) / self.k_mineral
            - dry_bulk / self.k_mineral**2
        )
        if torch.any(denominator <= 0.0):
            raise ValueError("Gassmann denominator must be positive")
        return dry_bulk + frame_term**2 / denominator

    def velocities_from_moduli(
        self,
        bulk: torch.Tensor | float,
        shear: torch.Tensor | float,
        density: torch.Tensor | float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Vp, Vs from isotropic moduli and density.

        Parameters
        ----------
        bulk, shear : torch.Tensor or float
            Bulk and shear moduli in Pa.
        density : torch.Tensor or float
            Bulk density in kg/m^3.

        Returns
        -------
        tuple of torch.Tensor
            ``(vp, vs)`` in m/s.
        """
        bulk = self._as_tensor(bulk)
        shear = self._as_tensor(shear, bulk)
        density = self._as_tensor(density, bulk)
        vp = torch.sqrt((bulk + 4.0 * shear / 3.0) / density)
        vs = torch.sqrt(shear / density)
        return vp, vs


# ---------------------------------------------------------------------------
# Saturation-field maps
# ---------------------------------------------------------------------------
def _fluid_buffer(value) -> torch.Tensor:
    """Constant rock/fluid property as a tensor on the runtime defaults."""
    return torch.as_tensor(
        value, dtype=runtime.get_dtype(), device=runtime.get_device()
    ).clone()


class GassmannFluidSubstitution(Map):
    """Gassmann fluid substitution: CO2 saturation -> property changes.

    Mixes brine and CO2 with the Brie law, applies Gassmann's relation to
    the dry-rock frame (the shear modulus is unaffected by fluids), and
    returns perturbations relative to the reference (reservoir)
    properties.

    Units: moduli in GPa, densities in kg/m^3, velocities in m/s
    (``vp_res``/``vs_res``/``rho_res`` must use the same units).

    Parameters
    ----------
    space : ModelSpace
        Grid of the saturation field. The map's domain is this grid with
        the single field ``("sco2",)`` — CO2 saturation — and its range carries
        ``("vp", "vs", "ro")`` perturbations.
    vp_res, vs_res, rho_res : float or array-like
        Reference (reservoir) velocities [m/s] and density [kg/m^3],
        subtracted from the saturated properties in :meth:`forward`.
    K_dry, G_dry : float or array-like
        Dry-rock bulk and shear moduli [GPa].
    K_min, Rho_min : float or array-like
        Mineral bulk modulus [GPa] and density [kg/m^3].
    K_brine, Rho_brine : float or array-like
        Brine bulk modulus [GPa] and density [kg/m^3].
    K_co2, Rho_co2 : float or array-like
        CO2 bulk modulus [GPa] and density [kg/m^3].
    phi : float or array-like
        Porosity (fraction).
    brie_component : float, optional
        Brie mixing exponent (default 2, patchy saturation; see
        :class:`BrieMixing`).
    label : str, optional
        Descriptive name (defaults to the class name).

    Notes
    -----
    Array-like inputs (e.g. per-cell porosity) must broadcast against the
    spatial grid; all constants are registered as buffers and move with
    the module across devices.
    """

    linearity = "nonlinear"

    def __init__(
        self,
        space: ModelSpace,
        vp_res,
        vs_res,
        rho_res,
        K_dry,
        G_dry,
        K_min,
        Rho_min,
        K_brine,
        Rho_brine,
        K_co2,
        Rho_co2,
        phi,
        brie_component: float = 2,
        *,
        label: str | None = None,
    ):
        if not isinstance(space, ModelSpace):
            raise TypeError(
                f"{type(self).__name__} space must be a ModelSpace, got "
                f"{type(space).__name__}"
            )
        super().__init__(
            domain=space.with_fields(("sco2",)),
            range=space.with_fields(("vp", "vs", "ro")),
            label=label,
        )
        self.register_buffer("vp_res", _fluid_buffer(vp_res))
        self.register_buffer("vs_res", _fluid_buffer(vs_res))
        self.register_buffer("rho_res", _fluid_buffer(rho_res))
        self.register_buffer("K_dry", _fluid_buffer(K_dry))
        self.register_buffer("G_dry", _fluid_buffer(G_dry))
        self.register_buffer("K_min", _fluid_buffer(K_min))
        self.register_buffer("Rho_min", _fluid_buffer(Rho_min))
        self.register_buffer("K_brine", _fluid_buffer(K_brine))
        self.register_buffer("Rho_brine", _fluid_buffer(Rho_brine))
        self.register_buffer("K_co2", _fluid_buffer(K_co2))
        self.register_buffer("Rho_co2", _fluid_buffer(Rho_co2))
        self.register_buffer("phi", _fluid_buffer(phi))
        self.brie_component = float(brie_component)

    def saturated_properties(
        self, sco2: torch.Tensor | float
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Saturated ``(vp, vs, rho)`` at CO2 saturation ``sco2``.

        Accepts a scalar, a
        1-D saturation sweep, or a grid-shaped field (any broadcastable
        shape), and is differentiable in ``sco2``.

        Parameters
        ----------
        sco2 : torch.Tensor or float
            CO2 saturation in ``[0, 1]``.

        Returns
        -------
        tuple of torch.Tensor
            ``(vp_sat [m/s], vs_sat [m/s], rho_sat [kg/m^3])``.
        """
        Sco2 = sco2
        if not torch.is_tensor(Sco2):
            Sco2 = torch.as_tensor(
                Sco2, dtype=runtime.get_dtype(), device=runtime.get_device()
            )

        # Mix fluid with patchy saturation: Kf = (Kw-Kgas)*Sw**e + Kgas
        K_fluid = _brie(self.K_brine, self.K_co2, 1 - Sco2, self.brie_component)
        Rho_fluid = (1 - Sco2) * self.Rho_brine + Sco2 * self.Rho_co2

        # Gassmann fluid substitution for the saturated bulk modulus
        Ksat = _gassmann_sat(self.K_dry, self.K_min, self.phi, K_fluid)

        # Update elastic properties; shear is unaffected by the fluid
        rho_sat = (1.0 - self.phi) * self.Rho_min + self.phi * Rho_fluid
        Gsat = self.G_dry
        vp_sat, vs_sat = _vp_vs_from_moduli_rho(Ksat, Gsat, rho_sat)

        return vp_sat, vs_sat, rho_sat

    def forward(self, m: torch.Tensor, **kwargs: Any) -> torch.Tensor:
        """Perturbations ``(dvp, dvs, drho)`` for a saturation field.

        Parameters
        ----------
        m : torch.Tensor
            CO2-saturation field of shape ``(1, nz, [ny,] nx)`` (field
            ``sco2``).
        **kwargs
            Ignored.

        Returns
        -------
        torch.Tensor
            ``(3, nz, [ny,] nx)`` tensor stacking
            ``(vp_sat - vp_res, vs_sat - vs_res, rho_sat - rho_res)``.
        """
        vp_sat, vs_sat, rho_sat = self.saturated_properties(m[0])
        return torch.stack(
            (
                vp_sat - self.vp_res,
                vs_sat - self.vs_res,
                rho_sat - self.rho_res,
            ),
            dim=0,
        )


class CO2RockPhysicsMap(GassmannFluidSubstitution):
    """End-to-end CO2 rock physics from reservoir conditions.

    Convenience assembly of the building blocks: brine properties from
    :class:`BatzleWangBrine`, CO2 properties from the Span & Wagner EOS
    table (package data, loaded via ``importlib.resources``), Brie fluid
    mixing, and Gassmann substitution. The reference properties are the
    brine-saturated state (``sco2 = 0``) computed through the identical
    chain, so :meth:`forward` returns perturbations that vanish exactly
    at zero saturation.

    Fluid densities from the tables (g/cc) are converted to kg/m^3
    (x 1000) to match the SI Gassmann chain (GPa moduli in, m/s / kg/m^3
    out).

    Parameters
    ----------
    space : ModelSpace
        Grid of the saturation field (domain field ``("sco2",)``, range
        fields ``("vp", "vs", "ro")``).
    temperature : float
        Reservoir temperature in deg C.
    pressure : float
        Pore pressure in MPa (EOS table nodes: 5-100 MPa).
    salinity : float
        Brine salinity as an NaCl weight fraction.
    K_dry, G_dry : float or array-like
        Dry-rock bulk and shear moduli [GPa].
    K_min, Rho_min : float or array-like
        Mineral bulk modulus [GPa] and density [kg/m^3].
    phi : float or array-like
        Porosity (fraction).
    brie_component : float, optional
        Brie mixing exponent (default 2).
    label : str, optional
        Descriptive name (defaults to the class name).

    Raises
    ------
    ValueError
        If the reservoir conditions fall outside the EOS table.

    Examples
    --------
    >>> co2map = CO2RockPhysicsMap(
    ...     space, temperature=60.0, pressure=32.0, salinity=0.05,
    ...     K_dry=1.5, G_dry=1.2, K_min=37.0, Rho_min=2650.0, phi=0.30)
    >>> dm = co2map(saturation)          # (3, nz, nx): dvp, dvs, drho
    """

    def __init__(
        self,
        space: ModelSpace,
        *,
        temperature: float,
        pressure: float,
        salinity: float,
        K_dry,
        G_dry,
        K_min,
        Rho_min,
        phi,
        brie_component: float = 2,
        label: str | None = None,
    ):
        self.temperature = float(temperature)
        self.pressure = float(pressure)
        self.salinity = float(salinity)

        brine = BatzleWangBrine(self.temperature, self.pressure, self.salinity)
        rho_co2_gcc, k_co2, _vel_co2 = self.co2_properties(
            self.pressure, self.temperature
        )

        super().__init__(
            space,
            0.0,  # vp_res — replaced below by the brine-saturated state
            0.0,  # vs_res
            0.0,  # rho_res
            K_dry,
            G_dry,
            K_min,
            Rho_min,
            brine.bulk_modulus,  # K_brine [GPa]
            brine.density * 1000.0,  # Rho_brine [g/cc -> kg/m^3]
            k_co2,  # K_co2 [GPa]
            rho_co2_gcc * 1000.0,  # Rho_co2 [g/cc -> kg/m^3]
            phi,
            brie_component,
            label=label,
        )

        # Brine-saturated reference through the identical formula chain:
        # forward perturbations vanish exactly at sco2 = 0. Re-registered
        # (not updated in place) so per-cell rock properties keep their
        # shape.
        with torch.no_grad():
            zero = torch.zeros(
                (), dtype=runtime.get_dtype(), device=runtime.get_device()
            )
            vp0, vs0, rho0 = self.saturated_properties(zero)
        self.vp_res = vp0.detach().clone()
        self.vs_res = vs0.detach().clone()
        self.rho_res = rho0.detach().clone()

    @staticmethod
    def co2_properties(
        pressure: float, temperature: float
    ) -> tuple[float, float, float]:
        """CO2 density, bulk modulus, and sound speed from the EOS table.

        EOS lookup (Span & Wagner 1996 samples, linear pressure
        interpolation between 5 MPa table nodes), with the table shipped
        as package data and resolved via ``importlib.resources``.

        Parameters
        ----------
        pressure : float
            Pressure in MPa.
        temperature : float
            Temperature in deg C.

        Returns
        -------
        tuple of float
            ``(density [g/cc], bulk modulus [GPa], sound speed [m/s])``.

        Raises
        ------
        ValueError
            If the conditions fall outside the table.
        """
        return _co2_eos_lookup(pressure, temperature)
