"""Empirical relation factories for geophysical parameters.

Factory functions building standard mappings between P-wave velocity,
S-wave velocity, and density. These relations reduce the number of
independent parameters in seismic inversion (mudrock line, Gardner's
relation, Brocher's crustal regressions) and are consumed as callables by
geologic maps (``swit.models.geologic``), by the empirical
parameterizations in :mod:`swit.models.constitutive`, and by user
parameterizations.

All factories take and return **SI units** — velocities in m/s, density
in kg/m$^3$ — even where the source publication is written in km/s and
g/cm$^3$; the unit conversion is folded into the returned callable.

Two families are provided:

- *Castagna / Gardner* — two-parameter analytic trends, cheap and
  familiar, calibrated on clastic silicate rocks and sedimentary
  sections.
- *Brocher (2005)* — polynomial regression fits over the full crustal
  range, including the shallow low-velocity zone. These are the usual
  choice for surface-wave inversion, where the sensitivity is
  concentrated in the near surface and the mudrock line is poorly
  calibrated.
"""

from __future__ import annotations

from collections.abc import Callable

import torch

__all__ = [
    "make_brocher_vp_to_ro",
    "make_brocher_vp_to_vs",
    "make_brocher_vs_to_vp",
    "make_castagna_eq",
    "make_gardner_eq",
]


def make_castagna_eq(
    a: float = 1.16, b: float = 1360.0
) -> Callable[[torch.Tensor], torch.Tensor]:
    """Castagna (mudrock) relation ``vp = a * vs + b``.

    Returns a function mapping shear-wave velocity to compressional-wave
    velocity along the clastic-silicate linear trend.

    Parameters
    ----------
    a : float, optional
        Slope of the linear trend (default 1.16).
    b : float, optional
        Intercept in m/s (default 1360.0).

    Returns
    -------
    Callable[[torch.Tensor], torch.Tensor]
        Function taking ``vs`` and returning ``vp`` (differentiable).

    References
    ----------
    Castagna, J. P., Batzle, M. L., & Eastwood, R. L. (1985).
    Relationships between compressional-wave and shear-wave velocities
    in clastic silicate rocks. Geophysics, 50(4), 571-581.
    """
    return lambda vs: a * vs + b


def make_gardner_eq(
    alpha: float = 310.0, beta: float = 0.25
) -> Callable[[torch.Tensor, torch.Tensor], torch.Tensor]:
    """Gardner density relation ``ro = alpha * vp**beta``.

    Returns a function estimating bulk density (kg/m$^3$) from seismic
    velocity (m/s).

    Parameters
    ----------
    alpha : float, optional
        Scaling coefficient (default 310.0, SI units).
    beta : float, optional
        Exponent (default 0.25).

    Returns
    -------
    Callable[[torch.Tensor, torch.Tensor], torch.Tensor]
        Function taking ``(vp, vs)`` and returning ``ro``. Standard
        Gardner depends only on ``vp``; ``vs`` is accepted and ignored
        so the signature matches ``vp_vs_to_rho`` hooks.

    References
    ----------
    Gardner, G. H. F., Gardner, L. W., & Gregory, A. (1974). Formation
    velocity and density — The diagnostic basics for stratigraphic
    traps. Geophysics, 39(6), 770-780.
    """
    # Gardner needs only vp: the lambda accepts (vp, vs) and ignores vs.
    return lambda vp, vs: alpha * (vp**beta)


# ---------------------------------------------------------------------------
# Brocher (2005) crustal regression fits
# ---------------------------------------------------------------------------
#: Brocher (2005) eq. 9, ``vp`` from ``vs``; ascending powers of vs (km/s).
_BROCHER_VS_TO_VP = (0.9409, 2.0947, -0.8206, 0.2683, -0.0251)

#: Brocher (2005) eq. 8, ``vs`` from ``vp``; ascending powers of vp (km/s).
_BROCHER_VP_TO_VS = (0.7858, -1.2344, 0.7949, -0.1238, 0.0064)

#: Brocher (2005) eq. 1 (Nafe-Drake), ``ro`` (g/cm^3) from ``vp`` (km/s);
#: ascending powers, no constant term.
_BROCHER_VP_TO_RO = (0.0, 1.6612, -0.4721, 0.0671, -0.0043, 0.000106)

#: Metres per kilometre; converts SI velocities to the km/s the Brocher
#: polynomials are written in (and g/cm^3 densities back to kg/m^3).
_KM = 1.0e3


def _poly(x: torch.Tensor, coeffs: tuple[float, ...]) -> torch.Tensor:
    """Evaluate ``sum_i coeffs[i] * x**i`` by Horner's rule.

    Horner keeps the evaluation to ``len(coeffs) - 1`` multiply-adds and
    avoids the large intermediate powers a naive sum would build, which
    matters for the quintic Nafe-Drake fit in float32.
    """
    out = torch.full_like(x, coeffs[-1])
    for c in reversed(coeffs[:-1]):
        out = out * x + c
    return out


def make_brocher_vs_to_vp() -> Callable[[torch.Tensor], torch.Tensor]:
    """Brocher (2005) eq. 9: ``vp`` from ``vs`` (SI in, SI out).

    Quartic regression fit over the crustal range, valid for
    ``0 < vs < 4500`` m/s. Unlike the mudrock line it stays calibrated
    through the shallow low-velocity zone, which is where surface waves
    put most of their sensitivity — hence the default for
    :class:`~swit.models.constitutive.VsEmpiricalMap`.

    Returns
    -------
    Callable[[torch.Tensor], torch.Tensor]
        Function taking ``vs`` in m/s and returning ``vp`` in m/s
        (differentiable).

    Notes
    -----
    The fit is not the exact inverse of :func:`make_brocher_vp_to_vs`;
    the two are independent regressions and agree to roughly 1% over
    their common validity range.

    References
    ----------
    Brocher, T. M. (2005). Empirical relations between elastic
    wavespeeds and density in the Earth's crust. Bulletin of the
    Seismological Society of America, 95(6), 2081-2092.
    """

    def vs_to_vp(vs: torch.Tensor) -> torch.Tensor:
        return _poly(vs / _KM, _BROCHER_VS_TO_VP) * _KM

    return vs_to_vp


def make_brocher_vp_to_vs() -> Callable[[torch.Tensor], torch.Tensor]:
    """Brocher (2005) eq. 8: ``vs`` from ``vp`` (SI in, SI out).

    Quartic regression fit valid for ``1500 < vp < 8000`` m/s.

    Returns
    -------
    Callable[[torch.Tensor], torch.Tensor]
        Function taking ``vp`` in m/s and returning ``vs`` in m/s
        (differentiable).

    References
    ----------
    Brocher, T. M. (2005). Empirical relations between elastic
    wavespeeds and density in the Earth's crust. Bulletin of the
    Seismological Society of America, 95(6), 2081-2092.
    """

    def vp_to_vs(vp: torch.Tensor) -> torch.Tensor:
        return _poly(vp / _KM, _BROCHER_VP_TO_VS) * _KM

    return vp_to_vs


def make_brocher_vp_to_ro() -> Callable[..., torch.Tensor]:
    """Brocher (2005) eq. 1 (Nafe-Drake): ``ro`` from ``vp``.

    Quintic fit to the Nafe-Drake curve, valid for ``1500 < vp < 8500``
    m/s. Preferred over Gardner in the shallow section, where Gardner's
    power law is least reliable.

    Returns
    -------
    Callable[..., torch.Tensor]
        Function taking ``vp`` in m/s (and an optional, ignored ``vs``,
        so the signature also fits the ``vp_vs_to_rho`` hooks used by
        :mod:`swit.models.geologic`) and returning density in
        kg/m$^3$ (differentiable).

    References
    ----------
    Brocher, T. M. (2005). Empirical relations between elastic
    wavespeeds and density in the Earth's crust. Bulletin of the
    Seismological Society of America, 95(6), 2081-2092.
    """

    def vp_to_ro(vp: torch.Tensor, vs: torch.Tensor | None = None) -> torch.Tensor:
        # Nafe-Drake is a function of vp alone; vs is accepted and
        # ignored so this drops into vp_vs_to_rho hooks unchanged.
        return _poly(vp / _KM, _BROCHER_VP_TO_RO) * _KM

    return vp_to_ro
