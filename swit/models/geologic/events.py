"""Differentiable geological events: coordinate warps and rock physics.

A geological history is a coordinate field ``X(x)`` mapping present-day
position to position in *reference (depositional) space*, plus material
rules evaluated at ``X``. Deformation events compose warps on the frame,
``X <- X - u(X)``; material events read the warped coordinate. The
payoff is that **a fault applied to the frame offsets every horizon
deposited before it, exactly and for free** — which the previous
implementation, a velocity anomaly painted along a plane, could not do
at all.

Everything here is a plain function of tensors so the scenes in
:mod:`swit.models.geologic.scenes` can compose them freely; every
argument may carry a leading batch dimension broadcast against the grid.

References
----------
Walsh, J. J., & Watterson, J. (1987). Distributions of cumulative
displacement and seismic slip on a single normal fault surface. Journal
of Structural Geology, 9(8), 1039-1046.

Kim, Y.-S., & Sanderson, D. J. (2005). The relationship between
displacement and length of faults. Earth-Science Reviews, 68(3-4),
317-334.

Athy, L. F. (1930). Density, porosity, and compaction of sedimentary
rocks. AAPG Bulletin, 14(1), 1-24.

Berryman, J. G. (1995). Mixture theories for rock properties. In Rock
Physics and Phase Relations, AGU Reference Shelf 3.
"""

from __future__ import annotations

import math

import torch

from swit.models.geologic.base import smooth_step

__all__ = [
    "athy_porosity",
    "fault_frame",
    "fault_slip",
    "fold_warp",
    "hashin_shtrikman",
    "listric_fault_warp",
    "soft_union",
]


# ---------------------------------------------------------------------------
# Faulting
# ---------------------------------------------------------------------------
def fault_frame(
    gx: torch.Tensor,
    gz: torch.Tensor,
    xc: torch.Tensor,
    zc: torch.Tensor,
    dip_deg: torch.Tensor,
    curvature: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    r"""Along-dip and fault-normal coordinates of a listric fault.

    With the upper tip at ``(xc, zc)``, dip :math:`\theta` from
    horizontal, tangent :math:`\hat t = (\cos\theta, \sin\theta)` and
    normal :math:`\hat n = (-\sin\theta, \cos\theta)` (``z`` positive
    down),

    .. math:: \xi = \hat t\cdot(x - x_0), \qquad
        \eta = \hat n\cdot(x - x_0) + \tfrac12 \kappa\,\xi^2

    The quadratic term is a second-order-exact stand-in for a circular
    arc: :math:`\kappa = 0` is an exactly planar fault and
    :math:`\kappa > 0` a **listric** fault that flattens with depth onto
    a detachment. It needs no square root and has no singularity at
    :math:`\kappa = 0`, so it stays cheap and differentiable everywhere —
    which a true arc-distance would not.

    The local dip along the surface is :math:`\theta - \arctan(\kappa\xi)`,
    so the **total dip reduction at the base of the fault is**
    :math:`\arctan(\kappa L)` — which makes :math:`\kappa` easy to set:
    :math:`\kappa = 1.2/L` takes a 65-degree fault to about 15 degrees at
    its base. (The opposite sign convention steepens the fault instead,
    and past :math:`\kappa\xi = \tan(90^\circ - \theta)` it overturns it
    entirely.)

    Listric normal faults dominate extensional basins, which is where the
    surface-wave and basin-scale examples live, so this is the geometry
    worth having as the default rather than an afterthought.

    Returns
    -------
    (xi, eta) : tuple of torch.Tensor
        Along-dip and signed fault-normal distance, in metres.
    """
    ang = torch.deg2rad(dip_deg)
    sin_a, cos_a = torch.sin(ang), torch.cos(ang)
    dx, dz = gx - xc, gz - zc
    xi = dx * cos_a + dz * sin_a
    eta = (-dx * sin_a + dz * cos_a) + 0.5 * curvature * xi**2
    return xi, eta


def fault_slip(
    xi: torch.Tensor,
    eta: torch.Tensor,
    length: torch.Tensor,
    throw: torch.Tensor,
    decay: torch.Tensor,
) -> torch.Tensor:
    r"""Slip magnitude: elliptical along dip, decaying away from the plane.

    .. math:: D(\xi,\eta) = D_{max}\,(1 - r^2)_+^{3/2}\,
        e^{-|\eta|/w}, \qquad r = 2\xi/L - 1

    Walsh & Watterson (1987) observed slip that peaks near the middle of
    a fault surface and dies to zero at both tips; the
    :math:`(1-r^2)^{3/2}` bell is :math:`C^1` at the tips and exactly
    zero beyond them, so no slip leaks past the fault.

    ``decay`` is the distance over which displacement dies out *normal*
    to the fault, and it must be a substantial fraction of the fault
    length (the default recipe uses ``0.5 L``), not a narrow drag zone.
    A finite fault cannot displace a rigid half-space — the displacement
    has to relax to zero away from the plane or the model tears at the
    tips — but if ``decay`` is set to a tens-of-metres "damage width",
    the hanging wall barely moves at all and the fault stops offsetting
    stratigraphy, which is the entire point of modelling it. Small
    values give tight drag folding, large values approach a rigid-block
    offset.
    """
    r = (2.0 * xi / length.clamp_min(1e-6) - 1.0).clamp(-1.0, 1.0)
    along = (1.0 - r**2).clamp_min(0.0) ** 1.5
    across = torch.exp(-eta.abs() / decay.clamp_min(1e-6))
    return throw * along * across


def listric_fault_warp(
    gx: torch.Tensor,
    gz: torch.Tensor,
    xc: torch.Tensor,
    zc: torch.Tensor,
    dip_deg: torch.Tensor,
    length: torch.Tensor,
    throw: torch.Tensor,
    curvature: torch.Tensor,
    decay: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Back-warp the frame across a fault; also return the slip field.

    Only the hanging wall (``eta > 0``) moves, by ``D`` down-dip. The
    returned coordinates are *pre-faulting* positions, so evaluating any
    earlier stratigraphy there produces the offset section.

    Returns
    -------
    (x_ref, z_ref, slip) : tuple of torch.Tensor
        Back-warped coordinates and the slip magnitude field (the latter
        is what the damage-zone velocity reduction keys off).
    """
    xi, eta = fault_frame(gx, gz, xc, zc, dip_deg, curvature)
    hanging = smooth_step(eta, eps)
    slip = fault_slip(xi, eta, length, throw, decay) * hanging

    ang = torch.deg2rad(dip_deg)
    ux = slip * torch.cos(ang)
    uz = slip * torch.sin(ang)
    return gx - ux, gz - uz, slip


# ---------------------------------------------------------------------------
# Folding
# ---------------------------------------------------------------------------
def fold_warp(
    gx: torch.Tensor,
    gz: torch.Tensor,
    amplitude: torch.Tensor,
    wavelength: torch.Tensor,
    phase: torch.Tensor,
    decay: torch.Tensor,
) -> torch.Tensor:
    r"""Vertical fold warp with depth decay.

    .. math:: u_z = A\,\cos(2\pi x/\lambda + \varphi)\, e^{-z/z_d}

    Applied to the frame *before* deposition so every layer folds
    coherently — which independent per-horizon perturbations (the
    previous implementation) cannot achieve. The depth decay makes folds
    die out downward, the usual detachment-fold geometry.

    Returns
    -------
    torch.Tensor
        Reference-space ``z`` coordinate.
    """
    k = 2.0 * math.pi / wavelength.clamp_min(1e-6)
    return gz - amplitude * torch.cos(k * gx + phase) * torch.exp(
        -gz / decay.clamp_min(1e-6)
    )


# ---------------------------------------------------------------------------
# Compaction
# ---------------------------------------------------------------------------
def athy_porosity(
    z: torch.Tensor, phi0: torch.Tensor, z_c: torch.Tensor
) -> torch.Tensor:
    r"""Athy's law :math:`\phi(z) = \phi_0 e^{-z/z_c}`.

    The empirical porosity-depth curve for compacting clastics. Two
    parameters buy the single most recognisable feature of a basin
    section — differential compaction, which drapes and onlaps younger
    layers over basement highs.
    """
    return phi0 * torch.exp(-z.clamp_min(0.0) / z_c.clamp_min(1e-6))


# ---------------------------------------------------------------------------
# Two-phase rock physics
# ---------------------------------------------------------------------------
def soft_union(fields: list[torch.Tensor], sharpness: float = 20.0) -> torch.Tensor:
    r"""Smooth maximum of indicator fields, ``logsumexp`` flavoured.

    ``torch.maximum`` has a kink and gives exactly zero gradient on the
    losing branch, so a sill that is momentarily weaker than the
    reservoir stops receiving updates. The soft maximum

    .. math:: \max_k f_k \approx \frac{1}{\beta}
        \log \sum_k e^{\beta f_k}

    keeps every element in the gradient. Fields are assumed to lie in
    ``[0, 1]``; the result is clamped back into it.

    The ``log(n)/beta`` correction matters: without it a union of ``n``
    identically-zero fields returns ``log(n)/beta`` rather than zero,
    which would put a uniform melt fraction across the whole background.
    """
    stack = torch.stack(fields, dim=0)
    out = (
        torch.logsumexp(sharpness * stack, dim=0) - math.log(len(fields))
    ) / sharpness
    return out.clamp(0.0, 1.0)


def hashin_shtrikman(
    k_solid: float | torch.Tensor,
    mu_solid: float | torch.Tensor,
    k_fluid: float | torch.Tensor,
    melt_fraction: torch.Tensor,
    geometry: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    r"""Two-phase moduli between the Hashin-Shtrikman bounds.

    ``geometry`` interpolates the melt *distribution*, which is the whole
    scientific question in magma imaging:

    - ``geometry = 0`` -> HS\ :sup:`-`, the soft phase enveloping the
      stiff one: thin films wetting grain boundaries. A few percent melt
      collapses the shear modulus.
    - ``geometry = 1`` -> HS\ :sup:`+`, isolated pockets in a stiff
      frame. The same melt fraction barely registers.

    Vp is far less sensitive to this than Vs, so **Vp alone cannot
    separate melt fraction from melt geometry, and Vp/Vs can** — the
    reason the volcano example is worth doing elastically and
    probabilistically rather than as an acoustic blob hunt.

    Parameters
    ----------
    k_solid, mu_solid : float or torch.Tensor
        Host bulk and shear moduli (Pa).
    k_fluid : float or torch.Tensor
        Melt bulk modulus (Pa); its shear modulus is zero by definition.
    melt_fraction : torch.Tensor
        Melt volume fraction in ``[0, 1]``.
    geometry : torch.Tensor
        Interpolation weight in ``[0, 1]`` (broadcastable).

    Returns
    -------
    (k_eff, mu_eff) : tuple of torch.Tensor
        Effective bulk and shear moduli (Pa).
    """
    f = melt_fraction.clamp(0.0, 1.0)
    g = geometry.clamp(0.0, 1.0)
    ks = torch.as_tensor(k_solid, dtype=f.dtype, device=f.device)
    mus = torch.as_tensor(mu_solid, dtype=f.dtype, device=f.device)
    kf = torch.as_tensor(k_fluid, dtype=f.dtype, device=f.device)
    zero = torch.zeros_like(ks)

    tiny = 1.0e-9

    def _nonzero(t: torch.Tensor) -> torch.Tensor:
        """Defensive: real solid/melt contrasts are never this small."""
        return torch.where(t.abs() < tiny, torch.full_like(t, tiny), t)

    def _hs(k1, mu1, f1, k2, mu2, f2):
        """Hashin-Shtrikman with phase 1 as the enveloping material.

        ``mu1 = 0`` (melt outside) drives the shear denominator to
        infinity through the clamp, giving ``mu = 0`` — which is the
        correct HS-minus limit, not a numerical accident.
        """
        k1, mu1 = torch.as_tensor(k1) + zero, torch.as_tensor(mu1) + zero
        k2, mu2 = torch.as_tensor(k2) + zero, torch.as_tensor(mu2) + zero
        k_shear = (k1 + 4.0 / 3.0 * mu1).clamp_min(tiny)
        k = k1 + f2 / (1.0 / _nonzero(k2 - k1) + f1 / k_shear)
        extra = 2.0 * f1 * (k1 + 2.0 * mu1) / (5.0 * mu1 * k_shear).clamp_min(tiny)
        mu = mu1 + f2 / (1.0 / _nonzero(mu2 - mu1) + extra)
        return k, mu

    # HS+ : stiff solid envelopes the melt.  HS- : melt envelopes solid.
    k_up, mu_up = _hs(ks, mus, 1.0 - f, kf, zero, f)
    k_lo, mu_lo = _hs(kf, zero, f, ks, mus, 1.0 - f)

    k_eff = g * k_up + (1.0 - g) * k_lo
    mu_eff = g * mu_up + (1.0 - g) * mu_lo
    return k_eff.clamp_min(1e6), mu_eff.clamp_min(1e-12)
