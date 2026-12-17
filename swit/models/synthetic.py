"""Synthetic model builders.

NumPy helpers that construct simple velocity models and perturbations for
tests, tutorials, and initial-model design: layer cakes, elliptical and
Gaussian anomalies, the classic checkerboard resolution pattern, and a
compact Marmousi2-inspired near-surface *elastic* section. Outputs are
plain ``(nz, nx)`` float32 arrays (the elastic builder returns a
``(vp, vs, rho)`` tuple) — wrap them with ``ModelSpace.to_tensor`` to
enter the torch world.
"""

from __future__ import annotations

import numpy as np

from swit.core import runtime

__all__ = [
    "build_checkerboard",
    "build_ellipse_anomaly",
    "build_gaussian_anomaly",
    "build_layered_model",
    "build_marmousi2_nearsurface",
]


def build_layered_model(
    nx: int,
    nz: int,
    dh: float,
    depths: list[float],
    velocities: list[float],
) -> np.ndarray:
    """Generate a 1-D layered velocity model extended to 2-D.

    Useful for creating initial models or simple "layer-cake" geology.

    Parameters
    ----------
    nx : int
        Number of grid points in x.
    nz : int
        Number of grid points in z.
    dh : float
        Grid spacing (m).
    depths : list of float
        Depth interfaces (m) where layers *end*, sorted ascending.
    velocities : list of float
        Velocity per layer. Either ``len(depths) + 1`` values (the last
        fills the bottom half-space) or ``len(depths)`` values (the last
        fills to the bottom).

    Returns
    -------
    np.ndarray
        2-D velocity array of shape ``(nz, nx)`` (float32).
    """
    runtime.logger.debug("generating layered model: %d interfaces", len(depths))
    model = np.zeros((nz, nx), dtype=np.float32)
    z_axis = np.arange(nz) * dh

    current_depth = 0.0
    # strict=False: velocities may carry one extra half-space entry.
    for depth, vel in zip(depths, velocities, strict=False):
        mask = (z_axis >= current_depth) & (z_axis < depth)
        model[mask, :] = vel
        current_depth = depth

    # Bottom-most layer: everything below the last interface.
    if len(velocities) >= len(depths):
        model[z_axis >= current_depth, :] = velocities[-1]
    else:
        runtime.logger.warning(
            "fewer velocities than depth intervals; bottom layers may be 0"
        )
    return model


def build_ellipse_anomaly(
    nx: int,
    nz: int,
    dh: float,
    center: tuple[float, float],
    radii: tuple[float, float],
    value: float,
    cutoff: str | None = None,
) -> np.ndarray:
    r"""Create a model with a constant-value elliptical anomaly.

    Points satisfying
    :math:`((x-c_x)/r_x)^2 + ((z-c_z)/r_z)^2 \le 1` get ``value``.

    Parameters
    ----------
    nx, nz : int
        Grid dimensions.
    dh : float
        Grid spacing (m).
    center : tuple of float
        ``(x_center, z_center)`` in meters.
    radii : tuple of float
        ``(x_radius, z_radius)`` axis lengths in meters.
    value : float
        Velocity value assigned inside the ellipse.
    cutoff : {"top", "bottom"}, optional
        ``"top"`` removes the top half (semicircle opening up);
        ``"bottom"`` removes the bottom half (opening down).

    Returns
    -------
    np.ndarray
        2-D array ``(nz, nx)`` containing the anomaly (zeros elsewhere).
    """
    runtime.logger.debug(
        "generating ellipse anomaly at %s with radii %s", center, radii
    )
    out_model = np.zeros((nz, nx), dtype=np.float32)

    cx, cz = center
    rx, rz = radii

    x = np.arange(nx) * dh
    z = np.arange(nz) * dh
    xx, zz = np.meshgrid(x, z)  # shape (nz, nx)

    dist_sq = ((xx - cx) / rx) ** 2 + ((zz - cz) / rz) ** 2
    mask = dist_sq <= 1.0

    if cutoff == "top":
        mask &= zz >= cz
    elif cutoff == "bottom":
        mask &= zz <= cz

    out_model[mask] = value
    return out_model


def build_gaussian_anomaly(
    model: np.ndarray,
    dh: float,
    center: tuple[float, float],
    sigmas: tuple[float, float],
    amplitude: float,
    cutoff: str | None = None,
) -> np.ndarray:
    r"""Add a Gaussian perturbation to an existing model.

    "Soft" anomalies are easier for FWI to resolve than sharp ones:

    .. math:: \Delta v = A \exp\!\left(-\tfrac{1}{2}\left[
        \frac{(x-c_x)^2}{\sigma_x^2} +
        \frac{(z-c_z)^2}{\sigma_z^2}\right]\right)

    Parameters
    ----------
    model : np.ndarray
        Base velocity model ``(nz, nx)``.
    dh : float
        Grid spacing (m).
    center : tuple of float
        ``(x_center, z_center)`` in meters.
    sigmas : tuple of float
        ``(sigma_x, sigma_z)`` standard deviations in meters.
    amplitude : float
        Peak amplitude of the perturbation (added to existing values).
    cutoff : {"top", "bottom"}, optional
        ``"top"`` zeros the perturbation above the center;
        ``"bottom"`` below it.

    Returns
    -------
    np.ndarray
        Modified model (a copy; the input is untouched).
    """
    runtime.logger.debug("adding Gaussian anomaly at %s, amp=%s", center, amplitude)
    nz, nx = model.shape
    out_model = model.copy()

    cx, cz = center
    sx, sz = sigmas

    x = np.arange(nx) * dh
    z = np.arange(nz) * dh
    xx, zz = np.meshgrid(x, z)

    exponent = -0.5 * (((xx - cx) ** 2 / sx**2) + ((zz - cz) ** 2 / sz**2))
    perturbation = amplitude * np.exp(exponent)

    # The cutoff masks the perturbation, not the model.
    if cutoff == "top":
        perturbation[zz < cz] = 0.0
    elif cutoff == "bottom":
        perturbation[zz > cz] = 0.0

    out_model += perturbation
    return out_model


def build_checkerboard(
    nx: int,
    nz: int,
    dx: float,
    dz: float,
    period_x: float,
    period_z: float,
    amplitude: float,
) -> np.ndarray:
    r"""Generate a checkerboard perturbation pattern.

    The standard benchmark for testing the resolution of a tomographic
    or FWI result: :math:`A \sin(k_x x)\sin(k_z z)` with
    :math:`k = 2\pi / \text{period}`.

    Parameters
    ----------
    nx, nz : int
        Grid dimensions.
    dx, dz : float
        Grid spacing (m).
    period_x, period_z : float
        Spatial period of the sine waves (size of two checks).
    amplitude : float
        Amplitude of the perturbation ($\\pm$).

    Returns
    -------
    np.ndarray
        Checkerboard pattern of shape ``(nz, nx)``.
    """
    runtime.logger.debug("generating checkerboard: Px=%s, Pz=%s", period_x, period_z)
    x = np.arange(nx) * dx
    z = np.arange(nz) * dz
    xx, zz = np.meshgrid(x, z)

    kx = 2 * np.pi / period_x
    kz = 2 * np.pi / period_z
    return amplitude * np.sin(kx * xx) * np.sin(kz * zz)


def build_marmousi2_nearsurface(
    nx: int = 200,
    nz: int = 80,
    dh: float = 1.5,
    *,
    vs_top: float = 250.0,
    vs_gradient: float = 4.2,
    vp_vs_top: float = 3.0,
    vp_vs_bottom: float = 1.9,
    channel: bool = True,
    channel_depth_frac: float = 0.30,
    channel_dvs: float = 0.22,
    seed: int | None = 0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    r"""Build a compact Marmousi2-inspired near-surface elastic section.

    A self-contained stand-in for the shallow, land-style near surface —
    the regime where Rayleigh (surface) waves dominate and their
    dispersion carries the shear-velocity structure. It is *not* a
    digitized copy of the Marmousi2 model (which is a marine section with
    a water column on top); it is a laptop-sized synthetic that captures
    the features surface-wave / elastic FWI examples need: a slow
    weathered top, shear velocity increasing with depth, gently dipping
    layering, and a localized low-velocity anomaly.

    The three elastic fields are returned separately so the caller stacks
    them in whatever field order a :class:`~swit.core.ModelSpace` declares
    (typically ``["vp", "vs", "ro"]``)::

        vp, vs, ro = build_marmousi2_nearsurface(nx, nz, dh)
        space = ModelSpace(n=(nz, nx), d=(dh, dh), fields=["vp", "vs", "ro"])
        m = space.to_tensor(np.stack([vp, vs, ro]))

    Physics of the construction:

    - **Shear velocity** grows from ``vs_top`` at the free surface with a
      compaction gradient ``vs_gradient`` (m/s per metre of depth), warped
      by two gently dipping interfaces so the section is laterally
      heterogeneous rather than 1-D.
    - **P velocity** follows a depth-varying ratio that eases from
      ``vp_vs_top`` (a high near-surface Poisson ratio, e.g. shallow water
      table) to ``vp_vs_bottom`` — so ``vp = (vp/vs)(z) * vs``.
    - **Density** uses Gardner's relation
      :math:`\rho = 310\,v_p^{0.25}` (kg/m³), the same convention as the
      DAS elastic example.
    - An optional buried **low-velocity channel** (``channel=True``) drops
      ``vs`` by ~20 % in a lens at mid-depth — the feature an inversion is
      asked to recover.

    Parameters
    ----------
    nx, nz : int
        Grid dimensions (lateral, depth). Defaults give a 300 m x 120 m
        section at ``dh = 1.5`` m.
    dh : float
        Grid spacing (m). Surface waves are slow and short: keep at least
        ~6 cells per minimum wavelength (``vs_top / f_max``).
    vs_top : float
        Shear velocity (m/s) at the free surface.
    vs_gradient : float
        Compaction gradient (m/s of shear velocity per metre of depth).
    vp_vs_top, vp_vs_bottom : float
        P-to-S velocity ratio at the surface and at the base of the grid;
        interpolated linearly with depth.
    channel : bool
        Add a localized low-shear-velocity lens (the inversion target).
    channel_depth_frac : float
        Depth of the lens centre as a fraction of the grid depth. Keep it
        shallow (surface waves only sense ~half a wavelength deep).
    channel_dvs : float
        Fractional shear-velocity drop at the centre of the lens.
    seed : int, optional
        Seed for the small dip perturbations; ``None`` disables jitter for
        a perfectly reproducible smooth section.

    Returns
    -------
    tuple of np.ndarray
        ``(vp, vs, ro)``, each a ``(nz, nx)`` float32 array. Units:
        velocities in m/s, density in kg/m³.
    """
    runtime.logger.debug(
        "generating Marmousi2 near-surface: %dx%d @ %.2f m", nz, nx, dh
    )
    x = np.arange(nx) * dh
    z = np.arange(nz) * dh
    xx, zz = np.meshgrid(x, z)  # (nz, nx)

    # Two gently dipping interfaces warp the compaction trend laterally.
    # Depth offsets (m) added to the effective depth per column.
    warp = 6.0 * np.sin(2 * np.pi * xx / (0.9 * nx * dh)) + 3.0 * np.sin(
        2 * np.pi * xx / (0.35 * nx * dh) + 0.7
    )
    if seed is not None:
        rng = np.random.default_rng(seed)
        warp = warp + rng.normal(0.0, 0.6, size=nx)[None, :]
    z_eff = np.clip(zz + warp, 0.0, None)

    vs = vs_top + vs_gradient * z_eff

    # A shallow weathered wedge: an extra-slow triangular top-left corner
    # thinning to the right — the classic low-velocity surface layer.
    wedge = np.clip(1.0 - z_eff / 12.0, 0.0, 1.0) * (1.0 - 0.4 * xx / (nx * dh))
    vs = vs - 45.0 * np.clip(wedge, 0.0, 1.0)

    if channel:
        cx, cz = 0.62 * nx * dh, channel_depth_frac * nz * dh
        lens = np.exp(
            -(((xx - cx) / (0.14 * nx * dh)) ** 2 + ((zz - cz) / (0.09 * nz * dh)) ** 2)
        )
        vs = vs - channel_dvs * vs * lens

    vs = np.clip(vs, 120.0, None).astype(np.float32)

    # Depth-varying vp/vs eases from high (shallow, wet) to low (deeper).
    frac = np.clip(zz / (nz * dh), 0.0, 1.0)
    vp_vs = vp_vs_top + (vp_vs_bottom - vp_vs_top) * frac
    vp = (vp_vs * vs).astype(np.float32)

    ro = (310.0 * vp**0.25).astype(np.float32)  # Gardner (kg/m^3)
    return vp, vs, ro
