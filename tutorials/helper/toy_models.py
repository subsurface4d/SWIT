"""Small synthetic models and surveys shared by all tutorial chapters.

Numpy + swit only. The fixtures are deliberately tiny (a few thousand grid
cells, a handful of shots) so every chapter runs on CPU in well under a
minute. Swap them for realistic models (Marmousi crops, field SEG-Y) once
the API is familiar.
"""

from __future__ import annotations

import numpy as np

import swit


def layered_vp(
    nz: int = 40,
    nx: int = 60,
    dh: float = 10.0,
    velocities: tuple[float, ...] = (1500.0, 2000.0, 2500.0),
    anomaly: float = 0.0,
    anomaly_center: tuple[float, float] | None = None,
) -> np.ndarray:
    """Layer-cake vp array ``(nz, nx)`` with an optional Gaussian blob.

    Parameters
    ----------
    nz, nx : int, optional
        Grid points in depth and distance.
    dh : float, optional
        Grid spacing in meters (dz = dx).
    velocities : tuple of float, optional
        One vp per layer (equal thickness), top to bottom, in m/s.
    anomaly : float, optional
        Peak amplitude in m/s of a Gaussian blob (0 disables it).
    anomaly_center : (z, x) in meters, optional
        Blob center; defaults to the grid center.

    Returns
    -------
    np.ndarray
        vp of shape ``(nz, nx)`` in m/s.
    """
    vp = np.zeros((nz, nx))
    edges = np.linspace(0, nz, len(velocities) + 1).astype(int)
    for v, z0, z1 in zip(velocities, edges[:-1], edges[1:], strict=False):
        vp[z0:z1, :] = v
    if anomaly:
        cz, cx = anomaly_center or (nz * dh / 2.0, nx * dh / 2.0)
        z = np.arange(nz)[:, None] * dh - cz
        x = np.arange(nx)[None, :] * dh - cx
        vp = vp + anomaly * np.exp(
            -(z**2 / (2 * (6 * dh) ** 2) + x**2 / (2 * (10 * dh) ** 2))
        )
    return vp


def marmousi_model(
    nz: int = 96,
    nx: int = 240,
    dh: float = 12.5,
    *,
    elastic: bool = False,
    smooth: float = 220.0,
):
    """A Marmousi-flavoured, structured 2-D model for realistic demos.

    A self-contained synthetic (no data download): a water layer over
    folded, banded sedimentary reflectors on a compaction trend, with a
    high-velocity carbonate lens and a low-velocity gas pocket. Bigger and
    more structured than :func:`toy_model_2d`, yet still CPU-fast for a
    handful of shots — the model to reach for when a chapter should look
    like real geology rather than a three-layer cake.

    Parameters
    ----------
    nz, nx : int, optional
        Grid points (depth, distance). Defaults give a 1.2 km x 3.0 km
        section at ``dh = 12.5`` m.
    dh : float, optional
        Grid spacing (m), ``dz = dx``.
    elastic : bool, optional
        If ``True`` the space carries ``["vp", "vs", "ro"]`` (vs from a
        Vp/Vs of 1.75 below the water, ro from Gardner); otherwise
        ``["vp"]``.
    smooth : float, optional
        Gaussian-smoother sigma (m) for the initial model.

    Returns
    -------
    (ModelSpace, torch.Tensor, torch.Tensor)
        ``space``, the true model, and a smoothed initial model.
    """
    z = np.arange(nz) * dh
    x = np.arange(nx) * dh
    xx, zz = np.meshgrid(x, z)
    width, depth = nx * dh, nz * dh

    # A broad anticline warps the layering; layers band a compaction trend.
    fold = (
        120.0
        * np.exp(-(((xx - 0.45 * width) / (0.30 * width)) ** 2))
        * np.cos(2 * np.pi * (xx - 0.2 * width) / (1.1 * width))
    )
    s = np.clip(zz - fold, 0.0, None)
    vp = 1700.0 + 1.9 * s + 140.0 * np.sin(2 * np.pi * s / 220.0)

    # A carbonate (fast) lens and a gas (slow) pocket.
    vp += 500.0 * np.exp(
        -(
            ((xx - 0.68 * width) / (0.10 * width)) ** 2
            + ((zz - 0.62 * depth) / (0.09 * depth)) ** 2
        )
    )
    vp -= 350.0 * np.exp(
        -(
            ((xx - 0.33 * width) / (0.09 * width)) ** 2
            + ((zz - 0.45 * depth) / (0.07 * depth)) ** 2
        )
    )

    vp[zz < 180.0] = 1500.0  # water layer on top
    vp = np.clip(vp, 1500.0, 5200.0).astype(np.float32)

    fields = ["vp", "vs", "ro"] if elastic else ["vp"]
    space = swit.ModelSpace(n=(nz, nx), d=(dh, dh), fields=fields)

    if elastic:
        vs = np.where(zz < 180.0, 0.0, vp / 1.75).astype(np.float32)
        ro = (310.0 * vp**0.25).astype(np.float32)  # Gardner
        m_true = space.to_tensor(np.stack([vp, vs, ro]))
    else:
        m_true = space.to_tensor(vp[None])

    smoother = swit.operators.GaussianSmoother(space, sigma=smooth)
    m_init = smoother.simulate(m_true)
    return space, m_true, m_init


def toy_model_2d(
    nz: int = 40,
    nx: int = 60,
    dh: float = 10.0,
    anomaly: float = 200.0,
    smooth: float = 80.0,
):
    """Toy vp model space plus true and initial model tensors.

    The true model is a three-layer medium with a Gaussian high-velocity
    blob; the initial model is its Gaussian-smoothed version (built with
    ``swit.operators.GaussianSmoother`` — sigma in meters).

    Returns
    -------
    (ModelSpace, torch.Tensor, torch.Tensor)
        ``space`` of shape ``(1, nz, nx)``, ``m_true``, ``m_init``.
    """
    space = swit.ModelSpace(n=(nz, nx), d=(dh, dh), fields=["vp"])
    m_true = space.to_tensor(layered_vp(nz, nx, dh, anomaly=anomaly)[None])
    smoother = swit.operators.GaussianSmoother(space, sigma=smooth)
    m_init = smoother.simulate(m_true)
    return space, m_true, m_init


def toy_acquisition_2d(
    nx: int = 60,
    dh: float = 10.0,
    nsrc: int = 3,
    nrec: int | None = None,
    nt: int = 400,
    dt: float = 0.002,
    f0: float = 15.0,
) -> swit.Acquisition:
    """Regular 2-D surface acquisition matching :func:`toy_model_2d`.

    Sources spread evenly across the model, receivers along the full
    surface, a Ricker wavelet at ``f0`` Hz attached.
    """
    from swit.signals import wavelets

    nrec = nx if nrec is None else nrec
    length = (nx - 1) * dh
    return swit.Acquisition.regular_2d(
        nsrc=nsrc,
        src_x0=length / (2 * nsrc),
        src_dx=length / nsrc,
        src_z=dh,
        nrec=nrec,
        rec_x0=0.0,
        rec_dx=length / (nrec - 1),
        rec_z=dh,
        nt=nt,
        dt=dt,
        wavelet=wavelets.ricker(f0=f0, nt=nt, dt=dt),
    )


def toy_gather(
    nrec: int = 48,
    nt: int = 400,
    dt: float = 0.002,
    dx: float = 12.5,
    v: float = 1800.0,
    t0: float = 0.08,
    f0: float = 18.0,
    noise: float = 0.05,
    seed: int = 0,
) -> np.ndarray:
    """Pure-numpy shot gather ``(nrec, nt)`` for the signals chapters.

    One linear-moveout Ricker arrival (apparent velocity ``v``, intercept
    ``t0``) plus white noise scaled by ``noise`` — no wave propagation
    needed, so chapters on off-loop processing stay physics-free.
    """
    rng = np.random.default_rng(seed)
    t = np.arange(nt) * dt
    arrivals = t0 + np.arange(nrec) * dx / v
    a = (np.pi * f0) ** 2
    tau = t[None, :] - arrivals[:, None]
    gather = (1.0 - 2.0 * a * tau**2) * np.exp(-a * tau**2)
    gather += noise * rng.standard_normal(gather.shape)
    return gather
