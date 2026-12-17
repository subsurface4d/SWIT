"""Shared cross-well setup for the SWIT FWI benchmark notebooks.

Every crosswell notebook in this suite (15, 17-23) uses the *identical* toy
problem: a 140 x 100 @ 5 m grid, a homogeneous 2500 m/s background with three
Gaussian anomalies, and a cross-well survey with 5 sources in the left well and
60 geophones in the right well. Defining it once here keeps the notebooks in
lock-step and removes the copy-pasted setup that used to drift between them.

Only the model grid and the acquisition live here — the propagator is *not*
built here, because it differs per notebook (deepwave `ScalarPropagator`,
`AcousticPropagator`, `ElasticPropagator`, or DeepSEM `SEM*Propagator2D`) and
each carries its own boundary keyword. Build the ModelSpace/acquisition here,
then construct the propagator inline in the notebook.

This module imports ``swit`` / ``torch``; keep it out of ``helper/__init__``
so ``helper.plotting`` stays importable without a torch runtime.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import torch

from swit.core.acquisition import Acquisition
from swit.core.spaces import ModelSpace
from swit.signals.wavelets import ricker

# The three Gaussian anomalies, identical to NB15/NB23.
# Each entry is (center_xz, sigma_xz, amplitude) in METRES / (m/s), x-then-z.
ANOMALIES: list[tuple[tuple[float, float], tuple[float, float], float]] = [
    ((250.0, 250.0), (45.0, 45.0), +320.0),   # fast
    ((250.0, 400.0), (40.0, 55.0), -260.0),   # slow
    ((260.0, 540.0), (50.0, 40.0), +360.0),   # fast
]


@dataclass
class CrossWellModel:
    """Bundle returned by :func:`build_model`."""

    space: ModelSpace
    m_true: torch.Tensor          # (1, nz, nx) true vp on device
    m0: torch.Tensor              # (1, nz, nx) homogeneous start
    Zg: np.ndarray                # (nz, nx) z-coordinate meshgrid
    Xg: np.ndarray                # (nz, nx) x-coordinate meshgrid
    vp0: float
    vmin: float
    vmax: float
    clim: tuple[float, float]
    anomalies: list = field(default_factory=lambda: list(ANOMALIES))


@dataclass
class CrossWellAcq:
    """Bundle returned by :func:`build_acquisition`."""

    acq: Acquisition
    src_coord: np.ndarray         # (nsrc, 2) = (z, x)
    rec_coord: np.ndarray         # (nrec, 2) = (z, x)
    x_src: float
    x_rec: float
    f0: float
    dt: float
    nt: int


def build_model(
    *,
    nz: int = 140,
    nx: int = 100,
    dz: float = 5.0,
    dx: float = 5.0,
    vp0: float = 2500.0,
    anomalies=ANOMALIES,
) -> CrossWellModel:
    """Build the cross-well ModelSpace, true model and homogeneous start.

    Homogeneous ``vp0`` background plus the three Gaussian ``anomalies``
    (identical to NB15/NB23). Returns a :class:`CrossWellModel` carrying the
    ``space``, ``m_true`` / ``m0`` tensors (on the active runtime device via
    ``space.to_tensor`` / ``space.full``), the ``(Zg, Xg)`` coordinate
    meshgrids and the vmin/vmax/clim colour limits.
    """
    space = ModelSpace(n=(nz, nx), d=(dz, dx), o=(0.0, 0.0), fields=["vp"])

    Zg, Xg = np.meshgrid(space.z, space.x, indexing="ij")   # (nz, nx)
    vp = np.full((nz, nx), vp0, np.float32)
    for (cx, cz), (sx, sz), amp in anomalies:
        vp = vp + amp * np.exp(
            -(((Xg - cx) ** 2) / (2 * sx ** 2) + ((Zg - cz) ** 2) / (2 * sz ** 2))
        )

    m_true = space.to_tensor(vp[np.newaxis])        # (1, nz, nx)
    m0 = space.full(vp0)                            # homogeneous start

    vmin, vmax = float(m_true.min()), float(m_true.max())
    return CrossWellModel(
        space=space, m_true=m_true, m0=m0, Zg=Zg, Xg=Xg,
        vp0=float(vp0), vmin=vmin, vmax=vmax, clim=(vmin, vmax),
        anomalies=list(anomalies),
    )


def build_acquisition(
    space: ModelSpace,
    *,
    f0: float = 25.0,
    dt: float = 5e-4,
    nt: int = 1000,
    x_src: float = 75.0,
    x_rec: float = 420.0,
    n_src: int = 5,
    n_rec: int = 60,
    src_z: tuple[float, float] = (120.0, 600.0),
    rec_z: tuple[float, float] = (60.0, 660.0),
    amp0: float = 1e5,
) -> CrossWellAcq:
    """Build the cross-well :class:`Acquisition` for ``space``.

    Left well at ``x_src`` (``n_src`` sources), right well at ``x_rec``
    (``n_rec`` geophones); coordinate columns are ``(z, x)`` in metres.
    ``dt`` / ``nt`` are parameters so the DeepSEM notebook can pass the halved
    step / doubled count (``dt=2.5e-4, nt=2000``) for the same 0.5 s record.
    Returns a :class:`CrossWellAcq` carrying the acquisition plus the raw
    ``src_coord`` / ``rec_coord`` arrays (needed by the preconditioner
    notebook) and ``x_src`` / ``x_rec``.
    """
    src_z_arr = np.linspace(src_z[0], src_z[1], n_src)     # top to bottom
    rec_z_arr = np.linspace(rec_z[0], rec_z[1], n_rec)

    src_coord = np.stack([src_z_arr, np.full_like(src_z_arr, x_src)], axis=1)
    rec_coord = np.stack([rec_z_arr, np.full_like(rec_z_arr, x_rec)], axis=1)

    acq = Acquisition(
        src_coord=src_coord, rec_coord=rec_coord,
        nt=nt, dt=dt,
        wavelet=ricker(f0, nt, dt, amp0=amp0),
        src_comp="pr", rec_comp=("pr",),
    )
    return CrossWellAcq(
        acq=acq, src_coord=src_coord, rec_coord=rec_coord,
        x_src=float(x_src), x_rec=float(x_rec),
        f0=float(f0), dt=float(dt), nt=int(nt),
    )


def rmse(a: torch.Tensor, b: torch.Tensor) -> float:
    """Root-mean-square difference of two tensors, as a Python float."""
    return float(((a - b) ** 2).mean().sqrt())
