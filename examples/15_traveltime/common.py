"Shared setup for the staged GO_3D_OBS traveltime example."

from __future__ import annotations
from examples.helper.artifacts import (
    read_array,
    read_bundle,
)
import os
from pathlib import Path
import numpy as np
import torch
import swit
from swit.core import distributed

HERE = Path(__file__).resolve().parent
OUT = HERE / "outputs"
SLICE = (
    HERE.parent / "models" / "GO_3D_OBS" / "GO_3D_OBS-Vp-slice-y50km-3501x601-50m.npy"
)
DH = 200.0
DH_W = 100.0
OBS_DX, OBS_X0, OBS_X1 = (5000.0 / 3, 5000.0, 170000.0)
SHOT_DX, SHOT_X0, SHOT_X1 = (500.0, 1000.0, 174000.0)
SHOT_Z = 100.0
WIN_X0, WIN_X1 = (57500.0, 117500.0)
F0_W, DT_W = (2.0, 0.002)
T_DELAY = 1.2 / F0_W
T_PRE, T_POST, T_TAPER = (0.8 / F0_W, 0.4 / F0_W, 0.3 / F0_W)


def init() -> torch.device:
    """Seed, float64 (traveltimes want the digits), and distributed.

    Under torchrun each rank takes cuda:LOCAL_RANK and the shot axis is
    sharded across ranks; a no-op single-process. On Sherlock launch with
    ``NCCL_P2P_DISABLE=1 torchrun --nproc_per_node=4 02_tomo.py``.
    """
    swit.runtime.set_seed(11)
    swit.runtime.set_dtype("float64")
    distributed.init(backend=os.environ.get("SWIT_BACKEND"))
    OUT.mkdir(exist_ok=True)
    return swit.runtime.get_device()


def is_main() -> bool:
    return distributed.is_main()


def finish() -> None:
    """Barrier then teardown: no rank exits while a peer is still working."""
    distributed.barrier()
    distributed.teardown()


def load_slice() -> tuple[np.ndarray, np.ndarray]:
    """The 50 m section ``(vp (nz, nx), bathy (nx,))``.

    ``SLICE`` is a pre-extracted 2-D crossline of the 18 GB GO_3D_OBS cube
    (IG PAS: https://geodata.igf.edu.pl/go_3d_obs), stored ``(nx, nz)`` —
    horizontal fast, depth slow. There is no header water-depth flag as
    there was for the SU cube, so the seafloor is picked directly from the
    velocity: the first depth sample below the constant 1500 m/s column.
    """
    vp = read_array(SLICE).T.astype(np.float32)
    seafloor = np.argmax(vp > 1500.0, axis=0)
    bathy = seafloor * 50.0
    return (vp, bathy)


def _decimate(vp50: np.ndarray, dh: float) -> np.ndarray:
    """Anti-aliased decimation of the 50 m section to ``dh``.

    The smoothing averages solid cells only, so the 1500 m/s column never
    bleeds into the sediments and the water bottom stays sharp.
    """
    from scipy.ndimage import gaussian_filter

    step = round(dh / 50.0)
    sigma = 0.5 * step
    solid = vp50 > 1500.0
    num = gaussian_filter(np.where(solid, vp50, 0.0), sigma)
    den = gaussian_filter(solid.astype(np.float32), sigma)
    vp = np.full_like(vp50, 1500.0)
    np.divide(num, den, out=vp, where=solid)
    return vp[::step, ::step]


def model_space(dh: float = DH) -> swit.ModelSpace:
    vp50, _ = load_slice()
    nz = (vp50.shape[0] - 1) // round(dh / 50.0) + 1
    nx = (vp50.shape[1] - 1) // round(dh / 50.0) + 1
    return swit.ModelSpace(n=(nz, nx), d=(dh, dh), fields=["vp"])


def true_model(space: swit.ModelSpace) -> torch.Tensor:
    vp50, _ = load_slice()
    return space.to_tensor(_decimate(vp50, space.dz)[np.newaxis])


def bathy_on(space: swit.ModelSpace) -> np.ndarray:
    """Bathymetry (m) sampled on the space's x axis."""
    _, bathy = load_slice()
    x50 = 50.0 * np.arange(len(bathy))
    return np.interp(space.x, x50, bathy)


def start_model(space: swit.ModelSpace) -> torch.Tensor:
    """Exact water column over a 1-D gradient hung from the seafloor.

    v = 1800 + 0.28 (z - z_bed) m/s, capped at 8300 — no plate, no mantle
    wedge, no sediment basins; everything below the seafloor is the
    inversion's to find.
    """
    zbed = bathy_on(space)[np.newaxis, :]
    z = space.z[:, np.newaxis]
    v = np.where(
        z < zbed, 1500.0, np.minimum(1800.0 + 0.28 * (z - zbed), 8300.0)
    ).astype(np.float32)
    return space.to_tensor(v[np.newaxis])


def water_mask(space: swit.ModelSpace) -> torch.Tensor:
    """1 in the solid earth, 0 in the (known) water column."""
    keep = (space.z[:, np.newaxis] >= bathy_on(space)[np.newaxis, :]).astype(np.float32)
    return space.to_tensor(keep[np.newaxis])


def acquisition(x0: float = 0.0, x1: float | None = None) -> swit.Acquisition:
    """Reciprocal OBN survey restricted to ``[x0, x1]`` (default: all).

    Eikonal sources = nodes on the seafloor (one grid cell into the solid),
    receivers = surface shot positions. ``nt``/``dt`` are placeholders —
    first arrivals carry no time axis of their own.
    """
    if x1 is None:
        x1 = float("inf")
    obs_x = np.arange(OBS_X0, OBS_X1 + 1.0, OBS_DX)
    obs_x = obs_x[(obs_x >= x0) & (obs_x <= x1)]
    shot_x = np.arange(SHOT_X0, SHOT_X1 + 1.0, SHOT_DX)
    shot_x = shot_x[(shot_x >= x0) & (shot_x <= x1)]
    space = model_space()
    obs_z = np.interp(obs_x, space.x, bathy_on(space)) + DH
    return swit.Acquisition(
        src_coord=np.stack([obs_z, obs_x], axis=1),
        rec_coord=np.stack([np.full_like(shot_x, SHOT_Z), shot_x], axis=1),
        nt=1,
        dt=0.001,
    )


def window_space() -> swit.ModelSpace:
    """The 100 m grid over the waveform target window."""
    space = model_space()
    i0, i1 = (int(WIN_X0 / space.dx), int(WIN_X1 / space.dx) + 1)
    return swit.ModelSpace(
        n=(2 * space.nz - 1, 2 * (i1 - i0) - 1),
        d=(DH_W, DH_W),
        o=(0.0, WIN_X0),
        fields=["vp"],
    )


def to_window(m200: np.ndarray) -> torch.Tensor:
    """Resample a coarse-grid model onto the 100 m window grid."""
    from scipy.ndimage import zoom

    space, space_w = (model_space(), window_space())
    i0, i1 = (int(WIN_X0 / space.dx), int(WIN_X1 / space.dx) + 1)
    a = m200[0, :, i0:i1]
    factors = tuple(((2 * n - 1) / n for n in a.shape))
    return space_w.to_tensor(zoom(a, factors, order=1)[np.newaxis])


def waveform_acquisition(nt: int) -> swit.Acquisition:
    """Window survey with a 2 Hz Ricker on the waveform time axis."""
    from swit.signals import wavelets

    return acquisition(WIN_X0, WIN_X1).replace(
        nt=nt, dt=DT_W, wavelet=wavelets.ricker(f0=F0_W, nt=nt, dt=DT_W, amp0=100.0)
    )


def record_length(picks: np.ndarray) -> int:
    """``nt`` that holds the latest pick plus the window tail."""
    return int(np.ceil((picks.max() + T_DELAY + T_POST + T_TAPER) / DT_W)) + 1


def first_break_window(picks: np.ndarray, nt: int) -> np.ndarray:
    """Cosine-tapered first-arrival window, ``(nsrc, nrec, nt)``."""
    from swit.signals.masks import design_taper

    t = np.arange(nt) * DT_W
    centre = (picks + T_DELAY).ravel()
    return design_taper(t, centre - T_PRE, centre + T_POST, T_TAPER).reshape(
        *picks.shape, nt
    )


def require(name: str) -> dict:
    """Load an earlier stage's ``outputs/<name>``."""
    return dict(read_bundle(OUT / f"""{name}"""))


def illuminated_zone(space: swit.ModelSpace) -> np.ndarray:
    """Bool ``(1, nz, nx)``: solid earth the diving waves actually sample.

    Below the seafloor, above 20 km, inside the OBN span — outside it the
    data carry no constraint and any error metric is noise.
    """
    zb = bathy_on(space)[np.newaxis, :]
    z = space.z[:, np.newaxis]
    x = space.x[np.newaxis, :]
    zone = (z >= zb) & (z < 20000.0) & (x >= OBS_X0 + 5000.0) & (x <= OBS_X1 - 5000.0)
    return zone[np.newaxis]
