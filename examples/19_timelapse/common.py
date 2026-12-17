"Shared setup for the 3-D Sleipner baseline/monitor example."

from __future__ import annotations
from examples.helper.artifacts import (
    read_array,
)
import os
import sys
import warnings
from pathlib import Path
import numpy as np
import torch
from scipy.ndimage import gaussian_filter, zoom
from swit import Acquisition, ModelSpace, runtime
from swit.core import distributed
from swit.models import VpIpMap
from swit.operators import Log
from swit.physics import AcousticPropagator
from swit.problem import preconditioners
from swit.signals.wavelets import ricker

HERE = Path(__file__).resolve().parent
OUT = HERE / "outputs"
MODELS = HERE / "../models/Sleipner"
TAG = "161x101x600-50x50x2.5m"
X_SL, Y_SL, Z_SL = (slice(15, 66), slice(25, 76), slice(0, 480))
ZDECIM = 4
DZ, DY, DX = (10.0, 25.0, 25.0)
VP_MIN, VP_MAX, RO_MIN, RO_MAX = (1200.0, 2800.0, 950.0, 2400.0)
SMOOTH = (8.0, 6.0, 6.0)
SRC_GRID = tuple(np.linspace(250.0, 2250.0, 8))
SRC_Z = 10.0
REC_Z, REC_D = (20.0, 50.0)
NT, DT = (1500, 0.002)
F0 = 15.0
A0 = 2000000.0
NSRC_PER_RANK = 2
GRAD_INTERVAL = 8
X_SLICE, Y_SLICE, Z_SLICE = (1400.0, 1300.0, 900.0)


def init():
    """Runtime + distributed setup. Returns is_main."""
    warnings.filterwarnings("ignore", message=".*six grid cells per wavelength.*")
    runtime.set_seed(42)
    runtime.set_device(None)
    runtime.set_dtype("float32")
    runtime.set_logger("ERROR")
    distributed.init(backend=os.environ.get("SWIT_BACKEND"))
    print(
        f"""device={runtime.get_device()}, dtype={runtime.get_dtype()}, rank {distributed.rank()}/{distributed.world_size()}"""
    )
    OUT.mkdir(exist_ok=True)
    return distributed.is_main()


def load_crop(field: str, vintage: str = "Baseline") -> np.ndarray:
    """One cropped, resampled field as ``(z, y, x)``.

    ``vintage`` is ``"Baseline"``, ``"Monitor"``, or ``"Monitor-V1".."V4"``
    (the plume-growth vintages built by ``models/Sleipner``).
    """
    path = MODELS / f"""Sleipner-{field}-{vintage}-{TAG}.npy"""
    if not path.is_file():
        sys.exit(
            f"""missing {path}\n  build it: (cd {MODELS} && python3 download.py && python3 build_sleipner_vp.py --vintages)"""
        )
    a = read_array(path)[X_SL, Y_SL, Z_SL].astype(np.float64)
    a = zoom(a, (2, 2, 1), order=1)[:101, :101]
    nx, ny, nz = a.shape
    a = a.reshape(nx, ny, nz // ZDECIM, ZDECIM).mean(axis=3)
    return np.transpose(a, (2, 1, 0)).astype(np.float32)


def spaces(shape):
    """(physical (vp, ro) space, optimization (vp, ip) space)."""
    nz, ny, nx = shape
    d = (DZ, DY, DX)
    return (
        ModelSpace(n=(nz, ny, nx), d=d, fields=["vp", "ro"]),
        ModelSpace(n=(nz, ny, nx), d=d, fields=["vp", "ip"]),
    )


def water_mask(vp: np.ndarray) -> np.ndarray:
    """Sea water: slow *and* shallow — the depth cap keeps deep shale out."""
    depth = np.arange(vp.shape[0])[:, None, None] * DZ
    return (vp < 1520.0) & (depth < 150.0)


def smooth_start(vp, ro, water):
    """Smoothed model with the known water column restored exactly."""
    vp0 = gaussian_filter(vp, sigma=SMOOTH)
    ro0 = gaussian_filter(ro, sigma=SMOOTH)
    vp0[water], ro0[water] = (vp[water], ro[water])
    return (vp0, ro0)


def to_x(space_opt, vp, ro):
    """Physical (vp, ro) -> optimization variable x = log(vp, ip)."""
    return space_opt.to_tensor(np.log(np.stack([vp, vp * ro])))


def to_phy(space_opt, space_phy, x):
    """x = log(vp, ip) -> solver fields (vp, ro = ip / vp)."""
    return VpIpMap(space_opt, space_phy)(x.exp())


def parameter_map(space_opt, space_phy):
    """The Problem's map: exp, then impedance -> density."""
    return [Log(space_opt).inverse(), VpIpMap(space_opt, space_phy)]


def bounds(space_opt, shape):
    lo = np.log(
        np.stack(
            [
                np.full(shape, VP_MIN, np.float32),
                np.full(shape, VP_MIN * RO_MIN, np.float32),
            ]
        )
    )
    hi = np.log(
        np.stack(
            [
                np.full(shape, VP_MAX, np.float32),
                np.full(shape, VP_MAX * RO_MAX, np.float32),
            ]
        )
    )
    return (space_opt.to_tensor(lo), space_opt.to_tensor(hi))


def acquisition() -> Acquisition:
    ry, rx = np.meshgrid(
        np.arange(250.0, 2251.0, REC_D), np.arange(250.0, 2251.0, REC_D), indexing="ij"
    )
    sy, sx = np.meshgrid(SRC_GRID, SRC_GRID, indexing="ij")
    return Acquisition(
        src_coord=np.column_stack([np.full(sy.size, SRC_Z), sy.ravel(), sx.ravel()]),
        rec_coord=np.column_stack([np.full(ry.size, REC_Z), ry.ravel(), rx.ravel()]),
        nt=NT,
        dt=DT,
        wavelet=ricker(f0=F0, nt=NT, dt=DT, amp0=A0),
        src_comp="pr",
        rec_comp=("pr",),
    )


def propagator(space_phy, acq):
    return AcousticPropagator(
        space_phy,
        acq,
        npml=15,
        f0=F0,
        nsrc_per_rank=NSRC_PER_RANK,
        grad_interval=GRAD_INTERVAL,
    )


def simulate_all(F, m, nsrc):
    """COLLECTIVE. Each rank models its shard; one all-reduce gathers.

    ``simulate()`` ignores ``nsrc_per_rank`` and would otherwise model every
    shot on every rank in one huge call. Problem indexes shots globally, so
    every rank needs the full gather. Single-process: shard = all.
    """
    d = torch.zeros(
        F.range.shape, device=runtime.get_device(), dtype=runtime.get_dtype()
    )
    mine = distributed.shard_shots(nsrc)
    if mine:
        d[:, mine] = F.simulate(m, shot_idxs=mine)
    distributed.all_reduce_(d)
    return d


def precond(space_opt, like, water, z_wb):
    """Water freeze, softened depth ramp, anisotropic smoothing."""
    keep = torch.ones_like(like)
    keep[:, torch.as_tensor(water)] = 0.0
    return (
        preconditioners.mask(space_opt, keep)
        @ preconditioners.depth_scaling(space_opt, power=0.5, z0=z_wb)
        @ preconditioners.smoothing(space_opt, {"z": 10.0, "y": 30.0, "x": 30.0})
    )


def water_base(water) -> float:
    return float((np.count_nonzero(water.any(axis=(1, 2))) - 1) * DZ)


def score_4d(dvp_est, dvp_true, water, label):
    """Print a 4D vp estimate against the truth, scored below the sea floor."""
    sub = ~water
    t = dvp_true.detach().cpu().numpy()[sub]
    e = dvp_est.detach().cpu().numpy()[sub]
    plume = np.abs(t) > 1.0
    print(
        f"""{label}: est {e.min():+.1f} .. {e.max():+.1f} m/s (true {t.min():+.1f} .. {t.max():+.1f})"""
    )
    if plume.any():
        print(
            f"""{" " * len(label)}  in plume {e[plume].mean():+.1f} vs true {t[plume].mean():+.1f} m/s, leakage rms {np.sqrt((e[~plume] ** 2).mean()):.1f} m/s"""
        )


def require(name: str) -> Path:
    """Path to an earlier stage's output, or exit with a hint."""
    path = OUT / name
    if not path.exists():
        sys.exit(f"""missing {path} — run the earlier stage first""")
    return path


def finish():
    """Barrier then teardown, so no rank destroys NCCL while a peer works."""
    distributed.barrier()
    distributed.teardown()
