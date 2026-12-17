"""13_das_elastic: compute and save results; use 02_plot.py for figures."""

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
os.chdir(Path(__file__).resolve().parent)


from examples.helper.artifacts import (
    read_array,
    save_inversion,
)
import warnings
import numpy as np
import torch
from scipy.ndimage import gaussian_filter
import swit
from swit.core import distributed
from swit.models import VpVsIpMap
from swit.operators import Affine, Log
from swit.physics import ElasticPropagator, FiberCableGeometry
from swit.problem import preconditioners
from swit.signals import wavelets

warnings.filterwarnings("ignore", message=".*six grid cells per wavelength.*")
swit.runtime.set_seed(42)
swit.runtime.set_device(None)
swit.runtime.set_dtype("float32")
distributed.init(backend=os.environ.get("SWIT_BACKEND"))
print(
    f"""device={swit.runtime.get_device()}, dtype={swit.runtime.get_dtype()}, rank {distributed.rank()}/{distributed.world_size()}"""
)
HERE = Path(__file__).resolve().parent
out = HERE / "outputs"
out.mkdir(exist_ok=True)
CMAP = "Turbo"
MODEL_DIR = HERE / "../models/Marmousi2"
NZ, NX, DH = (201, 481, 12.5)
IX0 = 0
SMOOTH_M = 100.0
space_phy = swit.ModelSpace(n=(NZ, NX), d=(DH, DH), fields=["vp", "vs", "ro"])
fields = []
for name in ("Vp", "Vs", "Ro"):
    f = read_array(MODEL_DIR / f"""Marmousi-{name}-1361x281-12.5m.npy""")
    crop = f[IX0 : IX0 + NX, :NZ].T
    fields.append(np.ascontiguousarray(crop, dtype=np.float32))
vp, vs, ro = fields
water = vs < 1.0
Z_WB = float((np.count_nonzero(water.any(axis=1)) - 1) * DH)
m_obs = space_phy.to_tensor(np.stack([vp, vs, ro]))
solid = (~water).astype(np.float64)
den = np.maximum(gaussian_filter(solid, sigma=SMOOTH_M / DH), 1e-06)


def smooth_solid(f):
    num = gaussian_filter(f * solid, sigma=SMOOTH_M / DH)
    return np.where(water, f, num / den).astype(np.float32)


vp0, vs0, ro0 = (smooth_solid(f) for f in (vp, vs, ro))
m_int = space_phy.to_tensor(np.stack([vp0, vs0, ro0]))
WL = 1.0
space_opt = swit.ModelSpace(n=(NZ, NX), d=(DH, DH), fields=["vp", "vs", "ip"])
C_np = np.array([0.0, WL, 0.0], np.float32)[:, None, None]
C = space_opt.to_tensor(np.broadcast_to(C_np, (3, NZ, NX)).copy())
to_x = lambda a, b, c: space_opt.to_tensor(np.log(np.stack([a, b + WL, a * c])))
x_true = to_x(vp, vs, ro)
x0 = to_x(vp0, vs0, ro0)
lb = space_opt.to_tensor(
    np.log(np.stack([np.full((NZ, NX), v) for v in (900.0, 0.0, 1000000.0)]) + C_np)
)
ub = space_opt.to_tensor(
    np.log(
        np.stack([np.full((NZ, NX), v) for v in (5000.0, 3000.0, 14000000.0)]) + C_np
    )
)
print(f"""model {NZ}x{NX} @ {DH} m — Marmousi2 left, marine (seabed <= {Z_WB:.0f} m)""")
NSRC, SRC_Z = (60, 12.5)
WELL_X = 3000.0
z_bend = np.linspace(1600.0, 2400.0, 33)
x_bend = WELL_X + 1000.0 * ((z_bend - 1600.0) / 800.0) ** 2
FIB_TRAJ = np.vstack([[[600.0, WELL_X]], np.column_stack([z_bend, x_bend])])
CHANN_LEN, CHANN_NUM, GAUGE_LEN = (25.0, 85, 50.0)
NT, DT = (1750, 0.002)
NSRC_PER_RANK = 15
F0, A0 = (5.0, 10000000000.0)
cable = FiberCableGeometry(
    FIB_TRAJ, chann_len=CHANN_LEN, chann_num=CHANN_NUM, gauge_len=GAUGE_LEN, order="zyx"
)
src_x = np.linspace(125.0, 5875.0, NSRC)
acq = swit.Acquisition(
    src_coord=np.column_stack([np.full(NSRC, SRC_Z), src_x]),
    rec_coord=cable.query_rec_loc(),
    nt=NT,
    dt=DT,
    wavelet=wavelets.ricker(f0=F0, nt=NT, dt=DT, amp0=A0),
    src_comp="pr",
    rec_comp=("vz", "vx"),
    fiber_cable=cable,
)
print(
    f"""{NSRC} marine shots -> {cable.nchann} DAS channels (fiber {FIB_TRAJ[0, 0]:.0f}-{FIB_TRAJ[-1, 0]:.0f} m, deviated TD)"""
)
G = ElasticPropagator(
    space_phy, acq, npml=20, f0=F0, nsrc_per_rank=NSRC_PER_RANK, grad_interval=8
)
d_obs = torch.zeros(
    G.range.shape, device=swit.runtime.get_device(), dtype=swit.runtime.get_dtype()
)
my_shots = distributed.shard_shots(NSRC)
if my_shots:
    d_obs[:, my_shots] = G.simulate(
        m_obs, shot_idxs=my_shots, nsrc_per_batch=NSRC_PER_RANK
    )
distributed.all_reduce_(d_obs)
print(f"""d_obs {tuple(d_obs.shape)}, max |strain rate| = {d_obs.abs().max():.3e}""")
keep = np.ones((3, NZ, NX), np.float32)
keep[:, water] = 0.0
P = (
    preconditioners.mask(space_opt, space_opt.to_tensor(keep))
    @ preconditioners.depth_scaling(space_opt, power=0.5, z0=Z_WB)
    @ preconditioners.smoothing(space_opt, {"z": 15.0, "x": 100.0})
)
M = [
    Log(space_opt).inverse(),
    Affine(space_opt, shift=-C),
    VpVsIpMap(space_opt, space_phy),
]
prob = swit.Problem(
    G, d_obs, x0, misfit_fn=swit.misfits.L2, map=M, preconditioner=P, label="vsp"
)
result = swit.minimize(
    prob,
    method="plbfgs",
    bounds=(lb, ub),
    niter_max=100,
    grad_scale=0.03,
    lbfgs_memory=5,
)
save_inversion(out, prob, result, m_obs, d_obs, bounds=(lb, ub), m_mask=keep)
x_fwi = result.m
J = result.J_history
print(
    f"""converged={result.success} niter={result.niter}  J: {J[0]:.3e} -> {J[-1]:.3e}"""
)
if distributed.is_main():
    models_x = {"true": x_true, "initial": x0, "FWI": x_fwi}
    sub = ~water
    for i, name in enumerate(space_opt.fields):
        e0 = float((x0 - x_true)[i].cpu().numpy()[sub].std())
        e1 = float((x_fwi - x_true)[i].cpu().numpy()[sub].std())
        print(f"""{name} log-error std below seabed: {e0:.4g} -> {e1:.4g}""")
    FIELD_LABELS = {"vp": "vp (m/s)", "vs": "vs (m/s)", "ip": "Ip (kg/m2s)"}
    for r, fname in enumerate(space_opt.fields):
        row_vals = [(x.exp() - C)[r].cpu().numpy() for x in models_x.values()]
        zmin = min((v.min() for v in row_vals))
        zmax = max((v.max() for v in row_vals))
    m_fwi = VpVsIpMap(space_opt, space_phy)(x_fwi.exp() - C)
    d_fwi = G.simulate(m_fwi)
    swit.io.write(out / "m_fwi.h5", space_phy, m_fwi)
distributed.barrier()
distributed.teardown()
