"""08_preconditioner: compute and save results; use 02_plot.py for figures."""

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
os.chdir(Path(__file__).resolve().parent)


from examples.helper.artifacts import (
    read_array,
    save_inversion,
)
import numpy as np
import swit
import torch
from swit.core import runtime

runtime.set_dtype("float32")
runtime.set_device()
runtime.set_seed(0)
device, dtype = (runtime.get_device(), runtime.get_dtype())
print(
    f"""swit {swit.__version__} | torch {torch.__version__} | dtype {dtype} | device {device}"""
)

out = Path("outputs")
out.mkdir(exist_ok=True)
from scipy.ndimage import gaussian_filter
from swit.signals.wavelets import ricker

MODEL_NPY = Path("../models/Marmousi2/Marmousi-Vp-1361x281-12.5m.npy")
NZ, NX, DH = (141, 240, 25.0)
WATER_VP, WATER_DEPTH = (1500.0, 450.0)
NSRC, SRC_X0, SRC_DX, SRC_Z = (12, 400.0, 500.0, 25.0)
NREC, REC_X0, REC_DX, REC_Z = (120, 25.0, 50.0, 25.0)
NT, DT = (3000, 0.002)
F0, A0 = (4.0, 100.0)
SMOOTH_M = 400.0
VP_MIN, VP_MAX = (1000.0, 4800.0)
space = swit.ModelSpace(n=(NZ, NX), d=(DH, DH), fields=["vp"])
vp = read_array(MODEL_NPY)
m_obs_np = np.ascontiguousarray(vp[::2, ::2].T, dtype=np.float32)[:, :NX]
m_int_np = gaussian_filter(m_obs_np, sigma=SMOOTH_M / DH).astype(np.float32)
n_water = int(WATER_DEPTH / DH)
m_int_np[:n_water] = WATER_VP
m_obs = space.to_tensor(m_obs_np[np.newaxis])
m_int = space.to_tensor(m_int_np[np.newaxis])
acq = swit.Acquisition.regular_2d(
    nsrc=NSRC,
    src_x0=SRC_X0,
    src_dx=SRC_DX,
    src_z=SRC_Z,
    nrec=NREC,
    rec_x0=REC_X0,
    rec_dx=REC_DX,
    rec_z=REC_Z,
    nt=NT,
    dt=DT,
    wavelet=ricker(f0=F0, nt=NT, dt=DT, amp0=A0),
)
F = swit.physics.ScalarPropagator(space, acq, npml=20, f0=F0, tasks_parallel=6)
d_obs = F.simulate(m_obs)


def rmse(a, b):
    return float(((a - b) ** 2).mean().sqrt())


mopt = dict(niter_max=20, grad_scale=40.0, bounds=(VP_MIN, VP_MAX))
clim = (1500.0, 4700.0)
amp = float((m_obs - m_int).abs().max())
print("d_obs", tuple(d_obs.shape))
Zg, Xg = np.meshgrid(np.arange(NZ) * DH, np.arange(NX) * DH, indexing="ij")
prob = swit.Problem(F, d_obs, m_int, misfit_fn=swit.misfits.L2)
pc = swit.preconditioners


def ramp(u):
    u = np.clip(u, 0.0, 1.0)
    return u * u * (3.0 - 2.0 * u)


m_z = ramp((Zg - WATER_DEPTH) / 100.0)
m_x = ramp(Xg / 100.0) * ramp((NX * DH - Xg) / 100.0)
keep = (m_x * m_z).astype(np.float32)
r0 = DH
E_src = sum(
    (1.0 / np.maximum(np.hypot(Zg - sz, Xg - sx), r0) for sz, sx in acq.src_coord)
)
E_rec = sum(
    (1.0 / np.maximum(np.hypot(Zg - rz, Xg - rx), r0) for rz, rx in acq.rec_coord)
)
E = (E_src * E_rec).astype(np.float32)
E = E / E[keep > 0.5].max()
PC_POWER, PC_SIGMA = (0.5, 40.0)
W = pc.illumination(space, E[None], power=PC_POWER, eps=1e-06) @ pc.mask(
    space, keep[None]
)
P = W @ pc.smoothing(space, PC_SIGMA) @ W
live = keep > 0.5
w_live = 1.0 / E[live] ** PC_POWER
print(f"""frozen cells (keep < 0.01): {(keep < 0.01).mean():.1%}""")
print(
    f"""illumination correction inside the aperture: {w_live.max() / w_live.min():.2f}x  (power={PC_POWER})"""
)
_, g_raw = prob.value_and_grad(m_int, include_reg=False, preconditioned=False)
g_pre = P(g_raw)
unit = lambda g: g / g.abs().max()
PRECOND_RUNS = [
    ("sd", None),
    ("sd", P),
    ("nlcg", None),
    ("nlcg", P),
    ("lbfgs", None),
    ("plbfgs", P),
    ("trn", None),
    ("ptrn", P),
]
res_pc, m_pc = ({}, {})
print(f"""{"run":>10}{"niter":>7}{"ngrad":>7}{"J/J0":>12}{"RMSE":>9}  stop""")
print("-" * 62)
for method, pre in PRECOND_RUNS:
    label = f"""{method}+P""" if pre is not None else method
    p = swit.Problem(F, d_obs, m_int, misfit_fn=swit.misfits.L2)
    r = swit.minimize(p, method=method, precond=pre, **mopt)
    save_inversion(
        out / label,
        p,
        r,
        m_obs,
        d_obs,
        bounds=mopt["bounds"],
        m_mask=keep[None] if pre is not None else None,
    )
    res_pc[label], m_pc[label] = (r, r.m.detach())
    print(
        f"""{label:>10}{r.niter:>7d}{r.n_grad_evals:>7d}{r.J_history[-1] / r.J_history[0]:>12.3e}{rmse(r.m, m_obs):>9.1f}  {r.stop_reason}"""
    )
names_pc = list(res_pc)
