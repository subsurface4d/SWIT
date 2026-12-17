"""06_misfit: compute and save results; use 02_plot.py for figures."""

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
from swit.problem.misfits import CC, DD, GC, L1, L2, Envelope, Phase

MISFITS = {
    "L2": L2(),
    "L1": L1(),
    "GC": GC(),
    "CC": CC(),
    "Envelope": Envelope(),
    "Phase": Phase(),
    "DD": DD(),
}
res_mf, m_mf = ({}, {})
print(f"""{"misfit":>10}{"niter":>7}{"ngrad":>7}{"J/J0":>12}{"RMSE":>9}  stop""")
print("-" * 62)
for name, mf in MISFITS.items():
    p = swit.Problem(F, d_obs, m_int, misfit_fn=mf)
    r = swit.minimize(p, method="lbfgs", **mopt)
    save_inversion(out / name, p, r, m_obs, d_obs, bounds=mopt["bounds"])
    res_mf[name], m_mf[name] = (r, r.m.detach())
    print(
        f"""{name:>10}{r.niter:>7d}{r.n_grad_evals:>7d}{r.J_history[-1] / r.J_history[0]:>12.3e}{rmse(r.m, m_obs):>9.1f}  {r.stop_reason}"""
    )
names_mf = list(MISFITS)
