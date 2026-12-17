"""02_api: compute and save results; use 02_plot.py for figures."""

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
from scipy.ndimage import gaussian_filter
from swit import Acquisition, ModelSpace, Problem, io, minimize, runtime
from swit.problem.misfits import L2
from swit.physics import ScalarPropagator
from swit.signals.wavelets import ricker

runtime.set_seed(42)
runtime.set_device(None)
runtime.set_dtype("float32")
runtime.set_logger("INFO")
print(f"""device={runtime.get_device()}, dtype={runtime.get_dtype()}""")
MODEL_NPY = Path("../models/Marmousi2/Marmousi-Vp-1361x281-12.5m.npy")
NZ, NX, DH = (141, 240, 25.0)
WATER_VP, WATER_DEPTH = (1500.0, 450.0)
NSRC, SRC_X0, SRC_DX, SRC_Z = (12, 400.0, 500.0, 25.0)
NREC, REC_X0, REC_DX, REC_Z = (120, 25.0, 50.0, 25.0)
NT, DT = (3000, 0.002)
F0, A0 = (4.0, 100.0)
SMOOTH_M = 400.0
VP_MIN, VP_MAX = (1000.0, 4800.0)
space = ModelSpace(n=(NZ, NX), d=(DH, DH), fields=["vp"])
vp = read_array(MODEL_NPY)
m_obs_np = np.ascontiguousarray(vp[::2, ::2].T, dtype=np.float32)[:, :NX]
m_int_np = gaussian_filter(m_obs_np, sigma=SMOOTH_M / DH).astype(np.float32)
n_water = int(WATER_DEPTH / DH)
m_int_np[:n_water] = WATER_VP
m_obs_np = m_obs_np[np.newaxis]
m_int_np = m_int_np[np.newaxis]
m_obs = space.to_tensor(m_obs_np)
m_int = space.to_tensor(m_int_np)
acq = Acquisition.regular_2d(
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
F = ScalarPropagator(space, acq, npml=20, f0=F0, tasks_parallel=6)
d_obs = F.simulate(m_obs)
print(f"""d_obs {tuple(d_obs.shape)}  # (ncomp, nsrc, nrec, nt)""")
prob = Problem(F, d_obs, m_int, misfit_fn=L2)
result = minimize(
    prob,
    method="lbfgs",
    niter_max=10,
    grad_scale=40.0,
    lbfgs_memory=5,
    bounds=(VP_MIN, VP_MAX),
)
save_inversion(Path("outputs"), prob, result, m_obs, d_obs, bounds=(VP_MIN, VP_MAX))
m_fwi = result.m
print(
    f"""converged={result.success} niter={result.niter} J: {result.J_history[0]:.3e} -> {result.J_history[-1]:.3e}"""
)
d_fwi = F.simulate(m_fwi)
out = Path("outputs")
out.mkdir(exist_ok=True)
io.write(out / "m_fwi.h5", space, m_fwi)
print(f"""wrote {out}/m_fwi.h5""")
