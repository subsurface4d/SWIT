"""16_surfacewave: compute and save results; use 06_plot_all.py for figures."""

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
os.chdir(Path(__file__).resolve().parent)


from examples.helper.artifacts import (
    save_inversion,
)
import time
import common as C
import numpy as np
import torch
import swit

DEVICE = C.init()
data = C.load("01_data")
space_phy, space_opt = (C.model_space(), C.vs_space())
x0 = torch.log(space_opt.to_tensor(data["vs0"][np.newaxis]))
F = C.propagator(space_phy, C.acquisition())
M = C.log_vs_map()
P = C.precond(space_opt)
prob = swit.Problem(
    F,
    torch.as_tensor(data["d_obs"], device=DEVICE),
    x0,
    misfit_fn=swit.misfits.L2,
    map=M,
    preconditioner=P,
    label="FWI",
)
zone = C.sensitivity_zone(space_phy)
rms = lambda a: float(np.sqrt(np.mean((a - data["vs_true"])[zone] ** 2)))
print(f"""start vs RMS in the sensitivity zone: {rms(data["vs0"]):.1f} m/s""")
t0 = time.perf_counter()
res = swit.minimize(
    prob, method="plbfgs", niter_max=20, bounds=C.LOG_VS_BOUNDS, grad_scale=0.03
)
save_inversion(
    C.OUT / "fwi",
    prob,
    res,
    space_phy.to_tensor(C.stack(data["vs_true"])),
    torch.as_tensor(data["d_obs"], device=DEVICE),
    bounds=C.LOG_VS_BOUNDS,
)
vs = torch.exp(res.m)[0].detach().cpu().numpy()
print(
    f"""{res.niter} iterations, J {res.J_history[0]:.3e} -> {res.J_history[-1]:.3e} ({time.perf_counter() - t0:.1f} s), vs RMS {rms(vs):.1f} m/s"""
)
C.save("04_fwi", vs=vs, J_history=np.asarray(res.J_history))
C.finish()
