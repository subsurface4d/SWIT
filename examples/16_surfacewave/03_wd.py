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
from swit.problem.preprocessors import DispersionExtractor

DEVICE = C.init()
data = C.load("01_data")
d_obs = torch.as_tensor(data["d_obs"], device=DEVICE)
space_phy, space_opt = (C.model_space(), C.vs_space())
acq = C.acquisition()
x0 = torch.log(space_opt.to_tensor(data["vs0"][np.newaxis]))
ext = DispersionExtractor.from_acquisition(
    acq, **C.BAND, **C.SCAN, **C.APERTURE, beta=50.0
)
F = C.propagator(space_phy, acq)
M = C.log_vs_map()
P = C.precond(space_opt)
prob = swit.Problem(
    F,
    d_obs,
    x0,
    map=M,
    preprocessor=ext,
    preconditioner=P,
    label="wave-equation dispersion",
)
t0 = time.perf_counter()
res = swit.minimize(
    prob, method="plbfgs", niter_max=20, bounds=C.LOG_VS_BOUNDS, grad_scale=0.03
)
save_inversion(
    C.OUT / "wd",
    prob,
    res,
    space_phy.to_tensor(C.stack(data["vs_true"])),
    d_obs,
    bounds=C.LOG_VS_BOUNDS,
)
print(
    f"""{res.niter} iterations, J {res.J_history[0]:.3e} -> {res.J_history[-1]:.3e} ({time.perf_counter() - t0:.1f} s, {res.stop_reason})"""
)
vs = torch.exp(res.m)[0].detach().cpu().numpy()
zone = C.sensitivity_zone(space_phy)
rms = lambda a: float(np.sqrt(np.mean((a - data["vs_true"])[zone] ** 2)))
print(
    f"""vs RMS in the sensitivity zone: start {rms(data["vs0"]):.1f} -> {rms(vs):.1f}"""
)
C.save(
    "03_wd",
    vs=vs,
    J_history=np.asarray(res.J_history),
    f=ext.f.cpu().numpy(),
    c_obs=ext(d_obs).cpu().numpy(),
)
C.finish()
