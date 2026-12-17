"""15_traveltime: compute and save results; use 05_plot_all.py for figures."""

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
os.chdir(Path(__file__).resolve().parent)


from examples.helper.artifacts import (
    write_bundle,
    save_inversion,
)
import time
import common as C
import numpy as np
import torch
import swit
from swit.physics.eikonal import EikonalPropagator

DEVICE = C.init()
data = C.require("01_data")
d_obs = torch.as_tensor(data["d_obs"], device=DEVICE)
m_obs = torch.as_tensor(data["m_obs"], device=DEVICE)
m_int = torch.as_tensor(data["m_int"], device=DEVICE)
space = C.model_space()
F = EikonalPropagator(space, C.acquisition())
keep = C.water_mask(space)
illum = torch.as_tensor(C.illuminated_zone(space), device=DEVICE)


def score(m: torch.Tensor) -> str:
    rms_t = float((F.simulate(m) - d_obs).pow(2).mean().sqrt()) * 1000.0
    rms_m = float((m - m_obs)[illum].pow(2).mean().sqrt())
    return f"""traveltime RMS {rms_t:7.1f} ms | illuminated vp RMS {rms_m:6.1f} m/s"""


print("start:     ", score(m_int))
SIGMA_ZX, NITER = ([1500.0, 4000.0], 24)
t0 = time.perf_counter()
P = swit.preconditioners.mask(space, keep) @ swit.preconditioners.smoothing(
    space, SIGMA_ZX
)
prob = swit.Problem(
    F,
    d_obs,
    m_int,
    misfit_fn=swit.misfits.L2,
    preconditioner=P,
    nsrc_per_batch=25,
    label=f"""tomography sigma={SIGMA_ZX}""",
)
res = swit.minimize(
    prob, method="lbfgs", niter_max=NITER, bounds=(1490.0, 8700.0), verbose=True
)
save_inversion(
    C.OUT / "tomography", prob, res, m_obs, d_obs, bounds=(1490.0, 8700.0), m_mask=keep
)
m = res.m
print(
    f"""sigma {SIGMA_ZX}: {res.niter} its, J {res.J_history[0]:.2e} -> {res.J_history[-1]:.2e} ({time.perf_counter() - t0:.0f} s)"""
)
print("           ", score(m))
if C.is_main():
    write_bundle(
        C.OUT / "02_tomo",
        m=m.detach().cpu().numpy(),
        J_history=np.asarray(res.J_history),
    )
    print(f"""wrote {C.OUT}/02_tomo""")
C.finish()
