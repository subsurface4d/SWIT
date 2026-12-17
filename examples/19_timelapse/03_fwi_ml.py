import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
os.chdir(Path(__file__).resolve().parent)

import torch

"""19_timelapse: compute and save results; use 05_plot.py for figures."""
from examples.helper.artifacts import (
    save_inversion,
)
import common as C
import swit
from swit import Problem, minimize
from swit.problem.misfits import L2

is_main = C.init()
space_phy, m_obs_bl = swit.io.read(C.require("m_obs_bl.h5"))
_, m_obs_ml = swit.io.read(C.require("m_obs_ml.h5"))
_, d_obs_ml = swit.io.read(C.require("d_obs_ml.h5"))
_, m_fwi_bl = swit.io.read(C.require("m_fwi_bl.h5"))
_, x_bl = swit.io.read(C.require("x_bl_fwi.h5"))
shape = tuple(space_phy.n)
_, space_opt = C.spaces(shape)
water = C.water_mask(m_obs_bl[0].cpu().numpy())
z_wb = C.water_base(water)
lb, ub = C.bounds(space_opt, shape)
acq = C.acquisition()
F = C.propagator(space_phy, acq)
P = C.precond(space_opt, x_bl, water, z_wb)
M = C.parameter_map(space_opt, space_phy)
prob = Problem(F, d_obs_ml, x_bl, misfit_fn=L2, map=M, preconditioner=P)
result = minimize(prob, method="nlcg", niter_max=50, grad_scale=0.05, bounds=(lb, ub))
save_inversion(
    C.OUT / "monitor",
    prob,
    result,
    m_obs_ml,
    d_obs_ml,
    bounds=(lb, ub),
    m_mask=torch.as_tensor(~water).expand_as(x_bl),
)
x_ml = result.m
m_fwi_ml = C.to_phy(space_opt, space_phy, x_ml)
J = result.J_history
print(f"""J: {J[0]:.3e} -> {J[-1]:.3e}  ({J[-1] / J[0]:.1%} of start)""")
d_fwi = C.simulate_all(F, m_fwi_ml, acq.nsrc)
dvp_est = m_fwi_ml[0] - m_fwi_bl[0]
dvp_obs = m_obs_ml[0] - m_obs_bl[0]
if is_main:
    C.score_4d(dvp_est, dvp_obs, water, "sequential")
    swit.io.write(C.OUT / "m_fwi_ml.h5", space_phy, m_fwi_ml)
    swit.io.write(C.OUT / "dm_4d.h5", space_phy, m_fwi_ml - m_fwi_bl)
    print(f"""wrote {C.OUT}/: m_fwi_ml.h5, dm_4d.h5""")
C.finish()
