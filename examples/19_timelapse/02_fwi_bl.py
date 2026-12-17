"""19_timelapse: compute and save results; use 05_plot.py for figures."""

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
os.chdir(Path(__file__).resolve().parent)


from examples.helper.artifacts import (
    save_inversion,
)
import common as C
import torch
import swit
from swit import Problem, minimize
from swit.problem.misfits import L2

is_main = C.init()
space_phy, m_obs_bl = swit.io.read(C.require("m_obs_bl.h5"))
_, m_int = swit.io.read(C.require("m_int.h5"))
_, d_obs_bl = swit.io.read(C.require("d_obs_bl.h5"))
shape = tuple(space_phy.n)
_, space_opt = C.spaces(shape)
vp_bl = m_obs_bl[0].cpu().numpy()
water = C.water_mask(vp_bl)
z_wb = C.water_base(water)
x_obs = C.to_x(space_opt, vp_bl, m_obs_bl[1].cpu().numpy())
x0 = C.to_x(space_opt, m_int[0].cpu().numpy(), m_int[1].cpu().numpy())
lb, ub = C.bounds(space_opt, shape)
acq = C.acquisition()
F = C.propagator(space_phy, acq)
P = C.precond(space_opt, x0, water, z_wb)
M = C.parameter_map(space_opt, space_phy)
prob = Problem(F, d_obs_bl, x0, misfit_fn=L2, map=M, preconditioner=P)
result = minimize(prob, method="nlcg", niter_max=50, grad_scale=0.05, bounds=(lb, ub))
save_inversion(
    C.OUT / "baseline",
    prob,
    result,
    m_obs_bl,
    d_obs_bl,
    bounds=(lb, ub),
    m_mask=torch.as_tensor(~water).expand_as(x0),
)
x_bl = result.m
m_fwi_bl = C.to_phy(space_opt, space_phy, x_bl)
J = result.J_history
print(f"""J: {J[0]:.3e} -> {J[-1]:.3e}  ({J[-1] / J[0]:.1%} of start)""")
d_fwi = C.simulate_all(F, m_fwi_bl, acq.nsrc)
if is_main:
    sub = ~water
    for i, (name, unit) in enumerate((("vp", "m/s"), ("ro", "kg/m3"))):
        e0 = (m_int[i] - m_obs_bl[i])[sub].abs().mean()
        e1 = (m_fwi_bl[i] - m_obs_bl[i])[sub].abs().mean()
        print(f"""mean |{name} error| below the water: {e0:.1f} -> {e1:.1f} {unit}""")
    swit.io.write(C.OUT / "m_fwi_bl.h5", space_phy, m_fwi_bl)
    swit.io.write(C.OUT / "x_bl_fwi.h5", space_opt, x_bl)
    print(f"""wrote {C.OUT}/: m_fwi_bl.h5, x_bl_fwi.h5""")
C.finish()
