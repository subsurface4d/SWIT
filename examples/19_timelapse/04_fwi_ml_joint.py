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
from swit import JointProblem, ModelSpace, Problem, minimize
from swit.operators import Restriction
from swit.problem.misfits import L2

is_main = C.init()
space_phy, m_obs_bl = swit.io.read(C.require("m_obs_bl.h5"))
_, m_obs_ml = swit.io.read(C.require("m_obs_ml.h5"))
_, d_obs_bl = swit.io.read(C.require("d_obs_bl.h5"))
_, d_obs_ml = swit.io.read(C.require("d_obs_ml.h5"))
_, x_bl = swit.io.read(C.require("x_bl_fwi.h5"))
_, dm_seq = swit.io.read(C.require("dm_4d.h5"))
shape = tuple(space_phy.n)
_, space_base = C.spaces(shape)
water = C.water_mask(m_obs_bl[0].cpu().numpy())
z_wb = C.water_base(water)
lb, ub = C.bounds(space_base, shape)
acq = C.acquisition()
F = C.propagator(space_phy, acq)
space_opt = ModelSpace(n=shape, d=(C.DZ, C.DY, C.DX), fields=["vp", "ip", "dvp", "dip"])
take_x = Restriction(space_opt, [0, 1], axis="field")
take_dx = Restriction(space_opt, [2, 3], axis="field")
sel_ml = take_x + take_dx
x0 = torch.cat([x_bl, torch.zeros_like(x_bl)], dim=0)
span = ub - lb
bounds = (torch.cat([lb, -span]), torch.cat([ub, span]))
P = C.precond(space_opt, x0, water, z_wb)
M_bl = [take_x, *C.parameter_map(space_base, space_phy)]
M_ml = [sel_ml, *C.parameter_map(space_base, space_phy)]
p_bl = Problem(F, d_obs_bl, x0, misfit_fn=L2, preconditioner=P, label="baseline", map=M_bl)
p_ml = Problem(F, d_obs_ml, x0, misfit_fn=L2, label="monitor", map=M_ml)
joint = JointProblem([p_bl, p_ml])
result = minimize(
    joint, x0, method="nlcg", niter_max=50, grad_scale=0.05, bounds=bounds
)
save_inversion(
    C.OUT / "joint_baseline",
    p_bl,
    result,
    m_obs_bl,
    d_obs_bl,
    bounds=bounds,
    m_mask=torch.as_tensor(~water).expand_as(x0),
)
save_inversion(
    C.OUT / "joint_monitor",
    p_ml,
    result,
    m_obs_ml,
    d_obs_ml,
    bounds=bounds,
    m_mask=torch.as_tensor(~water).expand_as(x0),
)
x = result.m
m_fwi_bl_joint = C.to_phy(space_base, space_phy, take_x(x))
m_fwi_ml_joint = C.to_phy(space_base, space_phy, sel_ml(x))
J = result.J_history
print(f"""J: {J[0]:.3e} -> {J[-1]:.3e}  ({J[-1] / J[0]:.1%} of start)""")
d_fwi = C.simulate_all(F, m_fwi_ml_joint, acq.nsrc)
dvp_joint = m_fwi_ml_joint[0] - m_fwi_bl_joint[0]
dvp_obs = m_obs_ml[0] - m_obs_bl[0]
if is_main:
    C.score_4d(dvp_joint, dvp_obs, water, "joint")
    C.score_4d(dm_seq[0], dvp_obs, water, "sequential (03)")
    swit.io.write(C.OUT / "m_fwi_joint_bl.h5", space_phy, m_fwi_bl_joint)
    swit.io.write(C.OUT / "m_fwi_joint_ml.h5", space_phy, m_fwi_ml_joint)
    swit.io.write(C.OUT / "dm_4d_joint.h5", space_phy, m_fwi_ml_joint - m_fwi_bl_joint)
    print(f"""wrote {C.OUT}/: m_fwi_joint_bl.h5, m_fwi_joint_ml.h5, dm_4d_joint.h5""")
C.finish()
