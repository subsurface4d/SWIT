"""20_inference: compute and save results; use 07_plot_all.py for figures."""

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
os.chdir(Path(__file__).resolve().parent)


from examples.helper.artifacts import (
    save_inversion,
)
import common as C
import numpy as np
import torch
import swit
from swit import minimize

is_main = C.init()
space_phy, space_opt = C.spaces()
M = C.parameter_map(space_opt, space_phy)
c_true = C.true_coefficients(space_opt)
c_init = torch.zeros_like(c_true)
with torch.no_grad():
    m_obs, m_int = (M(c_true), M(c_init))
vmin, vmax = (float(m_obs.min()), float(m_obs.max()))
print(
    f"""{space_opt.shape[-1]} RBF coefficients, +-{C.DC:.0f} m/s -> vp {vmin:.0f}..{vmax:.0f} m/s"""
)
print(
    f"""points/wavelength ~{vmin / (2.5 * C.F0) / C.DX:.1f} | Courant {vmax * C.DT / C.DX:.2f}"""
)
acq = C.acquisition()
F = C.propagator(space_phy, acq)
print(
    f"""{acq.nsrc} shots at z={C.SRC_Z:.0f} m, {acq.rec_coord.shape[0]} receivers in the well at x={C.REC_X:.0f} m, F.range {tuple(F.range.shape)}"""
)
d_syn = C.simulate_all(F, m_obs, acq.nsrc)
cal = C.calibration(d_syn, d_syn.numel())
gen = torch.Generator(device="cpu").manual_seed(C.SEED)
noise = torch.randn(tuple(d_syn.shape), generator=gen) * cal["sigma_noise"]
d_obs = d_syn + noise.to(d_syn)
print(
    f"""sigma_noise = {cal["sigma_noise"]:.3e} ({100 * C.NOISE_LEVEL:.0f}% of peak) | n_data = {cal["n_data"]} -> n_eff = {cal["n_eff"]}"""
)
print(f"""effective likelihood scale sigma = {cal["sigma"]:.3e}""")
if is_main:
    C.save_calibration(cal)
prior = C.prior(space_opt)
prob = swit.Problem(
    F,
    d_obs,
    c_init,
    map=M,
    misfit_fn="L2",
    prior=prior,
    sigma=cal["sigma"],
    label="rbf-vsp",
)
print(f"""log_prob(init) = {float(prob.log_prob(c_init)): .4e}""")
print(f"""log_prob(true) = {float(prob.log_prob(c_true)): .4e}   (should be higher)""")
result = minimize(
    prob,
    c_init,
    method="lbfgs",
    niter_max=100,
    conv=0.0001,
    bounds=(C.PRIOR_LOW, C.PRIOR_HIGH),
    grad_scale=10.0,
    verbose=is_main,
)
save_inversion(
    C.OUT / "fwi", prob, result, m_obs, d_obs, bounds=(C.PRIOR_LOW, C.PRIOR_HIGH)
)
c_map = result.m.detach()
J = result.J_history
with torch.no_grad():
    m_map = M(c_map)
print(
    f"""J: {J[0]:.3e} -> {J[-1]:.3e} ({J[-1] / J[0]:.1%} of start), stop={result.stop_reason}"""
)
if is_main:
    err = (c_map - c_true).cpu().numpy().ravel()
    C.report(
        "map",
        {
            "niter": int(result.niter),
            "stop_reason": result.stop_reason,
            "J_ratio": float(J[-1] / J[0]),
            "coeff_rmse": float(np.sqrt((err**2).mean())),
            "vel_rmse": float((m_map - m_obs).pow(2).mean().sqrt()),
            "log_prob_map": float(prob.log_prob(c_map)),
        },
    )
    swit.io.write(C.OUT / "d_obs.h5", F.range, d_obs, acquisition=acq)
    swit.io.write(C.OUT / "c_true.h5", space_opt, c_true)
    swit.io.write(C.OUT / "c_map.h5", space_opt, c_map)
    swit.io.write(C.OUT / "m_obs.h5", space_phy, m_obs)
    print(
        f"""wrote {C.OUT}/: d_obs.h5, c_true.h5, c_map.h5, m_obs.h5, calibration.json"""
    )
C.finish()
