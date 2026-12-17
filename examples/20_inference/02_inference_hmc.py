"""20_inference: compute and save results; use 07_plot_all.py for figures."""

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
os.chdir(Path(__file__).resolve().parent)


import common as C
import numpy as np
import swit
from swit.solver import bayes
from swit.solver.bayes import diagnostics

is_main = C.init()
space_phy, space_opt, acq, F, M, d_obs, c_true, c_map, prob = C.load_stage01()
c_start = C.clamp_to_prior(c_map)
print(f"""log_prob(MAP) = {float(prob.log_prob(c_start)): .4e}""")
METHOD = "hmc"
CHAINS, WARMUP, DRAWS = (1, 400, 300)
NUM_STEPS = 10
STEP_SIZE = 0.005
TARGET_ACCEPT = 0.75
MASS_MATRIX = "diag"
opts = {
    "step_size": STEP_SIZE,
    "mass_matrix": MASS_MATRIX,
    "target_accept_prob": TARGET_ACCEPT,
}
if METHOD == "hmc":
    opts["num_steps"] = NUM_STEPS
post = bayes.sample(
    prob,
    METHOD,
    chains=CHAINS,
    warmup=WARMUP,
    draws=DRAWS,
    seed=C.SEED,
    init=c_start,
    progress=is_main,
    **opts,
)
print(f"""{METHOD.upper()}: samples {tuple(post.samples.shape)}""")
s = C.draws(post)
mean, std = (s.mean(axis=0), s.std(axis=0))
c_true_np, c_map_np = (c_true.cpu().numpy().ravel(), c_map.cpu().numpy().ravel())
payload = {
    "draws": int(s.shape[0]),
    "mean_std": float(std.mean()),
    "contraction": float(std.mean() / C.prior_std()),
    "coeff_rmse": float(np.sqrt(((mean - c_true_np) ** 2).mean())),
}
try:
    summary = diagnostics.summarize(post)
    payload["max_rhat"] = float(summary["r_hat"].max())
    payload["min_ess_bulk"] = float(summary["ess_bulk"].min())
except Exception as exc:
    print(f"""ArviZ diagnostics skipped ({type(exc).__name__}: {exc})""")
if is_main:
    C.report("hmc", payload)
    vp = C.to_velocity(s, M)
    C.save_posterior(post, "hmc")
    swit.io.write(C.OUT / C.POSTERIORS["hmc"] / "m_mean.h5", space_phy, vp.mean(0).unsqueeze(0))
    swit.io.write(C.OUT / C.POSTERIORS["hmc"] / "m_std.h5", space_phy, vp.std(0).unsqueeze(0))
    print(
        f"""wrote {C.OUT}/{C.POSTERIORS["hmc"]}/ (samples.h5, posterior.nc, mean/std maps, metadata.json)"""
    )
C.finish()
