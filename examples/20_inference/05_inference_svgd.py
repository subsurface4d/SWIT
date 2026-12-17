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

is_main = C.init()
space_phy, space_opt, acq, F, M, d_obs, c_true, c_map, prob = C.load_stage01()
c_start = C.clamp_to_prior(c_map)
print(f"""log_prob(MAP) = {float(prob.log_prob(c_start)): .4e}""")
KERNEL = "rbf"
N_PARTICLES = 50
STEPS = 400
LR = 0.02
PARTICLE_INIT = "m0"
JITTER = 75.0
post = bayes.svgd(
    prob,
    KERNEL,
    n_particles=N_PARTICLES,
    steps=STEPS,
    lr=LR,
    seed=C.SEED,
    init=c_start,
    particle_init=PARTICLE_INIT,
    jitter=JITTER,
    progress=is_main,
)
s = C.draws(post)
mean, std = (s.mean(axis=0), s.std(axis=0))
c_true_np, c_map_np = (c_true.cpu().numpy().ravel(), c_map.cpu().numpy().ravel())
n_outside = int(((s < C.PRIOR_LOW) | (s > C.PRIOR_HIGH)).sum())
print(f"""{N_PARTICLES} particles | out-of-box coordinates {n_outside}/{s.size}""")
payload = {
    "kernel": KERNEL,
    "n_particles": N_PARTICLES,
    "n_outside_box": n_outside,
    "mean_std": float(std.mean()),
    "contraction": float(std.mean() / C.prior_std()),
    "coeff_rmse": float(np.sqrt(((mean - c_true_np) ** 2).mean())),
}
refs = {}
for tag in ("hmc", "laplace"):
    ref = C.load_posterior(tag)
    if ref is None:
        print(f"""no posterior_{tag}/ yet — skipping the SVGD-vs-{tag} check""")
        continue
    refs[tag] = C.draws(ref).std(axis=0)
    ratio = std / refs[tag]
    payload[f"""std_ratio_vs_{tag}"""] = float(ratio.mean())
    payload[f"""frac_collapsed_vs_{tag}"""] = float(np.mean(ratio < 0.5))
    if np.mean(ratio < 0.5) > 0.25:
        print(
            f"""  WARNING: variance collapse vs {tag.upper()} — {100 * np.mean(ratio < 0.5):.0f}% of coefficients below half width"""
        )
if is_main:
    C.report("svgd", payload)
    vp = C.to_velocity(s, M)
    C.save_posterior(post, "svgd")
    swit.io.write(C.OUT / C.POSTERIORS["svgd"] / "m_mean.h5", space_phy, vp.mean(0).unsqueeze(0))
    swit.io.write(C.OUT / C.POSTERIORS["svgd"] / "m_std.h5", space_phy, vp.std(0).unsqueeze(0))
    print(f"""wrote {C.OUT}/{C.POSTERIORS["svgd"]}/""")
C.finish()
