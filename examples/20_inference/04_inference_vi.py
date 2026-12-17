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
GUIDE = "mvn"
STEPS = 1200
LR = 0.01
N_SAMPLES = 1000
post = bayes.fit(
    prob,
    GUIDE,
    steps=STEPS,
    lr=LR,
    n_samples=N_SAMPLES,
    seed=C.SEED,
    init=c_start,
    progress=is_main,
)
elbo = np.asarray(post.metadata["elbo"], dtype=float)
s = C.draws(post)
mean, std = (s.mean(axis=0), s.std(axis=0))
c_true_np, c_map_np = (c_true.cpu().numpy().ravel(), c_map.cpu().numpy().ravel())
print(f"""negative ELBO: {elbo[0]:.4e} -> {elbo[-1]:.4e} (min {elbo.min():.4e})""")
payload = {
    "guide": GUIDE,
    "steps": STEPS,
    "neg_elbo_last": float(elbo[-1]),
    "mean_std": float(std.mean()),
    "contraction": float(std.mean() / C.prior_std()),
    "coeff_rmse": float(np.sqrt(((mean - c_true_np) ** 2).mean())),
}
cov_vi = C.spd(np.cov(s.T))
refs = {}
for tag in ("hmc", "laplace"):
    ref = C.load_posterior(tag)
    if ref is None:
        print(f"""no posterior_{tag}/ yet — skipping the VI-vs-{tag} comparison""")
        continue
    r = C.draws(ref)
    ref_cov = (
        np.asarray(ref.metadata["covariance"], dtype=float)
        if tag == "laplace"
        else np.cov(r.T)
    )
    refs[tag] = r.std(axis=0)
    payload[f"""forstner_vs_{tag}"""] = C.forstner(cov_vi, C.spd(ref_cov))
    payload[f"""std_ratio_vs_{tag}"""] = float(np.mean(std / refs[tag]))
if is_main:
    C.report("vi", payload)
    vp = C.to_velocity(s, M)
    C.save_posterior(post, "vi")
    swit.io.write(C.OUT / C.POSTERIORS["vi"] / "m_mean.h5", space_phy, vp.mean(0).unsqueeze(0))
    swit.io.write(C.OUT / C.POSTERIORS["vi"] / "m_std.h5", space_phy, vp.std(0).unsqueeze(0))
    print(f"""wrote {C.OUT}/{C.POSTERIORS["vi"]}/""")
C.finish()
