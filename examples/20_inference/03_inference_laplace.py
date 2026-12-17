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
print(f"""log_prob(MAP) = {float(prob.log_prob(c_map)): .4e}""")
N_SAMPLES = 1000
JITTER = 1.0 / C.prior_std() ** 2
post = bayes.laplace(
    prob, c_map, n_samples=N_SAMPLES, seed=C.SEED, jitter=JITTER, progress=is_main
)
eig = np.sort(np.asarray(post.metadata["eigenvalues"], dtype=float))[::-1]
cov = np.asarray(post.metadata["covariance"], dtype=float)
std = np.sqrt(np.clip(np.diag(cov), 0.0, None))
mean = C.draws(post).mean(axis=0)
c_true_np, c_map_np = (c_true.cpu().numpy().ravel(), c_map.cpu().numpy().ravel())
n_informed = int((eig > 2.0 * JITTER).sum())
print(
    f"""data-informed directions: {n_informed}/{len(eig)} | eigenvalues {eig.min():.3e} .. {eig.max():.3e}"""
)
payload = {
    "n_informed": n_informed,
    "ndim": len(eig),
    "jitter": float(JITTER),
    "map_grad_norm": float(post.metadata["map_grad_norm"]),
    "mean_std": float(std.mean()),
    "contraction": float(std.mean() / C.prior_std()),
    "coeff_rmse": float(np.sqrt(((mean - c_true_np) ** 2).mean())),
}
hmc = C.load_posterior("hmc")
if hmc is not None:
    h = C.draws(hmc)
    payload["forstner_vs_hmc"] = C.forstner(C.spd(cov), C.spd(np.cov(h.T)))
    payload["std_ratio_vs_hmc"] = float(np.mean(std / h.std(axis=0)))
else:
    print("no posterior_hmc/ yet — run 02_inference_hmc.py for the calibration check")
if is_main:
    C.report("laplace", payload)
    vp = C.to_velocity(C.draws(post), M)
    C.save_posterior(post, "laplace")
    swit.io.write(C.OUT / C.POSTERIORS["laplace"] / "m_mean.h5", space_phy, vp.mean(0).unsqueeze(0))
    swit.io.write(C.OUT / C.POSTERIORS["laplace"] / "m_std.h5", space_phy, vp.std(0).unsqueeze(0))
    print(f"""wrote {C.OUT}/{C.POSTERIORS["laplace"]}/""")
C.finish()
