# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Tutorial 09: Bayesian Inference with `swit.bayes`
#
# **Learning goals**
#
# 1. `Problem.log_prob`: prior + sigma-scaled likelihood — the single
#    differentiable density all samplers consume.
# 2. `bayes.sample` (MCMC/NUTS), `bayes.fit` (SVI, including the IAF
#    normalizing-flow guide), `bayes.svgd` (particles).
# 3. The standardized `Posterior` output, its diagnostics, and
#    `plot_posterior_maps`.
#
# To keep every cell in seconds, we swap the wave equation for a tiny
# *linear* forward operator — `Problem` does not care, and MCMC becomes
# cheap. The identical calls run on the FWI problem of chapter 07 (each
# `log_prob` then costs one wave propagation).
#
# Pyro loads lazily: NUTS/SVI/SVGD need it, while the random-walk
# fallback (`method="rwmh"`) runs without it.

# %%
import importlib.util

import torch

import swit

HAVE_PYRO = importlib.util.find_spec("pyro") is not None
print("pyro available:", HAVE_PYRO)

# %% [markdown]
# ### 1. A tiny problem with a known answer
#
# Recover a 4 x 6 velocity anomaly from *smoothed* observations with
# additive Gaussian noise — linear physics, Gaussian prior and noise, so
# the posterior is Gaussian too and easy to sanity-check.

# %%
torch.manual_seed(0)
space = swit.ModelSpace(n=(4, 6), d=(10.0, 10.0), fields=["vp"])
F = swit.operators.GaussianSmoother(space, sigma=7.5)

m_true = space.full(2000.0)
m_true[:, 1:3, 2:4] += 150.0
sigma_noise = 5.0
d_obs = F.simulate(m_true) + sigma_noise * torch.randn(F.range.shape)

prob = swit.Problem(
    F,
    d_obs,
    m0=space.full(2000.0),
    prior=swit.priors.gaussian(space, mean=2000.0, std=100.0),
    sigma=sigma_noise,  # log_lik = -J_data / (2 sigma^2)
)
print("log_prob(m0):", float(prob.log_prob(prob.m0)))

# %% [markdown]
# ### 2. MCMC: `bayes.sample`
#
# PyMC-style verbs: `sample` returns a `Posterior` with samples shaped
# `(chains, draws, *model_shape)`. `temperature=` tempers the likelihood
# for harder problems.

# %%
method = "nuts" if HAVE_PYRO else "rwmh"
post = swit.bayes.sample(prob, method, chains=2, warmup=100, draws=200, seed=0)
print(post.kind, tuple(post.samples.shape), "| pooled draws:", post.n_draws)

# %%
fig = swit.viewer.plot_posterior_maps(post.mean(), post.std(), space)
fig

# %% [markdown]
# The uncertainty concentrates where the smoothing kernel destroyed
# information — exactly what a posterior should report.

# %%
# Marginal of one cell inside vs outside the anomaly.
fig = swit.viewer.hist(
    post.draws[:, 0, 2, 3],
    compare=post.draws[:, 0, 0, 0],
    titles="posterior marginals: anomaly vs background",
)
fig

# %% [markdown]
# ### 3. Variational inference: `bayes.fit`
#
# `guide` picks the family: mean-field `"normal"`, full-rank `"mvn"`,
# `"lowrank"`, or the **normalizing-flow** guide `"iaf"` (inverse
# autoregressive flow — the neural-transport option).

# %%
if HAVE_PYRO:
    post_vi = swit.bayes.fit(prob, guide="normal", steps=500, n_samples=500, seed=0)
    print(post_vi.kind, tuple(post_vi.samples.shape))
    print("final ELBO:", post_vi.metadata["elbo"][-1])

    post_iaf = swit.bayes.fit(prob, guide="iaf", steps=500, n_samples=500, seed=0)
    print("IAF flow guide:", tuple(post_iaf.samples.shape))
else:
    print("skipping SVI (pyro-ppl not importable)")

# %% [markdown]
# ### 4. SVGD: particle-based inference
#
# `bayes.svgd` moves `n_particles` jointly (RBF or IMQ kernel,
# median-heuristic bandwidth) and returns `kind="svgd"` samples of shape
# `(particles, *model_shape)`.

# %%
if HAVE_PYRO:
    post_svgd = swit.bayes.svgd(prob, kernel="rbf", n_particles=16, steps=200, seed=0)
    print(post_svgd.kind, tuple(post_svgd.samples.shape))
else:
    print("skipping SVGD (pyro-ppl not importable)")

# %% [markdown]
# ### 5. The Posterior output and diagnostics
#
# Every method returns the same `Posterior`: samples + metadata + model
# space, with reductions (`mean/std/quantile`), ArviZ-backed convergence
# diagnostics, and `save(dir)` writing the standardized `posterior/` directory
# (what the `uncertainty` task writes as `outputs/posterior<tag>/`).

# %%
q10, q90 = post.quantile((0.1, 0.9))
print(
    "80% interval width at anomaly cell:",
    float(q10[0, 1, 2] - 2000.0),
    "to",
    float(q90[0, 1, 2] - 2000.0),
)

try:
    from swit.solver.bayes import diagnostics

    print(diagnostics.summarize(post).head())  # r-hat, ESS, ...
    maps = diagnostics.summary_maps(post)  # model-shaped tensors
    print("summary maps:", sorted(maps))
except ImportError as err:
    print("diagnostics need arviz:", err)

# %% [markdown]
# ```python
# post.save("results/toy/posterior")     # -> netcdf + summary maps + json
# ```
#
# **Next:** chapter 10 shows the second face of the dual API — the same
# inversions from YAML and the `swit` CLI.
