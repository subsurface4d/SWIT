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
# # Tutorial 06: Assembling the Inverse Problem
#
# **Learning goals**
#
# 1. Misfits (`L2`, `L1`, `GC`, `CC`, `GSOT`) and why correlation-based
#    ones resist cycle skipping.
# 2. Regularizers built on catalog operators (`Tikhonov`, `TotalVariation`).
# 3. In-loop preprocessors (`TraceWeighter`, `Envelope`) — the
#    differentiable exception to off-loop signals.
# 4. Priors and the MAP/Bayesian view.
# 5. The `Problem` evaluation API: `simulate` / `value` /
#    `value_and_grad` — and the one-tape rule: gradients build
#    exactly one autograd graph per evaluation.
# 6. `JointProblem` vs `VStack`: where operator structure ends and
#    problem structure begins.

# %%
import numpy as np
import torch

import swit
from tutorials.helper import toy_acquisition_2d, toy_model_2d

# %% [markdown]
# ### 1. Misfits and cycle skipping
#
# A misfit is a callable `misfit(d_syn, d_obs, mask=None) -> 0-dim
# tensor`, shape-agnostic over `(..., nt)` and masking dead traces
# automatically. `L2` compares samples; when the synthetic is more than
# half a period late, its landscape turns multimodal — the classic
# cycle-skipping trap. Global correlation (`GC`) and cross-correlation
# traveltime (`CC`) stay informative far beyond that.

# %%
from swit.problem import CC, GC, L2

nt, dt, f0 = 400, 0.002, 12.0
t = np.arange(nt) * dt
a = (np.pi * f0) ** 2


def trace(t0):
    tau = t - t0
    return torch.as_tensor(
        ((1 - 2 * a * tau**2) * np.exp(-a * tau**2))[None], dtype=torch.float32
    )


d_ref = trace(0.35)
shifts = np.linspace(-0.12, 0.12, 61)
curves = {name: [] for name in ("L2", "GC", "CC")}
for s in shifts:
    d_shift = trace(0.35 + s)
    curves["L2"].append(float(L2()(d_shift, d_ref)))
    curves["GC"].append(float(GC()(d_shift, d_ref)))
    curves["CC"].append(float(CC()(d_shift, d_ref)))

fig = swit.viewer.line(
    [np.array(c) / max(c) for c in curves.values()],
    x=shifts * 1000.0,
    labels=list(curves),
    titles="normalized misfit vs time shift (ms): L2 is multimodal",
)
fig

# %% [markdown]
# ### 2. Regularizers: penalties built from catalog operators
#
# `Tikhonov(space, order=k)` uses `Identity`/`Gradient`/`Laplacian` from
# the operator catalog; `TotalVariation` promotes blocky models. Each is a callable
# `R(m)` bound to a declared evaluation space — by default the *physical*
# model, even when you optimize reduced parameters through a map (so total variation
# is never applied to DCT coefficients).

# %%
space, m_true, m_init = toy_model_2d()
R_smooth = swit.regularizers.Tikhonov(space, order=2)
R_tv = swit.regularizers.TotalVariation(space)
print(
    "Tikhonov(m_true):",
    float(R_smooth(m_true)),
    "| TotalVariation(m_true):",
    float(R_tv(m_true)),
)

# %% [markdown]
# ### 3. In-loop preprocessors
#
# Preprocessors are differentiable `DataSpace -> DataSpace` operators
# applied to *both* misfit sides — e.g. `TraceWeighter` (chapter 04's
# weights), `TraceNormalizer`, `EnvelopeTransform`. They run inside the tape;
# everything else stays off-loop in `swit.signals`.

# %%
acq = toy_acquisition_2d(nx=space.nx, dh=space.dz, nsrc=3, nt=400, dt=0.002)
E = swit.problem.EnvelopeTransform(acq.data_space)
print(E, "|", E.linearity)

# %% [markdown]
# ### 4. Priors
#
# Factories in `swit.priors` return `torch.distributions` objects over a
# space. A prior turns the regularized least-squares view into a MAP
# problem and powers `Problem.log_prob` for chapter 09.

# %%
prior = swit.priors.gaussian(space, mean=2000.0, std=400.0)
print("log p(m_init):", float(prior.log_prob(m_init)))

# %% [markdown]
# ### 5. The Problem: one object, one evaluation API
#
# `Problem` composes physics, observed data, misfit, regularizer,
# preprocessors, prior, preconditioner, and an optional parameter map.
# Observed data may be a resident tensor, an HDF5-backed `ShotStore`, or
# a file path.

# %%
from swit.physics import ScalarPropagator

F = ScalarPropagator(space, acq, npml=20)
d_obs = F.simulate(m_true)

prob = swit.Problem(
    F,
    d_obs,
    m_init,
    misfit_fn="l2",  # registry name, class, or instance
    regularizer=swit.regularizers.Tikhonov(space, order=2),
    reg_weight=1e-3,
    prior=prior,
    sigma=1.0,
)

# %% [markdown]
# The evaluation API mirrors the operator no-tape rule:
#
# - `simulate(m)` — synthetic data through the full chain, **no tape**;
# - `value(m)` — objective under `no_grad` (QC, screening);
# - `value_and_grad(m)` — **exactly one tape per shot batch**, gradients
#   accumulated over batches, regularizer added after the reduce;
# - `hvp(m, v)` — Hessian-vector products for TRN (chapter 07);
# - `log_prob(m)` — sigma-scaled likelihood + prior (chapter 09).

# %%
d_syn = prob.simulate(m_init)
print("no tape:", d_syn.grad_fn is None)

J0 = prob.value(m_init)
J, g = prob.value_and_grad(m_init)
print(
    f"J = {J:.4e} | grad shape {tuple(g.shape)} | value agrees "
    f"{abs(J - J0) / J0 < 1e-5}"
)

fig = swit.viewer.plot_model(g, space, titles="initial FWI gradient", cmap="RdBu")
fig

# %%
fig = swit.viewer.plot_data_comparison(d_obs, d_syn, F.range, isrc=1)
fig

# %% [markdown]
# The `Envelope` preprocessor from section 3, made concrete: it replaces
# each trace by its analytic-signal envelope, discarding the oscillation —
# the transform that flattens the cycle-skipping landscape of section 1, at
# the cost of resolution. Preprocessors like this apply to *both* misfit
# sides inside the tape.

# %%
d_env = E.simulate(d_obs)
fig = swit.viewer.image(
    [d_obs[0, 1].cpu().numpy(), d_env[0, 1].cpu().numpy()],
    titles=["shot 1", "envelope"],
    cmap="gather",
    sync=True,
)
fig

# %% [markdown]
# ### 6. Joint problems: the operator/problem boundary rule
#
# Two ways to invert several datasets against one model:
#
# - **Operator level** — `VStack([F1, F2])` inside a *single* `Problem`
#   when one misfit applies to the stacked data.
# - **Problem level** — `JointProblem([p1, p2], weights=...)` when the
#   parts need *different* misfits, weights, preprocessors, or observed
#   datasets.
#
# Here: the same physics judged by two misfits at once (a common
# robust-FWI trick — L2 anchors amplitudes, GC guards phase).

# %%
prob_l2 = swit.Problem(F, d_obs, m_init, misfit_fn="l2", label="waveform-l2")
prob_gc = swit.Problem(F, d_obs, m_init, misfit_fn="gc", label="waveform-gc")

joint = swit.JointProblem([prob_l2, prob_gc], weights=[1.0, 0.5])
Jj, gj = joint.value_and_grad(m_init)
print(f"joint J = {Jj:.4e} | parameter space {joint.parameter_space.shape}")

# %% [markdown]
# **Next:** chapter 07 hands the `Problem` to `swit.minimize` and runs a
# full FWI on this toy.
