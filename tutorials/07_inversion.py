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
# # Tutorial 07: Deterministic Inversion with `swit.minimize`
#
# **Learning goals**
#
# 1. `swit.minimize(problem, ...)` — the SciPy-shaped front end over the
#    built-in optimizers, returning an `InversionResult`.
# 2. Compare optimizers (SD / NLCG / l-BFGS) through one `method` argument.
# 3. Box bounds and gradient preconditioning.
# 4. Multiscale FWI "by hand": off-loop `bandpass` stages with warm
#    starts.
# 5. Where TRN (`hvp`) and the per-iteration callback fit.

# %%
import torch

import swit
from swit.physics import ScalarPropagator
from swit.signals import filtering
from tutorials.helper import toy_acquisition_2d, toy_model_2d

space, m_true, m_init = toy_model_2d()
acq = toy_acquisition_2d(nx=space.nx, dh=space.dz, nsrc=3, nt=400, dt=0.002)
F = ScalarPropagator(space, acq, npml=20)
d_obs = F.simulate(m_true)

# %% [markdown]
# ### 1. End-to-end FWI in four lines
#
# `minimize` drives the built-in optimizers
# (`method in {"sd", "nlcg", "lbfgs", "plbfgs", "trn", "ptrn"}`) — you
# never touch the FLAG loop. Options like `niter_max`, `conv`,
# `lbfgs_memory` pass through.

# %%
prob = swit.Problem(F, d_obs, m_init, misfit_fn="l2")
result = swit.minimize(prob, method="lbfgs", niter_max=8)
print(result)
print("gradient evaluations:", result.n_grad_evals)

# %%
fig = swit.viewer.plot_loss_curve(result.J_history, log_y=True)
fig

# %%
fig = swit.viewer.plot_model(
    [m_init, result.m, m_true], space, titles=["initial", "FWI", "true"]
)
fig

# %% [markdown]
# ### 2. Comparing optimizers
#
# `minimize` exposes the whole optimizer family through one `method`
# argument. On the identical problem, watch how the algorithms descend:
# steepest descent (`sd`) crawls straight down the gradient, nonlinear conjugate gradient
# (`nlcg`) accelerates with conjugate directions, and l-BFGS (`lbfgs`) adds
# quasi-Newton curvature and usually wins per iteration — which is why it is
# the default. (`plbfgs`/`ptrn` add preconditioning; `trn` runs an inner CG
# on Hessian-vector products for the hardest, ill-conditioned problems.)

# %%
# A slightly harder setup (more shots, higher frequency) so the methods
# separate visibly over ~15 iterations.
acq_c = toy_acquisition_2d(nx=space.nx, dh=space.dz, nsrc=4, nt=500, dt=0.002, f0=12.0)
F_c = ScalarPropagator(space, acq_c, npml=20)
prob_c = swit.Problem(F_c, F_c.simulate(m_true), m_init, misfit_fn="l2")

opt_histories = {}
for meth in ["sd", "nlcg", "lbfgs"]:
    res_m = swit.minimize(prob_c, m0=m_init, method=meth, niter_max=16)
    opt_histories[meth] = res_m.J_history
    print(
        f"{meth:6s}: {res_m.niter:2d} its, "
        f"J {res_m.J_history[0]:.2e} -> {res_m.J_history[-1]:.2e}"
    )

fig = swit.viewer.plot_loss_curve(
    list(opt_histories.values()),
    labels=list(opt_histories),
    log_y=True,
    titles="convergence by optimizer",
)
fig

# %% [markdown]
# ### 3. Bounds and preconditioning
#
# - `bounds=(lb, ub)` — scalars or tensors, enforced by box
#   projection.
# - `precond=` — a gradient transform `g <- P(g)`: any linear
#   operator or callable on the parameter space. Smoothing the gradient
#   is the classic cheap preconditioner; `GradientClip` is the nonlinear
#   one. No more identity-forward pseudo-operators — `P` acts on `g`
#   explicitly and stays out of the operator law tests.

# %%
P = swit.operators.GaussianSmoother(space, sigma=2 * space.dz)
result_pc = swit.minimize(
    prob,
    m0=m_init,
    method="lbfgs",
    bounds=(1200.0, 3200.0),
    precond=P,
    niter_max=8,
)
print(result_pc)

# %% [markdown]
# ### 4. Multiscale by hand
#
# Frequency continuation is an *off-loop data operation*: at each
# stage, band-limit `d_obs` and the wavelet with `signals.filtering`,
# rebuild the stage `Problem`, and warm-start from the previous model.
# (The workflow layer automates exactly this loop via
# `multiscale.stages` — chapter 10.)

# %%
stages = [(2.0, 8.0), (2.0, 16.0)]
d_np = d_obs.cpu().numpy()
w_np = acq.wavelet

m = m_init.clone()
histories = []
for fmin, fmax in stages:
    d_stage = torch.as_tensor(
        filtering.bandpass(d_np, acq.dt, fmin, fmax), dtype=d_obs.dtype
    )
    w_stage = filtering.bandpass(w_np, acq.dt, fmin, fmax)
    F_stage = ScalarPropagator(space, acq.replace(wavelet=w_stage), npml=20)
    prob_stage = swit.Problem(F_stage, d_stage, m, misfit_fn="l2")
    res = swit.minimize(prob_stage, method="lbfgs", niter_max=5)
    m = res.m
    histories.append(res.J_history)
    print(
        f"stage {fmin}-{fmax} Hz: {res.niter} its, "
        f"J {res.J_history[0]:.3e} -> {res.J_history[-1]:.3e}"
    )

fig = swit.viewer.plot_model([m, m_true], space, titles=["multiscale FWI", "true"])
fig

# %%
fig = swit.viewer.plot_well(
    [m_init, m, m_true],
    space,
    x_location=space.x[space.nx // 2],
    labels=["initial", "FWI", "true"],
)
fig

# %% [markdown]
# ### 5. Second-order methods and long runs
#
# - **TRN/PTRN** (`method="trn"`) drive the truncated-Newton inner CG
#   with `problem.hvp(m, v)` — Hessian-vector products by
#   double-backward, no explicit Hessian. Worth it when the gradient is
#   cheap relative to the ill-conditioning.
# - A `callback` receives `{"niter", "m", "J", "g_norm"}` per accepted
#   iteration — handy for custom QC without touching the driver.
#
# **Next:** chapter 08 extends a single inversion to a time-lapse (4D) pair.
