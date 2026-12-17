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
# # Tutorial 05: Physics — Forward Modeling Operators
#
# **Learning goals**
#
# 1. Propagators are `Operator`s: `ModelSpace -> DataSpace`, built from
#    `(model_space, acquisition, **options)`.
# 2. `ScalarPropagator` (deepwave) — the daily-driver FWI engine.
# 3. `simulate` vs `__call__`: the no-tape rule for physics.
# 4. Per-call wavelet overrides (the acquisition is never mutated).
# 5. Shot batching with `shot_idxs` / `nsrc_per_batch`.
# 6. Optional backends (analytical, dispersion) degrade gracefully; the
#    eikonal backend is pure torch and always available.

# %%
import torch

import swit
from swit.physics import ScalarPropagator
from tutorials.helper import toy_acquisition_2d, toy_model_2d

space, m_true, m_init = toy_model_2d()
acq = toy_acquisition_2d(nx=space.nx, dh=space.dz, nsrc=3, nt=400, dt=0.002)

# %% [markdown]
# ### 1. Construct and inspect
#
# Options are keyword-only and shared across the deepwave family
# (`npml`, `free_surface`, `accuracy`, ...). The range is derived from
# the acquisition: `(ncomp, nsrc, nrec, nt)`.

# %%
F = ScalarPropagator(space, acq, npml=20, free_surface=True)
print(F)
print(F.domain.shape, "->", F.range.shape, "|", F.linearity)

# %% [markdown]
# ### 2. `simulate` vs `__call__`
#
# `F.simulate(m)` is for data generation and QC: it runs in shot batches
# under `torch.no_grad` and returns a detached tensor — *never* an
# autograd tape (a tested guarantee). `F(m)` is the
# differentiable path the `Problem` uses inside the inversion loop.

# %%
d_obs = F.simulate(m_true)
print("shape:", tuple(d_obs.shape), "| taped:", d_obs.grad_fn is not None)

fig = swit.viewer.plot_data(d_obs, F.range, isrc=1, titles="shot 1")
fig

# %%
m_req = m_init.clone().requires_grad_(True)
d_taped = F(m_req)  # differentiable: gradients can flow
print("taped:", d_taped.grad_fn is not None)

# %% [markdown]
# ### 3. Per-call wavelet override
#
# The frozen `Acquisition` is never mutated. Source-signature updates
# (e.g. in-loop Wiener estimation, chapter 06) pass a wavelet per call —
# and gradients flow into a differentiable override.

# %%
from swit.signals import wavelets

w_low = wavelets.ricker(f0=8.0, nt=acq.nt, dt=acq.dt)
d_low = F.simulate(m_true, wavelet=w_low)
print(
    "acquisition unchanged:",
    acq.wavelet is not None,
    "| low-band data:",
    tuple(d_low.shape),
)

# %% [markdown]
# ### 4. Shot batching
#
# `shot_idxs` selects a subset of sources (the range shrinks with it);
# `nsrc_per_batch` bounds the memory of a full `simulate`. Under
# `torchrun`, the same mechanism shards shots across ranks.

# %%
d_sub = F.simulate(m_true, shot_idxs=[0, 2])
d_batched = F.simulate(m_true, nsrc_per_batch=1)
print(tuple(d_sub.shape), "|", bool(torch.allclose(d_batched, d_obs)))

# %% [markdown]
# ### 5. Optional backends
#
# Backends resolve lazily and raise actionable `ImportError`s when their
# extra is missing — tutorials skip gracefully instead of crashing.
#
# | backend | class | extra |
# |---|---|---|
# | deepwave scalar/acoustic/elastic/Born | `ScalarPropagator`, ... | core |
# | analytical (Aki & Richards) | `AnalyticalPropagator` | core |
# | first-arrival traveltimes (2-D/3-D) | `EikonalPropagator/3D` | — (pure torch) |
# | surface-wave dispersion | `DispersionPropagator` | `dispersion` |

# %%
# Analytical: a 14-parameter homogeneous-medium point source. Its domain
# is a plain VectorSpace of source/medium parameters, not a grid.
try:
    from swit.physics import AnalyticalPropagator

    p_space = AnalyticalPropagator.parameter_space()
    print("analytical parameter space:", p_space.shape)
except ImportError as err:
    print("analytical backend unavailable:", err)

# %%
# Eikonal: vp grid -> first-arrival traveltime table (nsrc, nrec).
try:
    from swit.physics import EikonalPropagator

    F_eik = EikonalPropagator(space, acq)  # wavelet is ignored
    t_first = F_eik.simulate(m_true)
    print("traveltimes:", tuple(t_first.shape))
except ImportError as err:
    print("eikonal backend unexpectedly unavailable:", err)

# %% [markdown]
# ### 6. A realistic shot
#
# The toy keeps the mechanics fast; real geology produces realistic data.
# Model a shot through the Marmousi section and view the gather — the direct
# wave, refractions, and the train of reflections FWI actually fits. A `t²`
# display gain lifts the late, weak reflections.

# %%
import numpy as np

from tutorials.helper import marmousi_model

msp, m_marm, m_marm_init = marmousi_model()
acq_m = toy_acquisition_2d(nx=msp.nx, dh=msp.dz, nsrc=3, nt=1600, dt=0.0015, f0=8.0)
Fm = ScalarPropagator(msp, acq_m, npml=20)
d_marm = Fm.simulate(m_marm)

t_gain = (np.arange(acq_m.nt) * acq_m.dt) ** 2
gather = d_marm[0, 1].cpu().numpy() * t_gain[None, :]
fig = swit.viewer.image(
    gather, titles="Marmousi shot (center source, t² gain)", cmap="gather"
)
fig

# %% [markdown]
# ### 7. Observed vs synthetic: the picture FWI closes
#
# Inversion always compares two datasets: observed (from the true model) and
# synthetic (from the *current* model). Model the smooth starting model's
# shot and view it against the observed one with the residual — the exact
# comparison the misfits of chapter 06 act on. The large residual is the
# signal FWI drives to zero.

# %%
d_init = Fm.simulate(m_marm_init)
fig = swit.viewer.plot_data_comparison(d_marm, d_init, Fm.range, mode="RES", isrc=1)
fig

# %% [markdown]
# **Next:** chapter 06 assembles `F`, observed data, misfits, and priors
# into a `Problem`.
