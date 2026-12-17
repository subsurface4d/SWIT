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
# # Tutorial 04: Off-Loop Signal Processing
#
# **Learning goals**
#
# 1. The `swit.signals` philosophy: pure numpy/scipy, *never* inside the
#    differentiable loop. The canonical flow is **design in numpy, apply
#    in torch**.
# 2. Wavelets and zero-phase filtering.
# 3. Source signature estimation and designature.
# 4. The mask pipeline: `pick_first_breaks` -> mutes ->
#    `build_trace_weights` -> a torch `TraceWeighter` operator.
# 5. A quick look at f-k filtering; where SEG-Y loading fits.

# %%
import numpy as np
import torch

import swit
from swit.signals import filtering, fk, masks, signature, spectral, wavelets
from tutorials.helper import toy_gather

dt, dx = 0.002, 12.5
gather = toy_gather(nrec=48, nt=400, dt=dt, dx=dx)  # (nrec, nt), numpy
nrec, nt = gather.shape

fig = swit.viewer.plot_data(gather, titles="toy gather")
fig

# %% [markdown]
# ### 0. Ways to display a gather
#
# Before processing, know how to *look* at data. The same gather reads as an
# image (section), with a **time gain** to lift late arrivals, as **wiggle**
# traces (phase and polarity), and — the inversion workhorse — an
# interleaved **observed-vs-synthetic** comparison.

# %%
t = np.arange(nt) * dt
gained = gather * (t[None, :] ** 2)  # t^2 display gain
fig = swit.viewer.image([gather, gained], titles=["section", "t² gain"], sync=False)
fig

# %%
fig = swit.viewer.image(gather, titles="wiggle traces", wiggle=True)
fig

# %%
# Interleave the raw gather against a band-passed "synthetic".
fig = swit.viewer.plot_data_comparison(
    gather,
    filtering.bandpass(gather, dt, fmin=5.0, fmax=20.0),
    mode="OBS|SYN",
)
fig

# %% [markdown]
# Two more staples. **Per-trace normalization** rescales every trace to unit
# amplitude, so weak far-offset arrivals stay visible next to strong near
# ones — a numpy one-liner in the design-in-numpy spirit of this chapter.

# %%
norm = gather / (np.abs(gather).max(axis=1, keepdims=True) + 1e-12)
fig = swit.viewer.image(
    [gather, norm], titles=["raw amplitude", "per-trace normalized"], sync=False
)
fig

# %% [markdown]
# And the three-panel **OBS | SYN | RES** view: `mode="RES"` appends the
# residual (SYN − OBS) that the misfit actually sees, on shared color limits.

# %%
fig = swit.viewer.plot_data_comparison(
    gather,
    filtering.bandpass(gather, dt, fmin=5.0, fmax=20.0),
    mode="RES",
)
fig

# %% [markdown]
# ### 1. Wavelets
#
# All wavelet builders are pure functions of `(f0/corners, nt, dt)`.
# These arrays attach to an `Acquisition` (`acq.replace(wavelet=...)`) or
# override a propagator call (`F(m, wavelet=...)`, chapter 05).

# %%
w_rick = wavelets.ricker(f0=18.0, nt=nt, dt=dt)
w_orms = wavelets.ormsby(f1=4.0, f2=8.0, f3=25.0, f4=35.0, nt=nt, dt=dt)
fig = swit.viewer.plot_wavelet(w_rick, dt, fmax=60.0)
fig

# %% [markdown]
# ### 2. Zero-phase band-pass
#
# `filtering.bandpass` is the workhorse of multiscale FWI (chapter 07
# band-limits `d_obs` and the wavelet per stage — off-loop, once per
# stage, never in the iteration).

# %%
gather_bp = filtering.bandpass(gather, dt, fmin=5.0, fmax=25.0)
freqs, amp = spectral.amplitude_spectrum(gather, dt)
freqs_bp, amp_bp = spectral.amplitude_spectrum(gather_bp, dt)
fig = swit.viewer.line(
    [amp.mean(axis=0), amp_bp.mean(axis=0)],
    x=freqs,
    labels=["raw", "5-25 Hz"],
    titles="mean spectrum",
)
fig

# %% [markdown]
# ### 3. Source signature: estimate, then deconvolve
#
# `estimate_source` robustly stacks near-offset traces (keeping only the
# ones most similar to the pilot); `deconvolve_source` removes a known
# signature with a water-level stabilized spectral inverse.

# %%
w_est = signature.estimate_source(gather, keep_percent=0.6)
gather_deconv = signature.deconvolve_source(
    gather, w_est, dt, water_level=1e-2, fband=(3.0, 60.0)
)
fig = swit.viewer.image([gather, gather_deconv], titles=["input", "designatured"])
fig

# %% [markdown]
# ### 4. The mask pipeline: numpy design, torch application
#
# Trace weights (mutes, offset windows, live-trace masks) are *designed*
# once in numpy, multiplied into a single array by
# `build_trace_weights`, then *applied* in-loop by the differentiable
# `TraceWeighter` operator. This is the design-in-numpy, apply-in-torch pipeline verbatim.

# %%
# Step 1 — pick first breaks (per shot: add a leading source axis).
picks = masks.pick_first_breaks(gather[None], dt, threshold=0.2)
print("picks (s):", np.round(picks[0, ::12], 3))

# Step 2/3 — combine mute + window components into one weight array.
weights = masks.build_trace_weights(
    picks=picks,
    pick_mute="above",  # keep energy after the pick
    time_window=(0.0, 0.6),  # keep the first 0.6 s
    nt=nt,
    dt=dt,
    taper_win=0.1,
)
print("weights:", weights.shape)  # (nsrc, nrec, nt)

# %%
# Step 4 — wrap in the torch operator and apply inside the loop.
# Weights are (nsrc, nrec) per-trace, or 4-D broadcastable to the data
# shape (ncomp, nsrc, nrec, nt) — add the component axis for ours.
dspace = swit.DataSpace(nsrc=1, nrec=nrec, nt=nt, dt=dt)
W = swit.problem.TraceWeighter(
    dspace, torch.as_tensor(weights[None], dtype=torch.float32)
)
d = dspace.to_tensor(gather[None, None].astype(np.float32))
d_muted = W(d)
W.dot_product_test(seed=0)  # it is an operator like any other

fig = swit.viewer.image([d[0, 0], d_muted[0, 0]], titles=["raw", "muted + windowed"])
fig

# %% [markdown]
# ### 5. f-k analysis
#
# `fk_forward` returns the centered spectrum with its axes; `fk_filter`
# fans out apparent velocities (eliminate or retain).

# %%
fk_data, k_axis, f_axis = fk.fk_forward(gather, dt, dx)
gather_fk = fk.fk_filter(gather, dt, dx, vmin=1200.0, vmax=2500.0, mode="extract")
fig = swit.viewer.image(
    20 * np.log10(np.abs(fk_data).T + 1e-12), titles="|F| (dB), wavenumber vs frequency"
)
fig

# %% [markdown]
# ### 6. Field data
#
# The same pipeline applies to SEG-Y input from chapter 01:
#
# ```python
# acq, d_obs = swit.io.read_segy("shots.sgy")
# d_np = d_obs.cpu().numpy()                       # -> numpy, design masks
# picks = masks.pick_first_breaks(d_np[0], acq.dt)
# weights = masks.build_trace_weights(rec_mask=acq.rec_mask, picks=picks,
#                                     nt=acq.nt, dt=acq.dt)
# ```
#
# **Next:** chapter 05 — the wave-equation operators the weights feed.
