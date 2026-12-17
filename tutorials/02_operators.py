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
# # Tutorial 02: The Operator Layer
#
# **Learning goals**
#
# 1. Read an `Operator`'s anatomy: `domain`, `range`, `linearity`.
# 2. Compose with algebra: `@` (chain), `+` (sum), scalar `*`, `-`, `.T`.
# 3. Trust but verify: `dot_product_test` for every operator.
# 4. `linearize` nonlinear operators; use `simulate` for tape-free
#    evaluation.
# 5. Build block structure on `ProductSpace`: `VStack`, `BlockDiagonal`,
#    `Difference` — the machinery behind joint and time-lapse problems.

# %%
import torch

import swit
from swit.operators import (
    BlockDiagonal,
    Difference,
    FirstDerivative,
    GaussianSmoother,
    Sigmoid,
    VStack,
)

space = swit.ModelSpace(n=(30, 40), d=(10.0, 10.0), fields=["vp"])

# %% [markdown]
# ### 1. Anatomy
#
# Every operator takes its spaces at construction and validates inputs
# against them. `linearity` declares which law test applies.

# %%
S = GaussianSmoother(space, sigma=30.0)  # sigma in meters
D = FirstDerivative(space, axis="z")

print(S.domain == S.range, S.linearity)
print(D, "|", D.domain.shape, "->", D.range.shape)

x = space.randn()
y = S(x)  # forward = __call__

# %% [markdown]
# ### 2. Algebra
#
# Operators compose without new classes: chains, sums, scalings, and
# negation all return operators with correctly derived spaces and
# linearity. This is design principle 4 — *compose, never reimplement*.

# %%
C = D @ S  # smooth, then differentiate
A = S + 0.5 * D  # weighted sum
N = -C
print(C.linearity, "|", A(x).shape, N(x).shape)

# %% [markdown]
# ### 3. Adjoints and the dot-product test
#
# `.T` returns the adjoint (hand-written where it pays, autograd-derived
# otherwise). Every linear operator must satisfy
# `<A x, y> == <x, A.T y>` — `dot_product_test` checks it and raises on
# failure, printing the classic report with `verbose=True`.

# %%
yr = D.range.randn()
lhs = torch.sum(D(x) * yr)
rhs = torch.sum(x * D.T(yr))
print(float(lhs), float(rhs))

D.dot_product_test(seed=0, verbose=True)
(D @ S).dot_product_test(seed=0)  # compositions inherit the law

# %% [markdown]
# ### 4. Nonlinear operators: `linearize` and the Jacobian test
#
# For nonlinear operators, `dot_product_test` automatically switches to
# the Jacobian test `<J dm, dd> == <dm, J.T dd>` at a linearization
# point. `linearize(m0)` returns that Jacobian as a first-class linear
# operator (Born modeling in chapter 05 is the physics version).

# %%
B = Sigmoid(space, lo=1500.0, hi=3500.0)  # bounded reparameterization
print(B.linearity)
B.dot_product_test(m0=space.randn(), seed=0)

J = B.linearize(space.randn())  # linear operator dm -> dd
print(J.linearity)
J.dot_product_test(seed=1)

# %% [markdown]
# ### 5. `simulate`: the no-tape rule
#
# `__call__` participates in autograd (a tape is built when the input
# requires grad). `simulate` is the QC/forward-study path: it runs under
# `torch.no_grad`, returns a detached result, and can chunk over a batch
# axis. **Rule: if you do not need a gradient, call `simulate`.**

# %%
x_req = space.randn().requires_grad_(True)
print("__call__ builds a tape:", S(x_req).grad_fn is not None)
print("simulate never does:  ", S.simulate(x_req).grad_fn is None)

# %% [markdown]
# ### 6. Combinators on ProductSpace
#
# Block structure turns several operators into one, with `ProductSpace`
# bookkeeping the concatenated vectors:
#
# - `VStack([A, B])` — same domain, stacked ranges: two observations of
#   one model (joint inversion with a *single* misfit).
# - `BlockDiagonal([A, B])` — independent pairs side by side: e.g. one
#   propagator per time-lapse vintage.
# - `Difference(M)` — `(m0, m1) -> m1 - m0`: the monitoring update.

# %%
V = VStack([S, D])  # one model -> two datasets
y2 = V(x)  # flat concatenation
y_s, y_d = V.range.split(y2)
print(type(V.range).__name__, V.range.nparts, y_s.shape, y_d.shape)
V.dot_product_test(seed=0)

# %%
BD = BlockDiagonal([S, S])  # two vintages, one operator each
m4 = BD.domain.concat([x, space.randn()])
print(BD(m4).shape)
BD.dot_product_test(seed=0)

# %%
Dm = Difference(space)  # [-I, I] on ProductSpace([M, M])
m_base, m_mon = space.randn(), space.randn()
dm = Dm(Dm.domain.concat([m_base, m_mon]))
print("max |(m1 - m0) - D(m)|:", float((dm - (m_mon - m_base)).abs().max()))
Dm.dot_product_test(seed=0)

# %% [markdown]
# ### 7. Operators at work on a real model
#
# The algebra above earns its keep on real geology. Load the Marmousi
# section and watch what a few operators actually *do* to it — each is one
# line, each is autograd- and adjoint-ready, and each is a building block of
# FWI. `simulate` keeps these QC passes off the autograd tape.

# %%
from tutorials.helper import marmousi_model
from swit.operators import Laplacian, WavenumberFilter

msp, m_vp, _ = marmousi_model()

smooth = GaussianSmoother(msp, sigma=150.0)  # -> a smooth FWI starting model
lowpass = WavenumberFilter(msp, kmax=0.02)  # -> keep long wavelengths only
d_dz = FirstDerivative(msp, axis="z")  # -> vertical reflectivity
lap = Laplacian(msp)  # -> curvature / edge emphasis

m_smooth = smooth.simulate(m_vp)
m_low = lowpass.simulate(m_vp)
reflectivity = d_dz.simulate(m_vp)
m_lap = lap.simulate(m_vp)

# %% [markdown]
# Velocity-domain outputs share the model colormap; the smoother and the
# wavenumber low-pass are two routes to the smooth background FWI starts
# from.

# %%
fig = swit.viewer.plot_model(
    [m_vp, m_smooth, m_low],
    msp,
    titles=["true vp", "GaussianSmoother", "WavenumberFilter (low-k)"],
)
fig

# %% [markdown]
# Derivative-based operators return *signed* fields — the reflectivity a
# migration images, and the Laplacian's edge map — so they read best on a
# diverging scale.

# %%
fig = swit.viewer.image(
    [reflectivity[0].cpu().numpy(), m_lap[0].cpu().numpy()],
    msp,
    titles=["d/dz  (reflectivity)", "Laplacian"],
    cmap="residual",
    sync=True,
)
fig

# %% [markdown]
# Composition is the payoff: `d/dz @ smoother` builds one operator that
# smooths *then* differentiates — a band-limited reflectivity — and it is
# adjoint-tested like any other.

# %%
band_refl = (d_dz @ smooth).simulate(m_vp)
fig = swit.viewer.image(
    band_refl[0].cpu().numpy(), msp, titles="(d/dz ∘ smooth) vp", cmap="residual"
)
fig

# %% [markdown]
# **Next:** chapter 03 — `Map` operators that connect parameter spaces to
# physical model grids.
