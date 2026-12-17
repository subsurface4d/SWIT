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
# # Tutorial 03: Model Parameterizations (Maps)
#
# **Learning goals**
#
# 1. The `Map` concept: an `Operator` from a *parameter* space to a
#    physical `ModelSpace` — chosen once, then plugged into `Problem`
#    via `map=` (chapter 06).
# 2. `GridMap` — optimize on a coarse grid, model physics on a fine one.
# 3. Basis maps — `DCTMap` (spectral truncation) and `RBFMap`
#    (target-oriented nodes).
# 4. Constitutive maps — reparameterize multi-field models (`VpIpMap`).
# 5. Geologic maps — differentiable geometric primitives (`VoronoiMap`).
# 6. Rock physics — Gassmann fluid substitution with an explicit
#    `phi` (porosity) argument.
# 7. Visualize models beyond a flat 2-D grid: 3-D orthogonal slices, cube
#    isosurfaces, and 4-D time-lapse differences.

# %%
import torch

import swit
from tutorials.helper import toy_model_2d

space, m_true, m_init = toy_model_2d()  # (1, 40, 60) vp grid
nz, nx = space.nz, space.nx
dh = space.dz

# %% [markdown]
# ### 1. GridMap: coarse optimization grid -> fine physics grid
#
# Linear bi/trilinear resampling between two `ModelSpace`s covering the
# same physical extent. Optimizing the coarse vector regularizes by
# construction and shrinks the parameter count.

# %%
coarse = swit.ModelSpace(n=(10, 15), d=(dh * 39 / 9, dh * 59 / 14), fields=["vp"])
G = swit.models.GridMap(coarse, space)
print(G, "|", coarse.size, "->", space.size, "parameters")
G.dot_product_test(seed=0)

m_coarse = coarse.full(2000.0)
fig = swit.viewer.plot_model(G(m_coarse), space, titles="GridMap output")
fig

# %% [markdown]
# ### 2. DCTMap: keep only low-wavenumber structure
#
# The map's forward is the inverse orthonormal DCT-II — coefficients in,
# model out. Because the basis is orthonormal, the adjoint projects a
# model onto the retained coefficients: `D(D.T(m))` is a low-pass
# reconstruction.

# %%
coeff_space = swit.ModelSpace(n=(8, 12), d=(dh, dh), fields=["vp"])
Dct = swit.models.DCTMap(coeff_space, space)
Dct.dot_product_test(seed=0)

c = Dct.T(m_true)  # project: 96 coefficients
m_lp = Dct(c)  # reconstruct
fig = swit.viewer.plot_model(
    [m_true, m_lp], space, titles=["true", "96-coefficient DCT"]
)
fig

# %% [markdown]
# ### 3. RBFMap: a handful of geographic nodes
#
# Weights on radial-basis kernels centered at chosen `(x, z)` locations —
# the tool for target-oriented updates. Note the node convention is
# `(x, z)` columns (matching the map's internal grid coordinates).

# %%
xs = torch.linspace(100.0, 500.0, 4)
zs = torch.linspace(100.0, 300.0, 3)
nodes = torch.cartesian_prod(xs, zs)  # (12, 2) as (x, z)
rbf_dom = swit.VectorSpace(
    axes=[swit.Axis("field", 1), swit.Axis("node", nodes.shape[0])]
)
R = swit.models.RBFMap(rbf_dom, space, nodes=nodes, sigma=1.5)
R.dot_product_test(seed=0)

w = rbf_dom.zeros()
w[0, 5] = 300.0  # light one node up
fig = swit.viewer.plot_model(R(w), space, titles="single RBF node")
fig

# %% [markdown]
# ### 4. Constitutive maps: physics-friendly parameter combinations
#
# Multi-field conversions between what you *optimize* and what the solver
# *consumes*. `VpIpMap` optimizes velocity and P-impedance (reduced
# crosstalk) and hands `[vp, ro]` to the propagator with `ro = ip / vp`.
# Nonlinear maps carry a physical default linearization point, so the
# Jacobian test needs no arguments.

# %%
dom = swit.ModelSpace(n=(nz, nx), d=(dh, dh), fields=["vp", "ip"])
rng = swit.ModelSpace(n=(nz, nx), d=(dh, dh), fields=["vp", "ro"])
VpIp = swit.models.VpIpMap(dom, rng)
VpIp.dot_product_test(seed=0)  # Jacobian test at physical m0

m_vp_ip = torch.stack([m_true[0], 2000.0 * m_true[0]], dim=0)
print(
    "recovered density range:",
    float(VpIp(m_vp_ip)[1].min()),
    "-",
    float(VpIp(m_vp_ip)[1].max()),
)

# %% [markdown]
# ### 5. Geologic maps: geometry as parameters
#
# Differentiable geological primitives parameterize the model with a few
# interpretable numbers. `VoronoiMap` optimizes seed positions and cell
# velocities of a soft tessellation — flattened `[x, z, v]` per seed.

# %%
n_seeds = 6
vor_dom = swit.VectorSpace(axes=[swit.Axis("param", 3 * n_seeds)])
Vor = swit.models.VoronoiMap(vor_dom, space, n_seeds=n_seeds)

g = torch.Generator().manual_seed(0)
seeds = torch.stack(
    [
        torch.rand(n_seeds, generator=g) * (nx - 1) * dh,  # x
        torch.rand(n_seeds, generator=g) * (nz - 1) * dh,  # z
        1500.0 + 1500.0 * torch.rand(n_seeds, generator=g),  # v
    ],
    dim=1,
).reshape(-1)
fig = swit.viewer.plot_model(
    Vor(seeds.to(vor_dom.zeros().dtype)), space, titles="soft Voronoi tessellation"
)
fig

# %% [markdown]
# ### 6. Rock physics: Gassmann with explicit porosity
#
# `GassmannFluidSubstitution` maps CO2 saturation to property *changes*
# (chapter 08 uses it for monitoring). Porosity is an explicit
# constructor argument and can be a per-cell array.

# %%
gass = swit.models.GassmannFluidSubstitution(
    space,
    vp_res=2100.0,
    vs_res=900.0,
    rho_res=2200.0,  # reference reservoir
    K_dry=6.0,
    G_dry=4.0,  # dry frame [GPa]
    K_min=37.0,
    Rho_min=2650.0,  # mineral
    K_brine=2.6,
    Rho_brine=1030.0,  # fluids
    K_co2=0.08,
    Rho_co2=700.0,
    phi=0.2,  # porosity (explicit!)
)
sco2 = torch.linspace(0.0, 1.0, 50)
vp_sat, vs_sat, rho_sat = gass.saturated_properties(sco2)
fig = swit.viewer.line(
    [vp_sat, vs_sat], x=sco2, labels=["vp", "vs"], titles="velocity vs CO2 saturation"
)
fig

# %% [markdown]
# ### 7. On real geology: how many coefficients?
#
# The toy makes the mechanics clear; the payoff is compressing real
# structure. Project the Marmousi section onto DCT bases of growing size and
# reconstruct — the image sharpens as the coefficient budget grows, the
# trade-off every reduced-basis inversion balances (thousands of grid cells
# vs a few dozen numbers).

# %%
from tutorials.helper import marmousi_model

msp, m_marm, _ = marmousi_model()
panels, titles = [m_marm[0].cpu().numpy()], [f"true ({msp.size} cells)"]
for kz, kx in [(6, 10), (12, 24)]:
    cs = swit.ModelSpace(n=(kz, kx), d=(msp.dz, msp.dx), fields=["vp"])
    dct = swit.models.DCTMap(cs, msp)
    recon = dct(dct.T(m_marm))  # project then reconstruct
    rms = float(((recon - m_marm) ** 2).mean() ** 0.5)
    panels.append(recon[0].cpu().numpy())
    titles.append(f"{kz * kx} coeffs (RMSE {rms:.0f})")

fig = swit.viewer.image(panels, msp, titles=titles, cmap="model", sync=True)
fig

# %% [markdown]
# ### 8. Visualizing models in 3-D and 4-D
#
# A `ModelSpace` is a `ModelSpace` in any dimension. A 3-D grid
# (`n=(nz, ny, nx)`) drives the same viewer: `plot_model` routes a 3-D
# volume to an orthogonal **slices** grid, `volume` renders a **cube**, and
# a monitor − baseline **difference** is just another model to plot. This is
# the acoustic-CO2 monitoring showcase, ported to the toy scale so it runs
# on CPU.

# %%
import numpy as np

# A compact layered 3-D volume with a fast ellipsoidal lens.
nz3, ny3, nx3, dh3 = 40, 48, 60, 25.0
space3d = swit.ModelSpace(n=(nz3, ny3, nx3), d=(dh3, dh3, dh3), fields=["vp"])
Z, Y, X = np.meshgrid(np.arange(nz3), np.arange(ny3), np.arange(nx3), indexing="ij")
vp3 = 1800.0 + 12.0 * Z  # compaction trend
vp3 = vp3 + 700.0 * np.exp(
    -(((Z - 24) / 5) ** 2 + ((Y - 24) / 8) ** 2 + ((X - 30) / 9) ** 2)
)  # fast lens
m3 = space3d.to_tensor(vp3[None].astype(np.float32))
print("3-D model space:", space3d)

# %% [markdown]
# `plot_model` sees the 3-D space and draws the map / side / front slice grid
# with linked crosshairs. Pass `x` / `y` / `z` (metres) to cut through a
# feature — here, the lens.

# %%
fig = swit.viewer.plot_model(m3, space3d, x=750.0, y=600.0, z=600.0)
fig

# %% [markdown]
# `volume` renders the cube directly. Giving an `isomin`/`isomax` band draws
# an isosurface instead of a translucent cloud — the clean way to see the
# fast lens as a body.

# %%
fig = swit.viewer.volume(
    m3, space3d, isomin=2350.0, isomax=2600.0, titles="fast lens (isosurface)"
)
fig

# %% [markdown]
# **4-D time-lapse.** A CO2 plume lowers velocity where it spreads. Build a
# baseline and a few monitor vintages, then *view the difference* — the
# signed change reads best on the `residual` (diverging) colormap with a
# symmetric percentile clip.


# %%
def _plume(cz, cy, cx, radius, amp):
    g = np.exp(
        -(
            ((Z - cz) / (0.6 * radius)) ** 2
            + ((Y - cy) / radius) ** 2
            + ((X - cx) / radius) ** 2
        )
    )
    return amp * g


base = vp3.copy()
monitors = [base - _plume(26, 24, 30, rr, 500.0) for rr in (4.0, 7.0, 10.0)]

m_diff = space3d.to_tensor((monitors[-1] - base)[None].astype(np.float32))
fig = swit.viewer.plot_model(
    m_diff, space3d, x=750.0, y=600.0, z=650.0, cmap="residual", pclip=99.5
)
fig

# %% [markdown]
# Evolution over the vintages is an animation. `animate_models` locks the
# color scale across frames (no flicker) and draws 2-D grids, so take a
# vertical section through the plume (a `(nz, nx)` slice at the plume's
# cross-line) for each vintage and scrub through them.

# %%
sec_space = swit.ModelSpace(n=(nz3, nx3), d=(dh3, dh3), fields=["dvp"])
sections = [
    sec_space.to_tensor((mon - base)[:, 24, :][None].astype(np.float32))
    for mon in monitors
]
fig = swit.viewer.animate_models(sections, sec_space, cmap="residual", pclip=99.5)
fig

# %% [markdown]
# **Next:** chapter 04 leaves torch entirely — the numpy/scipy signals
# toolbox that prepares data *before* it enters the differentiable loop.
