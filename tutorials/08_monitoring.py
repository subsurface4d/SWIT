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
# # Tutorial 08: Time-Lapse (4D) Monitoring
#
# **Learning goals**
#
# 1. Vintages as `ProductSpace` elements; `Difference` as the coupling
#    operator.
# 2. Cross-equalization with `signals.matching` and NRMS QC with
#    `signals.metrics`.
# 3. The three inversion strategies: parallel, sequential, and
#    double-difference.
# 4. Joint 4D objectives: `BlockDiagonal` physics and `JointProblem`.
# 5. Hooking up CO2 rock physics for saturation-domain monitoring.

# %%
import numpy as np
import torch

import swit
from swit.operators import BlockDiagonal, Difference
from swit.physics import ScalarPropagator
from swit.signals import matching, metrics
from tutorials.helper import layered_vp, toy_acquisition_2d, toy_model_2d

# %% [markdown]
# ### 1. Baseline and monitor vintages
#
# The monitor model carries a CO2-plume velocity *decrease* in layer two.
# The pair lives naturally in `ProductSpace([M, M])`, and `Difference`
# extracts the 4D signal `m1 - m0`.

# %%
space, m_base, m_init = toy_model_2d(anomaly=0.0)
plume = layered_vp(
    space.nz,
    space.nx,
    space.dz,
    velocities=(0.0, 0.0, 0.0),
    anomaly=-150.0,
    anomaly_center=(180.0, 300.0),
)
m_mon = m_base + space.to_tensor(plume[None])

vintages = swit.ProductSpace([space, space], label="4d")
m4 = vintages.concat([m_base, m_mon])
D = Difference(space)
fig = swit.viewer.plot_model(D(m4), space, titles="true 4D change", cmap="RdBu")
fig

# %% [markdown]
# ### 2. Surveys never repeat perfectly
#
# Simulate both vintages, then corrupt the monitor with a residual
# wavelet distortion and a mild amplitude bias — the classic
# non-repeatability that swamps the 4D signal.

# %%
acq = toy_acquisition_2d(nx=space.nx, dh=space.dz, nsrc=2, nt=400, dt=0.002)
F = ScalarPropagator(space, acq, npml=20)

d_base = F.simulate(m_base).cpu().numpy()
d_mon_clean = F.simulate(m_mon).cpu().numpy()

rng = np.random.default_rng(0)
d_mon = 1.06 * np.roll(d_mon_clean, 2, axis=-1)  # bias + 4 ms shift
d_mon += 0.002 * d_base.std() * rng.standard_normal(d_mon.shape)

# %% [markdown]
# ### 3. Cross-equalization and NRMS QC
#
# `estimate_matching_filter` finds the Wiener filter mapping monitor onto
# baseline (least squares over all traces); NRMS quantifies repeatability
# before/after. Only acquisition artifacts should be removed — the true
# 4D difference survives.

# %%
filt = matching.estimate_matching_filter(d_base[0], d_mon[0])
d_mon_eq = d_mon.copy()
d_mon_eq[0] = matching.apply_matching_filter(d_mon[0], filt)

nrms_raw = metrics.nrms(d_base, d_mon)  # per trace
nrms_eq = metrics.nrms(d_base, d_mon_eq)
nrms_true = metrics.nrms(d_base, d_mon_clean)
print(
    f"median NRMS  raw: {100 * np.median(nrms_raw):.1f}% | "
    f"equalized: {100 * np.median(nrms_eq):.1f}% | "
    f"true 4D signal: {100 * np.median(nrms_true):.1f}%"
)

fig = swit.viewer.hist(
    nrms_raw.ravel(),
    compare=nrms_eq.ravel(),
    titles="NRMS before/after cross-equalization",
)
fig

# %%
fig = swit.viewer.image(
    [d_mon[0, 0] - d_base[0, 0], d_mon_eq[0, 0] - d_base[0, 0]],
    titles=["monitor - baseline (raw)", "after equalization"],
    sync=True,
)
fig

# %% [markdown]
# ### 4. Parallel and sequential strategies
#
# The simplest 4D workflows invert each vintage on its own. **Parallel**:
# invert baseline and monitor independently from the same start, then
# difference the two recovered models. **Sequential**: warm-start the
# monitor inversion from the recovered baseline. Both are a couple of
# `minimize` calls — but any non-repeatability the equalization missed leaks
# straight into the difference image, which is exactly what the
# double-difference strategy below suppresses.

# %%
d_base_t = torch.as_tensor(d_base, dtype=torch.float32)
d_mon_t = torch.as_tensor(d_mon_eq, dtype=torch.float32)

res_base = swit.minimize(
    swit.Problem(F, d_base_t, m_init, misfit_fn="l2"), method="lbfgs", niter_max=8
)
res_mon = swit.minimize(
    swit.Problem(F, d_mon_t, m_init, misfit_fn="l2"), method="lbfgs", niter_max=8
)
dm_parallel = res_mon.m - res_base.m

# Sequential: the monitor inversion starts from the baseline result.
res_mon_seq = swit.minimize(
    swit.Problem(F, d_mon_t, res_base.m, misfit_fn="l2"), method="lbfgs", niter_max=8
)
dm_sequential = res_mon_seq.m - res_base.m

fig = swit.viewer.plot_model(
    [D(m4), dm_parallel, dm_sequential],
    space,
    titles=["true change", "parallel", "sequential"],
    cmap="RdBu",
    sync=True,
)
fig

# %% [markdown]
# ### 5. Double-difference inversion
#
# Instead of inverting the monitor data directly, invert the *composite*
# `d_dd = d_mon - d_base + F(m_base)` starting from the baseline model:
# acquisition-consistent errors cancel, and only the 4D update remains.
# (`monitor.method: double_difference` in the workflow config.)

# %%
m_base_inv = res_base.m  # the inverted baseline
d_syn_base = F.simulate(m_base_inv).cpu().numpy()

d_dd = torch.as_tensor(d_mon_eq - d_base + d_syn_base, dtype=torch.float32)
prob_dd = swit.Problem(F, d_dd, m_base_inv, misfit_fn="l2")
res = swit.minimize(prob_dd, method="lbfgs", niter_max=6)
print(res)

fig = swit.viewer.plot_model(
    [D(m4), res.m - m_base_inv],
    space,
    titles=["true change", "double-difference"],
    cmap="RdBu",
    sync=True,
)
fig

# %% [markdown]
# ### 6. Joint 4D objectives on the vintage ProductSpace
#
# `BlockDiagonal([F, F])` propagates both vintages of `m4` at once —
# one `Problem` over the stacked data. Coupling between vintages enters
# as a regularizer built on `Difference` (penalize wild 4D updates), or
# via `JointProblem` when the vintages need different misfits or weights.

# %%
from swit.problem.regularizers import Regularizer


class VintageCoupling(Regularizer):
    """||m1 - m0||^2 on the vintage pair — smallest-change coupling."""

    def __init__(self, part_space):
        super().__init__(swit.ProductSpace([part_space, part_space]))
        self.diff = Difference(part_space)

    def forward(self, m):
        return torch.sum(self.diff(m) ** 2)


F4 = BlockDiagonal([F, F])
d4 = F4.range.concat(
    [torch.as_tensor(d_base), torch.as_tensor(d_mon_eq, dtype=torch.float32)]
)
m4_init = vintages.concat([m_base_inv, m_base_inv])

prob_4d = swit.Problem(
    F4, d4, m4_init, regularizer=VintageCoupling(space), reg_weight=1e-4
)
J, g = prob_4d.value_and_grad(m4_init)
g_base, g_mon = vintages.split(g)
print(f"joint 4D objective {J:.3e}; per-vintage gradients {tuple(g_base.shape)}")

# Different misfits per vintage instead? That is problem-level structure:
joint = swit.JointProblem(
    [
        swit.Problem(F4, d4, m4_init, misfit_fn="l2"),
        swit.Problem(F4, d4, m4_init, misfit_fn="gc"),
    ],
    weights=[1.0, 0.5],
)
print("JointProblem value:", f"{joint.value(m4_init):.3e}")

# %% [markdown]
# ### 7. CO2 rock physics: monitor in saturation, not velocity
#
# `CO2RockPhysicsMap` assembles Batzle-Wang brine, the Span & Wagner CO2
# EOS table, Brie mixing, and Gassmann substitution into one `Map` from
# CO2 saturation to elastic property *changes* — so the monitoring
# unknown becomes the physically meaningful `sw` field (plug it into
# `Problem(map=...)` to invert saturation directly).

# %%
co2 = swit.models.CO2RockPhysicsMap(
    space,
    temperature=45.0,
    pressure=12.0,
    salinity=0.05,  # reservoir conditions
    K_dry=6.0,
    G_dry=4.0,
    K_min=37.0,
    Rho_min=2650.0,
    phi=0.2,
)
sco2 = torch.linspace(0.0, 0.8, 60)
vp_sat, _, rho_sat = co2.saturated_properties(sco2)
fig = swit.viewer.line(
    [vp_sat, rho_sat],
    x=sco2,
    labels=["vp (m/s)", "rho (kg/m3)"],
    titles="Gassmann response to CO2 saturation",
)
fig

# %% [markdown]
# The workflow version of this chapter is `swit run config.yaml --task
# monitor`: point `monitor.m_base` at the baseline model (or leave it
# null to invert it first), `monitor.d_mon` at the repeat survey, choose
# `method: parallel | sequential | double_difference | joint` — and QC
# `dm<tag>.h5` with `swit plot outputs`.
#
# **Next:** chapter 09 replaces the point estimate with a full posterior.
