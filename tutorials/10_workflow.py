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
# # Tutorial 10: The Workflow Layer and the Dual API
#
# **Learning goals**
#
# 1. Dual-API parity: everything the YAML front end does, you can
#    do by hand — the factory builds nothing a notebook cannot.
# 2. Typed configs: `load_config`, validation with precise errors,
#    dot-path `apply_overrides`, per-stage `stage_config`.
# 3. The factory: config -> live objects you already know.
# 4. The `swit` CLI and its tagged output files.

# %% [markdown]
# ### 1. One inversion, two faces
#
# The pure-API version (chapters 05-07):
#
# ```python
# space, m_init = swit.io.read("m_init.h5")
# acq = swit.io.hdf5.read_acquisition("survey.h5")
# _, d_obs = swit.io.read("d_obs.h5")
# F = swit.physics.ScalarPropagator(space, acq)
# prob = swit.Problem(F, d_obs, m_init, misfit_fn="l2")
# result = swit.minimize(prob, method="lbfgs", niter_max=50)
# ```
#
# And the same run as configuration — `swit run config.yaml --task
# inversion`. The task calls the same public entry points (`minimize`,
# `bayes.sample`), so results are identical by construction. The YAML
# only ever *points at* prepared files; geometry, wavelets, and
# band-limiting are done offline in Python.

# %%
import tempfile
from pathlib import Path

import swit
import swit.workflow as wf
from swit.io.hdf5 import write_acquisition
from tutorials.helper import toy_acquisition_2d, toy_model_2d

tmp = Path(tempfile.mkdtemp())

# The runner reads everything from files: write the toy inputs.
space, m_true, m_init = toy_model_2d()
acq = toy_acquisition_2d()
F = swit.physics.ScalarPropagator(space, acq)
d_obs = F.simulate(m_true)
swit.io.write(tmp / "m_int.h5", space, m_init)
swit.io.write(tmp / "d_obs.h5", F.range, d_obs)
write_acquisition(tmp / "survey.h5", acq)

(tmp / "config.yaml").write_text("""
project: toy
output:  outputs
inputs:
  survey: survey.h5
  m_int:  m_int.h5
  d_obs:  d_obs.h5
physics:
  propagator: scalar
  options: {npml: 20}
problem:
  misfit_fn: L2
optimizer:
  method: LBFGS
  niter_max: 8
multiscale:
  - tag: _a
    overrides: {optimizer.niter_max: 4}
  - tag: _b
    overrides: {optimizer.niter_max: 4, problem.misfit_fn: GC}
""")

cfg = wf.load_config(tmp / "config.yaml")  # relative paths -> tmp/
print(cfg.optimizer.method, "|", [s.tag for s in cfg.multiscale], "|", cfg.output)

# %% [markdown]
# ### 2. Validation that cannot drift
#
# The schema is one pydantic model tree with `extra="forbid"`: unknown or
# stale keys are *hard errors with suggestions* — a mistyped key can
# never be silently ignored. Names are case-insensitive (`LBFGS`, `L2`).

# %%
try:
    wf.validate_config({"optimizr": {"method": "lbfgs"}})
except ValueError as err:
    print(err)

# %%
print("\n".join(wf.TEMPLATE.splitlines()[:16]), "\n...")

# %% [markdown]
# ### 3. Dot-path overrides and stages
#
# `apply_overrides` re-validates a modified copy — the notebook
# equivalent of editing the YAML. `stage_config` is what the multiscale
# loop uses: the stage's `inputs` replace the global files, its
# `overrides` apply on top.

# %%
cfg2 = wf.apply_overrides(cfg, {"optimizer.niter_max": 20, "problem.misfit_fn": "gc"})
stage_b = wf.stage_config(cfg, 1)
print(
    cfg2.optimizer.niter_max,
    cfg2.problem.misfit_fn,
    "|",
    stage_b.optimizer.niter_max,
    stage_b.problem.misfit_fn,
)

# %% [markdown]
# ### 4. The factory: config -> objects you already know
#
# Each `build_*` returns exactly what the corresponding chapter built by
# hand — parity is auditable object by object.

# %%
acq_cfg = wf.load_acquisition(cfg)
space_cfg, m0 = wf.load_model(cfg.inputs.m_int, "m_int")
F_cfg = wf.build_propagator(cfg, space_cfg, acq_cfg)
print(
    type(acq_cfg).__name__,
    acq_cfg.nsrc,
    "shots |",
    type(F_cfg).__name__,
    F_cfg.domain.shape,
    "->",
    F_cfg.range.shape,
)

# %% [markdown]
# Parity, verified: run the config-built problem and the hand-built one
# side by side. The factory assembles the *same* objects, so the two
# inversions descend identically.

# %%
res_cfg = swit.minimize(
    wf.build_problem(cfg, F_cfg, d_obs, m0, space=space_cfg),
    method=cfg.optimizer.method,
    niter_max=cfg.optimizer.niter_max,
)
res_api = swit.minimize(
    swit.Problem(F, d_obs, m_init, misfit_fn="l2"),
    method="lbfgs",
    niter_max=8,
)
print(
    f"config J -> {res_cfg.J_history[-1]:.6e} | "
    f"hand-built J -> {res_api.J_history[-1]:.6e} | "
    f"identical: {abs(res_cfg.J_history[-1] - res_api.J_history[-1]) < 1e-9}"
)

# %% [markdown]
# ### 5. The runner and the CLI
#
# `Runner` is what `swit run` drives. Outputs land flat in `output`,
# each file name carrying the stage tag (plus any `--tag` suffix), so a
# directory of results is self-describing without an index file.

# %%
runner = wf.Runner(cfg)
runner.run("inversion")
print(sorted(p.name for p in Path(cfg.output).iterdir()))

# %% [markdown]
# ```console
# $ swit init proj/                              # commented config.yaml template
# $ swit check config.yaml --task inversion      # schema + input files
# $ swit run   config.yaml --task inversion      # -> outputs/m_fwi<tag>.h5, ...
# $ swit run   config.yaml --task forward --tag _test
# $ swit plot  outputs --tag _b                  # model, loss curve, data, misfit map
# ```
#
# Distributed deepwave runs launch the same command under `torchrun`
# (`-m swit.workflow.cli run ...`), sharding shots across ranks with
# identical results.
#
# *End of the curriculum — the `examples/` directory scales these toys to
# Marmousi, joint physics, DAS, and multi-GPU runs.*
