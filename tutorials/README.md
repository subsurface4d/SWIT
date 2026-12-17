# SWIT Tutorials

Ten focused chapters that walk the whole library, bottom to top, on a toy
problem small enough to run on any laptop CPU. Each chapter is a
[jupytext](https://jupytext.readthedocs.io) percent-format script: read it
as code, run it as a script, or convert it to a notebook.

## Curriculum

| Chapter | What you learn | Key API |
|---|---|---|
| [01_basics](01_basics.py) | Spaces and metadata, runtime defaults, acquisition, IO | `Axis`, `ModelSpace`, `DataSpace`, `ProductSpace`, `runtime.use`, `Acquisition.regular_2d/.replace`, `io.read/write`, `io.read_segy` |
| [02_operators](02_operators.py) | Operator anatomy, algebra, adjoints, law tests, block structure | `Operator`, `@ + * .T`, `dot_product_test`, `linearize`, `simulate`, `VStack`, `BlockDiagonal`, `Difference` |
| [03_models](03_models.py) | Parameterizations: grids, bases, constitutive, geologic, rock physics | `models.GridMap`, `DCTMap`, `RBFMap`, `VpIpMap`, `VoronoiMap`, `GassmannFluidSubstitution(phi=...)` |
| [04_signals](04_signals.py) | Off-loop prep: wavelets, filters, designature, masks, f-k | `signals.wavelets/filtering/signature/masks/fk`, `build_trace_weights` -> `TraceWeighter` |
| [05_physics](05_physics.py) | Forward modeling operators; batching; optional backends | `physics.ScalarPropagator`, `simulate` vs `__call__`, `shot_idxs`, per-call `wavelet=` |
| [06_problem](06_problem.py) | Misfits (incl. cycle-skipping-resistant), regularizers, priors, the Problem API | `misfits.L2/GC/CC`, `regularizers.Tikhonov/TotalVariation`, `priors.gaussian`, `Problem.value_and_grad`, `JointProblem` |
| [07_inversion](07_inversion.py) | End-to-end FWI, bounds, preconditioning, multiscale | `swit.minimize`, `InversionResult`, `bounds=`, `precond=`, off-loop `bandpass` stages |
| [08_monitoring](08_monitoring.py) | Time-lapse: cross-equalization, NRMS, double difference, joint 4D, CO2 rock physics | `signals.matching/metrics`, `Difference`, `BlockDiagonal`, `JointProblem`, `CO2RockPhysicsMap` |
| [09_bayesian](09_bayesian.py) | Posterior sampling, variational fits (incl. IAF flows), SVGD, diagnostics | `bayes.sample/fit/svgd`, `Posterior`, `diagnostics.summarize`, `plot_posterior_maps` |
| [10_workflow](10_workflow.py) | Dual API: YAML configs, factory, runner, CLI | `workflow.load_config/apply_overrides/stage_config`, `build_*`, `Runner`, `swit init/check/run/plot` |

`helper/` provides the shared toy fixtures (`toy_model_2d`,
`toy_acquisition_2d`, `toy_gather`, `layered_vp`) so every chapter is
self-contained and finishes in seconds to ~1 minute on CPU.

## How to run

From the repository root (so `tutorials.helper` imports resolve):

```bash
# as scripts
python tutorials/01_basics.py

# as notebooks
pip install jupytext
jupytext --to notebook tutorials/*.py     # writes tutorials/*.ipynb
jupyter lab tutorials/01_basics.ipynb
```

Figures use plotly via `swit.viewer`; in notebooks each cell ends with a
bare `fig` for inline display (no `.show()` calls anywhere).

## Optional dependencies by chapter

| Chapter | Needs beyond `pip install swit-suite` |
|---|---|
| 01-04, 06, 07, 08, 10 | nothing (deepwave and segyio ship with the core install) |
| 05 | no extras — the eikonal backend is pure torch |
| 09 | nothing — pyro-ppl and arviz ship with the core install |
