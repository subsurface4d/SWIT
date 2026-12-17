# SWIT FWI benchmarks

Full-waveform-inversion benchmarks for SWIT, numbered `NN-name.ipynb`. The suite
is built around a single canonical inversion problem — a cross-well scalar FWI —
and reorganized so that each axis of the method is exercised in isolation, on top
of that one shared problem.

## Design

Two ideas separate the notebooks:

- **One canonical FWI benchmark, run under every physics.** `15` fixes the model,
  the survey and a deliberately minimal configuration (`L2` misfit, L-BFGS, no
  regularizer, no preconditioner) and runs it across the deepwave scalar,
  acoustic and elastic propagators; `16` repeats the identical test on the five
  DeepSEM spectral-element propagators. Physics is the only thing that changes, so
  these two notebooks validate every propagator + adjoint + inversion driver
  against the same reference.

- **Parameterization separated from physics.** *What* the optimizer updates is its
  own study (`21`–`23`), held identical to `15` on everything except the
  parameterization: geologic shape maps, pointwise/reduced-basis/rock transforms,
  and multi-parameter constitutive coordinates.

The component sweeps of the inversion machinery — optimizer, misfit,
regularizer, preconditioner — now live in [`../examples/`](../examples/) as
`05_optimizer`, `06_misfit`, `07_regularizer` and `08_preconditioner`.

## Runtime convention

Every notebook's imports cell ends with the same `# --- SWIT runtime ---` block:
precision, device and seed are set through `swit.core.runtime` before anything
else is built, then the versions in effect are printed.

```python
# --- SWIT runtime ---------------------------------------------------------
runtime.set_dtype("float32")            # SWIT default precision
runtime.set_device()                    # auto: cuda if available, else cpu
runtime.set_seed(0)

device, dtype = runtime.get_device(), runtime.get_dtype()
print(f"swit {swit.__version__} | torch {torch.__version__} | "
      f"dtype {dtype} | device {device}")
```

`float32`, the auto device and `set_seed(0)` are the default. The only exception
is `25-fwi-bayes.ipynb`, which uses `float64` because posterior sampling needs the
double precision; it says so on the `set_dtype` line. MPS is supported but never
auto-selected — add an explicit `runtime.set_device("mps")` on Apple Silicon.

## Physics — canonical benchmark

| # | Notebook | What it checks |
|---|---|---|
| 15 | `15-fwi-crosswell-fdm.ipynb` | canonical cross-well FWI across the deepwave scalar / acoustic / elastic propagators |
| 16 | `16-fwi-crosswell-sem.ipynb` | the same benchmark on the five DeepSEM propagators (acoustic, elastic, anisotropic-elastic, visco-elastic, visco-anisotropic-elastic) |

## Parameterization — what the optimizer updates

| # | Notebook | What it checks |
|---|---|---|
| 21 | `21-fwi-parameterization-geologic.ipynb` | geologic *shape* maps (fault, salt, magma, basin, subduction, Voronoi), each recovering its own structural truth on a dedicated surface-reflection survey |
| 22 | `22-fwi-parameterization-rock.ipynb` | the optimization *variable* and *dimension* — pointwise transforms of $v_p$ (Family A), reduced bases (Family B), and a CO₂-saturation rock-physics map |
| 23 | `23-fwi-parameterization-multiparameter.ipynb` | multi-parameter constitutive coordinates for acoustic $(v_p,\rho)$ and elastic $(v_p,v_s,\rho)$, measured through a leakage (crosstalk) matrix |

## Other applications

| # | Notebook | What it checks |
|---|---|---|
| 24 | `24-fwi-time-lapse.ipynb` | joint 4-D (time-lapse) FWI strategies on a blocky reservoir change |
| 25 | `25-fwi-bayes.ipynb` | Bayesian scalar FWI in an RBF basis — MAP, four posteriors, uncertainty maps (`float64`) |

## Shared helper

`helper/` holds the code several benchmarks share, defined once so it stays
consistent:

- `helper/crosswell.py` — the canonical cross-well model and acquisition
  (`build_model`, `build_acquisition`, `rmse`), used by the crosswell
  notebooks (`15`, `16`, `21`–`23`). A copy
  ships in `../examples/helper/` for the optimizer sweep in
  `../examples/05_optimizer/`.
- `helper/schemes.py` — the scalar parameterization harness (`Scheme`,
  `run_scheme`, `report`) and the shared solver constants (`METHOD = "lbfgs"`,
  `MOPT = niter_max=100, grad_scale=10`, `VP_BOX`), used by the parameterization
  notebooks.
- `helper/plotting.py` — matplotlib/numpy-only figure helpers, re-exported at
  package level so `from helper import plot_fields` works without a torch runtime.

## Notes

- The notebooks ship **un-executed** (no stored outputs). They run on a GPU with
  `swit` installed; run each top to bottom to reproduce its figures.
- `16-fwi-crosswell-sem.ipynb` and the acoustic branch of the parameterization
  notebooks probe the installed backend at import time (`HAS_ACOUSTIC`) and skip
  gracefully when a propagator is unavailable, rather than failing.
