# 11_sampler

Compare samplers against analytic Gaussian and mixture targets; no seismic forward problem.

```bash
python3 01_run.py
python3 02_plot.py
# Or launch only the numerical work:
bash submit.sh
```

`submit.sh` is a plain Bash launcher. Use an environment with SWIT and its dependencies installed. Plotting reads saved HDF5 files on CPU and writes HTML under `figures/`; it does not import `01_run.py`.

Each `outputs/<target>/<method>/` contains `samples.h5`, `mean_obs.h5`, and `covariance_obs.h5`. Seismic data, masks, and FWI bounds do not apply to these analytic targets.


## Folder layout

```text
inputs/     # Case inputs
outputs/    # Saved numerical results
figures/    # Plots generated from saved results
README.md   # Setup and usage
01_run.py      # Numerical run
02_plot.py     # Plot saved results
submit.sh   # Bash launcher
```
