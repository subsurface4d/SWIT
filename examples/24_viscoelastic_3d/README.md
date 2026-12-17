# 24_viscoelastic_3d

Forward-only 3-D viscoelastic and elastic earthquake/DAS simulations.

```bash
python3 01_run.py
python3 02_plot.py
# Or launch only the numerical work:
bash submit.sh
```

`submit.sh` is a plain Bash launcher. Use an environment with SWIT and its dependencies installed. Plotting reads saved HDF5 files on CPU and writes HTML under `figures/`; it does not import `01_run.py`.

Each forward case (`outputs/viscoelastic/`, `outputs/elastic/`) saves `m_obs.h5` and `d_syn.h5`. There is no initial or inverted model for this example. `SWIT_SMOKE=1` uses shorter records.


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
