# 16_surfacewave

Compare windowed MASW, wave-equation dispersion inversion, and FWI.

```bash
python3 00_run_all.py
python3 06_plot_all.py
# Or launch only the numerical work:
bash submit.sh
```

`submit.sh` is a plain Bash launcher. Use an environment with SWIT and its dependencies installed. The launcher defaults to four processes; edit the process count to match your GPUs. Plotting reads saved HDF5 files on CPU and writes HTML under `figures/`; it does not import `00_run_all.py`.

`00_run_all.py` executes the numbered numerical stages in order. Pass prefixes to select stages, for example `python3 00_run_all.py 02 03`; their preceding outputs must already exist. Set `SWIT_NPROC=4` to distribute supported inversion stages. Plot/compare stages are excluded from the run.

Each inversion case saves SWIT HDF5 artifacts in `outputs/` or a case/stage subdirectory:

- `m_obs`, `m_int`, `m_fwi`: synthetic truth, physical starting model, physical recovered model.
- `d_obs`, `d_int`, `d_fwi`: observations and raw predictions from the starting and recovered models.
- `d_mask`, `m_mask`: data weights/masks and the parameter-space mask. All ones means no mask.
- `m_lb`, `m_up`: lower and upper optimizer bounds in **parameter space**. Infinity means unbounded.
- `misfit_map`, `loss_history`: final misfit map with the actual preprocessing/masking, and convergence history.

All names above have the `.h5` suffix. A model map also produces `parameters_int.h5` and `parameters_fwi.h5`; their space matches `m_mask`, `m_lb`, and `m_up`. Maps (`M`), preconditioners (`P`), regularizers (`R`), and preprocessing operators are defined before they are passed to `Problem`.

For MASW, `m_obs` is the true heterogeneous 2-D model; `m_int` and `m_fwi` are the fitted layered models. Each file retains its own SWIT space. Numbered stage directories also retain picked curves and intermediate arrays for subsequent stages.


## Folder layout

```text
inputs/     # Case inputs
outputs/    # Saved numerical results
figures/    # Plots generated from saved results
README.md   # Setup and usage
00_run_all.py      # Numerical run
06_plot_all.py     # Plot saved results
submit.sh   # Bash launcher
```
