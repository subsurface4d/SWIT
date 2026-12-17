# 22_generative_prior

Latent-space plume inversion and inference with a trained VAE.

```bash
python3 01_run.py
python3 02_plot.py
# Or launch only the numerical work:
bash submit.sh
```

`submit.sh` is a plain Bash launcher. Use an environment with SWIT and its dependencies installed. Plotting reads saved HDF5 files on CPU and writes HTML under `figures/`; it does not import `01_run.py`.

Each inversion case saves SWIT HDF5 artifacts in `outputs/` or a case/stage subdirectory:

- `m_obs`, `m_int`, `m_fwi`: synthetic truth, physical starting model, physical recovered model.
- `d_obs`, `d_int`, `d_fwi`: observations and raw predictions from the starting and recovered models.
- `d_mask`, `m_mask`: data weights/masks and the parameter-space mask. All ones means no mask.
- `m_lb`, `m_up`: lower and upper optimizer bounds in **parameter space**. Infinity means unbounded.
- `misfit_map`, `loss_history`: final misfit map with the actual preprocessing/masking, and convergence history.

All names above have the `.h5` suffix. A model map also produces `parameters_int.h5` and `parameters_fwi.h5`; their space matches `m_mask`, `m_lb`, and `m_up`. Maps (`M`), preconditioners (`P`), regularizers (`R`), and preprocessing operators are defined before they are passed to `Problem`.

VAE checkpoints use PyTorch checkpoint I/O; seismic arrays use SWIT I/O. The run saves numeric movie frames under `outputs/movie_frames/`; `02_plot.py` renders the animation from those frames.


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
