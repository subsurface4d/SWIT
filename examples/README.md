# Examples

Run numbered numerical scripts in order; render saved results with the final numbered plot script. Each folder has a plain Bash `submit.sh`. Run commands from the example folder. Launch it with `bash submit.sh`.

| Folder | Case |
| --- | --- |
| [01_cli](01_cli/) | Marmousi scalar FWI configured through the workflow YAML. |
| [02_api](02_api/) | The Marmousi inversion through the Python API. |
| [03_operators](03_operators/) | Coarse-grid FWI with explicit model mapping, smoothing, masking, and regularization. |
| [04_multiscale](04_multiscale/) | Frequency stages with warm starts and explicit trace windows. |
| [05_optimizer](05_optimizer/) | Compare optimization methods on one Marmousi problem. |
| [06_misfit](06_misfit/) | Compare data misfit functions on one Marmousi problem. |
| [07_regularizer](07_regularizer/) | Compare model regularizers with a common starting model. |
| [08_preconditioner](08_preconditioner/) | Compare gradient preconditioners and unpreconditioned references. |
| [09_parameterization](09_parameterization/) | DCT model representations and regularized model denoising. |
| [10_joint_physics](10_joint_physics/) | Waveform-only and joint waveform/gravity inversion. |
| [11_sampler](11_sampler/) | Compare samplers against analytic Gaussian and mixture targets; no seismic forward problem. |
| [12_multigpu](12_multigpu/) | Shot-sharded Marmousi FWI using the workflow configuration. |
| [13_das_elastic](13_das_elastic/) | Marine elastic DAS inversion on Marmousi, with log-parameterized elastic fields. |
| [14_das_vs_geophone](14_das_vs_geophone/) | Compare DAS and ocean-bottom geophone inversions. |
| [15_traveltime](15_traveltime/) | GO_3D_OBS traveltime tomography followed by waveform refinement. |
| [16_surfacewave](16_surfacewave/) | Compare windowed MASW, wave-equation dispersion inversion, and FWI. |
| [17_viscoelastic_topo](17_viscoelastic_topo/) | Invert shear velocity under topography with fixed attenuation. |
| [18_anisotropic](18_anisotropic/) | Anisotropic elastic inversion on Valhall. |
| [19_timelapse](19_timelapse/) | Baseline, monitor, and joint time-lapse inversion on Sleipner. |
| [20_inference](20_inference/) | RBF-parameterized Bayesian waveform inference with HMC, Laplace, VI, and SVGD. |
| [21_uncertainty](21_uncertainty/) | Level-set salt inversion and posterior uncertainty. |
| [22_generative_prior](22_generative_prior/) | Latent-space plume inversion and inference with a trained VAE. |
| [23_structural_imaging](23_structural_imaging/) | Born least-squares imaging with a fixed background. |
| [24_viscoelastic_3d](24_viscoelastic_3d/) | Forward-only 3-D viscoelastic and elastic earthquake/DAS simulations. |

Outputs use SWIT I/O and retain their model/data spaces. `m_obs` is synthetic truth; `m_int` and `m_fwi` are physical models. Bounds and model masks remain in optimizer parameter space. Every sweep/stage saves a separate case.

The `models/` directory contains source datasets and acquisition scripts; these are inputs, not runnable inversion cases. Many seismic examples require downloaded models and substantial compute. Multi-GPU launchers specify their process count in `submit.sh`.

## Folder layout

```text
inputs/     # Case inputs
outputs/    # Saved numerical results
figures/    # Plots generated from saved results
README.md   # Setup and usage
01_run.py   # Numerical run (or numbered stages)
02_plot.py  # Plot saved results (or the final numbered stage)
submit.sh   # Bash launcher
```

Every numbered example uses this layout. The scripts create these directories when needed, so a fresh checkout may not contain empty directories.

When physical and optimization spaces differ, use `space_phy` and `space_opt`. Additional intermediate spaces keep descriptive names, such as `space_plume` or `space_base`.
