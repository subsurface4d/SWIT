<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/logo-dark.svg">
    <img src="docs/logo.svg" alt="SWIT" width="360"/>
  </picture>
</p>

<p align="center">
  <b>Seismic Waveform Inference Toolbox</b><br/>
  A pythonic, differentiable operator library for seismic
  inversion, imaging, monitoring, and Bayesian inference —
  acoustic, elastic, viscoelastic, anisotropic and
  visco-anisotropic wave physics, in 2-D and 3-D, on CPU and GPU.
</p>

<p align="center">
  <a href="https://github.com/subsurface4d/SWIT/actions/workflows/ci.yml"><img src="https://github.com/subsurface4d/SWIT/actions/workflows/ci.yml/badge.svg" alt="CI"/></a>
  <a href="https://swit.readthedocs.io/en/latest/"><img src="https://readthedocs.org/projects/swit/badge/?version=latest" alt="Docs"/></a>
  <a href="https://pypi.org/project/swit-suite/"><img src="https://img.shields.io/pypi/v/swit-suite" alt="PyPI"/></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache_2.0-blue.svg" alt="License: Apache-2.0"/></a>
  <a href="https://doi.org/10.5281/zenodo.25312828"><img src="https://zenodo.org/badge/DOI/10.5281/zenodo.25312828.svg" alt="DOI"/></a>
  <a href="pyproject.toml"><img src="https://img.shields.io/badge/python-3.11%20%7C%203.12%20%7C%203.13-blue" alt="Python"/></a>
</p>

<p align="center">
  <a href="https://subsurface4d.github.io/SWIT/">Website</a> ·
  <a href="https://swit.readthedocs.io/en/latest/">Documentation</a> ·
  <a href="tutorials/">Tutorials</a> ·
  <a href="examples/">Examples</a> ·
  <a href="CONTRIBUTING.md">Contributing</a>
</p>

---

Physics backends, data transforms, regularizers, and parametrizations
are all composable `Operator`s on typed vector spaces: chain them,
differentiate through them with autograd, and hand the resulting
`Problem` to a deterministic optimizer (`swit.minimize`) or to the
Bayesian stack (`swit.bayes.sample/fit/svgd/laplace`). Every workflow
runs two ways with zero duplication: a YAML config through the `swit`
CLI, or the same objects built by hand in a notebook.

## Install

| Path | Command | For |
| --- | --- | --- |
| pip | `pip install swit-suite` (imports as `swit`) | users |
| conda | `conda env create -f environment.yml && conda activate swit` | contributors |
| docker | `docker build -t swit .` (GPU) / `docker build --target cpu -t swit:cpu .` | clusters / CI |

Everything in the table below ships in the core install — wave engines,
Bayesian inference and the viewer included. The extras are
narrow: `[dev]` and `[docs]` for contributors, `[more]` for the opt-in
`cigvis` 3-D viewer.

Requires Python ≥ 3.11 (< 3.14) and `torch ≥ 2.4`; the daily-driver wave
engine is [deepwave](https://github.com/ar4/deepwave) (installed with the
core).

## Quickstart

**CLI + YAML** — a config points at prepared `.h5` inputs and sets the
physics, problem, and optimizer; the schema validates it:

```bash
swit init proj/ && cd proj                 # commented config.yaml template
swit check config.yaml --task inversion    # schema + input files
swit run   config.yaml --task inversion    # -> outputs/m_fwi<tag>.h5, d_fwi, loss maps, FWI.log
swit plot  outputs --tag _6Hz              # quick-look figures
```

**Notebook / script** — the same inversion, no framework in the way:

```python
import swit
from swit.signals import wavelets

space = swit.ModelSpace(n=(100, 200), d=(10.0, 10.0), fields=["vp"])
acq = swit.Acquisition.regular_2d(
    nsrc=8, src_x0=100.0, src_dx=240.0, src_z=20.0,
    nrec=100, rec_x0=10.0, rec_dx=20.0, rec_z=20.0, nt=1000, dt=0.002,
    wavelet=wavelets.ricker(f0=10.0, nt=1000, dt=0.002),
)
F = swit.physics.ScalarPropagator(space, acq)

d_obs = F.simulate(m_true)               # forward only — no autograd tape
prob = swit.Problem(F, d_obs, m0,
                    misfit_fn=swit.misfits.L2,
                    regularizer=swit.regularizers.Tikhonov(space, order=1))
result = swit.minimize(prob, method="lbfgs", niter_max=50)
m_fwi = result.m
```

End-to-end versions: [`examples/01_cli/`](examples/01_cli/) (YAML + CLI)
and [`examples/02_api/`](examples/02_api/) (Python API). The full list of 24
examples is in [`examples/`](examples/).

## Wave physics

Every engine is a `Propagator` — the same `forward`/`simulate` contract,
the same typed spaces, autograd end to end — so swapping physics is a
one-line change, and two of them can be inverted jointly through a
`JointProblem`.

| Engine | Physics | Notes |
| --- | --- | --- |
| `deepwave` | scalar, constant-density acoustic, isotropic elastic, scalar Born | the daily driver: GPU, shot-batched, finite differences |
| `deepsem` | acoustic, isotropic elastic, general anisotropic (VTI/TTI), viscoelastic, visco-anisotropic — each in 2-D **and** 3-D | pure-torch spectral elements on GLL quads/hexes; unstructured meshes with topography (gmsh); gradient checkpointing and `torch.compile` |
| `eikonal` | first-arrival traveltimes (2-D + 3-D) | factored Godunov relaxation, pure torch; implicitly differentiated adjoint via autograd |
| `dispersion` | surface-wave phase / group velocity curves | pure-torch surf96-style kernels, differentiable |
| `analytical` | homogeneous-space Green's functions | reference solutions for verification |
| `fibercable` | DAS strain / strain-rate | an operator over an elastic wavefield, arbitrary cable geometry |

The `deepsem` family carries the richest constitutive physics: bulk and
shear attenuation as a generalized standard linear solid (`Qkappa`,
`Qmu`), Thomsen anisotropy with a differentiable Bond rotation, moment-
tensor as well as point-force sources, and full-order Lagrange
source/receiver interpolation. Because the material build is plain
differentiable torch, autograd returns gradients directly in whichever
parameters you chose — velocities, Thomsen coefficients, or `Q`.

## What's in the box

| Layer | Highlights |
| --- | --- |
| `swit.core` | typed spaces, immutable `Acquisition`, runtime (device/dtype/seed), distributed primitives |
| `swit.operators` | composable, law-tested operator catalog: calculus, filtering, sampling, structure, pointwise |
| `swit.io` | HDF5 with axis metadata, SEG-Y, SEP, npy; lazy `ShotStore` for larger-than-memory data |
| `swit.physics` | the wave engines above, all as operators — see the table |
| `swit.models` | parametrizations: grids, B-spline/DCT/RBF bases, constitutive, geologic and rock-physics maps |
| `swit.problem` | `Problem`/`JointProblem`; misfits `L2/L1/GC/CC/W2/Envelope/Phase/DD`; regularizers, preconditioners, preprocessors, priors |
| `swit.solver` | `swit.minimize` (SD/CG/LBFGS/PLBFGS/TRN/PTRN); `swit.bayes` (NUTS/HMC/RWMH, SVI, SVGD, Laplace) → `Posterior` + ArviZ |
| `swit.signals` | off-loop processing: wavelets, filters, mutes, matching, gain, spectra, f-k, source signature, NRMS |
| `swit.viewer` | plotly figure families + FWI presets under one styling contract |
| `swit.workflow` | typed YAML schema, factory, forward/inversion/monitor/uncertainty runner with multiscale stages and wavelet update, `swit` CLI |

Design principles: operators compose instead of special-casing; forward
modeling and QC never build autograd tapes; everything a config can
build, a notebook user can build by hand.

## Learning it

- [`tutorials/`](tutorials/) — ten chapters, basics through workflow,
  written as jupytext scripts that build into notebooks.
- [`examples/`](examples/) — thirteen self-contained, CPU-runnable
  projects: multiscale FWI, multi-GPU DDP, joint FWI + traveltime, DAS,
  LSRTM/Born, robust misfits, parameterization and regularization,
  time-lapse monitoring, Bayesian UQ, traveltime tomography, and
  dispersion inversion.

## Citing

If SWIT contributes to your research, please cite the software —
metadata in [`CITATION.cff`](CITATION.cff) (GitHub's "Cite this
repository" button uses it directly). Please also cite the paper closest
to your study:

- If your study uses **refraction or reflection (body-wave) imaging**:
  Li, H., Li, J., Luo, S., Bem, T. S., Yao, H., & Huang, X. (2023).
  Continent‐continent collision between the South and North China plates
  revealed by seismic refraction and reflection at the southern segment
  of the Tanlu Fault Zone. *Journal of Geophysical Research: Solid Earth*,
  128(1), e2022JB025748. https://doi.org/10.1029/2022JB025748
- If your study uses **Bayesian inversion or uncertainty quantification**:
  Li, H., Wang, N., Durlofsky, L. J., & Biondi, B. L. (2026). Bayesian
  full‐waveform monitoring of CO<sub>2</sub> storage with fluid‐flow priors
  via generative modeling. *Journal of Geophysical Research: Machine
  Learning and Computation*, 3(3), e2025JH001190.
  https://doi.org/10.1029/2025JH001190
- If your study uses **DAS or surface-wave inversion and monitoring**:
  Li, H., Liu, J., Mao, S., Yuan, S., Clapp, R. G., & Biondi, B. L. (2025).
  Fiber‐optic seismic full waveform monitoring of groundwater dynamics.
  *Geophysical Research Letters*, 52(20), e2025GL117610.
  https://doi.org/10.1029/2025GL117610

**Methods and engines.** If your results depend on one of these
components, please also cite:

| If you use | Please cite |
| --- | --- |
| `deepwave` backend (the default wave engine) | Richardson, A. *Deepwave*. Zenodo. https://doi.org/10.5281/zenodo.3829886 |
| `deepsem` backend (spectral elements, SPECFEM formulation) | Komatitsch, D., & Vilotte, J.-P. (1998). *BSSA*, 88(2), 368–392. https://doi.org/10.1785/BSSA0880020368; Komatitsch, D., & Tromp, J. (1999). *GJI*, 139(3), 806–822. https://doi.org/10.1046/j.1365-246x.1999.00967.x |
| `dispersion` backend (surf96 algorithms) | Herrmann, R. B. (2013). *Seismological Research Letters*, 84(6), 1081–1088. https://doi.org/10.1785/0220110096 |
| `swit.bayes` (MCMC, VI, SVGD) | Bingham, E., et al. (2019). Pyro: Deep universal probabilistic programming. *JMLR*, 20(28), 1–6. https://jmlr.org/papers/v20/18-403.html |

SWIT is also built on PyTorch, NumPy, SciPy, ArviZ and gmsh.

<details>
<summary>BibTeX</summary>

```bibtex
@software{swit,
  author  = {Li, Haipeng},
  title   = {{SWIT}: Seismic Waveform Inference Toolbox},
  version = {1.0.1},
  year    = {2026},
  doi     = {10.5281/zenodo.25312828},
  url     = {https://doi.org/10.5281/zenodo.25312828}
}

@article{li2023tanlu,
  author  = {Li, Haipeng and Li, Junlun and Luo, Song and Bem, Terhemba Shadrach and Yao, Huajian and Huang, Xianliang},
  title   = {Continent-Continent Collision Between the {South} and {North China} Plates Revealed by Seismic Refraction and Reflection at the Southern Segment of the {Tanlu} Fault Zone},
  journal = {Journal of Geophysical Research: Solid Earth},
  volume  = {128},
  number  = {1},
  pages   = {e2022JB025748},
  year    = {2023},
  doi     = {10.1029/2022JB025748}
}

@article{li2026bayesian,
  author  = {Li, Haipeng and Wang, Nanzhe and Durlofsky, Louis J. and Biondi, Biondo L.},
  title   = {Bayesian Full-Waveform Monitoring of {CO$_2$} Storage With Fluid-Flow Priors via Generative Modeling},
  journal = {Journal of Geophysical Research: Machine Learning and Computation},
  volume  = {3},
  number  = {3},
  pages   = {e2025JH001190},
  year    = {2026},
  doi     = {10.1029/2025JH001190}
}

@article{li2025fiber,
  author  = {Li, Haipeng and Liu, Jingxiao and Mao, Shujuan and Yuan, Siyuan and Clapp, Robert G. and Biondi, Biondo L.},
  title   = {Fiber-Optic Seismic Full Waveform Monitoring of Groundwater Dynamics},
  journal = {Geophysical Research Letters},
  volume  = {52},
  number  = {20},
  pages   = {e2025GL117610},
  year    = {2025},
  doi     = {10.1029/2025GL117610}
}
```

</details>

## License

[Apache License 2.0](LICENSE). © 2026 Haipeng Li and SWIT contributors.
Earlier releases of SWIT (2021–2022, a Fortran/Python 2-D FWI package) were released under GPL-3.0; the current code is a complete rewrite. See [NOTICE](NOTICE).
