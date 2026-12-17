Citing SWIT
===========

If SWIT contributes to your research, please cite the software:

    Li, H. (2026). *SWIT: Seismic Waveform Inference Toolbox* (Version 1.0.1)
    [Computer software]. https://doi.org/10.5281/zenodo.25312828

Please also cite the paper closest to your study.

Refraction or reflection (body-wave) imaging
--------------------------------------------

Li, H., Li, J., Luo, S., Bem, T. S., Yao, H., & Huang, X. (2023).
Continent‐continent collision between the South and North China plates
revealed by seismic refraction and reflection at the southern segment of the
Tanlu Fault Zone. *Journal of Geophysical Research: Solid Earth*, 128(1),
e2022JB025748. https://doi.org/10.1029/2022JB025748

Bayesian inversion or uncertainty quantification
------------------------------------------------

Li, H., Wang, N., Durlofsky, L. J., & Biondi, B. L. (2026). Bayesian
full‐waveform monitoring of CO\ :sub:`2` storage with fluid‐flow priors via
generative modeling. *Journal of Geophysical Research: Machine Learning and
Computation*, 3(3), e2025JH001190. https://doi.org/10.1029/2025JH001190

DAS or surface-wave inversion and monitoring
--------------------------------------------

Li, H., Liu, J., Mao, S., Yuan, S., Clapp, R. G., & Biondi, B. L. (2025).
Fiber‐optic seismic full waveform monitoring of groundwater dynamics.
*Geophysical Research Letters*, 52(20), e2025GL117610.
https://doi.org/10.1029/2025GL117610

Methods and engines
-------------------

If your results depend on one of these components, please also cite:

``deepwave`` backend (the default wave engine)
   Richardson, A. *Deepwave*. Zenodo. https://doi.org/10.5281/zenodo.3829886

``deepsem`` backend (spectral elements, SPECFEM formulation)
   Komatitsch, D., & Vilotte, J.-P. (1998). *Bulletin of the Seismological
   Society of America*, 88(2), 368–392. https://doi.org/10.1785/BSSA0880020368

   Komatitsch, D., & Tromp, J. (1999). *Geophysical Journal International*,
   139(3), 806–822. https://doi.org/10.1046/j.1365-246x.1999.00967.x

``dispersion`` backend (surf96 algorithms)
   Herrmann, R. B. (2013). Computer Programs in Seismology. *Seismological
   Research Letters*, 84(6), 1081–1088. https://doi.org/10.1785/0220110096

``swit.bayes`` (MCMC, VI, SVGD)
   Bingham, E., et al. (2019). Pyro: Deep universal probabilistic
   programming. *Journal of Machine Learning Research*, 20(28), 1–6.
   https://jmlr.org/papers/v20/18-403.html

SWIT is also built on PyTorch, NumPy, SciPy, ArviZ and gmsh.

BibTeX
------

.. code-block:: bibtex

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
