SWIT — Seismic Waveform Inference Toolbox
==========================================

A pythonic, PyTorch-based, differentiable, operator-oriented library for
seismic waveform inversion, imaging, monitoring, and Bayesian inference.

Physics backends, data transforms, regularizers, and parametrizations
are composable operators on typed vector spaces; problems assembled
from them feed one deterministic optimizer front end
(:func:`swit.minimize`) and one Bayesian stack (``swit.bayes``). Every
workflow runs from a validated YAML config through the ``swit`` CLI or
as the same objects built by hand in a notebook.

Bayesian monitoring, one draw at a time
=======================================

Every frame below is one posterior sample from an HMC chain run in the
16-dimensional latent space of a generative CO2-plume prior: the plume
it decodes to over the baseline geology (the truth dashed on top), the
waveform it predicts at a single cross-well receiver against the
observed monitor trace, and its place in the chain's log-posterior
history. The whole chain — VAE decoder, Gassmann fluid substitution,
wave propagation — is one composed operator behind
:func:`swit.solver.bayes.sample`; the code is
`examples/22_generative_prior/
<https://github.com/subsurface4d/SWIT/tree/main/examples/22_generative_prior>`_.

.. raw:: html

   <iframe src="_static/hmc_movie.html" width="100%" height="660"
           style="border: none;" loading="lazy"
           title="HMC sampling of a CO2 plume posterior"></iframe>

.. toctree::
   :maxdepth: 1
   :caption: Contents

   getting_started
   user_guide
   api
   config_reference
   cli
   citing

Tutorials and examples
======================

- The 10-chapter jupytext course lives in `tutorials/
  <https://github.com/subsurface4d/SWIT/tree/main/tutorials>`_
  (rendered notebook pages will join these docs via myst-nb).
- Twenty-four integrated examples live in `examples/
  <https://github.com/subsurface4d/SWIT/tree/main/examples>`_ —
  Marmousi FWI (CLI and pure-API), joint two-physics inversion,
  time-lapse monitoring, Bayesian UQ, multi-GPU torchrun, and DAS
  elastic inversion.

Indices
=======

* :ref:`genindex`
* :ref:`search`
