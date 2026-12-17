User guide
==========

SWIT's design rests on a handful of concepts. This page walks through
them in the order you meet them in practice.

Spaces and acquisition
----------------------

Every tensor in SWIT belongs to a typed vector space carrying named
axes with physical sampling — shape errors surface at construction, not
three layers deep:

.. code-block:: python

   space = swit.ModelSpace(n=(200, 400), d=(10.0, 10.0), fields=["vp"])
   m = space.zeros()                  # (1, 200, 400) on runtime defaults
   space.axis("z").coords             # depth coordinates in meters

``ModelSpace`` describes gridded Earth models ``(nfields, nz, [ny,]
nx)``; ``DataSpace`` describes waveform data ``(ncomp, nsrc, nrec,
nt)``; plain ``VectorSpace`` covers everything else (traveltimes,
dispersion curves, coefficients); ``ProductSpace`` combines spaces for
block problems. The immutable ``Acquisition`` holds geometry, timing,
wavelet, components, masks, and optional DAS cables — derived copies
via ``acq.replace(wavelet=...)``.

Runtime defaults (device, dtype, seed, logger) are process-global and
explicit:

.. code-block:: python

   swit.runtime.set_device("cuda")
   swit.runtime.set_dtype("float64")
   swit.runtime.set_seed(42)

Operators
---------

Physics, transforms, regularizer stencils, and parametrizations share
one abstraction: an ``Operator`` maps a domain space to a range space,
is an ``nn.Module`` (autograd flows through), and composes:

.. code-block:: python

   from swit.operators import GaussianSmoother, Gradient, VStack

   S = GaussianSmoother(space, sigma=50.0)
   D = Gradient(space)
   chain = D @ S                       # composition: D(S(x))
   stack = VStack([A, B])              # block column on a ProductSpace

Two evaluation regimes are spelled out in the API (never guessed):
``op(x)`` participates in autograd; ``op.simulate(x)`` never builds a
tape (detached, optionally chunked) — the QC/forward-study path. Linear
operators expose adjoints and pass dot-product tests; nonlinear ones
pass Jacobian tests.

Physics backends are operators too — ``ScalarPropagator``,
``ElasticPropagator``, ``EikonalPropagator``, ... map model space to
data space, so a DAS survey is just ``FiberCable(acq) @
ElasticPropagator(space, acq)``.

Problems
--------

``swit.Problem`` assembles physics, observed data, misfit,
regularizer, preconditioner, in-loop preprocessors, prior, and an
optional parametrization ``map`` into one evaluation API:

.. code-block:: python

   prob = swit.Problem(F, d_obs, m0, misfit_fn=swit.misfits.L2)

   d   = prob.simulate(m)         # forward through the chain — no tape
   J   = prob.value(m)            # objective under no_grad
   J, g = prob.value_and_grad(m)  # exactly one tape build + backprop
   logp = prob.log_prob(m)        # sigma-scaled Bayesian potential

The rule is absolute: ``simulate``/``value`` never build autograd
graphs; ``value_and_grad``/``hvp``/``log_prob`` build exactly one.
``swit.JointProblem([p1, p2], weights=...)`` sums problems sharing a
model space — joint physics, time-lapse couplings.

Deterministic inversion: ``swit.minimize``
------------------------------------------

A scipy-shaped front end over SWIT's own optimizers — SD, NLCG,
l-BFGS, preconditioned l-BFGS, truncated Newton — with a Wolfe line
search and box projection. The algorithms follow Nocedal (1980) for the
limited-memory BFGS update and Eisenstat & Walker (1996) for the
truncated-Newton forcing terms:

.. code-block:: python

   result = swit.minimize(prob, method="lbfgs", niter_max=50,
                          bounds=(1400.0, 4500.0))
   result.m, result.success, result.niter, result.J_history

Per-iteration ``callback``, box bounds, and gradient preconditioning
(``g <- P(g)``) are all keyword options.

Bayesian inference: ``swit.bayes``
----------------------------------

The Pyro-based stack mirrors PyMC's
verbs and consumes the same ``Problem.log_prob``:

.. code-block:: python

   post = swit.bayes.sample(prob, "nuts", chains=4, warmup=500,
                            draws=1000)                  # MCMC
   post = swit.bayes.fit(prob, guide="iaf", steps=2000)  # flow VI
   post = swit.bayes.svgd(prob, "rbf", n_particles=64)   # SVGD

   from swit.solver.bayes import diagnostics
   diagnostics.summarize(post)      # r-hat, ESS, HDI (ArviZ)
   post.save("results/run/posterior")   # NetCDF + mean/std model maps

Signals: off-loop preparation
-----------------------------

``swit.signals`` is a numpy/scipy toolbox that *prepares* inversion
inputs — it is never called inside the differentiable loop: wavelets,
zero-phase filtering, source-signature estimation, time-lapse matching
filters and NRMS, mute/weight design, gain, f-k, spectra. The canonical
flow is *design in numpy, apply in torch*: e.g. ``signals.masks`` builds
a weight array that becomes a differentiable ``TraceWeighter``
preprocessor.

Viewer
------

``swit.viewer`` renders plotly figures with axis metadata pulled from
spaces: six families (``line``, ``hist``, ``scatter``, ``image``,
``slices``, ``volume``) plus FWI presets (``plot_model``,
``plot_data_comparison``, ``plot_loss_curve``, ``plot_acquisition``,
posterior maps). Multi-panel figures come back with linked axes; the
same presets power ``swit plot``.

Workflow: configs, tasks, runs
------------------------------

The YAML front end is a single pydantic schema — unknown keys are hard
errors with suggestions (:doc:`config_reference`). The config points at
prepared ``.h5`` inputs; ``swit run config.yaml --task forward |
inversion | monitor | uncertainty`` runs one task and writes flat, tagged
output files (``m_fwi<tag>.h5``, ``d_fwi<tag>.h5``, ``loss_*<tag>.npy``,
``J_history<tag>.json``, ``FWI<tag>.log``) that ``swit plot`` and your
scripts consume. Multiscale continuation is a config-level stage list:
each stage names its (offline band-passed) input files and dot-path
overrides, and warm-starts from the previous stage's model.

Under ``torchrun``, deepwave problems shard shots across ranks with a
single gradient all-reduce per evaluation — the config is unchanged
(see ``examples/12_multigpu/``).

Extending SWIT
--------------

New misfits, regularizers, preconditioners, and priors are ordinary
classes/functions in ``swit.problem``; adding their name to the module's
``get()`` map and to the allowed names in ``swit.workflow.schema`` makes
them selectable from a config.
