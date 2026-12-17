Configuration reference
=======================

One YAML file describes a job. It points at prepared ``.h5`` inputs
(survey, models, data, masks — written offline with ``swit.io``) and sets
the physics, the inverse problem, the optimizer, and optional
``multiscale`` / ``monitor`` / ``inference`` blocks. The *task* is not
part of the file: it is the ``--task`` argument of ``swit run``.

The schema is a single pydantic model tree (``swit.workflow.schema.Config``)
with ``extra="forbid"``: unknown or stale keys are hard errors with
did-you-mean suggestions; names (``LBFGS``, ``L2``, ``Tikhonov``) are
case-insensitive; relative paths resolve against the config file's
directory. The ``problem`` block mirrors the objective it assembles::

   phi(m) = L< W d , W A P M m >  +  w R(M m)

with one sub-block per letter: misfit ``L`` (``misfit_fn``), preprocessor
``W``, propagator ``A`` (``physics``), preconditioner ``P``, parameterizer
``M``, regularizer ``R``.

Template (what ``swit init`` writes)
------------------------------------

.. code-block:: yaml

   # ******************************************************************************
   #           Seismic Waveform Inference Toolbox (SWIT) Configuration            #
   # ******************************************************************************
   # The task is a CLI argument, not a YAML key:
   #     swit check config.yaml --task inversion
   #     swit run   config.yaml --task forward | inversion | monitor | uncertainty
   #     swit run   config.yaml --task inversion --tag test
   # Relative paths below resolve against the directory of this file.

   # -----------------------------------------------------------------------------
   # GLOBAL PROJECT SETTINGS
   # -----------------------------------------------------------------------------
   project:   "project"                # Project name
   output:    "outputs"                # Output directory (flat; file names carry the tag)
   log_level: "WARNING"                # Options: DEBUG, INFO, WARNING, ERROR
   device:    null                     # Options: cuda, cuda:0, cpu; null: auto
   dtype:     "float32"                # Options: float32, float64
   seed:      null                     # Optional: int for reproducible runs

   # -----------------------------------------------------------------------------
   # INPUTS (SURVEY, MODELS, DATA, MASKS — ALL .h5 FILES PREPARED IN ADVANCE)
   # -----------------------------------------------------------------------------
   inputs:
     # Required Inputs
     survey: "inputs/survey.h5"        # Acquisition (sources/receivers/wavelet/fiber)
     m_syn:  "inputs/m_syn.h5"         # True model      -> 'forward' task
     m_int:  "inputs/m_int.h5"         # Initial model   -> 'inversion' task
     d_obs:  "inputs/d_obs.h5"         # Observed data   -> 'inversion' task

     # Optional dual grid (the model space itself is read from m_int)
     space_phy: null                   # Physics-grid space file; null: same grid as m_int

     # Constraints & Masks (Optional)
     m_mask: null                      # Model gradient mask (e.g. water layer)
     m_lb:   null                      # Lower-bound model (requires optimizer.bound=true)
     m_ub:   null                      # Upper-bound model (requires optimizer.bound=true)
     d_mask: null                      # Data mask / weights, applied to both misfit sides
     w_mask: null                      # Data mask for wavelet estimation (early arrivals)

   # -----------------------------------------------------------------------------
   # WAVE PROPAGATION SETTINGS
   # -----------------------------------------------------------------------------
   physics:
     propagator: "scalar"              # Options: scalar, acoustic, elastic,
                                       #          scalar_born, eikonal, analytical
     output_path: null                 # 'forward' output; null -> <output>/d_syn_<tag>.h5
     options:                          # Passed verbatim to the propagator constructor
       free_surface: true
       npml: 20
       accuracy: 4
       nsrc_per_rank: 4                # Sources per GPU per batch (memory control)

   # -----------------------------------------------------------------------------
   # DETERMINISTIC OPTIMIZATION
   # -----------------------------------------------------------------------------
   optimizer:
     method: "LBFGS"                   # Options: SD, NLCG, LBFGS, PLBFGS, TRN, PTRN
     niter_max: 10                     # Max iterations
     grad_scale: 20.0                  # First-step scaling of the objective
     conv: 1.0e-4                      # Convergence tolerance (relative cost)
     lbfgs_memory: 5                   # L-BFGS history size
     nls_max: 6                        # Max line-search trials
     bound: false                      # Box constraints (uses inputs.m_lb / m_ub)
     debug: false                      # Verbose optimizer output
     log_file: "FWI.log"               # Optimizer log -> <output>/FWI_<tag>.log

   # -----------------------------------------------------------------------------
   # INVERSION PROBLEM DEFINITION
   # phi(m) = L< W d , W A P M m >  +  w R(M m)
   # -----------------------------------------------------------------------------
   problem:
     # Misfit Function: L
     misfit_fn: "L2"                   # Options: L2, L1, GC, CC, W2, Envelope, Phase, DD
     misfit_options: {}                # Optional misfit constructor kwargs

     # Source Wavelet Update (Wiener deconvolution at the start of each stage)
     wavelet:
       update: false                   # Enable source wavelet update
       use_mask: false                 # Apply inputs.w_mask during estimation
       stack_all: false                # Stack all shots into one common wavelet
       stack_percent: 0.8              # Fraction of most-coherent shots kept in the stack
       taper_percent: 0.0              # Cosine taper fraction at the wavelet ends

     # Model Parameterization: M
     parameterizer:
       type: null                      # Options: null (grid), vp, vprho, vpip,
                                       #          vpvsrho, vpvsip, ipisrho, vpratioip
       use_log: false                  # Optimize log(m) instead of m

     # Gradient Preconditioning: P
     preconditioner:
       use_mask: false                 # Multiply the gradient by inputs.m_mask
       smoother: null                  # Gaussian smoothing sigma [z, x] or [z, y, x] (m)

     # Data Preprocessing: W  (applied to BOTH observed and synthetic data)
     preprocessor:
       use_mask: false                 # Apply inputs.d_mask
       normalize: false                # Trace normalization (amplitude balancing)
       normalize_method: "max"         # Options: max, abs, rms
       mute_percentile: null           # Drop traces above this misfit percentile (0-1)

     # Regularization: R
     regularizer:
       type: null                      # Options: null, Tikhonov, TV
       reg_weight: 0.0                 # Weight relative to the initial data misfit
       order: 1                        # Tikhonov derivative order (0, 1, 2)

     # Prior (uncertainty task only)
     prior:
       type: null                      # null, gaussian, uniform, laplace, lognormal
       options: {}                     # e.g. {mean: 3000.0, std: 200.0}
     sigma: 1.0                        # Per-sample data-noise std (data units)

   # -----------------------------------------------------------------------------
   # MULTI-SCALE SCHEDULE
   # -----------------------------------------------------------------------------
   # If defined, 'run --task inversion' iterates through these stages. Stage data
   # are prepared offline (band-pass in Python, write .h5). Results of stage i
   # (m_fwi_<tag>.h5) become the initial model of stage i+1 unless inputs.m_int is
   # given explicitly. Output files carry the stage tag (plus the --tag suffix).
   #
   # multiscale:
   #   - tag: "5Hz"
   #     inputs:
   #       survey: "inputs/survey_5Hz.h5"
   #       d_obs:  "inputs/d_obs_5Hz.h5"
   #     overrides:
   #       optimizer.niter_max: 20
   #       problem.preconditioner.smoother: [40, 40]
   #   - tag: "10Hz"
   #     inputs:
   #       survey: "inputs/survey_10Hz.h5"
   #       d_obs:  "inputs/d_obs_10Hz.h5"
   #     overrides:
   #       optimizer.niter_max: 20
   #       problem.regularizer.reg_weight: 0.01

   # -----------------------------------------------------------------------------
   # TIME-LAPSE MONITORING ('run --task monitor')
   # -----------------------------------------------------------------------------
   # monitor:
   #   method: "sequential"            # parallel | sequential | double_difference
   #   d_mon:  "inputs/d_mon.h5"       # Monitor-survey data (baseline uses inputs.d_obs)
   #   m_base: null                    # Baseline model; null -> invert it first

   # -----------------------------------------------------------------------------
   # BAYESIAN INFERENCE ('run --task uncertainty')
   # -----------------------------------------------------------------------------
   # inference:
   #   strategy: "NUTS"                # NUTS | HMC | RWMH | SVI | SVGD
   #   num_samples: 100                # Draws kept per chain (MCMC) / particles (SVGD)
   #   warmup_steps: 50                # MCMC warmup, or SVI/SVGD optimization steps
   #   num_chains: 1
   #   options: {}                     # Strategy extras, e.g. {guide: mvn, lr: 0.01,
   #                                   #   kernel: rbf, temperature: 2.0}

   # -----------------------------------------------------------------------------
   # END OF CONFIG FILE
   # -----------------------------------------------------------------------------

Multiscale stages
-----------------

``multiscale`` is a list. Each stage has a ``tag`` (appended to every
output file name), an ``inputs`` mapping that replaces global input
files for that stage (typically a band-passed ``d_obs`` and the matching
``survey`` with a band-passed wavelet — prepared offline), and dot-path
``overrides`` (``optimizer.niter_max: 20``,
``problem.preconditioner.smoother: [40, 40]``). Stage *i+1* warm-starts
from ``m_fwi_<tag_i>.h5`` unless its ``inputs.m_int`` is set explicitly.

Outputs
-------

Everything lands flat in ``output``, each name carrying the stage tag and
any ``--tag`` suffix:

===========================  =================================================
``m_int_<tag>.h5``            model a stage started from
``m_fwi_<tag>.h5``            model a stage produced
``d_int_<tag>.h5``            synthetics of the starting model (physical units)
``d_fwi_<tag>.h5``            synthetics of the result
``loss_int_<tag>.npy``        per-trace misfit map ``(nsrc, nrec)`` at the start
``loss_fwi_<tag>.npy``        per-trace misfit map at the end
``J_history_<tag>.json``      convergence record (``J_history``, ``niter``, ...)
``FWI_<tag>.log``             optimizer iteration table
``survey_updated_<tag>.h5``   acquisition with the re-estimated wavelet
``d_mask_updated_<tag>.npy``  data mask after dynamic muting
``m_base / m_mon / dm``      monitor task models (+ ``nrms_<tag>.npy``)
``posterior_<tag>/``          uncertainty task (+ ``posterior_mean/std``)
``swit_<tag>.log``            runtime log
===========================  =================================================
