Command-line interface
======================

Five commands (a `Typer <https://typer.tiangolo.com>`_ app); every one
supports ``-h/--help``. The task is always a command-line argument,
never a config key.

.. code-block:: text

   swit init  [dir] [--force]                  # write a commented config.yaml
   swit check config.yaml --task TASK          # validate config + input files
   swit run   config.yaml --task TASK [--tag]  # forward | inversion | monitor | uncertainty
   swit plot  <file | output-dir> [--tag]      # quick-look figures
   swit dashboard [results-root] [--port]      # read-only Dash results browser
   swit --version

``--verbose/-v`` (before the command) switches on debug logging and full
tracebacks; without it failures are reported as one ``[failed] ...``
line with exit code 1.

swit init
---------

Writes the fully commented template ``config.yaml`` (see
:doc:`config_reference`) into ``dir`` (default ``.``, created if
missing). Refuses to overwrite an existing file unless ``--force``.

swit check
----------

Validates the YAML against the schema (unknown keys are hard errors with
did-you-mean suggestions; names are case-insensitive) and verifies that
every input file the task needs exists — including per-stage inputs and
the files implied by switches (``optimizer.bound`` needs ``m_lb``/``m_ub``,
``preconditioner.use_mask`` needs ``m_mask``, ...). Stage overrides are
validated eagerly. Needs no GPU; shape mismatches surface in the first
seconds of ``run``.

Relative paths resolve **against the config file's own directory**, so
``check`` and ``run`` behave identically wherever you invoke them.

swit run
--------

Runs one task and writes flat, tagged files into ``output`` (the full
list is in :doc:`config_reference`):

``forward``
   ``d_syn = A(m_syn)`` to ``physics.output_path`` or ``d_syn_<tag>.h5``.
``inversion``
   One stage, or the ``multiscale`` schedule with warm starts. Per stage:
   optional Wiener wavelet update and dynamic trace muting, QC of the
   starting model, the optimizer loop, QC of the result.
``monitor``
   Baseline (``inputs.d_obs``) vs monitor (``monitor.d_mon``) by
   ``parallel`` / ``sequential`` / ``double_difference``;
   writes ``m_base``, ``m_mon``, ``dm`` and the NRMS map.
``uncertainty``
   ``inference.strategy`` on ``Problem.log_prob``; writes
   ``posterior_<tag>/`` plus mean/std maps.

``--tag SUFFIX`` is appended to every output name (after the stage tag),
so variants of one config never overwrite each other. Interrupting a run
(Ctrl-C) exits with code 130; the last written files stay.

Under ``torchrun`` the same command is the distributed program
(``torchrun --nproc_per_node=4 -m swit.workflow.cli run config.yaml
--task inversion``): deepwave propagators shard shots across ranks, rank
0 writes the outputs.

swit plot
---------

Given an output directory (with ``--tag`` selecting one stage/variant),
opens the model, the loss curve, the synthetic gather (or an
observed-vs-synthetic comparison with ``--obs inputs/d_obs.h5``), the
misfit map, and — when present — ``dm`` or the posterior maps. Given a single model/data file, plots it; given a
``J_history*.json``, plots the curve. Uses the ``swit.viewer`` presets.

swit dashboard
--------------

Serves the read-only Dash results browser (``swit.dashboard``) over a
results root, scanned recursively for runs — the ``manifest.json`` each
``swit run`` writes beside its outputs, plus output directories holding
a ``J_history*.json``. Pages: Runs, Acquisition, Model, Data & QC,
Convergence, Uncertainty; every figure card compares any two datasets
from any two runs. Strictly read-only — nothing it does writes to the
filesystem.

.. code-block:: text

   swit dashboard results/ --port 8050

Requires the ``dashboard`` extra (``pip install "swit-suite[dashboard]"``);
without it the command exits with the install hint.
