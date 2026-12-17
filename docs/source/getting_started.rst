Getting started
===============

Installation
------------

SWIT needs Python 3.11–3.13 and ``torch >= 2.4``. The daily-driver wave
engine `deepwave <https://github.com/ar4/deepwave>`_ is installed with
the core (it JIT-compiles a C++/CUDA extension on first use, so a
working compiler toolchain is required).

**pip (users)** — from a clone until the PyPI release:

.. code-block:: bash

   git clone https://github.com/subsurface4d/SWIT.git && cd SWIT
   pip install -e .

Optional stacks are extras:

.. code-block:: bash

   pip install -e ".[more]"        # cigvis 3-D viewer
   pip install -e ".[dev]"         # tests + lint + typing toolchain
   pip install -e ".[docs]"        # sphinx toolchain

**conda (contributors)** — the interpreter and non-pip tooling from
conda-forge, the package itself as an editable dev install:

.. code-block:: bash

   conda env create -f environment.yml
   conda activate swit

**docker** — a CUDA 12.4 GPU image and a slim CPU image for
CI/tutorials:

.. code-block:: bash

   docker build --target gpu -t swit .       # GPU
   docker build --target cpu -t swit:cpu .   # CPU

GPU wheels: install torch for your CUDA version first (e.g.
``pip install torch --index-url https://download.pytorch.org/whl/cu124``),
then install SWIT.

First run: the CLI route
------------------------

A YAML file points at prepared ``.h5`` inputs (survey, models, data,
masks) and sets the physics, problem, and optimizer; the task is a CLI
argument. ``swit init`` writes a fully commented template:

.. code-block:: bash

   swit init proj/ && cd proj
   # prepare inputs/ in Python (swit.io.write, write_acquisition), edit config.yaml
   swit check config.yaml --task inversion   # schema + input files
   swit run   config.yaml --task inversion   # -> outputs/m_fwi<tag>.h5, d_fwi, FWI.log, ...
   swit plot  outputs --tag _6Hz             # quick-look figures

Every output is a flat, tagged file under ``output`` — models and data as
swit-h5, misfit maps as ``.npy``, loss histories as ``.json``.
See :doc:`cli` and :doc:`config_reference`.

First run: the notebook route
-----------------------------

The same inversion in pure Python — the workflow builds nothing you
cannot build by hand:

.. code-block:: python

   import swit
   from swit.signals import wavelets

   space = swit.ModelSpace(n=(100, 200), d=(10.0, 10.0), fields=["vp"])
   acq = swit.Acquisition.regular_2d(
       nsrc=8, src_x0=100.0, src_dx=240.0, src_z=20.0,
       nrec=100, rec_x0=10.0, rec_dx=20.0, rec_z=20.0,
       nt=1000, dt=0.002,
       wavelet=wavelets.ricker(f0=10.0, nt=1000, dt=0.002),
   )
   F = swit.physics.ScalarPropagator(space, acq)

   d_obs = F.simulate(m_true)        # forward only — no autograd tape
   prob = swit.Problem(
       F, d_obs, m0,
       misfit_fn=swit.misfits.L2,
       regularizer=swit.regularizers.Tikhonov(space, order=1),
   )
   result = swit.minimize(prob, method="lbfgs", niter_max=50)
   m_fwi = result.m

Where next
----------

- :doc:`user_guide` — the concepts: spaces, operators, problems,
  solvers, workflow.
- ``examples/`` in the repository — twenty-four integrated
  examples (Marmousi FWI, joint physics, time-lapse, Bayesian UQ,
  multi-GPU, DAS, traveltime tomography, dispersion inversion).
- ``tutorials/`` — the 10-chapter jupytext course.
