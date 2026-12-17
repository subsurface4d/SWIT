API reference
=============

The public surface is curated: each subpackage's ``__init__`` exports
its catalog via ``__all__``, and ``import swit`` re-exports the ~20
names a notebook needs (``ModelSpace``, ``Acquisition``, ``Problem``,
``minimize``, ``bayes``, ``Viewer``, ...) lazily — anything deeper is
implementation detail. Pages below are generated with
``sphinx.ext.autosummary`` from the ``__all__`` of each subpackage.

.. autosummary::
   :toctree: generated
   :recursive:

   swit.core
   swit.operators
   swit.io
   swit.models
   swit.physics
   swit.signals
   swit.problem
   swit.solver
   swit.viewer
   swit.workflow
   swit.dashboard

Top-level entry points
----------------------

The names most sessions start with:

.. autosummary::
   :toctree: generated

   swit.minimize
   swit.Problem
   swit.JointProblem
   swit.ModelSpace
   swit.DataSpace
   swit.ProductSpace
   swit.Acquisition

.. note::

   ``swit.bayes`` (``sample`` / ``fit`` / ``svgd`` / ``Posterior``) is
   documented under :mod:`swit.solver`. Synthetic model builders live in :mod:`swit.models`
   and the ``Timer`` helper in :mod:`swit.core`.
