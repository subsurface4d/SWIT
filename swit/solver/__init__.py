"""Solver layer: deterministic optimization and Bayesian inference.

Two families make up the public API:

- :func:`~swit.solver.optim.minimize` — the deterministic optimizer front end,
  returning an :class:`~swit.solver.optim.InversionResult`.
- :mod:`swit.solver.bayes` — the Pyro-based Bayesian stack (``sample``, ``fit``,
  ``svgd``), each returning a :class:`~swit.solver.bayes.Posterior`.

The optimizer classes are re-exported for advanced use. Pyro is an optional
dependency: importing this package (and :mod:`swit.solver.bayes`) never imports
it.
"""

from swit.solver import bayes
from swit.solver.optim import (
    LBFGS,
    AlternatingAndersonPicard,
    AndersonAcceleration,
    InversionResult,
    NonlinearCG,
    Optimizer,
    SteepestDescent,
    StopReason,
    TruncatedNewton,
    minimize,
)

__all__ = [
    "LBFGS",
    "AndersonAcceleration",
    "AlternatingAndersonPicard",
    "InversionResult",
    "NonlinearCG",
    "Optimizer",
    "SteepestDescent",
    "StopReason",
    "TruncatedNewton",
    "bayes",
    "minimize",
]
