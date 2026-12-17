"""Gradient-based optimization for SWIT.

PyTorch-native optimizers built around a small set of composable pieces: an
objective evaluator, a Wolfe line search, optional box projection and
preconditioning, and a method-agnostic driver. Six method names
(``sd``, ``nlcg``, ``lbfgs``, ``plbfgs``, ``trn``, ``ptrn``) map onto four
optimizer classes, where the ``p``-prefixed names select the preconditioned
variant.

Entry point: :func:`minimize` (SciPy-style, returning an
:class:`InversionResult` that carries the final model, convergence history, and
full per-iteration diagnostics). The optimizer classes are exposed for advanced
use — driving :meth:`Optimizer.iterations` directly gives full control of the
loop. Anderson acceleration (``aa``/``paa``) and the Alternating
Anderson-Picard method (``aap``/``paap``) live in the self-contained
:mod:`swit.solver.optim.anderson` module.
"""
from swit.solver.optim.anderson import AlternatingAndersonPicard, AndersonAcceleration
from swit.solver.optim.base import (
    IterState,
    LineSearchFailure,
    Optimizer,
    register,
)
from swit.solver.optim.driver import StopReason
from swit.solver.optim.linesearch import BoxProjection, WolfeLineSearch
from swit.solver.optim.minimize import InversionResult, minimize
from swit.solver.optim.optimizers import (
    LBFGS,
    NonlinearCG,
    SteepestDescent,
    TruncatedNewton,
)
from swit.solver.optim.reporting import (
    ConsoleReporter,
    FileReporter,
    HistoryReporter,
    Reporter,
    build_reporters,
)

__all__ = [
    "minimize",
    "InversionResult",
    "Optimizer",
    "IterState",
    "LineSearchFailure",
    "StopReason",
    "WolfeLineSearch",
    "BoxProjection",
    "SteepestDescent",
    "NonlinearCG",
    "LBFGS",
    "TruncatedNewton",
    "AndersonAcceleration",
    "AlternatingAndersonPicard",
    "Reporter",
    "ConsoleReporter",
    "FileReporter",
    "HistoryReporter",
    "build_reporters",
    "register",
]
