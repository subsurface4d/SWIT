"""Problem layer: the assembled inverse problem and its strategies.

``Problem`` composes physics, maps, misfits, regularizers, preprocessors,
priors, and preconditioners into one evaluation API
(``simulate/value/value_and_grad/hvp/log_prob``); ``JointProblem`` sums
weighted problems sharing a model. The strategy modules (``misfits``,
``regularizers``, ``preconditioners``, ``preprocessors``, ``priors``)
are re-exported here both as modules and flat (see ``__all__``); each
exposes ``get(name)`` / ``available()`` for name-based lookup, and
``Problem`` accepts a name, class, or instance for every strategy slot.

Instantiation styles differ by family: misfits, regularizers, and
preprocessors are **classes** you construct; priors and the
config-resolvable preconditioners are **factory functions** you call.
Only :class:`~swit.problem.preconditioners.GradientClip` is flat-exported
from the preconditioner family — it is the hand-constructed (nonlinear)
preconditioner, whereas the linear factories live under ``preconditioners``
(``preconditioners.smoothing`` etc.).

Source-signature re-estimation is *not* here: it updates the
acquisition rather than the objective and lives off-loop in
:mod:`swit.signals.signature`.

Naming note: the envelope *preprocessor* is
:class:`~swit.problem.preprocessors.EnvelopeTransform` (flat
``EnvelopeTransform``); the envelope *misfit* is
:class:`~swit.problem.misfits.Envelope` (reached as ``misfits.Envelope``
or ``misfit_fn="envelope"``).
"""

from swit.problem import (
    misfits,
    preconditioners,
    preprocessors,
    priors,
    regularizers,
)
from swit.problem.misfits import (
    CC,
    DD,
    GC,
    L1,
    L2,
    W2,
    Phase,
)
from swit.problem.preconditioners import GradientClip
from swit.problem.preprocessors import (
    DispersionExtractor,
    EnvelopeTransform,
    TraceNormalizer,
    TraceWeighter,
)
from swit.problem.problem import JointProblem, Problem
from swit.problem.regularizers import (
    CrossGradient,
    StructureSmoothing,
    Tikhonov,
    TotalVariation,
)

__all__ = [
    "CC",
    "DD",
    "GC",
    "L1",
    "L2",
    "W2",
    "CrossGradient",
    "DispersionExtractor",
    "EnvelopeTransform",
    "GradientClip",
    "JointProblem",
    "Phase",
    "Problem",
    "StructureSmoothing",
    "Tikhonov",
    "TotalVariation",
    "TraceNormalizer",
    "TraceWeighter",
    "misfits",
    "preconditioners",
    "preprocessors",
    "priors",
    "regularizers",
]
