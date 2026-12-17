"""Differentiable geological model generators.

A geological history is expressed as a coordinate frame plus events:
deformation events warp the frame (``X <- X - u(X)``), material events
write properties evaluated at the warped coordinate. Because a fault is
a warp rather than a painted anomaly, it **offsets every horizon
deposited before it**, which is the part of a fault seismic data
actually sees.

Everything is a :class:`~swit.models.base.Map`, so a geological
parameterization composes with a physics operator and the chain rule
delivers ``dJ/dm_geo`` with no extra machinery. Parameter vectors are
small (13-30 for the scenes, 50-200 for the level sets), which is what
makes variational inference and MCMC affordable and every unknown
something a geologist would name.

Catalog
-------
``base``
    :class:`RockUnit` and the :data:`UNITS` library, the grid-tied
    smeared Heaviside/Dirac, and effective-medium mixing.
``events``
    Fault, fold and compaction kernels; Hashin-Shtrikman two-phase rock
    physics.
``levelset``
    :class:`LevelSetMap` (parametric level set, arbitrary topology).
``scenes``
    :class:`FaultMap`, :class:`SedimentaryBasinMap`, :class:`MagmaMap`,
    :class:`SubductionMap`.
``stochastic``
    :class:`VonKarmanMap` and :class:`VoronoiMap`.
"""

from swit.models.geologic.base import (
    UNITS,
    GeoMap,
    RockUnit,
    mix_units,
    smooth_delta,
    smooth_step,
)
from swit.models.geologic.events import (
    athy_porosity,
    fault_frame,
    fault_slip,
    fold_warp,
    hashin_shtrikman,
    listric_fault_warp,
    soft_union,
)
from swit.models.geologic.levelset import LevelSetMap
from swit.models.geologic.scenes import (
    FaultMap,
    MagmaMap,
    SedimentaryBasinMap,
    SubductionMap,
)
from swit.models.geologic.stochastic import VonKarmanMap, VoronoiMap

#: Backwards-compatible alias: the old star-shaped salt map is replaced
#: by the parametric level set, which can represent the overhangs the
#: polar parameterization structurally could not.
LevelSetSaltMap = LevelSetMap

__all__ = [
    "UNITS",
    "FaultMap",
    "GeoMap",
    "LevelSetMap",
    "LevelSetSaltMap",
    "MagmaMap",
    "RockUnit",
    "SedimentaryBasinMap",
    "SubductionMap",
    "VonKarmanMap",
    "VoronoiMap",
    "athy_porosity",
    "fault_frame",
    "fault_slip",
    "fold_warp",
    "hashin_shtrikman",
    "listric_fault_warp",
    "mix_units",
    "smooth_delta",
    "smooth_step",
    "soft_union",
]
