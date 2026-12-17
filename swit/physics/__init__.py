"""Physics backends: forward-modeling operators.

Production backends only. ``deepwave`` is the primary (finite-difference)
propagator for everyday use, ``deepsem`` holds the in-house pure-torch
spectral-element propagators, ``analytical`` is the closed-form reference
used for benchmarking and validation, and ``dispersion`` / ``eikonal`` /
``fibercable`` are supported physics modules.  ``dispersion`` is the pure-torch
surface-wave backend: it needs no optional dependency, and ``disba`` is used
only by the benchmark suite as a cross-implementation reference.

Backends resolve lazily (PEP 562) so importing ``swit.physics`` never pays
for heavy or optional dependencies (deepwave JIT compilation, scikit-fmm,
disba); each loads on first attribute access with an actionable
``ImportError`` when its extra is missing.
"""

from __future__ import annotations

import importlib
from typing import Any

__all__ = [
    "AcousticPropagator",
    "AnalyticalPropagator",
    "BasePropagator",
    "DispersionPropagator",
    "EikonalPropagator",
    "ElasticPropagator",
    "FiberCable",
    "FiberCableGeometry",
    "GravityPropagator",
    "SEMAcousticPropagator2D",
    "SEMAcousticPropagator3D",
    "SEMAnisotropicElasticPropagator2D",
    "SEMAnisotropicElasticPropagator3D",
    "SEMElasticPropagator2D",
    "SEMElasticPropagator3D",
    "SEMViscoAnisotropicElasticPropagator2D",
    "SEMViscoAnisotropicElasticPropagator3D",
    "SEMViscoElasticPropagator2D",
    "SEMViscoElasticPropagator3D",
    "ScalarBornPropagator",
    "ScalarPropagator",
    "SpectralMesh2D",
    "SpectralMesh3D",
]

_LAZY: dict[str, str] = {
    "BasePropagator": "swit.physics.base",
    "AnalyticalPropagator": "swit.physics.analytical.elastic",
    "ScalarPropagator": "swit.physics.deepwave.scalar",
    "AcousticPropagator": "swit.physics.deepwave.acoustic",
    "ElasticPropagator": "swit.physics.deepwave.elastic",
    "ScalarBornPropagator": "swit.physics.deepwave.born",
    "FiberCable": "swit.physics.fibercable.cable",
    "FiberCableGeometry": "swit.physics.fibercable.geometry",
    "EikonalPropagator": "swit.physics.eikonal.propagator",
    "GravityPropagator": "swit.physics.gravity.propagator",
    "DispersionPropagator": "swit.physics.dispersion.propagator",
    "SEMAcousticPropagator2D": "swit.physics.deepsem.acoustic",
    "SEMAcousticPropagator3D": "swit.physics.deepsem.acoustic",
    "SEMElasticPropagator2D": "swit.physics.deepsem.elastic",
    "SEMElasticPropagator3D": "swit.physics.deepsem.elastic",
    "SEMAnisotropicElasticPropagator2D": "swit.physics.deepsem.anisotropic",
    "SEMAnisotropicElasticPropagator3D": "swit.physics.deepsem.anisotropic",
    "SEMViscoElasticPropagator2D": "swit.physics.deepsem.viscoelastic",
    "SEMViscoElasticPropagator3D": "swit.physics.deepsem.viscoelastic",
    "SEMViscoAnisotropicElasticPropagator2D": "swit.physics.deepsem.viscoanisotropic",
    "SEMViscoAnisotropicElasticPropagator3D": "swit.physics.deepsem.viscoanisotropic",
    "SpectralMesh2D": "swit.physics.deepsem.mesh",
    "SpectralMesh3D": "swit.physics.deepsem.mesh",
}


def __getattr__(name: str) -> Any:
    try:
        module = _LAZY[name]
    except KeyError:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}") from None
    obj = getattr(importlib.import_module(module), name)
    globals()[name] = obj
    return obj


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(_LAZY))
