r"""Distributed acoustic sensing (DAS) module.

Unlike conventional geophones (particle velocity, :math:`\mathbf{v}`) or
hydrophones (pressure, :math:`P`), DAS systems measure the **average
strain rate** (:math:`\dot{\epsilon}`) projected along the fiber's axial
direction. This subpackage provides the geometry and the sensing physics
required to model seismic acquisition with fiber-optic cables:

- :class:`FiberCableGeometry` — curvilinear trajectory in (x, y, z),
  arc-length channel layout, tangent vectors, gauge-endpoint sampling.
- :class:`FiberCable` — the data-domain sensing :class:`Operator`
  (*not* a propagator): projects multi-component particle motion onto
  the fiber tangent and differences it over the gauge length,
  ``acquisition.data_space -> acquisition.das_space`` (the linear-sensor
  assumption, valid without significant curvature per gauge).

Names resolve lazily (PEP 562) so the torch-free geometry module stays
importable without torch.
"""

from __future__ import annotations

import importlib
from typing import Any

__all__ = ["FiberCable", "FiberCableGeometry"]

_LAZY: dict[str, str] = {
    "FiberCable": "swit.physics.fibercable.cable",
    "FiberCableGeometry": "swit.physics.fibercable.geometry",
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
