"""Off-loop signal processing: numpy/scipy, never inside the loop.

``swit.signals`` prepares inversion inputs and post-processes its
outputs; it is never called inside the differentiable iteration. The
canonical flow is **design in numpy → apply in torch** (in-loop
transforms live in ``swit.problem.preprocessors``). Functions are pure
``f(ndarray, ...) -> ndarray`` with explicit ``dt``/axis arguments and
callers own tensor conversion — the one exception is the torch pair
``signature.estimate_wavelet``/``update_wavelet``, which consumes
propagator output between inversion stages and so takes and returns
tensors. It is still off-loop: no gradient flows through it.

Submodules (listed in ``__all__``) resolve lazily (PEP 562), so the
numpy-only modules stay importable without scipy or torch; those load on
first use where needed.
"""

from __future__ import annotations

import importlib
from typing import Any

__all__ = [
    "align",
    "dispersion",
    "filtering",
    "fk",
    "gain",
    "masks",
    "matching",
    "metrics",
    "resample",
    "signature",
    "spectral",
    "wavelets",
]


def __getattr__(name: str) -> Any:
    """Resolve submodules on first access (PEP 562)."""
    if name in __all__:
        return importlib.import_module(f"swit.signals.{name}")
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
