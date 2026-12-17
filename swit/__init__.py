"""SWIT — Seismic Waveform Inference Toolbox.

A pythonic, PyTorch-based, differentiable, operator-oriented library for
seismic waveform inversion, imaging, monitoring, and Bayesian inference.

This top-level package re-exports the names a notebook needs — subpackage
namespaces plus the spaces, IO entry points, operator primitives,
``Problem``, ``minimize``, ``bayes``, and ``Viewer``. Everything resolves
lazily (PEP 562), so ``import swit`` is fast and heavy or optional
dependencies load on first use.

Notes
-----
The curated public surface is defined by ``__all__``; each subpackage's
``__init__`` curates its own full catalog. Anything deeper is implementation
detail.
"""

from __future__ import annotations

import importlib
from typing import Any

__version__ = "1.0.1"

# ---------------------------------------------------------------------------
# Lazy top-level API: name -> "module:attr" ("" attr re-exports the module).
# ---------------------------------------------------------------------------
_LAZY: dict[str, str] = {
    # subpackages as lazy namespaces
    "core": "swit.core:",
    "io": "swit.io:",
    "operators": "swit.operators:",
    "models": "swit.models:",
    "physics": "swit.physics:",
    "signals": "swit.signals:",
    # spaces and acquisition
    "Axis": "swit.core.spaces:Axis",
    "VectorSpace": "swit.core.spaces:VectorSpace",
    "ModelSpace": "swit.core.spaces:ModelSpace",
    "DataSpace": "swit.core.spaces:DataSpace",
    "ProductSpace": "swit.core.spaces:ProductSpace",
    "Acquisition": "swit.core.acquisition:Acquisition",
    "runtime": "swit.core.runtime:",
    # operator primitives
    "Operator": "swit.operators.base:Operator",
    # problem + solver
    "problem": "swit.problem:",
    "solver": "swit.solver:",
    "Problem": "swit.problem.problem:Problem",
    "JointProblem": "swit.problem.problem:JointProblem",
    "misfits": "swit.problem.misfits:",
    "regularizers": "swit.problem.regularizers:",
    "preconditioners": "swit.problem.preconditioners:",
    "preprocessors": "swit.problem.preprocessors:",
    "priors": "swit.problem.priors:",
    "minimize": "swit.solver:minimize",
    "InversionResult": "swit.solver:InversionResult",
    "bayes": "swit.solver.bayes:",
    # viewer
    "viewer": "swit.viewer:",
    "Viewer": "swit.viewer.viewer:Viewer",
    # workflow
    "workflow": "swit.workflow:",
}

__all__ = sorted(_LAZY)


def __getattr__(name: str) -> Any:
    """Resolve curated public names on first access (PEP 562)."""
    try:
        target = _LAZY[name]
    except KeyError:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}") from None
    module_path, _, attr = target.partition(":")
    module = importlib.import_module(module_path)
    obj = getattr(module, attr) if attr else module
    globals()[name] = obj  # cache: subsequent access skips __getattr__
    return obj


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(_LAZY))
