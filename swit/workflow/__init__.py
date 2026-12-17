"""Workflow layer: YAML config -> objects -> tasks -> tagged output files.

``swit init`` writes the commented template (:mod:`~swit.workflow.template`),
:mod:`~swit.workflow.schema` validates it, :mod:`~swit.workflow.factory`
turns it into the same propagator/problem a notebook builds by hand, and
:class:`~swit.workflow.runner.Runner` executes ``forward`` / ``inversion`` /
``monitor`` / ``uncertainty``. :mod:`~swit.workflow.cli` is the ``swit``
console script. Not imported by ``import swit``.
"""

from swit.workflow.factory import (
    build_parameterizer,
    build_problem,
    build_propagator,
    load_acquisition,
    load_model,
    physical_model,
)
from swit.workflow.runner import Runner
from swit.workflow.schema import (
    Config,
    apply_overrides,
    load_config,
    stage_config,
    validate_config,
)
from swit.workflow.template import TEMPLATE

__all__ = [
    "TEMPLATE",
    "Config",
    "Runner",
    "apply_overrides",
    "build_parameterizer",
    "build_problem",
    "build_propagator",
    "load_acquisition",
    "load_config",
    "load_model",
    "physical_model",
    "stage_config",
    "validate_config",
]
