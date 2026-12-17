"""Core layer: spaces, acquisition, runtime defaults, timing.

The full public catalog of ``swit.core``. Anything not exported here is
implementation detail.
"""

from swit.core import distributed, runtime
from swit.core.acquisition import Acquisition
from swit.core.spaces import (
    Axis,
    DataSpace,
    ModelSpace,
    ProductSpace,
    VectorSpace,
)
from swit.core.timer import Timer

__all__ = [
    "Acquisition",
    "Axis",
    "DataSpace",
    "ModelSpace",
    "ProductSpace",
    "Timer",
    "VectorSpace",
    "distributed",
    "runtime",
]
