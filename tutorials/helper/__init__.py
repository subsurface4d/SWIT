"""Shared toy fixtures for the SWIT tutorial chapters.

Every chapter builds on the same small, CPU-fast synthetic problem so the
chapters can be read independently and run top-to-bottom in seconds.
"""

from tutorials.helper.toy_models import (
    layered_vp,
    marmousi_model,
    toy_acquisition_2d,
    toy_gather,
    toy_model_2d,
)

__all__ = [
    "layered_vp",
    "marmousi_model",
    "toy_acquisition_2d",
    "toy_gather",
    "toy_model_2d",
]
