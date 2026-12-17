"""Shared helpers for the SWIT example notebooks.

``helper.crosswell`` defines the canonical cross-well model and acquisition
used by the optimizer sweep in ``05_optimizer``; it imports ``swit`` /
``torch``, so import it from the submodule::

    from helper.crosswell import build_model, build_acquisition, rmse
"""
