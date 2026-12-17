"""Shared helpers for the SWIT benchmark notebooks.

Small utilities that several benchmarks need, kept out of the notebooks so
they are defined once and stay consistent across them.

``helper.plotting`` is matplotlib + numpy only and is re-exported here, so
``from helper import plot_fields`` works without a torch runtime. The
crosswell setup and the scalar parameterization harness pull in ``swit`` /
``torch``, so they are NOT re-exported at package level — import them from
their submodules instead::

    from helper.crosswell import build_model, build_acquisition, rmse
    from helper.schemes import Scheme, run_scheme, report, METHOD, MOPT, VP_BOX
"""

from .plotting import plot_compare, plot_fields, plot_gather_triptych

__all__ = [
    "plot_compare",
    "plot_fields",
    "plot_gather_triptych",
]
