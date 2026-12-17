"""Dashboard layer: the read-only Dash results browser.

``swit dashboard results/`` (or :func:`main` from Python) scans a
results root for run manifests and serves six pages — *Runs*, *Model*,
*Data & QC*, *Convergence*, *Compare*, *Uncertainty*. Every figure comes
from :mod:`swit.viewer` (viewer reuse rule); the dashboard only adds
selection, layout and the per-figure display controls that steer the
viewer's own keywords, never launches computation, and never writes to
disk. Dash (and the optional ``dash-mantine-components``) belongs to the
``[dashboard]`` extra and is imported lazily on first use
(``pip install swit-suite[dashboard]``).
"""

from __future__ import annotations

__all__ = ["main"]


def main(
    results_root: str = ".", port: int = 8050, debug: bool = False
) -> None:
    """Launch the read-only results browser (blocking).

    Parameters
    ----------
    results_root : str, optional
        Directory scanned (recursively) for run manifests.
        Defaults to the current directory.
    port : int, optional
        HTTP port for the local Dash server (default 8050).
    debug : bool, optional
        Enable the Dash dev tools / hot reload (default False).

    Raises
    ------
    ImportError
        If the ``[dashboard]`` extra is not installed
        (``pip install swit-suite[dashboard]``).
    """
    from swit.dashboard.app import main as _main

    _main(results_root, port=port, debug=debug)
