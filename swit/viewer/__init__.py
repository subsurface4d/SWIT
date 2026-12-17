"""Viewer layer: plotly plot families, sync utilities, FWI presets.

Seven plot families sharing one convention (``data, space=None, *,
titles, theme``, with image-domain ``cmap/clim/pclip/sync`` only where
they mean something). A few families take domain-natural positional
arguments instead of ``data, space`` — ``scatter(x, y)`` (a crossplot has
no single ``space``), and the paired/typed presets ``compare(d_obs,
d_syn)`` and ``wavelet(w, dt)`` — but all accept ``titles``/``theme``:

- :func:`line` — curves, misfit histories, well logs, wavelets
- :func:`hist` — distributions + basic statistics
- :func:`scatter` — 2-D crossplots
- :func:`image` — 2-D models, shot gathers, misfit maps
- :func:`slices` — orthogonal slice grids of 3-D volumes
- :func:`volume` — 3-D cubes (plotly default, optional cigvis engine)
- :func:`mesh` — spectral-element meshes (2-D quads, 3-D hexes):
  element boundaries, GLL nodes, region/material coloring, and
  free-surface vs absorbing boundary highlighting

plus the :mod:`~swit.viewer.sync` machinery, the FWI presets
(re-exported flat) and the :class:`Viewer` facade. Every public
function returns a ``go.Figure`` and never calls ``fig.show()`` —
plotly loads lazily on first plot.
"""

from swit.viewer import sync
from swit.viewer.hist import hist
from swit.viewer.image import image
from swit.viewer.line import line
from swit.viewer.mesh import mesh
from swit.viewer.presets import (
    animate_data,
    animate_models,
    plot_acquisition,
    plot_data,
    plot_data_comparison,
    plot_data_spectrum,
    plot_loss_curve,
    plot_loss_hist,
    plot_loss_map,
    plot_model,
    plot_posterior_maps,
    plot_wavelet,
    plot_well,
)
from swit.viewer.scatter import scatter
from swit.viewer.slices import slices
from swit.viewer.viewer import Viewer
from swit.viewer.volume import volume

__all__ = [
    # facade
    "Viewer",
    # animations
    "animate_data",
    "animate_models",
    # families
    "hist",
    "image",
    "line",
    "mesh",
    # presets (flat)
    "plot_acquisition",
    "plot_data",
    "plot_data_comparison",
    "plot_data_spectrum",
    "plot_loss_curve",
    "plot_loss_hist",
    "plot_loss_map",
    "plot_model",
    "plot_posterior_maps",
    "plot_wavelet",
    "plot_well",
    "scatter",
    "slices",
    # sync machinery
    "sync",
    "volume",
]
