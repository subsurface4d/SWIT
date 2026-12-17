"""The ``Viewer`` facade: notebook entry point.

Holds default ``space``/``acquisition``/theme/output directory and
mirrors the presets and plot families as methods, so a notebook reads

>>> v = Viewer(space=space, acquisition=acq, path="figs")  # doctest: +SKIP
>>> v.model(m)                                             # doctest: +SKIP
>>> v.save(v.compare(d_obs, d_syn), "fit")                 # doctest: +SKIP

Every method returns a ``go.Figure`` and never shows it;
``save`` writes HTML always and PNG on request (``png=True``, needs
kaleido).
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

from swit.viewer import presets as _presets
from swit.viewer.hist import hist as _hist
from swit.viewer.image import image as _image
from swit.viewer.line import line as _line
from swit.viewer.mesh import mesh as _mesh
from swit.viewer.scatter import scatter as _scatter
from swit.viewer.slices import slices as _slices
from swit.viewer.volume import volume as _volume

if TYPE_CHECKING:  # pragma: no cover - typing only
    import plotly.graph_objects as go

__all__ = ["Viewer"]


class Viewer:
    """Facade over the plot families and presets with session defaults.

    Parameters
    ----------
    space : ModelSpace, optional
        Default grid for model/well plots.
    acquisition : Acquisition, optional
        Default geometry for data/acquisition/wavelet plots (its
        ``data_space`` labels gather axes).
    theme : str, optional
        Default theme (``"light"``/``"dark"``/plotly template name).
    path : str or pathlib.Path, optional
        Output directory for :meth:`save` (created on first save;
        default: current directory).
    html_path : str or pathlib.Path, optional
        Separate directory for the HTML files written by :meth:`save`
        (default: ``path``). Lets PNGs land in ``path`` while the
        bulkier interactive HTMLs go to a subfolder, e.g.
        ``Viewer(path="figures", html_path="figures/html")``.

    Examples
    --------
    >>> v = Viewer(space=space, acquisition=acq, theme="dark")
    ... # doctest: +SKIP
    >>> v.loss(result.J_history, log_y=True)               # doctest: +SKIP
    """

    def __init__(
        self,
        space: Any = None,
        acquisition: Any = None,
        theme: str | None = None,
        path: str | Path | None = None,
        html_path: str | Path | None = None,
    ):
        self.space = space
        self.acquisition = acquisition
        self.theme = theme
        self.path = Path(path) if path is not None else Path(".")
        self.html_path = Path(html_path) if html_path is not None else self.path

    # -- defaults -----------------------------------------------------------
    def _kw(self, kw: dict[str, Any]) -> dict[str, Any]:
        kw.setdefault("theme", self.theme)
        return kw

    def _space(self, space: Any) -> Any:
        return self.space if space is None else space

    def _data_space(self, space: Any) -> Any:
        if space is not None:
            return space
        if self.acquisition is not None:
            return self.acquisition.data_space
        return None

    # -- families -----------------------------------------------------------
    def line(self, data: Any, space: Any = None, **kw: Any) -> go.Figure:
        """Family :func:`swit.viewer.line` with session defaults."""
        return _line(data, space, **self._kw(kw))

    def hist(self, data: Any, space: Any = None, **kw: Any) -> go.Figure:
        """Family :func:`swit.viewer.hist` with session defaults."""
        return _hist(data, space, **self._kw(kw))

    def scatter(self, x: Any, y: Any, **kw: Any) -> go.Figure:
        """Family :func:`swit.viewer.scatter` with session defaults."""
        return _scatter(x, y, **self._kw(kw))

    def image(self, data: Any, space: Any = None, **kw: Any) -> go.Figure:
        """Family :func:`swit.viewer.image` (default: session space)."""
        return _image(data, self._space(space), **self._kw(kw))

    def slices(self, data: Any, space: Any = None, **kw: Any) -> go.Figure:
        """Family :func:`swit.viewer.slices` (default: session space)."""
        return _slices(data, self._space(space), **self._kw(kw))

    def volume(self, data: Any, space: Any = None, **kw: Any):
        """Family :func:`swit.viewer.volume` (default: session space)."""
        return _volume(data, self._space(space), **self._kw(kw))

    def mesh(self, mesh: Any, space: Any = None, **kw: Any) -> go.Figure:
        """Family :func:`swit.viewer.mesh` (default: session space).

        ``space`` is used only to sample a field for element coloring
        (``values=`` a grid array); the mesh itself carries its own geometry.
        """
        return _mesh(mesh, self._space(space), **self._kw(kw))

    # -- presets --------------------------------------------------------------
    def model(self, m: Any, space: Any = None, **kw: Any) -> go.Figure:
        """Preset :func:`swit.viewer.presets.plot_model`."""
        space = self._space(space)
        if space is None:
            raise ValueError("no model space: pass space= or set Viewer(space=...)")
        return _presets.plot_model(m, space, **self._kw(kw))

    def data(self, d: Any, space: Any = None, **kw: Any) -> go.Figure:
        """Preset :func:`swit.viewer.presets.plot_data`."""
        return _presets.plot_data(d, self._data_space(space), **self._kw(kw))

    def compare(
        self, d_obs: Any, d_syn: Any, space: Any = None, **kw: Any
    ) -> go.Figure:
        """Preset :func:`swit.viewer.presets.plot_data_comparison`."""
        return _presets.plot_data_comparison(
            d_obs, d_syn, self._data_space(space), **self._kw(kw)
        )

    def spectrum(self, datasets: Any, space: Any = None, **kw: Any) -> go.Figure:
        """Preset :func:`swit.viewer.presets.plot_data_spectrum`."""
        return _presets.plot_data_spectrum(
            datasets, self._data_space(space), **self._kw(kw)
        )

    def loss(self, J_history: Any, **kw: Any) -> go.Figure:
        """Preset :func:`swit.viewer.presets.plot_loss_curve`."""
        return _presets.plot_loss_curve(J_history, **self._kw(kw))

    def loss_map(self, misfit_map: Any, **kw: Any) -> go.Figure:
        """Preset :func:`swit.viewer.presets.plot_loss_map`."""
        return _presets.plot_loss_map(misfit_map, **self._kw(kw))

    def acquisition_map(
        self, acq: Any = None, space: Any = None, **kw: Any
    ) -> go.Figure:
        """Preset :func:`swit.viewer.presets.plot_acquisition`."""
        acq = self.acquisition if acq is None else acq
        if acq is None:
            raise ValueError("no acquisition: pass acq= or set Viewer(acquisition=...)")
        return _presets.plot_acquisition(acq, self._space(space), **self._kw(kw))

    def wavelet(self, w: Any = None, dt: float | None = None, **kw: Any) -> go.Figure:
        """Preset :func:`swit.viewer.presets.plot_wavelet` (defaults from
        the session acquisition)."""
        if w is None:
            if self.acquisition is None or self.acquisition.wavelet is None:
                raise ValueError("no wavelet: pass w= or attach one to acq")
            w = self.acquisition.wavelet
        if dt is None:
            if self.acquisition is None:
                raise ValueError("no dt: pass dt= or set Viewer(acquisition=...)")
            dt = self.acquisition.dt
        return _presets.plot_wavelet(w, dt, **self._kw(kw))

    def well(
        self, m: Any, x_location: float, space: Any = None, **kw: Any
    ) -> go.Figure:
        """Preset :func:`swit.viewer.presets.plot_well`."""
        space = self._space(space)
        if space is None:
            raise ValueError("no model space: pass space= or set Viewer(space=...)")
        return _presets.plot_well(m, space, x_location, **self._kw(kw))

    def posterior(self, mean: Any, std: Any, space: Any = None, **kw: Any) -> go.Figure:
        """Preset :func:`swit.viewer.presets.plot_posterior_maps`."""
        space = self._space(space)
        if space is None:
            raise ValueError("no model space: pass space= or set Viewer(space=...)")
        return _presets.plot_posterior_maps(mean, std, space, **self._kw(kw))

    def animate_models(self, models: Any, space: Any = None, **kw: Any) -> go.Figure:
        """Preset :func:`swit.viewer.presets.animate_models`."""
        space = self._space(space)
        if space is None:
            raise ValueError("no model space: pass space= or set Viewer(space=...)")
        return _presets.animate_models(models, space, **self._kw(kw))

    def animate_data(self, d: Any, space: Any = None, **kw: Any) -> go.Figure:
        """Preset :func:`swit.viewer.presets.animate_data`."""
        return _presets.animate_data(d, self._data_space(space), **self._kw(kw))

    # -- output ---------------------------------------------------------------
    def save(
        self,
        fig: go.Figure,
        name: str,
        *,
        png: bool = False,
        scale: float = 2.0,
    ) -> list[Path]:
        """Write ``fig`` into the Viewer's output directory.

        The HTML goes to ``html_path`` (default: ``path``); the PNG,
        when requested, goes to ``path``.

        Parameters
        ----------
        fig : go.Figure
            Figure to write.
        name : str
            File stem (no extension).
        png : bool, optional
            Also write a PNG (requires the optional ``kaleido``
            package; default False).
        scale : float, optional
            PNG resolution scale (default 2.0).

        Returns
        -------
        list of pathlib.Path
            Paths written (HTML first, then PNG when requested).

        Raises
        ------
        ImportError
            When ``png=True`` and kaleido is not installed.
        """
        self.path.mkdir(parents=True, exist_ok=True)
        self.html_path.mkdir(parents=True, exist_ok=True)
        written: list[Path] = []
        html = self.html_path / f"{name}.html"
        fig.write_html(str(html))
        written.append(html)
        if png:
            try:
                import kaleido  # noqa: F401
            except ImportError as exc:
                raise ImportError(
                    "PNG export requires the optional dependency kaleido: "
                    "pip install -U kaleido (HTML was still written)"
                ) from exc
            png_path = self.path / f"{name}.png"
            fig.write_image(str(png_path), scale=scale)
            written.append(png_path)
        return written

    def __repr__(self) -> str:
        return (
            f"Viewer(space={self.space!r}, "
            f"acquisition={'set' if self.acquisition is not None else None}, "
            f"theme={self.theme!r}, path={str(self.path)!r})"
        )
