r"""The vertical-gravity propagator — one class for 2-D and 3-D.

:class:`GravityPropagator` maps a density model on the standard regular-grid
:class:`~swit.core.spaces.ModelSpace` to the vertical gravity anomaly
:math:`g_z` recorded at a set of stations. Unlike the wave and eikonal physics
the forward map is **linear** in the density field, so the operator declares
``linearity = "linear"``: it carries a hand-written adjoint, ``F.T`` is
available directly, and :meth:`dot_product_test` runs the exact linear identity
rather than a Jacobian test.

The numerics live entirely in :mod:`~swit.physics.gravity.kernel`, which
assembles the analytic sensitivity matrix ``S`` (station x cell, m/s^2 per
kg/m^3) from geometry alone. Because ``S`` does not depend on ``rho`` it is
built once at construction and cached per ``(device, dtype)``; every forward is
then ``g = S rho`` and every adjoint ``S^T r`` — a single matmul, exact, with a
gradient that cannot drift out of step with the forward.

Range
-----
Gravity carries no source signature, no time axis, and no shots: the datum is a
single static field sampled at each station. The range is therefore a plain
:class:`~swit.core.spaces.VectorSpace` with one axis ``(station,)`` installed
through :class:`~swit.physics.base.BasePropagator`'s ``range_space`` hook. The
acquisition's ``wavelet``, ``nt`` and ``dt`` are ignored and its **sources are
ignored** — only ``rec_coord`` (the observation stations, a shared 2-D spread)
is read. :meth:`from_stations` builds a suitable acquisition for you.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import torch

from swit.core import runtime
from swit.core.acquisition import Acquisition
from swit.core.spaces import Axis, ModelSpace, VectorSpace
from swit.physics.base import BasePropagator
from swit.physics.gravity import kernel

__all__ = ["GravityPropagator"]


class GravityPropagator(BasePropagator):
    r"""Differentiable vertical gravity anomaly on a regular grid (2-D or 3-D).

    Maps a density model of shape ``(nfields, nz, nx)`` or
    ``(nfields, nz, ny, nx)`` — carrying a density field (``"rho"`` by default)
    — to the vertical attraction ``g_z`` at ``nstation`` observation points.
    Coordinate columns follow the model convention: ``(z, x)`` in 2-D,
    ``(z, y, x)`` in 3-D, with ``z`` positive down.

    The density field is interpreted as the **anomalous** density driving the
    anomaly: gravity is linear, so pass the density contrast if you want the
    anomaly, or the absolute density if you want the field of the whole model.

    Parameters
    ----------
    model_space : ModelSpace
        2-D or 3-D model space whose ``fields`` include the density field.
        Extra fields are allowed and ignored, so the same space can back a
        velocity propagator in a joint problem; the adjoint writes only into
        the density slot.
    acquisition : Acquisition
        Survey geometry whose coordinate columns match the model. Only
        ``rec_coord`` (the stations, a shared ``(nstation, sdim)`` spread) is
        used; sources, wavelet, ``nt`` and ``dt`` are ignored. Per-shot
        receiver spreads are rejected — gravity has no shots. Use
        :meth:`from_stations` to build one from station coordinates alone.
    options : dict, optional
        - ``field`` : str, name of the density field. Default ``"rho"`` (falls
          back to ``"ro"`` when that is the one present).
        - ``units`` : ``"SI"`` (default, m/s^2) or ``"mGal"`` (1e5 m/s^2).
        - ``station_chunk`` : int, stations per assembly block (memory knob).
          Default 4096.
    label : str, optional
        Descriptive label; defaults to ``"Gravity Propagator (2-D)"`` / ``"(3-D)"``.

    Raises
    ------
    TypeError
        If ``model_space`` is not a :class:`~swit.core.spaces.ModelSpace` or
        ``acquisition`` is not an :class:`~swit.core.acquisition.Acquisition`.
    ValueError
        If the density field is absent, the acquisition's coordinate columns
        disagree with the model dimensionality, the receiver spread is per-shot,
        the grid is irregular, or an option is invalid.

    Examples
    --------
    >>> space = swit.ModelSpace(n=(80, 160), d=(10.0, 10.0), fields=["rho"])
    >>> stations = np.stack([np.zeros(41), np.linspace(0, 1600, 41)], axis=1)
    >>> F = swit.physics.GravityPropagator.from_stations(
    ...     space, stations
    ... )  # doctest: +SKIP
    >>> g = F(space.to_tensor(rho[None]))    # (41,) m/s^2      doctest: +SKIP

    Notes
    -----
    **Linearity.** ``g = S rho`` with ``S`` fixed. ``F.linearize(m0)`` returns
    ``F`` itself, ``F.T`` is the adjoint ``S^T`` scattered back into the density
    field, and ``F.dot_product_test()`` verifies ``<S rho, y> = <rho, S^T y>``.

    **Memory.** ``S`` is dense: ``nstation * prod(n)`` float elements. A
    200-station survey over a 200x400 grid is 1.3e7 entries (~100 MB float32).
    In 3-D this grows with the volume; assemble on the device you will invert on
    and reuse the operator across iterations (the matrix is model-independent).

    **Stations.** The closed form is valid for stations outside the cells
    (the usual airborne/surface/borehole geometry). A station lying strictly
    inside the model volume is logged as a warning; move it onto a cell face if
    the datum matters there.

    **Precision.** ``S`` is assembled in float64 (survey coordinates are
    UTM-scale) and cast to the working dtype on first use, cached per
    ``(device, dtype)`` and invalidated by :meth:`to`.
    """

    linearity = "linear"
    batch_dim = 0

    def __init__(
        self,
        model_space: ModelSpace,
        acquisition: Acquisition,
        options: dict | None = None,
        label: str | None = None,
    ):
        cls = type(self).__name__

        # --- domain -----------------------------------------------------
        if not isinstance(model_space, ModelSpace):
            raise TypeError(
                f"{cls} requires a ModelSpace domain, got {type(model_space).__name__}."
            )
        dim = model_space.spatial_ndim
        if any(d is None for d in model_space.d):
            raise ValueError(
                f"{cls} needs a regular grid; a spatial axis has d=None "
                "(irregular subset)."
            )

        opts = dict(options or {})
        field = str(opts.pop("field", "rho"))
        if (
            field not in model_space.fields
            and field == "rho"
            and "ro" in model_space.fields
        ):
            field = "ro"
        if field not in model_space.fields:
            raise ValueError(
                f"{cls} requires a density field {field!r} in model_space.fields, "
                f"got {tuple(model_space.fields)}. Set options={{'field': ...}}."
            )
        units = str(opts.pop("units", "SI"))
        if units not in ("SI", "mGal"):
            raise ValueError(f"[{cls}] units must be 'SI' or 'mGal', got {units!r}")
        station_chunk = int(opts.pop("station_chunk", 4096))
        if station_chunk < 1:
            raise ValueError(f"[{cls}] station_chunk must be >= 1, got {station_chunk}")
        if opts:
            runtime.logger.warning(
                "[%s] ignoring unknown options: %s", cls, sorted(opts)
            )

        # --- acquisition / stations -------------------------------------
        if not isinstance(acquisition, Acquisition):
            raise TypeError(
                f"acquisition must be an Acquisition, got {type(acquisition).__name__}"
            )
        if acquisition.sdim != dim:
            columns = "(z, x)" if dim == 2 else "(z, y, x)"
            raise ValueError(
                f"{cls}: the model is {dim}-D so acquisition coordinates must "
                f"have {dim} columns {columns}, got sdim={acquisition.sdim}."
            )
        if acquisition.rec_coord.ndim != 2:
            raise ValueError(
                f"{cls}: gravity has no shots, so stations must be a shared "
                f"(nstation, {dim}) spread; got per-shot rec_coord with shape "
                f"{acquisition.rec_coord.shape}."
            )
        stations = np.asarray(acquisition.rec_coord, dtype=np.float64)
        nstation = stations.shape[0]

        range_space = VectorSpace(
            axes=[Axis("station", nstation, unit="m/s^2" if units == "SI" else "mGal")],
            label="gravity",
        )
        super().__init__(
            model_space,
            acquisition,
            range_space=range_space,
            label=label or f"Gravity Propagator ({dim}-D)",
        )

        #: Spatial dimensionality of this operator (2 or 3).
        self.dim = dim
        self.field = field
        self.units = units
        self._field_index = model_space.field_index(field)
        self._n = tuple(int(v) for v in model_space.n)
        self._d = tuple(float(v) for v in model_space.d)  # type: ignore[arg-type]
        self._o = tuple(float(v) for v in model_space.o)

        self._warn_stations_inside(stations)

        # Assemble the sensitivity once in float64 (m/s^2 per kg/m^3), scaled to
        # the requested output units. Model-independent, so this is the only
        # heavy step and it happens exactly once.
        scale = kernel.MGAL_PER_SI if units == "mGal" else 1.0
        s_np = scale * kernel.sensitivity_matrix(
            stations, self._n, self._d, self._o, station_chunk=station_chunk
        )
        # Dense sensitivity ``S`` (nstation x ncell), float64; ``g = S @ rho``.
        # ``persistent=False``: it is re-derived from geometry in __init__, so
        # keeping it out of the state dict keeps the serialized module small
        # (S can be large in 3-D). It still moves with ``.to(device)``.
        self.register_buffer("sensitivity", torch.from_numpy(s_np), persistent=False)
        # Provenance (mirrors the eikonal geometry buffers): station coordinates
        # for QC / acquisition plots; float64, never the compute dtype.
        self.register_buffer(
            "station_locs", torch.tensor(stations, dtype=torch.float64)
        )
        self._s_cache: dict[tuple[torch.device, torch.dtype], torch.Tensor] = {}

        runtime.logger.info(
            "Initialized %s | grid %s | %d stations | field=%s, units=%s",
            self.label,
            self._n,
            nstation,
            field,
            units,
        )

    # ------------------------------------------------------------------
    # constructor helper
    # ------------------------------------------------------------------
    @classmethod
    def from_stations(
        cls,
        model_space: ModelSpace,
        station_coord: np.ndarray | Sequence[Sequence[float]],
        *,
        options: dict | None = None,
        label: str | None = None,
    ) -> GravityPropagator:
        """Build directly from station coordinates (no dummy source needed).

        Wraps the stations in a geometry-only :class:`~swit.core.acquisition.
        Acquisition` (a single unused source at the grid centre) so callers do
        not have to fabricate a source line gravity never uses.

        Parameters
        ----------
        model_space : ModelSpace
            The density model space.
        station_coord : array-like, shape ``(nstation, sdim)``
            Observation points, columns ``(z, x)`` or ``(z, y, x)``, ``z`` down.
        options, label
            Forwarded to the constructor.
        """
        stations = np.asarray(station_coord, dtype=np.float64)
        if stations.ndim != 2 or stations.shape[1] != model_space.spatial_ndim:
            raise ValueError(
                f"station_coord must be (nstation, {model_space.spatial_ndim}), "
                f"got shape {stations.shape}"
            )
        centre = np.array(
            [
                oi + 0.5 * (ni - 1) * di
                for oi, ni, di in zip(
                    model_space.o, model_space.n, model_space.d, strict=True
                )
            ],
            dtype=np.float64,
        )[None, :]
        acq = Acquisition(src_coord=centre, rec_coord=stations, nt=1, dt=1.0)
        return cls(model_space, acq, options=options, label=label)

    # ------------------------------------------------------------------
    # sensitivity cache / device handling
    # ------------------------------------------------------------------
    def _sensitivity_cached(
        self, device: torch.device, dtype: torch.dtype
    ) -> torch.Tensor:
        """``S`` cast to ``(device, dtype)``, cached single-entry."""
        key = (device, dtype)
        s = self._s_cache.get(key)
        if s is None:
            s = self.sensitivity.to(device=device, dtype=dtype)
            self._s_cache.clear()
            self._s_cache[key] = s
        return s

    def _apply(self, fn, *args, **kwargs):
        cache = getattr(self, "_s_cache", None)
        if cache is not None:
            cache.clear()
        return super()._apply(fn, *args, **kwargs)

    # ------------------------------------------------------------------
    # internals
    # ------------------------------------------------------------------
    def _density(self, m: torch.Tensor) -> torch.Tensor:
        """Validate model shape and return the flattened density field."""
        if m.ndim != self.dim + 1 or tuple(m.shape[1:]) != self._n:
            raise ValueError(
                f"[{self.label}] expected a model of shape "
                f"(nfields, {', '.join(str(v) for v in self._n)}), got "
                f"{tuple(m.shape)}"
            )
        return m[self._field_index].reshape(-1)

    def _warn_stations_inside(self, stations: np.ndarray) -> None:
        """Log a warning for any station strictly inside the model volume."""
        inside = np.ones(stations.shape[0], dtype=bool)
        for a in range(self.dim):
            lo = self._o[a] - 0.5 * self._d[a]
            hi = self._o[a] + (self._n[a] - 0.5) * self._d[a]
            inside &= (stations[:, a] > lo) & (stations[:, a] < hi)
        n_in = int(inside.sum())
        if n_in:
            runtime.logger.warning(
                "[%s] %d/%d station(s) lie inside the model volume; the prism "
                "closed form is intended for stations outside the cells.",
                type(self).__name__,
                n_in,
                stations.shape[0],
            )

    # ------------------------------------------------------------------
    # public API
    # ------------------------------------------------------------------
    def forward(
        self,
        m: torch.Tensor,
        *,
        shot_idxs: Sequence[int] | slice | None = None,
        wavelet: torch.Tensor | None = None,
        **kwargs: Any,
    ) -> torch.Tensor:
        """Vertical gravity ``g_z`` at every station, shape ``(nstation,)``.

        Parameters
        ----------
        m : torch.Tensor
            Model of shape ``(nfields, *n)`` carrying the density field.
        shot_idxs : optional
            Gravity has no shots; only ``None`` (all stations) is accepted.
        wavelet : optional
            Ignored — gravity carries no source signature. Accepted for
            interface compatibility with
            :class:`~swit.physics.base.BasePropagator`.

        Returns
        -------
        torch.Tensor
            ``g_z`` on the same device/dtype as ``m``, differentiable w.r.t.
            ``m`` (the gradient flows only into the density field).
        """
        if shot_idxs is not None and self._normalize_shot_idxs(shot_idxs) != [0]:
            raise NotImplementedError(
                f"[{self.label}] gravity has no shots; call with shot_idxs=None."
            )
        rho = self._density(m)
        s = self._sensitivity_cached(m.device, m.dtype)
        return s @ rho

    def _adjoint(self, y: torch.Tensor) -> torch.Tensor:
        r"""Adjoint ``S^T y`` scattered into the density field of a zero model.

        The exact transpose of :meth:`forward`; the density field receives
        ``S^T y`` and every other field receives zero, matching what autograd
        would return.
        """
        s = self._sensitivity_cached(y.device, y.dtype)
        col = s.transpose(0, 1) @ y.reshape(-1)
        out = torch.zeros(self.domain.shape, device=y.device, dtype=y.dtype)
        out[self._field_index] = col.reshape(self._n)
        return out

    def simulate(  # type: ignore[override]
        self,
        m: torch.Tensor,
        **kwargs: Any,
    ) -> torch.Tensor:
        """Forward modeling without an autograd tape (QC / survey design).

        Gravity has no shots, so shot-batching arguments are accepted and
        ignored; the whole survey is one matmul.
        """
        with torch.no_grad():
            return self(m).detach()
