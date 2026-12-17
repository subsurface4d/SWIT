"""Acquisition: immutable survey geometry, wavelet, components, and masks.

Key contracts
-------------
- **Immutable.** Updates are functional: ``acq.replace(wavelet=w)``.
  Propagators additionally accept a per-call override (``F(m, wavelet=w)``)
  — the hook differentiable source estimation uses.
- **float64 geometry.** UTM-scale coordinates exceed float32 resolution,
  so coordinate tables never adopt the compute dtype; only fields entering
  the wave equation do. An optional local ``origin`` supports shifting
  UTM coordinates to a local frame without losing precision.
- **Trace mask.** ``rec_mask (nsrc, nrec) bool`` marks live traces;
  zero-filled pad traces from irregular acquisition are ``False`` and
  excluded from misfits downstream.

Coordinate order follows the model convention: columns are ``(z, x)`` in
2-D and ``(z, y, x)`` in 3-D.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from swit.core.spaces import DataSpace

__all__ = ["Acquisition"]

_VALID_SRC_2D = ("pr", "fx", "fz", "mt")
_VALID_SRC_3D = ("pr", "fx", "fy", "fz", "mt")
_VALID_REC_2D = ("pr", "vx", "vz")
_VALID_REC_3D = ("pr", "vx", "vy", "vz")


def _as_f64(name: str, arr: Any, ndim: int) -> np.ndarray:
    out = np.asarray(arr, dtype=np.float64)
    if out.ndim != ndim:
        raise ValueError(f"{name} must be {ndim}-D, got shape {out.shape}")
    if not np.isfinite(out).all():
        raise ValueError(f"{name} contains non-finite values")
    return out


@dataclass(frozen=True, eq=False)
class Acquisition:
    """Frozen acquisition description (geometry / wavelet / masks / DAS).

    Parameters
    ----------
    src_coord : ndarray, shape (nsrc, sdim)
        Source coordinates in meters, columns ``(z, x)`` or ``(z, y, x)``.
        Stored float64 (never the compute dtype).
    rec_coord : ndarray, shape (nrec, sdim) or (nsrc, nrec, sdim)
        Receiver coordinates; the 3-D form carries per-shot spreads
        (zero-filled pad slots hold the nearest live coordinate; validity
        lives in ``rec_mask``).
    nt : int
        Number of time samples.
    dt : float
        Time sampling interval in seconds.
    wavelet : ndarray, shape (nt,) or (nsrc, nt), optional
        Source signature(s), stored float64; ``None`` when supplied later
        (``acq.replace(wavelet=...)``) or per call.
    src_comp : str, optional
        Source mechanism: ``"pr"`` (pressure), ``"fx"/"fy"/"fz"`` (force),
        ``"mt"`` (moment tensor). Default ``"pr"``.
    rec_comp : str or sequence of str, optional
        Recorded components, e.g. ``("pr",)`` or ``("vx", "vz")``.
    moment_tensor : ndarray, shape (3, 3) or (nsrc, 3, 3), optional
        Required iff ``src_comp == "mt"``.
    rec_mask : ndarray of bool, shape (nsrc, nrec), optional
        Live-trace mask; ``None`` means all traces live.
    fiber_cable : object, optional
        DAS cable attachment (a data-domain sensing operator's geometry;
        duck-typed: must expose ``nchann``). Kept opaque here — core never
        imports physics.
    origin : ndarray, shape (sdim,), optional
        Local coordinate origin (e.g. UTM offset already subtracted from
        the tables); recorded for round-tripping to SEG-Y.

    Examples
    --------
    >>> acq = Acquisition.regular_2d(
    ...     nsrc=8, src_x0=0.0, src_dx=500.0, src_z=10.0,
    ...     nrec=101, rec_x0=0.0, rec_dx=40.0, rec_z=10.0,
    ...     nt=2001, dt=0.002,
    ... )
    >>> acq.data_space.shape
    (1, 8, 101, 2001)
    """

    src_coord: np.ndarray
    rec_coord: np.ndarray
    nt: int
    dt: float
    wavelet: np.ndarray | None = None
    src_comp: str = "pr"
    rec_comp: tuple[str, ...] = ("pr",)
    moment_tensor: np.ndarray | None = None
    rec_mask: np.ndarray | None = None
    fiber_cable: Any | None = field(default=None, repr=False)
    origin: np.ndarray | None = None

    # ------------------------------------------------------------------
    # Normalization + validation (runs once; the object is then frozen)
    # ------------------------------------------------------------------
    def __post_init__(self) -> None:
        _set = object.__setattr__

        src = _as_f64("src_coord", self.src_coord, 2)
        _set(self, "src_coord", src)
        sdim = src.shape[1]
        if sdim not in (2, 3):
            raise ValueError(
                f"src_coord must have 2 or 3 columns (z,[y,]x), got {sdim}"
            )

        rec = np.asarray(self.rec_coord, dtype=np.float64)
        if rec.ndim == 2:
            rec = _as_f64("rec_coord", rec, 2)
        elif rec.ndim == 3:
            rec = _as_f64("rec_coord", rec, 3)
            if rec.shape[0] != src.shape[0]:
                raise ValueError(
                    f"per-shot rec_coord first dim ({rec.shape[0]}) must equal "
                    f"nsrc ({src.shape[0]})"
                )
        else:
            raise ValueError(f"rec_coord must be 2-D or 3-D, got shape {rec.shape}")
        if rec.shape[-1] != sdim:
            raise ValueError(
                f"rec_coord has {rec.shape[-1]} coordinate columns, "
                f"src_coord has {sdim}"
            )
        _set(self, "rec_coord", rec)

        _set(self, "nt", int(self.nt))
        _set(self, "dt", float(self.dt))
        if self.nt <= 0:
            raise ValueError(f"nt must be positive, got {self.nt}")
        if self.dt <= 0:
            raise ValueError(f"dt must be positive, got {self.dt}")

        valid_src = _VALID_SRC_3D if sdim == 3 else _VALID_SRC_2D
        if self.src_comp not in valid_src:
            raise ValueError(
                f"src_comp {self.src_comp!r} invalid for {sdim}-D; "
                f"choose from {valid_src}"
            )
        rc = (
            (self.rec_comp,) if isinstance(self.rec_comp, str) else tuple(self.rec_comp)
        )
        valid_rec = _VALID_REC_3D if sdim == 3 else _VALID_REC_2D
        for c in rc:
            if c not in valid_rec:
                raise ValueError(
                    f"rec_comp {c!r} invalid for {sdim}-D; choose from {valid_rec}"
                )
        if len(set(rc)) != len(rc):
            raise ValueError(f"duplicate receiver components: {rc}")
        _set(self, "rec_comp", rc)

        if self.wavelet is not None:
            w = np.asarray(self.wavelet, dtype=np.float64)
            if not np.isfinite(w).all():
                raise ValueError("wavelet contains non-finite values")
            if w.ndim == 1:
                if w.shape[0] != self.nt:
                    raise ValueError(f"wavelet length {w.shape[0]} != nt {self.nt}")
                w = np.broadcast_to(w, (self.nsrc, self.nt)).copy()
            elif w.ndim == 2:
                if w.shape != (self.nsrc, self.nt):
                    raise ValueError(
                        f"wavelet shape {w.shape} != (nsrc, nt) "
                        f"({self.nsrc}, {self.nt})"
                    )
            else:
                raise ValueError(f"wavelet must be 1-D or 2-D, got shape {w.shape}")
            _set(self, "wavelet", w)

        if self.src_comp == "mt":
            if self.moment_tensor is None:
                raise ValueError('src_comp="mt" requires moment_tensor')
            mt = np.asarray(self.moment_tensor, dtype=np.float64)
            if mt.shape == (3, 3):
                mt = np.broadcast_to(mt, (self.nsrc, 3, 3)).copy()
            elif mt.shape != (self.nsrc, 3, 3):
                raise ValueError(
                    f"moment_tensor shape {mt.shape} != (3, 3) or (nsrc, 3, 3)"
                )
            _set(self, "moment_tensor", mt)
        elif self.moment_tensor is not None:
            raise ValueError('moment_tensor given but src_comp != "mt"')

        if self.rec_mask is not None:
            mask = np.asarray(self.rec_mask, dtype=bool)
            if mask.shape != (self.nsrc, self.nrec):
                raise ValueError(
                    f"rec_mask shape {mask.shape} != (nsrc, nrec) "
                    f"({self.nsrc}, {self.nrec})"
                )
            _set(self, "rec_mask", mask)

        if self.origin is not None:
            org = _as_f64("origin", self.origin, 1)
            if org.shape[0] != sdim:
                raise ValueError(f"origin must have {sdim} entries, got {org.shape[0]}")
            _set(self, "origin", org)

        # Harden immutability: the container is frozen, so its arrays are
        # too. Inputs are copied (never aliased, and the caller's array
        # flags are never mutated) and then locked. Views are copied even
        # when non-writeable themselves — their base may still be writable.
        for name in (
            "src_coord",
            "rec_coord",
            "wavelet",
            "moment_tensor",
            "rec_mask",
            "origin",
        ):
            arr = getattr(self, name)
            if arr is not None and (arr.flags.writeable or arr.base is not None):
                arr = arr.copy()
                arr.setflags(write=False)
                _set(self, name, arr)

    # ------------------------------------------------------------------
    # Functional update
    # ------------------------------------------------------------------
    def replace(self, **changes: Any) -> Acquisition:
        """A new :class:`Acquisition` with ``changes`` applied.

        Examples
        --------
        >>> acq2 = acq.replace(wavelet=ricker)   # doctest: +SKIP
        """
        return dataclasses.replace(self, **changes)

    # ------------------------------------------------------------------
    # Sizes
    # ------------------------------------------------------------------
    @property
    def sdim(self) -> int:
        """Spatial dimensionality (2 or 3)."""
        return self.src_coord.shape[1]

    @property
    def nsrc(self) -> int:
        """Number of sources."""
        return self.src_coord.shape[0]

    @property
    def nrec(self) -> int:
        """Number of receivers (dense regular maximum per shot)."""
        return self.rec_coord.shape[-2]

    @property
    def ncomp(self) -> int:
        """Number of recorded components."""
        return len(self.rec_comp)

    @property
    def fs(self) -> float:
        """Sampling frequency (Hz)."""
        return 1.0 / self.dt

    @property
    def time(self) -> np.ndarray:
        """Time coordinate vector (s, float64)."""
        return np.arange(self.nt, dtype=np.float64) * self.dt

    # ------------------------------------------------------------------
    # Derived spaces and masks
    # ------------------------------------------------------------------
    @property
    def data_space(self) -> DataSpace:
        """Waveform data space ``(ncomp, nsrc, nrec, nt)`` derived from
        this geometry."""
        return DataSpace(
            nsrc=self.nsrc,
            nrec=self.nrec,
            nt=self.nt,
            dt=self.dt,
            components=self.rec_comp,
        )

    @property
    def das_space(self) -> DataSpace:
        """DAS data space ``(1, nsrc, nchann, nt)`` (requires a fiber)."""
        if self.fiber_cable is None:
            raise AttributeError(
                "no fiber cable attached; use acq.replace(fiber_cable=...)"
            )
        nchann = int(self.fiber_cable.nchann)
        return DataSpace(
            nsrc=self.nsrc,
            nrec=nchann,
            nt=self.nt,
            dt=self.dt,
            components=("das",),
            label="das",
        )

    @property
    def live_mask(self) -> np.ndarray:
        """``rec_mask`` or an all-live mask when none is set."""
        if self.rec_mask is not None:
            return self.rec_mask
        return np.ones((self.nsrc, self.nrec), dtype=bool)

    def rec_coord_for(self, src_idx: int) -> np.ndarray:
        """Receiver coordinates ``(nrec, sdim)`` for shot ``src_idx``."""
        if self.rec_coord.ndim == 3:
            return self.rec_coord[src_idx]
        return self.rec_coord

    # ------------------------------------------------------------------
    # Tables (pandas built on demand; the container stays plain numpy)
    # ------------------------------------------------------------------
    def src_table(self):
        """Source table as a pandas ``DataFrame`` (columns src_z[, src_y], src_x)."""
        import pandas as pd

        dims = ("z", "x") if self.sdim == 2 else ("z", "y", "x")
        return pd.DataFrame(self.src_coord, columns=[f"src_{d}" for d in dims])

    def rec_table(self):
        """Receiver table as a pandas ``DataFrame`` (shared spread only)."""
        import pandas as pd

        if self.rec_coord.ndim == 3:
            raise ValueError(
                "per-shot receiver geometry: use rec_coord_for(src_idx) "
                "instead of a single shared table"
            )
        dims = ("z", "x") if self.sdim == 2 else ("z", "y", "x")
        return pd.DataFrame(self.rec_coord, columns=[f"rec_{d}" for d in dims])

    # ------------------------------------------------------------------
    # Constructor helpers
    # ------------------------------------------------------------------
    @classmethod
    def regular_2d(
        cls,
        *,
        nsrc: int,
        src_x0: float,
        src_dx: float,
        src_z: float,
        nrec: int,
        rec_x0: float,
        rec_dx: float,
        rec_z: float,
        nt: int,
        dt: float,
        wavelet: np.ndarray | None = None,
        src_comp: str = "pr",
        rec_comp: str | Sequence[str] = ("pr",),
    ) -> Acquisition:
        """Regular 2-D surface layout: equispaced source and receiver lines."""
        src = np.stack(
            [
                np.full(nsrc, src_z, dtype=np.float64),
                src_x0 + np.arange(nsrc, dtype=np.float64) * src_dx,
            ],
            axis=1,
        )
        rec = np.stack(
            [
                np.full(nrec, rec_z, dtype=np.float64),
                rec_x0 + np.arange(nrec, dtype=np.float64) * rec_dx,
            ],
            axis=1,
        )
        return cls(
            src_coord=src,
            rec_coord=rec,
            nt=nt,
            dt=dt,
            wavelet=wavelet,
            src_comp=src_comp,
            rec_comp=rec_comp,
        )

    @classmethod
    def regular_3d(
        cls,
        *,
        nsrc_y: int,
        nsrc_x: int,
        src_y0: float,
        src_dy: float,
        src_x0: float,
        src_dx: float,
        src_z: float,
        nrec_y: int,
        nrec_x: int,
        rec_y0: float,
        rec_dy: float,
        rec_x0: float,
        rec_dx: float,
        rec_z: float,
        nt: int,
        dt: float,
        wavelet: np.ndarray | None = None,
        src_comp: str = "pr",
        rec_comp: str | Sequence[str] = ("pr",),
    ) -> Acquisition:
        """Regular 3-D layout: gridded source and receiver carpets."""

        def _carpet(
            ny: int, nx: int, y0: float, dy: float, x0: float, dx: float, z: float
        ) -> np.ndarray:
            yy, xx = np.meshgrid(
                y0 + np.arange(ny, dtype=np.float64) * dy,
                x0 + np.arange(nx, dtype=np.float64) * dx,
                indexing="ij",
            )
            zz = np.full(yy.size, z, dtype=np.float64)
            return np.stack([zz, yy.ravel(), xx.ravel()], axis=1)

        return cls(
            src_coord=_carpet(nsrc_y, nsrc_x, src_y0, src_dy, src_x0, src_dx, src_z),
            rec_coord=_carpet(nrec_y, nrec_x, rec_y0, rec_dy, rec_x0, rec_dx, rec_z),
            nt=nt,
            dt=dt,
            wavelet=wavelet,
            src_comp=src_comp,
            rec_comp=rec_comp,
        )

    def __repr__(self) -> str:
        mask = "none" if self.rec_mask is None else "set"
        wav = "none" if self.wavelet is None else "set"
        fiber = "" if self.fiber_cable is None else ", fiber"
        return (
            f"Acquisition({self.sdim}D, nsrc={self.nsrc}, nrec={self.nrec}, "
            f"nt={self.nt}, dt={self.dt}, comps={self.rec_comp}, "
            f"wavelet={wav}, rec_mask={mask}{fiber})"
        )
