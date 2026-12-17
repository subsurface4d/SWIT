"""SEG-Y backend (segyio): trace headers → :class:`Acquisition` + dense cube.

The reader opens the file unstructured, parses per-trace headers, groups
traces into shots, regularizes to the dense
``(ncomp=1, nsrc, nrec, nt)`` shape with an explicit live-trace mask
("zero-fill + mask"), and constructs a validated
:class:`~swit.core.acquisition.Acquisition`. Geometry stays float64
end-to-end; only the trace samples adopt the compute dtype.

Header conventions (SEG-Y rev1)
-------------------------------
- ``scalco`` = ``TraceField.SourceGroupScalar`` (bytes 71-72) applies to
  ``SourceX/Y`` and ``GroupX/Y``; ``scalel`` = ``TraceField.ElevationScalar``
  (bytes 69-70) applies to ``SourceDepth`` and ``ReceiverGroupElevation``.
  Scalar semantics: a value $v < 0$ divides by $|v|$, $v > 0$
  multiplies by $v$, and $v = 0$ means a factor of 1.
- z columns (positive **down**, matching the model grid): source
  ``z = +SourceDepth`` (stored positive down); receiver
  ``z = -ReceiverGroupElevation`` (stored as elevation, positive up).
- Coordinate columns follow the model convention: ``(z, x)`` in 2-D,
  ``(z, y, x)`` in 3-D. 2-D is auto-detected when every ``SourceY`` and
  ``GroupY`` equals one constant (the constant is dropped).
- Shots are grouped by ``shot_key`` (default ``FieldRecord``/FFID) in
  first-appearance order. When that header word is constant (e.g. all
  zero), grouping falls back to hashing the source position ``(x, y,
  depth)`` rounded to 0.01 m.
- Regularization: ``nrec = max`` traces per shot; missing slots hold zero
  samples, ``rec_mask`` is ``False`` there, and their receiver coordinates
  repeat the shot's **last live** receiver coordinate (geometry stays
  finite; the mask excludes pads from misfits).

:func:`read_segy` is eager (the whole cube is materialized). For surveys
larger than memory, use the one-time :func:`segy_to_h5` ingest and read
shots lazily via ``swit.io.store.H5ShotStore``; a true streaming SEG-Y
path is future work.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch

from swit.core import runtime
from swit.core.acquisition import Acquisition
from swit.core.spaces import DataSpace, VectorSpace

__all__ = ["read", "read_segy", "segy_to_h5", "write", "write_segy"]

#: Rounding (meters) of source positions for fallback shot grouping.
_FALLBACK_ROUND_M = 0.01


# ---------------------------------------------------------------------------
# SEG-Y scalar words (rev1: <0 divide, >0 multiply, 0 -> 1)
# ---------------------------------------------------------------------------
def _scalar_factor(value: float) -> float:
    """Multiplicative factor encoded by one SEG-Y scalar word."""
    v = float(value)
    if v > 0:
        return v
    if v < 0:
        return 1.0 / abs(v)
    return 1.0


def _scalar_factors(raw: np.ndarray) -> np.ndarray:
    """Per-trace multiplicative factors from an array of scalar words."""
    raw = np.asarray(raw, dtype=np.float64)
    fac = np.ones(raw.shape, dtype=np.float64)
    pos = raw > 0
    neg = raw < 0
    fac[pos] = raw[pos]
    fac[neg] = 1.0 / np.abs(raw[neg])
    return fac


def _trace_field(segyio_mod: Any, key: str | int) -> Any:
    """Resolve a trace-header word given as a segyio name or byte offset."""
    if isinstance(key, int) and not isinstance(key, bool):
        return key
    try:
        return getattr(segyio_mod.TraceField, key)
    except (AttributeError, TypeError):
        raise ValueError(
            f"unknown SEG-Y trace header word {key!r}; pass a "
            "segyio.TraceField name (e.g. 'FieldRecord', "
            "'EnergySourcePoint') or a byte offset"
        ) from None


def _read_dt(segyio_mod: Any, f: Any, path: str | Path) -> float:
    """Sample interval in seconds: binary header, then trace-header fallback."""
    dt_us = int(f.bin[segyio_mod.BinField.Interval])
    if dt_us <= 0:
        # attributes(...)[0] is a length-1 array; .item() sidesteps the
        # NumPy >= 1.25 deprecation of int() on size-1 ndarrays.
        raw = f.attributes(segyio_mod.TraceField.TRACE_SAMPLE_INTERVAL)[0]
        dt_us = int(raw.item())
    if dt_us <= 0:
        raise ValueError(
            f"{path}: sample interval is zero in both the binary header "
            "(bytes 3217-3218) and the first trace header (bytes 117-118)"
        )
    return dt_us * 1e-6


# ---------------------------------------------------------------------------
# Reader
# ---------------------------------------------------------------------------
def read_segy(
    path: str | Path,
    *,
    shot_key: str | int = "FieldRecord",
    coord_scaling: str | float | None = "auto",
    wavelet: np.ndarray | None = None,
    rec_comp: str | Sequence[str] = ("pr",),
    twod: bool | None = None,
) -> tuple[Acquisition, torch.Tensor]:
    """Read a SEG-Y file into an :class:`Acquisition` and a dense data cube.

    Parameters
    ----------
    path : str or Path
        SEG-Y file (opened unstructured, ``ignore_geometry=True``).
    shot_key : str or int, optional
        Trace-header word that identifies shots (segyio ``TraceField``
        name or byte offset; default ``"FieldRecord"``). If constant
        across the file, grouping falls back to source positions rounded
        to 0.01 m (logged).
    coord_scaling : {"auto"} or float or None, optional
        ``"auto"`` applies the per-trace ``scalco``/``scalel`` words
        (rev1 semantics); a float applies that single factor to all
        coordinate *and* depth/elevation words; ``None`` disables scaling
        (raw header integers become meters).
    wavelet : ndarray, optional
        Source signature ``(nt,)`` or ``(nsrc, nt)`` attached to the
        returned :class:`Acquisition` (SEG-Y itself carries none).
    rec_comp : str or sequence of str, optional
        Recorded component of this file (exactly one; a SEG-Y file holds
        a single component — use one file per component).
    twod : bool, optional
        ``None`` auto-detects 2-D (all ``SourceY``/``GroupY`` equal one
        constant); ``True``/``False`` force 2-D / 3-D.

    Returns
    -------
    Acquisition
        Geometry (float64, per-shot receiver table ``(nsrc, nrec, sdim)``),
        ``rec_mask``, and the supplied wavelet/components.
    torch.Tensor
        Zero-filled dense cube ``(1, nsrc, nrec, nt)`` on the runtime
        device/dtype.

    Raises
    ------
    ValueError
        Empty file, unknown ``shot_key``, missing sample interval, or a
        multi-component ``rec_comp``.

    Examples
    --------
    >>> acq, d_obs = read_segy("shots.sgy")                # doctest: +SKIP
    >>> acq, d_obs = read_segy(
    ...     "shots.sgy", shot_key="EnergySourcePoint", twod=True
    ... )                                                  # doctest: +SKIP
    """
    if not Path(path).is_file():
        raise FileNotFoundError(f"SEG-Y file not found: {path}")

    import segyio

    rc = (rec_comp,) if isinstance(rec_comp, str) else tuple(rec_comp)
    if len(rc) != 1:
        raise ValueError(
            "a SEG-Y file carries exactly one recorded component; read "
            f"one file per component (got rec_comp={rc})"
        )

    with segyio.open(str(path), "r", ignore_geometry=True) as f:
        ntr = int(f.tracecount)
        if ntr == 0:
            raise ValueError(f"{path}: file contains no traces")
        nt = len(f.samples)
        dt = _read_dt(segyio, f, path)

        def _att(field: Any) -> np.ndarray:
            return np.asarray(f.attributes(field)[:], dtype=np.float64)

        raw_sx = _att(segyio.TraceField.SourceX)
        raw_sy = _att(segyio.TraceField.SourceY)
        raw_gx = _att(segyio.TraceField.GroupX)
        raw_gy = _att(segyio.TraceField.GroupY)
        raw_sdep = _att(segyio.TraceField.SourceDepth)
        raw_gel = _att(segyio.TraceField.ReceiverGroupElevation)

        if coord_scaling == "auto":
            cfac = _scalar_factors(f.attributes(segyio.TraceField.SourceGroupScalar)[:])
            efac = _scalar_factors(f.attributes(segyio.TraceField.ElevationScalar)[:])
        elif coord_scaling is None:
            cfac = efac = np.float64(1.0)
        elif isinstance(coord_scaling, int | float) and not isinstance(
            coord_scaling, bool
        ):
            cfac = efac = np.float64(coord_scaling)
        else:
            raise ValueError(
                f'coord_scaling must be "auto", a float, or None, got {coord_scaling!r}'
            )

        sx, sy = raw_sx * cfac, raw_sy * cfac
        gx, gy = raw_gx * cfac, raw_gy * cfac
        z_src = raw_sdep * efac  # SourceDepth: positive down
        z_rec = -(raw_gel * efac)  # elevation (up) -> depth (down)

        shot_vals = np.asarray(f.attributes(_trace_field(segyio, shot_key))[:])
        traces = np.asarray(f.trace.raw[:], dtype=np.float32)  # (ntr, nt)

    # ---- group traces into shots (first-appearance order) ----------------
    keys: list[Any]
    if np.unique(shot_vals).size <= 1:
        runtime.logger.warning(
            "SEG-Y %s: shot key %r is constant across all traces; falling "
            "back to grouping by source position rounded to %g m",
            path,
            shot_key,
            _FALLBACK_ROUND_M,
        )
        rounded = np.round(
            np.stack([sx, sy, z_src], axis=1) / _FALLBACK_ROUND_M
        ).astype(np.int64)
        keys = [tuple(row) for row in rounded]
    else:
        keys = [int(v) for v in shot_vals]

    shot_of = np.empty(ntr, dtype=np.int64)
    slot_of = np.empty(ntr, dtype=np.int64)
    counts: list[int] = []
    first_trace: list[int] = []
    index: dict[Any, int] = {}
    for t, key in enumerate(keys):
        s = index.get(key)
        if s is None:
            s = len(counts)
            index[key] = s
            counts.append(0)
            first_trace.append(t)
        shot_of[t] = s
        slot_of[t] = counts[s]
        counts[s] += 1
    nsrc, nrec = len(counts), max(counts)

    # ---- 2-D vs 3-D -------------------------------------------------------
    y_all = np.concatenate([sy, gy])
    is_2d = bool(np.all(y_all == y_all[0])) if twod is None else bool(twod)
    if twod is None and is_2d and y_all[0] != 0.0:
        runtime.logger.info(
            "SEG-Y %s: constant crossline coordinate y=%.6g m dropped "
            "(2-D auto-detected); pass twod=False to keep 3-D columns",
            path,
            y_all[0],
        )
    if is_2d:
        src_cols = np.stack([z_src, sx], axis=1)
        rec_cols = np.stack([z_rec, gx], axis=1)
    else:
        src_cols = np.stack([z_src, sy, sx], axis=1)
        rec_cols = np.stack([z_rec, gy, gx], axis=1)
    sdim = src_cols.shape[1]

    # ---- regularize: zero-fill + mask -------------------------------------
    cube = np.zeros((1, nsrc, nrec, nt), dtype=np.float32)
    rec_mask = np.zeros((nsrc, nrec), dtype=bool)
    rec_coord = np.zeros((nsrc, nrec, sdim), dtype=np.float64)
    cube[0, shot_of, slot_of] = traces
    rec_mask[shot_of, slot_of] = True
    rec_coord[shot_of, slot_of] = rec_cols
    for s, c in enumerate(counts):  # pad slots repeat the last live receiver
        if c < nrec:
            rec_coord[s, c:] = rec_coord[s, c - 1]
    src_coord = src_cols[np.asarray(first_trace)]  # first trace of each shot

    acq = Acquisition(
        src_coord=src_coord,
        rec_coord=rec_coord,
        nt=nt,
        dt=dt,
        wavelet=wavelet,
        rec_comp=rc,
        rec_mask=rec_mask,
    )
    return acq, acq.data_space.to_tensor(cube)


# ---------------------------------------------------------------------------
# Writer (inverse of the reader; live traces only)
# ---------------------------------------------------------------------------
def _zyx(row: Any, sdim: int) -> tuple[float, float, float]:
    """``(z, y, x)`` from a model-convention coordinate row (2-D: y = 0)."""
    if sdim == 2:
        return float(row[0]), 0.0, float(row[1])
    return float(row[0]), float(row[1]), float(row[2])


def _encode_coord(value: float, factor: float, what: str, scalar: int) -> int:
    """Integer header word storing ``value`` (meters) under ``scalar``."""
    stored = round(value / factor)
    if not -(2**31) <= stored < 2**31:
        raise ValueError(
            f"{what} = {value!r} m does not fit a 32-bit SEG-Y header "
            f"word with coord_scalar={scalar}; choose a coarser scalar"
        )
    return stored


def write_segy(
    path: str | Path,
    acq: Acquisition,
    data: torch.Tensor | np.ndarray,
    *,
    coord_scalar: int = -100,
) -> None:
    """Write an :class:`Acquisition` + data cube as SEG-Y (live traces only).

    Emits one trace per live ``rec_mask`` entry with reconstructed headers:
    ``FieldRecord = shot index + 1``, ``TraceNumber`` sequential within the
    shot (1-based; ``TRACE_SEQUENCE_LINE`` counts globally), coordinates
    encoded with ``scalco = scalel = coord_scalar``, source depth stored
    positive down and receiver z negated into an elevation, ``Interval``
    in microseconds, and data format 5 (IEEE float32).

    Parameters
    ----------
    path : str or Path
        Output SEG-Y file (created; unstructured).
    acq : Acquisition
        Geometry and mask; must have exactly one recorded component.
    data : torch.Tensor or ndarray
        Dense cube in ``acq.data_space`` shape ``(1, nsrc, nrec, nt)``;
        detached to numpy and written float32.
    coord_scalar : int, optional
        SEG-Y scalar word for coordinates *and* elevations (default
        ``-100``: values stored in centimeters, rev1 recommends powers
        of ten). Must be a nonzero int16.

    Raises
    ------
    ValueError
        Shape mismatch, multi-component acquisition, a shot with zero
        live traces (unrepresentable in SEG-Y), invalid ``coord_scalar``,
        or ``dt`` below microsecond resolution.

    Notes
    -----
    SEG-Y stores no pad-slot structure, so :func:`read_segy` repacks each
    shot's live traces contiguously. Round trips are exact for the
    canonical end-padded masks that :func:`read_segy` produces; a mask
    with *interior* gaps comes back left-packed (same live traces, data,
    and geometry — different slot positions).

    Examples
    --------
    >>> write_segy("shots.sgy", acq, d_obs)                # doctest: +SKIP
    """
    import segyio

    coord_scalar = int(coord_scalar)
    if coord_scalar == 0 or not -32768 <= coord_scalar <= 32767:
        raise ValueError(f"coord_scalar must be a nonzero int16, got {coord_scalar}")
    if acq.ncomp != 1:
        raise ValueError(
            "SEG-Y holds one component per file; write each component of "
            f"a {acq.ncomp}-component acquisition separately"
        )
    if isinstance(data, torch.Tensor):
        cube = data.detach().cpu().numpy()
    else:
        cube = np.asarray(data)
    expected = acq.data_space.shape
    if tuple(cube.shape) != expected:
        raise ValueError(
            f"data shape {tuple(cube.shape)} != acquisition data space {expected}"
        )
    cube = np.asarray(cube, dtype=np.float32)

    mask = acq.live_mask
    live_counts = mask.sum(axis=1)
    if (live_counts == 0).any():
        empty = np.flatnonzero(live_counts == 0).tolist()
        raise ValueError(
            f"shots {empty} have zero live traces and cannot be "
            "represented in SEG-Y; drop them from the acquisition first"
        )
    total = int(live_counts.sum())

    dt_us = round(acq.dt * 1e6)
    if dt_us <= 0:
        raise ValueError(
            f"dt={acq.dt} s is below the 1 µs resolution of the SEG-Y Interval header"
        )
    if abs(acq.dt * 1e6 - dt_us) > 1e-6:
        runtime.logger.warning(
            "dt=%.9g s is not an integral number of microseconds; "
            "rounded to %d µs in the SEG-Y headers",
            acq.dt,
            dt_us,
        )
    factor = _scalar_factor(coord_scalar)

    spec = segyio.spec()
    spec.format = 5  # IEEE float32
    spec.samples = np.arange(acq.nt)
    spec.tracecount = total

    tf = segyio.TraceField
    with segyio.create(str(path), spec) as f:
        f.bin.update(
            {
                segyio.BinField.Interval: dt_us,
                segyio.BinField.Samples: acq.nt,
                segyio.BinField.Format: 5,
            }
        )
        tr = 0
        for s in range(acq.nsrc):
            s_z, s_y, s_x = _zyx(acq.src_coord[s], acq.sdim)
            rcoords = acq.rec_coord_for(s)
            for j, r in enumerate(np.flatnonzero(mask[s])):
                r_z, r_y, r_x = _zyx(rcoords[r], acq.sdim)
                f.header[tr] = {
                    tf.TRACE_SEQUENCE_LINE: tr + 1,
                    tf.FieldRecord: s + 1,
                    tf.TraceNumber: j + 1,
                    tf.SourceGroupScalar: coord_scalar,
                    tf.ElevationScalar: coord_scalar,
                    tf.SourceX: _encode_coord(s_x, factor, "source x", coord_scalar),
                    tf.SourceY: _encode_coord(s_y, factor, "source y", coord_scalar),
                    tf.GroupX: _encode_coord(r_x, factor, "group x", coord_scalar),
                    tf.GroupY: _encode_coord(r_y, factor, "group y", coord_scalar),
                    tf.SourceDepth: _encode_coord(
                        s_z, factor, "source depth", coord_scalar
                    ),
                    tf.ReceiverGroupElevation: _encode_coord(
                        -r_z, factor, "receiver elevation", coord_scalar
                    ),
                    tf.TRACE_SAMPLE_COUNT: acq.nt,
                    tf.TRACE_SAMPLE_INTERVAL: dt_us,
                }
                f.trace[tr] = np.ascontiguousarray(cube[0, s, r])
                tr += 1


# ---------------------------------------------------------------------------
# One-time ingest
# ---------------------------------------------------------------------------
def segy_to_h5(segy_path: str | Path, h5_path: str | Path, **read_kw: Any) -> str:
    """Convert a SEG-Y survey to the native HDF5 format (one-time ingest).

    Reads eagerly via :func:`read_segy` and writes the shot-chunked native
    file (data + space metadata + acquisition tables), after which
    ``swit.io.store.H5ShotStore`` serves shot batches lazily. The current
    implementation materializes the full cube; a streaming conversion for
    files larger than memory is future work.

    Parameters
    ----------
    segy_path : str or Path
        Input SEG-Y file.
    h5_path : str or Path
        Output HDF5 file (overwritten).
    **read_kw
        Forwarded to :func:`read_segy` (``shot_key``, ``coord_scaling``,
        ``wavelet``, ``rec_comp``, ``twod``).

    Returns
    -------
    str
        ``h5_path`` as a string, for chaining into ``H5ShotStore``.

    Examples
    --------
    >>> store = H5ShotStore(segy_to_h5("big.sgy", "big.h5"))  # doctest: +SKIP
    """
    import swit.io.hdf5 as hdf5

    acq, data = read_segy(segy_path, **read_kw)
    hdf5.write(str(h5_path), acq.data_space, data)
    hdf5.write_acquisition(str(h5_path), acq)
    return str(h5_path)


# ---------------------------------------------------------------------------
# Registry façade (swit.io.base dispatches read/write by extension)
# ---------------------------------------------------------------------------
def read(path: str | Path, **kwargs: Any) -> tuple[DataSpace, torch.Tensor]:
    """Registry adapter: ``(space, data)`` view of :func:`read_segy`.

    The typed entry point :func:`read_segy` returning ``(Acquisition,
    data)`` is the primary SEG-Y API; this wrapper serves
    ``swit.io.read`` dispatch, discarding all acquisition metadata except
    the derived :class:`~swit.core.spaces.DataSpace`.
    """
    acq, data = read_segy(path, **kwargs)
    return acq.data_space, data


def write(
    path: str | Path,
    space: VectorSpace,
    data: torch.Tensor | np.ndarray,
    *,
    acquisition: Acquisition | None = None,
    **kwargs: Any,
) -> None:
    """Registry adapter for :func:`write_segy` (requires ``acquisition``).

    SEG-Y traces cannot be written from a bare vector space — headers
    need source/receiver geometry.

    Raises
    ------
    ValueError
        When ``acquisition`` is missing or its data space does not match
        ``space``.
    """
    if acquisition is None:
        raise ValueError(
            "writing SEG-Y requires geometry: pass acquisition=<Acquisition> "
            '(e.g. swit.io.write("d.sgy", space, data, acquisition=acq)) '
            "or call swit.io.write_segy(path, acq, data) directly"
        )
    if tuple(space.shape) != acquisition.data_space.shape:
        raise ValueError(
            f"space shape {tuple(space.shape)} does not match the "
            f"acquisition data space {acquisition.data_space.shape}"
        )
    write_segy(path, acquisition, data, **kwargs)
