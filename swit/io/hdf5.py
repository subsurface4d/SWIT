"""Native HDF5 backend.

Format ("swit-h5")
-----------------------------
Root attributes: ``format="swit-h5"``, plus the space
metadata of :func:`swit.io.base.space_to_meta` — ``space_class`` (one of
``"VectorSpace"|"ModelSpace"|"DataSpace"``), ``kind``, ``label``, per-axis
arrays ``axis_names/axis_n/axis_d/axis_has_d/axis_o/axis_units``, and
``fields`` (ModelSpace) or ``components``/``dt`` (DataSpace). An axis
spacing of ``None`` is stored as NaN in ``axis_d``; the boolean array
``axis_has_d`` is authoritative.

Dataset ``/data`` holds the tensor with its **dtype preserved** (a float64
tensor stays float64 on disk; :func:`read` converts to the runtime
device/dtype). For DataSpace-shaped 4-D data the dataset is chunked
``(ncomp, 1, nrec, nt)`` — shot-aligned, so
:class:`swit.io.store.H5ShotStore` reads whole chunks per shot; when a
single shot exceeds ~64 MB, the time axis is split into equal chunks (see
:func:`_data_chunks`). Other shapes use h5py auto-chunking, except scalar
and zero-sized data, which are stored contiguously (unchunkable in HDF5).

Optional group ``/acquisition`` round-trips
:class:`swit.core.acquisition.Acquisition`: datasets ``src_coord``,
``rec_coord`` (2-D shared or 3-D per-shot), ``wavelet``, ``rec_mask``,
``moment_tensor``, ``origin`` (the last four only when present) and
attributes ``nt``, ``dt``, ``src_comp``, ``rec_comp``.

``h5py`` is imported inside functions so ``import swit.io`` stays free of
it (import hygiene).
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from swit.core.acquisition import Acquisition
from swit.core.spaces import DataSpace, VectorSpace
from swit.io.base import (
    _decode_str,
    _decode_str_list,
    _to_numpy,
    space_from_meta,
    space_to_meta,
)

if TYPE_CHECKING:
    import os

    import torch

__all__ = [
    "read",
    "read_acquisition",
    "read_space",
    "write",
    "write_acquisition",
]

_FORMAT = "swit-h5"
_MAX_CHUNK_BYTES = 64 * 2**20  # ~64 MB cap per chunk


def _check_format(f: Any, path: Path) -> None:
    """Raise unless ``f`` is an open swit-h5 file."""
    fmt = f.attrs.get("format")
    if isinstance(fmt, bytes):
        fmt = fmt.decode("utf-8")
    if fmt != _FORMAT:
        raise ValueError(
            f"{path!s} is not a swit-h5 file (missing/foreign 'format' attribute)"
        )


def _data_chunks(
    space: VectorSpace, shape: tuple[int, ...], itemsize: int
) -> tuple[int, ...] | bool | None:
    """Chunk layout for the ``/data`` dataset.

    Scalar (0-d) and zero-sized data return ``None`` (contiguous layout):
    h5py rejects chunk options on scalar datasets, and HDF5 chunk
    dimensions must be >= 1. DataSpace-shaped 4-D data is chunked
    ``(ncomp, 1, nrec, nt)`` so every shot is one chunk and ``H5ShotStore``
    reads are I/O-aligned; if a shot exceeds ``_MAX_CHUNK_BYTES``, the time
    axis is split into ``ceil(nt / max_nt)`` equal chunks (each still
    spanning a single shot). Everything else returns ``True`` (h5py
    auto-chunking).
    """
    if len(shape) == 0 or 0 in shape:
        return None  # chunking needs ndim >= 1 and size > 0
    if not (isinstance(space, DataSpace) and len(shape) == 4):
        return True
    ncomp, _, nrec, nt = shape
    shot_bytes = ncomp * nrec * nt * itemsize
    if shot_bytes <= _MAX_CHUNK_BYTES:
        return (ncomp, 1, nrec, nt)
    max_nt = max(1, _MAX_CHUNK_BYTES // (ncomp * nrec * itemsize))
    pieces = math.ceil(nt / max_nt)
    return (ncomp, 1, nrec, math.ceil(nt / pieces))


def write(
    path: str | os.PathLike[str],
    space: VectorSpace,
    data: torch.Tensor,
    *,
    acquisition: Acquisition | None = None,
) -> None:
    """Write a space and its data tensor to a swit-h5 file.

    Parameters
    ----------
    path : path-like
        Output file (overwritten if it exists).
    space : VectorSpace
        ``VectorSpace``, ``ModelSpace``, or ``DataSpace`` describing
        ``data``.
    data : torch.Tensor
        Tensor in ``space``; written with its dtype preserved.
    acquisition : Acquisition, optional
        Bundle the acquisition into the same file under ``/acquisition``
        (see :func:`write_acquisition`).

    Raises
    ------
    NotImplementedError
        For ``ProductSpace`` (save each part separately).
    ValueError
        If ``data`` is not a member of ``space``.
    """
    import h5py

    meta = space_to_meta(space)  # raises NotImplementedError for ProductSpace
    space.check_vector(data)
    array = _to_numpy(data)
    with h5py.File(Path(path), "w") as f:
        f.attrs["format"] = _FORMAT
        for key, value in meta.items():
            f.attrs[key] = value
        f.create_dataset(
            "data",
            data=array,
            chunks=_data_chunks(space, array.shape, array.dtype.itemsize),
        )
        if acquisition is not None:
            _write_acquisition_group(f, acquisition)


def read(
    path: str | os.PathLike[str],
    *,
    device: torch.device | str | None = None,
    dtype: torch.dtype | None = None,
) -> tuple[VectorSpace, torch.Tensor]:
    """Read a swit-h5 file back into a space and a tensor.

    Parameters
    ----------
    path : path-like
        Input file (must be swit-h5; foreign HDF5 files raise).
    device, dtype : optional
        Overrides for the returned tensor; default runtime device/dtype
        (complex pairing on ``kind="complex"`` spaces), regardless of the
        on-disk dtype.

    Returns
    -------
    (VectorSpace, torch.Tensor)
        The rebuilt space (class per the stored ``space_class``) and the
        data tensor. A stored ``/acquisition`` group is *not* returned
        here — fetch it with :func:`read_acquisition`.

    Raises
    ------
    ValueError
        Not a swit-h5 file, or the file lacks ``/data``.
    """
    import h5py

    p = Path(path)
    with h5py.File(p, "r") as f:
        _check_format(f, p)
        space = space_from_meta(f.attrs)
        if "data" not in f:
            raise ValueError(f"{p!s}: swit-h5 file has no '/data' dataset")
        array = f["data"][...]
    return space, space.to_tensor(array, device=device, dtype=dtype)


def read_space(path: str | os.PathLike[str]) -> VectorSpace:
    """Read only the space metadata (cheap: root attributes, no data I/O).

    Parameters
    ----------
    path : path-like
        A swit-h5 file.

    Returns
    -------
    VectorSpace
        The rebuilt space; the ``/data`` payload is not touched.
    """
    import h5py

    p = Path(path)
    with h5py.File(p, "r") as f:
        _check_format(f, p)
        return space_from_meta(f.attrs)


# ---------------------------------------------------------------------------
# Acquisition round-trip (group "/acquisition")
# ---------------------------------------------------------------------------
def _write_acquisition_group(parent: Any, acq: Acquisition) -> None:
    """Write ``acq`` under ``parent["acquisition"]`` (replacing any old one)."""
    if not isinstance(acq, Acquisition):
        raise TypeError(f"expected an Acquisition, got {type(acq).__name__}")
    if "acquisition" in parent:
        del parent["acquisition"]
    g = parent.create_group("acquisition")
    g.attrs["nt"] = int(acq.nt)
    g.attrs["dt"] = float(acq.dt)
    g.attrs["src_comp"] = acq.src_comp
    g.attrs["rec_comp"] = list(acq.rec_comp)
    g.create_dataset("src_coord", data=acq.src_coord)
    g.create_dataset("rec_coord", data=acq.rec_coord)
    for name in ("wavelet", "rec_mask", "moment_tensor", "origin"):
        value = getattr(acq, name)
        if value is not None:
            g.create_dataset(name, data=value)
    if acq.fiber_cable is not None:
        # the cable serializes itself (duck-typed save_to_h5); reading
        # lazily imports the physics layer only when the group is present
        acq.fiber_cable.save_to_h5(g.create_group("fiber_cable"))


def _read_acquisition_group(parent: Any, where: str) -> Acquisition:
    """Rebuild an :class:`Acquisition` from ``parent["acquisition"]``."""
    if "acquisition" not in parent:
        raise KeyError(
            f"no '/acquisition' group in {where}; write one with "
            f"write_acquisition(...) or write(..., acquisition=acq)"
        )
    g = parent["acquisition"]

    def opt(name: str) -> np.ndarray | None:
        return np.asarray(g[name][...]) if name in g else None

    fiber = None
    if "fiber_cable" in g:
        from swit.physics.fibercable import FiberCableGeometry

        fiber = FiberCableGeometry.load_from_h5(g["fiber_cable"])

    return Acquisition(
        src_coord=np.asarray(g["src_coord"][...]),
        rec_coord=np.asarray(g["rec_coord"][...]),
        nt=int(g.attrs["nt"]),
        dt=float(g.attrs["dt"]),
        wavelet=opt("wavelet"),
        src_comp=_decode_str(g.attrs["src_comp"]),
        rec_comp=tuple(_decode_str_list(g.attrs["rec_comp"])),
        moment_tensor=opt("moment_tensor"),
        rec_mask=opt("rec_mask"),
        origin=opt("origin"),
        fiber_cable=fiber,
    )


def write_acquisition(
    path_or_group: str | os.PathLike[str] | Any, acq: Acquisition
) -> None:
    """Write an :class:`Acquisition` under group ``/acquisition``.

    Parameters
    ----------
    path_or_group : path-like or h5py.File/Group
        A file path (opened in append mode, created if missing — so an
        acquisition can be added to an existing data file) or an open
        h5py handle used as the parent of the ``acquisition`` group.
    acq : Acquisition
        Geometry/wavelet/masks to store: datasets ``src_coord``,
        ``rec_coord`` and, when present, ``wavelet``, ``rec_mask``,
        ``moment_tensor``, ``origin``; attrs ``nt/dt/src_comp/rec_comp``.
        An existing ``acquisition`` group is replaced.

    A fiber cable, when attached, is stored under
    ``acquisition/fiber_cable`` (its own ``save_to_h5``) and restored on
    read via a lazy physics-layer import.
    """
    import h5py

    if isinstance(path_or_group, h5py.File | h5py.Group):
        _write_acquisition_group(path_or_group, acq)
        return
    with h5py.File(Path(path_or_group), "a") as f:
        _write_acquisition_group(f, acq)


def read_acquisition(
    path_or_group: str | os.PathLike[str] | Any,
) -> Acquisition:
    """Read the :class:`Acquisition` stored under group ``/acquisition``.

    Parameters
    ----------
    path_or_group : path-like or h5py.File/Group
        File path or open h5py handle that *contains* the ``acquisition``
        group (the inverse of :func:`write_acquisition`).

    Returns
    -------
    Acquisition
        Full round-trip: geometry (incl. per-shot ``rec_coord``), wavelet,
        ``rec_mask``, ``moment_tensor``, ``origin``, components.

    Raises
    ------
    KeyError
        If no ``/acquisition`` group is present.
    """
    import h5py

    if isinstance(path_or_group, h5py.File | h5py.Group):
        return _read_acquisition_group(path_or_group, repr(path_or_group))
    p = Path(path_or_group)
    with h5py.File(p, "r") as f:
        return _read_acquisition_group(f, str(p))
