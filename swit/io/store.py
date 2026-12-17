"""ShotStore: observed-data residency behind a minimal protocol.

A dense ``(ncomp, nsrc, nrec, nt)`` cube is the right *shape* but must not
be a *residency* requirement — ``Problem.value_and_grad`` only touches one
shot batch at a time. The :class:`ShotStore` protocol separates the two
concerns:

- :class:`InMemoryShotStore` wraps a resident tensor (plain tensors passed
  to ``Problem`` are auto-wrapped via :func:`as_shot_store`, so
  small-problem users never see the abstraction);
- :class:`H5ShotStore` reads shot-aligned chunks lazily from the native
  swit-h5 format (see :mod:`swit.io.hdf5`), so only the batch in flight
  lives in memory.

``h5py`` is imported inside methods.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

import numpy as np
import torch

from swit.core import runtime
from swit.core.spaces import DataSpace
from swit.io.base import space_from_meta
from swit.io.hdf5 import _check_format

__all__ = [
    "H5ShotStore",
    "InMemoryShotStore",
    "ShotStore",
    "as_shot_store",
]


@runtime_checkable
class ShotStore(Protocol):
    """Protocol for shot-batched access to observed data.

    ``Problem`` consumes observed data exclusively through this protocol;
    under distribution each rank materializes only its own shard's shots.

    Attributes
    ----------
    space : DataSpace
        The full logical data space ``(ncomp, nsrc, nrec, nt)``.
    """

    space: DataSpace

    def shots(self, idxs: Sequence[int]) -> torch.Tensor:
        """Data for the requested shots, shape ``(ncomp, len(idxs), nrec, nt)``."""
        ...

    def rec_mask(self, idxs: Sequence[int]) -> torch.Tensor:
        """Live-trace mask for the shots, boolean ``(len(idxs), nrec)``."""
        ...


def _as_index_list(idxs: Sequence[int], nsrc: int, label: str) -> list[int]:
    """Validate shot indices (bounds; negatives rejected) -> list of int."""
    out = [int(i) for i in idxs]
    for i in out:
        if not 0 <= i < nsrc:
            raise IndexError(f"[{label}] shot index {i} out of range [0, {nsrc})")
    return out


class InMemoryShotStore:
    """ShotStore over a resident data tensor.

    Batches are served on ``data``'s device — device asymmetry with
    :class:`H5ShotStore`, which serves on the runtime device.

    Parameters
    ----------
    space : DataSpace
        Full logical space of ``data``.
    data : torch.Tensor
        The dense cube ``(ncomp, nsrc, nrec, nt)``; validated against
        ``space``. Batches are served from this tensor's device.
    rec_mask : array-like of bool, shape (nsrc, nrec), optional
        Live-trace mask; ``None`` means all traces live.

    Examples
    --------
    >>> store = InMemoryShotStore(space, d_obs)        # doctest: +SKIP
    >>> batch = store.shots([4, 1, 3])                 # doctest: +SKIP
    """

    def __init__(
        self,
        space: DataSpace,
        data: torch.Tensor,
        rec_mask: torch.Tensor | np.ndarray | None = None,
    ):
        if not isinstance(space, DataSpace):
            raise TypeError(f"space must be a DataSpace, got {type(space).__name__}")
        space.check_vector(data)
        self.space = space
        self.data = data
        if rec_mask is None:
            self._mask: torch.Tensor | None = None
        else:
            mask = torch.as_tensor(rec_mask)
            if tuple(mask.shape) != (space.nsrc, space.nrec):
                raise ValueError(
                    f"rec_mask shape {tuple(mask.shape)} != (nsrc, nrec) "
                    f"({space.nsrc}, {space.nrec})"
                )
            self._mask = mask.to(device=data.device, dtype=torch.bool)

    def shots(self, idxs: Sequence[int]) -> torch.Tensor:
        """Select shots along the src dim; result lives on ``data.device``."""
        idx_list = _as_index_list(idxs, self.space.nsrc, self.space.label)
        idx = torch.tensor(idx_list, dtype=torch.long, device=self.data.device)
        return self.data.index_select(1, idx)

    def rec_mask(self, idxs: Sequence[int]) -> torch.Tensor:
        """Mask rows for the shots (all-``True`` when no mask was given)."""
        idx_list = _as_index_list(idxs, self.space.nsrc, self.space.label)
        if self._mask is None:
            return torch.ones(
                (len(idx_list), self.space.nrec),
                dtype=torch.bool,
                device=self.data.device,
            )
        idx = torch.tensor(idx_list, dtype=torch.long, device=self.data.device)
        return self._mask.index_select(0, idx)

    def __repr__(self) -> str:
        mask = "none" if self._mask is None else "set"
        return (
            f"InMemoryShotStore({self.space!r}, device="
            f"{self.data.device}, rec_mask={mask})"
        )


class H5ShotStore:
    """Lazy ShotStore over a swit-h5 file (see :mod:`swit.io.hdf5`).

    Batches are served on the *runtime* device/dtype — device asymmetry
    with :class:`InMemoryShotStore`, which serves on its tensor's device.

    At construction only the cheap metadata is read: the space from the
    root attributes and the acquisition ``rec_mask`` (when stored). The
    HDF5 handle opens on the first :meth:`shots` call and is cached;
    pickling drops the handle and reopens it lazily in the receiving
    process (multiprocess safety).

    Parameters
    ----------
    path : path-like
        A swit-h5 file whose ``space_class`` is ``DataSpace`` — i.e.
        written by ``swit.io.write(path, data_space, cube)``. The shot-
        aligned chunking of the native format makes per-shot reads
        I/O-aligned.

    Examples
    --------
    >>> with H5ShotStore("d_obs.h5") as store:         # doctest: +SKIP
    ...     batch = store.shots([12, 4])               # (ncomp, 2, nrec, nt)
    """

    def __init__(self, path: str | Path):
        import h5py

        self.path = Path(path)
        self._file: Any | None = None
        with h5py.File(self.path, "r") as f:
            _check_format(f, self.path)
            space = space_from_meta(f.attrs)
            if not isinstance(space, DataSpace):
                raise TypeError(
                    f"{self.path!s} stores a {type(space).__name__}; "
                    f"H5ShotStore requires a DataSpace file"
                )
            if "data" not in f:
                raise ValueError(f"{self.path!s}: swit-h5 file has no '/data' dataset")
            if tuple(f["data"].shape) != space.shape:
                raise ValueError(
                    f"{self.path!s}: '/data' shape {f['data'].shape} does "
                    f"not match the stored space {space.shape}"
                )
            mask: np.ndarray | None = None
            if "acquisition" in f and "rec_mask" in f["acquisition"]:
                mask = np.asarray(f["acquisition"]["rec_mask"][...], dtype=bool)
                if mask.shape != (space.nsrc, space.nrec):
                    raise ValueError(
                        f"{self.path!s}: stored rec_mask shape {mask.shape} "
                        f"!= (nsrc, nrec) ({space.nsrc}, {space.nrec})"
                    )
        self.space: DataSpace = space
        self._mask_np = mask

    # -- lazy handle ----------------------------------------------------
    def _dataset(self) -> Any:
        if self._file is None:
            import h5py

            self._file = h5py.File(self.path, "r")
        return self._file["data"]

    def shots(self, idxs: Sequence[int]) -> torch.Tensor:
        """Read only the requested shot slices; runtime device/dtype.

        Indices are read in ascending order (chunk-friendly I/O) and
        placed back into the requested order; duplicates are allowed.
        """
        idx_list = _as_index_list(idxs, self.space.nsrc, self.space.label)
        dset = self._dataset()
        out = np.empty(
            (self.space.ncomp, len(idx_list), self.space.nrec, self.space.nt),
            dtype=dset.dtype,
        )
        for k in sorted(range(len(idx_list)), key=idx_list.__getitem__):
            out[:, k] = dset[:, idx_list[k]]
        sub = self.space.subset(idx_list, dim=1)
        return sub.to_tensor(out)

    def rec_mask(self, idxs: Sequence[int]) -> torch.Tensor:
        """Mask rows for the shots (all-``True`` when none is stored)."""
        idx_list = _as_index_list(idxs, self.space.nsrc, self.space.label)
        device = runtime.get_device()
        if self._mask_np is None:
            return torch.ones(
                (len(idx_list), self.space.nrec),
                dtype=torch.bool,
                device=device,
            )
        rows = self._mask_np[np.asarray(idx_list, dtype=np.int64)]
        return torch.as_tensor(rows).to(device=device)

    # -- lifecycle ------------------------------------------------------
    def close(self) -> None:
        """Close the cached HDF5 handle (reopened lazily if used again)."""
        if self._file is not None:
            self._file.close()
            self._file = None

    def __enter__(self) -> H5ShotStore:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()

    # -- pickling: never ship an open HDF5 handle across processes ------
    def __getstate__(self) -> dict[str, Any]:
        state = self.__dict__.copy()
        state["_file"] = None  # the clone reopens lazily on first use
        return state

    def __repr__(self) -> str:
        status = "closed" if self._file is None else "open"
        return f"H5ShotStore({str(self.path)!r}, {self.space!r}, {status})"


def as_shot_store(
    obj: torch.Tensor | ShotStore | str | Path,
    space: DataSpace | None = None,
    rec_mask: torch.Tensor | np.ndarray | None = None,
) -> ShotStore:
    """Coerce ``obj`` into a :class:`ShotStore` (the ``Problem`` auto-wrap).

    Parameters
    ----------
    obj : torch.Tensor, ShotStore, or path-like
        - Tensor -> :class:`InMemoryShotStore` (``space`` required);
        - existing ShotStore -> returned unchanged (``space``, when given,
          is cross-checked against ``obj.space``);
        - ``.h5``/``.hdf5`` path -> :class:`H5ShotStore`.
    space : DataSpace, optional
        Required for tensors; optional consistency check otherwise.
    rec_mask : array-like of bool, optional
        Only valid when wrapping a tensor; stores and files carry their
        own mask.

    Returns
    -------
    ShotStore

    Raises
    ------
    ValueError
        Missing ``space`` for a tensor, ``rec_mask`` passed for a
        store/path, non-HDF5 path, or a ``space`` mismatch.
    TypeError
        ``obj`` is none of the accepted kinds.
    """
    if isinstance(obj, torch.Tensor):
        if space is None:
            raise ValueError(
                "as_shot_store(tensor) needs space=DataSpace describing "
                "the (ncomp, nsrc, nrec, nt) cube"
            )
        return InMemoryShotStore(space, obj, rec_mask=rec_mask)

    if rec_mask is not None:  # reject before any H5ShotStore construction
        raise ValueError(
            "rec_mask cannot be attached to an existing store/file — it "
            "is read from the store itself (bake it into the file or use "
            "InMemoryShotStore directly)"
        )
    if isinstance(obj, str | Path):
        p = Path(obj)
        if p.suffix.lower() not in (".h5", ".hdf5"):
            raise ValueError(
                f"as_shot_store(path) supports .h5/.hdf5 files, got "
                f"{p.suffix!r} ({p!s}); convert other formats first "
                f"(e.g. segy_to_h5)"
            )
        store: ShotStore = H5ShotStore(p)
    elif isinstance(obj, ShotStore):
        store = obj
    else:
        raise TypeError(
            f"cannot make a ShotStore from {type(obj).__name__}; expected "
            f"a torch.Tensor (+space), a .h5/.hdf5 path, or a ShotStore"
        )

    if space is not None and store.space != space:
        raise ValueError(
            f"store space {store.space!r} does not match the expected space {space!r}"
        )
    return store
