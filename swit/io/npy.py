"""NumPy backend: raw ``.npy`` arrays and ``.npz`` bundles.

Two behaviors behind one backend:

- ``.npy`` — the raw array only. **Space metadata is lost by design**
  (interoperability format): ``write`` still validates the tensor against
  the space, and ``read`` synthesizes an anonymous :class:`VectorSpace`
  from the array shape (label = file stem, ``kind`` inferred from the
  dtype).
- ``.npz`` — key ``"data"`` plus the space metadata of
  :func:`swit.io.base.space_to_meta` (``space_class``, ``kind``,
  ``label``, per-axis arrays, ``fields``/``components``/``dt`` when
  applicable), giving the same full space round-trip as the native HDF5
  format.

Files are written through explicit file handles so uppercase suffixes
(``.NPY``) never trigger NumPy's implicit ``.npy`` suffix appending. The
on-disk dtype is the tensor's dtype; :func:`read` converts to the runtime
device/dtype.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from swit.core.spaces import VectorSpace
from swit.io.base import _to_numpy, space_from_meta, space_to_meta

if TYPE_CHECKING:
    import os

    import torch

__all__ = ["read", "write"]


def _suffix(path: Path) -> str:
    suffix = path.suffix.lower()
    if suffix not in (".npy", ".npz"):
        raise ValueError(
            f"the NumPy backend handles '.npy'/'.npz', got {path.suffix!r} ({path!s})"
        )
    return suffix


def write(path: str | os.PathLike[str], space: VectorSpace, data: torch.Tensor) -> None:
    """Write a tensor as ``.npy`` (raw) or ``.npz`` (with space metadata).

    Parameters
    ----------
    path : path-like
        Output file; ``.npy`` stores the raw array (space metadata lost),
        ``.npz`` bundles ``data`` with the full space metadata.
    space : VectorSpace
        ``VectorSpace``, ``ModelSpace``, or ``DataSpace``; ``data`` is
        validated against it once even for ``.npy``.
    data : torch.Tensor
        Tensor in ``space``; dtype preserved on disk.

    Raises
    ------
    NotImplementedError
        For ``ProductSpace`` (save each part separately).
    ValueError
        Unknown suffix, or ``data`` is not a member of ``space``.
    """
    p = Path(path)
    suffix = _suffix(p)
    meta = space_to_meta(space)  # raises NotImplementedError for ProductSpace
    space.check_vector(data)
    array = _to_numpy(data)
    with open(p, "wb") as fh:
        if suffix == ".npy":
            np.save(fh, array)
        else:
            np.savez(fh, data=array, **{k: np.asarray(v) for k, v in meta.items()})


def read(
    path: str | os.PathLike[str],
    *,
    device: torch.device | str | None = None,
    dtype: torch.dtype | None = None,
) -> tuple[VectorSpace, torch.Tensor]:
    """Read a ``.npy``/``.npz`` file into a space and a tensor.

    Parameters
    ----------
    path : path-like
        ``.npy`` yields an anonymous :class:`VectorSpace` synthesized from
        the array shape; ``.npz`` rebuilds the stored space exactly.
    device, dtype : optional
        Overrides for the returned tensor; default runtime device/dtype
        (complex pairing on complex spaces).

    Returns
    -------
    (VectorSpace, torch.Tensor)
        The space and the data tensor.

    Raises
    ------
    ValueError
        Unknown suffix, or a ``.npz`` without the swit metadata keys
        (raw multi-array archives are not swit bundles).
    """
    p = Path(path)
    suffix = _suffix(p)
    if suffix == ".npy":
        array = np.load(p)
        kind = "complex" if np.iscomplexobj(array) else "real"
        space = VectorSpace(shape=array.shape, label=p.stem, kind=kind)
        return space, space.to_tensor(array, device=device, dtype=dtype)
    with np.load(p, allow_pickle=False) as npz:
        keys = set(npz.files)
        if "data" not in keys or "space_class" not in keys:
            raise ValueError(
                f"{p!s} is not a swit .npz bundle (needs 'data' plus space "
                f"metadata; found keys {sorted(keys)}). Raw arrays belong "
                f"in .npy files."
            )
        meta = {k: npz[k] for k in keys if k != "data"}
        array = npz["data"]
    space = space_from_meta(meta)
    return space, space.to_tensor(array, device=device, dtype=dtype)
