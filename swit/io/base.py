"""Format-backend registry and the ``read``/``write`` façade.

One entry point per direction, dispatching on the file suffix:

>>> space, data = swit.io.read("model.h5")            # doctest: +SKIP
>>> swit.io.write("model.npz", space, data)           # doctest: +SKIP

Backends are registered *lazily* as module paths and resolved via
:mod:`importlib` on first use, so ``import swit.io`` never pulls h5py or
segyio. Every backend module exposes two module-level functions::

    read(path, **kw)  -> (VectorSpace, torch.Tensor)
    write(path, space, data, **kw) -> None

This module also hosts the space <-> metadata-dict (de)serialization shared
by the HDF5 and NumPy backends (:func:`space_to_meta` /
:func:`space_from_meta`): plain scalars and lists that store equally well as
HDF5 attributes and ``.npz`` entries. Axis spacing ``d=None`` is encoded as
a NaN sentinel in ``axis_d`` with the boolean array ``axis_has_d`` as the
authoritative flag.
"""

from __future__ import annotations

import importlib
import math
from collections.abc import Mapping
from pathlib import Path
from types import ModuleType
from typing import TYPE_CHECKING, Any

import numpy as np

from swit.core.spaces import (
    Axis,
    DataSpace,
    ModelSpace,
    ProductSpace,
    VectorSpace,
)

if TYPE_CHECKING:
    import os

    import torch

__all__ = ["read", "register_backend", "write"]

# ---------------------------------------------------------------------------
# Registry: suffix -> backend module path (resolved lazily on first use).
# Lookup lowercases the suffix except the case-sensitive SEP ".H".
# ---------------------------------------------------------------------------
_BACKENDS: dict[str, str] = {
    ".h5": "swit.io.hdf5",
    ".hdf5": "swit.io.hdf5",
    ".npy": "swit.io.npy",
    ".npz": "swit.io.npy",
    ".sgy": "swit.io.segy",
    ".segy": "swit.io.segy",
    ".H": "swit.io.sep",
}
_MODULES: dict[str, ModuleType] = {}  # module-path -> imported module cache


def _registry_key(suffix: str) -> str:
    """Normalized registry key: ``".H"`` is case-sensitive, others lower."""
    return suffix if suffix == ".H" else suffix.lower()


def _backend(path: Path) -> ModuleType:
    """Resolve (and cache) the backend module for ``path``'s suffix."""
    suffix = _registry_key(path.suffix)
    if not suffix:
        raise ValueError(
            f"cannot infer a format for {path!s} (no file suffix); "
            f"known suffixes: {', '.join(sorted(_BACKENDS))}"
        )
    try:
        module_path = _BACKENDS[suffix]
    except KeyError:
        raise ValueError(
            f"no IO backend registered for suffix {suffix!r} ({path!s}); "
            f"known suffixes: {', '.join(sorted(_BACKENDS))}. Third-party "
            f"formats can be added via "
            f"swit.io.base.register_backend(suffix, module_path)."
        ) from None
    module = _MODULES.get(module_path)
    if module is None:
        module = importlib.import_module(module_path)
        _MODULES[module_path] = module
    return module


def register_backend(suffix: str, module_path: str) -> None:
    """Register (or override) an IO backend for a file suffix.

    Parameters
    ----------
    suffix : str
        File suffix including the dot (e.g. ``".su"``). Stored lowercase —
        dispatch is case-insensitive — except the SEP header suffix
        ``".H"``, the lone case-sensitive format.
    module_path : str
        Importable module exposing ``read(path, **kw)`` and
        ``write(path, space, data, **kw)``; imported lazily on first use.

    Raises
    ------
    ValueError
        If ``suffix`` does not start with ``"."`` or ``module_path`` is
        empty.
    """
    if not suffix.startswith(".") or len(suffix) < 2:
        raise ValueError(f"suffix must look like '.ext', got {suffix!r}")
    if not module_path or not isinstance(module_path, str):
        raise ValueError(f"module_path must be a non-empty str, got {module_path!r}")
    _BACKENDS[_registry_key(suffix)] = module_path


def read(path: str | os.PathLike[str], **kw: Any) -> tuple[VectorSpace, torch.Tensor]:
    """Read a space and its data tensor, dispatching on the file suffix.

    Parameters
    ----------
    path : path-like
        Input file; the suffix selects the backend (``.h5/.hdf5`` native,
        ``.npy/.npz`` NumPy, ``.sgy/.segy`` SEG-Y, ``.H`` SEP).
    **kw
        Forwarded to the backend's ``read`` (e.g. ``device=``, ``dtype=``).

    Returns
    -------
    (VectorSpace, torch.Tensor)
        The reconstructed space and the data tensor on the runtime
        device/dtype (unless overridden).

    Raises
    ------
    ValueError
        Unknown suffix (the message lists the known ones).
    """
    p = Path(path)
    return _backend(p).read(p, **kw)


def write(
    path: str | os.PathLike[str],
    space: VectorSpace,
    data: torch.Tensor,
    **kw: Any,
) -> None:
    """Write a space and its data tensor, dispatching on the file suffix.

    Parameters
    ----------
    path : path-like
        Output file; the suffix selects the backend (see :func:`read`).
    space : VectorSpace
        Space describing ``data``; validated by the backend.
    data : torch.Tensor
        Tensor in ``space``; its dtype is preserved on disk.
    **kw
        Forwarded to the backend's ``write`` (e.g. the HDF5 backend's
        ``acquisition=``).

    Raises
    ------
    ValueError
        Unknown suffix (the message lists the known ones).
    """
    p = Path(path)
    _backend(p).write(p, space, data, **kw)


# ---------------------------------------------------------------------------
# Tensor -> NumPy conversion shared by the file backends.
# ---------------------------------------------------------------------------
def _to_numpy(tensor: torch.Tensor) -> np.ndarray:
    """Convert a tensor to a NumPy array for serialization.

    Normalizes the tensor states a bare ``.numpy()`` call rejects:
    detaches from autograd, materializes a lazy conjugate view
    (``resolve_conj``), moves to CPU, and casts bfloat16 — a dtype NumPy
    does not have — to float32.

    Parameters
    ----------
    tensor : torch.Tensor
        Tensor to convert; may live on any device, require grad, be a
        conjugate view, or be bfloat16.

    Returns
    -------
    numpy.ndarray
        CPU array with the tensor's values; dtype preserved except
        bfloat16, which becomes float32.
    """
    import torch

    t = tensor.detach()
    if t.is_conj():
        t = t.resolve_conj()
    t = t.cpu()
    if t.dtype == torch.bfloat16:
        t = t.to(torch.float32)
    return t.numpy()


# ---------------------------------------------------------------------------
# Space <-> plain-metadata dict, shared by the hdf5 and npy backends.
# ---------------------------------------------------------------------------
def _decode_str(value: Any) -> str:
    """Normalize an h5py/npz scalar (bytes, numpy scalar, 0-d array) to str."""
    if isinstance(value, bytes):
        return value.decode("utf-8")
    if isinstance(value, np.ndarray):
        if value.ndim != 0:
            raise ValueError(f"expected a scalar string, got array {value!r}")
        return _decode_str(value.item())
    return str(value)


def _decode_str_list(value: Any) -> list[str]:
    """Normalize an h5py/npz string array (bytes or str entries) to a list."""
    return [_decode_str(v) for v in np.atleast_1d(np.asarray(value)).tolist()]


def _decode_float(value: Any) -> float:
    """Normalize an h5py/npz numeric scalar (incl. 0-d array) to float."""
    return float(np.asarray(value).item())


def _decode_1d(value: Any, dtype: type) -> list:
    """Normalize an h5py/npz 1-D numeric array to a list of ``dtype``."""
    return [dtype(v) for v in np.atleast_1d(np.asarray(value)).tolist()]


def space_to_meta(space: VectorSpace) -> dict[str, Any]:
    """Serialize a space to a flat metadata dict (backend-agnostic).

    Values are plain scalars and lists, storable both as HDF5 attributes
    and as ``.npz`` entries. Axis spacing ``None`` becomes NaN in
    ``axis_d``; ``axis_has_d`` carries the authoritative presence flags.
    The result is round-trip checked against :func:`space_from_meta`
    before it is returned, so a successful write implies a readable file.

    Parameters
    ----------
    space : VectorSpace
        A ``VectorSpace``, ``ModelSpace``, or ``DataSpace``.

    Returns
    -------
    dict
        Keys: ``space_class``, ``kind``, ``label``, ``axis_names``,
        ``axis_n``, ``axis_d``, ``axis_has_d``, ``axis_o``, ``axis_units``,
        plus ``fields`` (ModelSpace) or ``components``/``dt`` (DataSpace).

    Raises
    ------
    NotImplementedError
        For ``ProductSpace`` (a flat concatenation would lose the part
        structure — save each part separately) and unknown subclasses.
    ValueError
        If the space fails the :func:`space_from_meta` round-trip check —
        non-canonical spaces such as subset views (irregular or shifted
        axes) would be written but unreadable, so they are rejected at
        write time.
    """
    if isinstance(space, ProductSpace):
        raise NotImplementedError(
            "ProductSpace serialization is not supported: a flat file would "
            "lose the part structure. Split the element with space.split() "
            "and save each part separately."
        )
    if type(space) not in (VectorSpace, ModelSpace, DataSpace):
        raise NotImplementedError(
            f"no serialization rule for space class {type(space).__name__}; "
            "supported: VectorSpace, ModelSpace, DataSpace"
        )
    axes = space.axes
    meta: dict[str, Any] = {
        "space_class": type(space).__name__,
        "kind": space.kind,
        "label": space.label,
        "axis_names": [ax.name for ax in axes],
        "axis_n": [int(ax.n) for ax in axes],
        "axis_d": [math.nan if ax.d is None else float(ax.d) for ax in axes],
        "axis_has_d": [ax.d is not None for ax in axes],
        "axis_o": [float(ax.o) for ax in axes],
        "axis_units": [ax.unit for ax in axes],
    }
    if isinstance(space, ModelSpace):
        meta["fields"] = list(space.fields)
    elif isinstance(space, DataSpace):
        meta["components"] = list(space.components)
        meta["dt"] = float(space.dt)
    # Write/read symmetry self-check: refuse metadata that space_from_meta
    # would reject (or rebuild differently), so anything written is
    # guaranteed readable.
    try:
        rebuilt = space_from_meta(meta)
    except Exception as exc:
        raise ValueError(
            f"space {space!r} is not canonically serializable "
            f"(space_from_meta rejects its own metadata: {exc}); subset "
            f"views (irregular or shifted axes) cannot round-trip — "
            f"construct a fresh canonical {type(space).__name__} instead"
        ) from exc
    if rebuilt != space:
        raise ValueError(
            f"space {space!r} is not canonically serializable (its "
            f"metadata rebuilds as {rebuilt!r}); construct a fresh "
            f"canonical {type(space).__name__} instead"
        )
    return meta


def space_from_meta(meta: Mapping[str, Any]) -> VectorSpace:
    """Rebuild a space from a :func:`space_to_meta` dict.

    Tolerant to storage round-trips: values may arrive as HDF5 attributes
    (numpy scalars/arrays, bytes) or ``.npz`` entries (0-d and 1-D arrays).
    Extra keys (e.g. the file-format attributes) are ignored.

    Parameters
    ----------
    meta : mapping
        Metadata produced by :func:`space_to_meta`.

    Returns
    -------
    VectorSpace
        A ``VectorSpace``, ``ModelSpace``, or ``DataSpace``, axis metadata
        identical to the serialized space.

    Raises
    ------
    ValueError
        Unknown ``space_class``, or metadata inconsistent with the
        canonical construction of the space class (e.g. a ModelSpace whose
        stored axes cannot come from its constructor).
    """
    cls = _decode_str(meta["space_class"])
    kind = _decode_str(meta["kind"])
    label = _decode_str(meta["label"])
    names = _decode_str_list(meta["axis_names"])
    n = _decode_1d(meta["axis_n"], int)
    d_raw = _decode_1d(meta["axis_d"], float)
    has_d = _decode_1d(meta["axis_has_d"], bool)
    o = _decode_1d(meta["axis_o"], float)
    units = _decode_str_list(meta["axis_units"])
    axes = tuple(
        Axis(nm, ni, di if hd else None, oi, un)
        for nm, ni, di, hd, oi, un in zip(names, n, d_raw, has_d, o, units, strict=True)
    )

    if cls == "VectorSpace":
        return VectorSpace(axes=axes, label=label, kind=kind)
    if cls == "ModelSpace":
        spatial = axes[1:]
        if any(ax.d is None for ax in spatial):
            raise ValueError(
                "ModelSpace metadata has spatial axes without spacing; the "
                "space cannot be rebuilt canonically (save irregular spaces "
                "as plain VectorSpace)"
            )
        space: VectorSpace = ModelSpace(
            n=[ax.n for ax in spatial],
            d=[ax.d for ax in spatial],  # type: ignore[misc]
            o=[ax.o for ax in spatial],
            fields=_decode_str_list(meta["fields"]),
            label=label,
        )
    elif cls == "DataSpace":
        if len(axes) != 4:
            raise ValueError(
                f"DataSpace metadata must carry 4 axes (comp, src, rec, "
                f"time), got {len(axes)}"
            )
        space = DataSpace(
            nsrc=axes[1].n,
            nrec=axes[2].n,
            nt=axes[3].n,
            dt=_decode_float(meta["dt"]),
            components=_decode_str_list(meta["components"]),
            label=label,
            kind=kind,
        )
    else:
        raise ValueError(
            f"unknown space_class {cls!r}; supported: VectorSpace, "
            "ModelSpace, DataSpace"
        )
    if space.axes != axes or space.kind != kind:
        raise ValueError(
            f"stored axis metadata is inconsistent with a canonical "
            f"{cls}: stored {axes}, rebuilt {space.axes} "
            f"(kind {kind!r} vs {space.kind!r})"
        )
    return space
