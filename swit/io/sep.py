"""SEP (Stanford Exploration Project) ``.H`` backend.

Supports the text-header conventions (``n1..n6``/``o``/``d``/``label``/
``unit``/``esize``/``data_format``/``in=``) and the associated binary
IO; cluster-specific tag/``datapath`` machinery is not supported.

Format conventions
------------------
- A dataset is a small *text* header (``model.H``) plus a sidecar *binary*
  referenced by ``in="..."``. Header axes ``n1..n6`` are Fortran-ordered
  (``n1`` fastest). Tensors are returned C-ordered with the axes
  **reversed**: shape ``(nN, ..., n2, n1)``, axes named ``labelN ...
  label1`` (fallback ``dim*`` when a label is absent).
- Trailing ``n == 1`` axes are dropped (every axis with ``n > 1`` is kept,
  pure-singleton *higher* dims are not); at least one axis always
  remains.
- ``data_format``: ``"xdr_float"`` is big-endian, ``"native_float"``
  little-endian; ``esize`` 4 = float32 (real), 8 = complex64 (complex).
- Parsing splits lines on whitespace and keeps ``key=value`` tokens
  (quotes stripped); the **last** occurrence of a key wins (SEP history
  semantics). Paths and labels therefore must not contain whitespace.
- :func:`write` emits the header at ``path`` and the binary next to it at
  ``path + "@"`` (its absolute path recorded in ``in=``), little-endian
  ``native_float``. :func:`read` falls back to a same-directory lookup
  when the recorded binary path is stale (relocated datasets).
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import torch

from swit.core import runtime
from swit.core.spaces import Axis, VectorSpace
from swit.io.base import _to_numpy

__all__ = ["read", "write"]

_MAX_AXES = 6


def _parse_pairs(text: str) -> dict[str, str]:
    """``key=value`` tokens from header text (last occurrence wins)."""
    pairs: dict[str, str] = {}
    for line in text.splitlines():
        for token in line.split():
            key, sep, value = token.partition("=")
            if not sep or not key:
                continue
            pairs[key] = value.strip('"')
    return pairs


def _parse_axes(
    pairs: dict[str, str], where: str
) -> list[tuple[int, float, float, str, str]]:
    """Header-order axis tuples ``(n, o, d, label, unit)`` for k = 1..K."""
    if "n1" not in pairs:
        raise ValueError(f"{where}: SEP header has no n1= axis entry")
    axes: list[tuple[int, float, float, str, str]] = []
    for k in range(1, _MAX_AXES + 1):
        nk = pairs.get(f"n{k}")
        if nk is None:
            break
        axes.append(
            (
                int(nk),
                float(pairs.get(f"o{k}", 0.0)),
                float(pairs.get(f"d{k}", 1.0)),
                pairs.get(f"label{k}", "").strip(),
                pairs.get(f"unit{k}", "").strip(),
            )
        )
    while len(axes) > 1 and axes[-1][0] == 1:  # drop trailing singletons
        axes.pop()
    return axes


def _parse_dtype(pairs: dict[str, str], where: str) -> tuple[np.dtype, str]:
    """(numpy dtype, space kind) from ``esize`` and ``data_format``."""
    esize = int(pairs.get("esize", 4))
    fmt = pairs.get("data_format", "xdr_float")
    if fmt == "xdr_float":
        byte = ">"
    elif fmt == "native_float":
        byte = "<"
    else:
        raise ValueError(
            f"{where}: unsupported data_format={fmt!r} "
            '(supported: "xdr_float", "native_float")'
        )
    if esize == 4:
        return np.dtype(byte + "f4"), "real"
    if esize == 8:
        return np.dtype(byte + "c8"), "complex"
    raise ValueError(
        f"{where}: unsupported esize={esize} (supported: 4 float, 8 complex)"
    )


def _resolve_binary(pairs: dict[str, str], header: Path) -> Path:
    """Locate the ``in=`` binary, tolerating relocated datasets."""
    if "in" not in pairs:
        raise ValueError(
            f"{header}: SEP header has no in= binary reference; expected a "
            'line like in="/path/to/file.H@"'
        )
    binary = Path(pairs["in"])
    if not binary.is_absolute():
        binary = header.parent / binary
    if not binary.is_file():
        fallback = header.parent / binary.name
        if fallback.is_file():
            runtime.logger.debug(
                "SEP %s: in=%s missing; using %s next to the header",
                header,
                pairs["in"],
                fallback,
            )
            return fallback
        raise FileNotFoundError(
            f"{header}: binary {binary} (from in=) not found, and no "
            f"{binary.name} next to the header"
        )
    return binary


def _token(text: str, fallback: str) -> str:
    """Whitespace/quote/equals-free header token (parse-safe)."""
    tok = "".join("_" if ch.isspace() else ch for ch in str(text))
    tok = tok.replace('"', "").replace("=", "_").strip()
    return tok or fallback


def read(path: str | Path) -> tuple[VectorSpace, torch.Tensor]:
    """Read a SEP ``.H`` header + binary into a space and tensor.

    Parameters
    ----------
    path : str or Path
        Text header file (the binary is located via its ``in=`` entry,
        falling back to a same-directory lookup).

    Returns
    -------
    VectorSpace
        Axes reversed into C-order (``labelN ... label1``, fallback
        ``dim*``), ``kind="complex"`` for ``esize=8``.
    torch.Tensor
        Data of shape ``(nN, ..., n2, n1)`` on the runtime device/dtype.

    Raises
    ------
    ValueError
        Missing ``n1=``/``in=`` entries, unsupported ``esize``/
        ``data_format``, or a binary shorter than the header promises.
    FileNotFoundError
        Referenced binary absent (also next to the header).

    Examples
    --------
    >>> space, vp = read("marmousi_vp.H")                  # doctest: +SKIP
    """
    header = Path(path)
    pairs = _parse_pairs(header.read_text(encoding="utf-8", errors="replace"))
    hdr_axes = _parse_axes(pairs, str(header))
    dtype, kind = _parse_dtype(pairs, str(header))
    binary = _resolve_binary(pairs, header)

    shape = tuple(n for n, _, _, _, _ in reversed(hdr_axes))
    count = math.prod(shape)
    arr = np.fromfile(binary, dtype=dtype, count=count)
    if arr.size < count:
        raise ValueError(
            f"{header}: binary {binary} holds {arr.size} elements, header "
            f"promises {count} (shape {shape})"
        )
    arr = arr.reshape(shape)
    if not arr.dtype.isnative:  # torch requires native byte order
        arr = arr.astype(arr.dtype.newbyteorder("="))

    axes = [
        Axis(label or f"dim{j}", n, d, o, unit)
        for j, (n, o, d, label, unit) in enumerate(reversed(hdr_axes))
    ]
    space = VectorSpace(axes=axes, label=header.stem, kind=kind)
    return space, space.to_tensor(arr)


def write(
    path: str | Path, space: VectorSpace, data: torch.Tensor | np.ndarray
) -> None:
    """Write a space + tensor as a SEP ``.H`` header and ``@`` binary.

    The header goes to ``path``; the binary goes next to it at
    ``path + "@"`` (absolute path recorded in ``in=``), little-endian
    ``native_float`` (``esize`` 4, or 8 with complex64 samples when
    ``space.kind == "complex"``). Header axes are the reverse of the
    tensor axes, so ``n1`` is the fastest (last) tensor dimension;
    axis names/units are sanitized into whitespace-free tokens.

    Parameters
    ----------
    path : str or Path
        Output header file.
    space : VectorSpace
        Space describing ``data`` (axis ``d=None`` is written as 1.0).
    data : torch.Tensor or ndarray
        Tensor in ``space``; detached to numpy before writing.

    Raises
    ------
    ValueError
        Shape mismatch with ``space``, more than 6 axes, or complex data
        on a real space.

    Examples
    --------
    >>> write("vp.H", model_space, vp)                     # doctest: +SKIP
    """
    header = Path(path)
    if isinstance(data, torch.Tensor):
        arr = _to_numpy(data)
    else:
        arr = np.asarray(data)
    if tuple(arr.shape) != tuple(space.shape):
        raise ValueError(
            f"data shape {tuple(arr.shape)} != space shape "
            f"{tuple(space.shape)} ({space.label})"
        )
    if space.ndim > _MAX_AXES:
        raise ValueError(
            f"SEP headers support at most {_MAX_AXES} axes, space has {space.ndim}"
        )
    if space.kind == "complex":
        cast, esize = "<c8", 8
    elif np.iscomplexobj(arr):
        raise ValueError(
            f'complex data on a kind="real" space ({space.label}); use a '
            'space with kind="complex"'
        )
    else:
        cast, esize = "<f4", 4

    binary = Path(str(header) + "@").resolve()
    lines = ["SWIT SEP header (swit.io.sep)"]
    lines.append(f'\t\tin="{binary}"')
    ndim = space.ndim
    for k, ax in enumerate(reversed(space.axes), start=1):
        d = 1.0 if ax.d is None else float(ax.d)
        name = _token(ax.name, f"dim{ndim - k}")
        entry = f"\t\tn{k}={ax.n} o{k}={float(ax.o)!r} d{k}={d!r} label{k}={name}"
        if ax.unit:
            entry += f" unit{k}={_token(ax.unit, 'unknown')}"
        lines.append(entry)
    lines.append(f'\t\tesize={esize} data_format="native_float"')
    header.write_text("\n".join(lines) + "\n", encoding="utf-8")
    # C-order raveling puts the last tensor axis (header n1) fastest.
    np.ascontiguousarray(arr).astype(cast).tofile(binary)
