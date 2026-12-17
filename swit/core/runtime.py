"""Process-wide runtime defaults with explicit overrides.

Notes
-----
Defaults are process-global (like ``torch.set_default_dtype``) and not
thread-local; scoped overrides via :func:`use` save and restore state and
are intended for tests and notebooks, not concurrent mutation.

Examples
--------
>>> from swit.core import runtime
>>> runtime.set_device()          # auto: cuda, else cpu
>>> runtime.set_device("cpu")
>>> runtime.set_dtype("float64")
>>> with runtime.use(dtype="float32", validation="off"):
...     pass  # scoped defaults
"""

from __future__ import annotations

import contextlib
import logging
import random
from collections.abc import Iterator
from typing import Any

import numpy as np
import torch

__all__ = [
    "complex_dtype",
    "get_device",
    "get_dtype",
    "get_seed",
    "get_state",
    "logger",
    "set_device",
    "set_dtype",
    "set_logger",
    "set_seed",
    "use",
    "validation",
]

logger = logging.getLogger("swit")
logger.addHandler(logging.NullHandler())  # the library logs; only the CLI prints

_BOUNDARY_DTYPES = {
    "float32": torch.float32,
    "float64": torch.float64,
    torch.float32: torch.float32,
    torch.float64: torch.float64,
}
_COMPLEX_OF = {torch.float32: torch.complex64, torch.float64: torch.complex128}

# device=None sentinel: resolved lazily on first get_device() so importing
# swit never probes CUDA.
_state: dict[str, Any] = {
    "device": None,
    "dtype": torch.float32,
    "seed": None,
    "validation": "strict",
}


# ---------------------------------------------------------------------------
# Device / dtype defaults
# ---------------------------------------------------------------------------
def _mps_available() -> bool:
    """True when torch exposes a usable MPS (Apple Silicon) backend."""
    backend = getattr(torch.backends, "mps", None)
    return bool(backend is not None and backend.is_available())


def _auto_device() -> str:
    """Device chosen when the caller passes ``None``: CUDA when available,
    else CPU. MPS is supported but never auto-selected -- ask for it with an
    explicit ``set_device("mps")``.
    """
    return "cuda" if torch.cuda.is_available() else "cpu"


def set_device(device: str | torch.device | None = None) -> torch.device:
    """Set the default device (``None`` auto-selects CUDA when available).

    Parameters
    ----------
    device : str or torch.device, optional
        E.g. ``"cpu"``, ``"cuda"``, ``"cuda:1"``, ``"mps"``. ``None`` picks
        ``"cuda"`` if available, else ``"cpu"``. ``"mps"`` is supported on
        Apple Silicon but is only ever selected by naming it explicitly.

    Returns
    -------
    torch.device
        The device now in effect.
    """
    if device is None:
        device = _auto_device()
    dev = torch.device(device)
    if dev.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA requested but torch reports no CUDA device")
    if dev.type == "mps" and not _mps_available():
        raise ValueError("MPS requested but torch reports no MPS device")
    _state["device"] = dev
    logger.debug("runtime default device set to %s", dev)
    return dev


def get_device() -> torch.device:
    """Default device for new tensors created by space factories.

    Resolved lazily on first use (CUDA when available, else CPU) so that
    importing swit performs no device probing. MPS is never auto-selected.
    """
    if _state["device"] is None:
        _state["device"] = torch.device(_auto_device())
    return _state["device"]


def set_dtype(dtype: str | torch.dtype) -> torch.dtype:
    """Set the default floating dtype at API boundaries.

    Only ``float32``/``float64`` are accepted at API boundaries; complex
    dtypes arise only inside spectral operators via :func:`complex_dtype`.
    """
    try:
        resolved = _BOUNDARY_DTYPES[dtype]
    except KeyError:
        raise ValueError(
            f"boundary dtype must be float32 or float64, got {dtype!r}"
        ) from None
    _state["dtype"] = resolved
    logger.debug("runtime default dtype set to %s", resolved)
    return resolved


def get_dtype() -> torch.dtype:
    """Default floating dtype for new tensors."""
    return _state["dtype"]


def complex_dtype(real_dtype: torch.dtype | None = None) -> torch.dtype:
    """Complex dtype paired with ``real_dtype`` (default: current default).

    ``float32 -> complex64``, ``float64 -> complex128``.
    """
    return _COMPLEX_OF[real_dtype or get_dtype()]


# ---------------------------------------------------------------------------
# Seeding and state capture
# ---------------------------------------------------------------------------
def set_seed(seed: int) -> None:
    """Seed torch, numpy, and ``random`` for reproducible runs."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    _state["seed"] = int(seed)
    logger.debug("runtime seed set to %d", seed)


def get_seed() -> int | None:
    """Last seed set via :func:`set_seed` (``None`` if never seeded)."""
    return _state["seed"]


def get_state() -> dict[str, Any]:
    """Snapshot of runtime state and versions, written into run manifests.

    Returns
    -------
    dict
        Keys: ``device``, ``dtype``, ``seed``, ``validation``,
        ``torch_version``, ``numpy_version``, ``cuda`` (version or None).
    """
    return {
        "device": str(get_device()),
        "dtype": str(get_dtype()).removeprefix("torch."),
        "seed": get_seed(),
        "validation": validation(),
        "torch_version": torch.__version__,
        "numpy_version": np.__version__,
        "cuda": torch.version.cuda if torch.cuda.is_available() else None,
    }


# ---------------------------------------------------------------------------
# Validation policy
# ---------------------------------------------------------------------------
def validation(mode: str | None = None) -> str:
    """Get or set the space-validation policy at operator boundaries.

    Parameters
    ----------
    mode : {"strict", "off"}, optional
        ``"strict"`` (default): every ``Operator.__call__`` validates
        shapes/dtypes — violations are errors, never warnings.
        ``"off"``: skip Python-level checks in hot loops /
        ``torch.compile`` regions. ``None``: return the current mode.

    Returns
    -------
    str
        The policy in effect.
    """
    if mode is not None:
        if mode not in ("strict", "off"):
            raise ValueError(f'validation mode must be "strict" or "off", got {mode!r}')
        _state["validation"] = mode
        logger.debug("runtime validation set to %s", mode)
    return _state["validation"]


# ---------------------------------------------------------------------------
# Scoped overrides
# ---------------------------------------------------------------------------
@contextlib.contextmanager
def use(
    *,
    device: str | torch.device | None = None,
    dtype: str | torch.dtype | None = None,
    validation: str | None = None,
) -> Iterator[None]:
    """Temporarily override runtime defaults within a ``with`` block.

    Examples
    --------
    >>> with use(device="cpu", dtype="float64"):
    ...     x = space.zeros()   # float64 on cpu inside the block
    """
    # seed is deliberately not scoped: set_seed() inside the block reseeds
    # global RNGs, so its bookkeeping must survive the block too.
    saved = {k: _state[k] for k in ("device", "dtype", "validation")}
    try:
        if device is not None:
            set_device(device)
        if dtype is not None:
            set_dtype(dtype)
        if validation is not None:
            globals()["validation"](validation)
        yield
    finally:
        _state.update(saved)


# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
def set_logger(
    level: int | str = logging.WARNING,
    handler: logging.Handler | None = None,
    fmt: str = "%(asctime)s %(name)s %(levelname)s: %(message)s",
) -> logging.Logger:
    """Configure the ``swit`` logger (library code never prints).

    Parameters
    ----------
    level : int or str, optional
        Logging level (default ``WARNING``).
    handler : logging.Handler, optional
        Replaces existing swit handlers; default installs a
        ``StreamHandler`` with ``fmt``.
    fmt : str, optional
        Format string for the default handler.
    """
    lg = logging.getLogger("swit")
    lg.setLevel(level)
    for h in list(lg.handlers):
        lg.removeHandler(h)
    if handler is None:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter(fmt))
    lg.addHandler(handler)
    return lg
