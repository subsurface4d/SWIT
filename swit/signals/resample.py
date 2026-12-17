"""Anti-aliased time resampling of traces.

Polyphase-FIR resampling built on :func:`scipy.signal.resample_poly`
(Kaiser window, ``beta=5.0``). Aliasing policy: **downsampling low-pass
filters at the output Nyquist before decimation** (zero-phase FIR), so
energy above the new Nyquist is attenuated rather than folded back;
upsampling inserts band-limited interpolants and is exact (up to FIR
ripple) for signals band-limited below the input Nyquist. Sample 0 maps
to time 0; the output has ``ceil(nt * dt / dt_new)`` samples.

Contents: :func:`decimate_time` (integer-factor decimation),
:func:`interpolate_time` (resample to a new ``dt``), and
:func:`resample_traces` (resample plus pad/truncate to a target ``nt``,
for matching acquisition sampling to a modeling grid). All functions are
pure ``f(ndarray, ...) -> ndarray`` with explicit ``dt`` and time-axis
arguments; results are returned in the input dtype (internally computed
in double precision).
"""

from __future__ import annotations

from fractions import Fraction

import numpy as np
import scipy.signal

__all__ = ["decimate_time", "interpolate_time", "resample_traces"]

# Largest denominator accepted when expressing dt/dt_new as p/q, and the
# relative error above which the ratio is rejected as non-rational.
_MAX_DENOMINATOR = 10_000
_RATIO_RTOL = 1e-9


def _as_ratio(dt: float, dt_new: float) -> tuple[int, int]:
    """Express ``dt / dt_new`` as an exact small integer ratio ``(up, down)``."""
    if dt <= 0 or dt_new <= 0:
        raise ValueError(f"dt and dt_new must be > 0, got {dt} and {dt_new}")
    ratio = dt / dt_new
    frac = Fraction(ratio).limit_denominator(_MAX_DENOMINATOR)
    if frac.numerator == 0 or abs(float(frac) - ratio) > _RATIO_RTOL * ratio:
        raise ValueError(
            f"dt/dt_new = {ratio!r} is not a simple rational ratio "
            f"(p/q with q <= {_MAX_DENOMINATOR}); choose sampling intervals "
            f"with an exact integer relation (e.g. 0.002 -> 0.001)"
        )
    return frac.numerator, frac.denominator


def decimate_time(
    data: np.ndarray, dt: float, factor: int, axis: int = -1
) -> np.ndarray:
    """Decimate traces in time by an integer factor with anti-aliasing.

    Equivalent to resampling from ``dt`` to ``factor * dt``. A zero-phase
    polyphase FIR low-pass at the output Nyquist ``1 / (2 * factor * dt)``
    is applied before decimation, so out-of-band energy is suppressed
    instead of aliased.

    Parameters
    ----------
    data : np.ndarray
        Traces with time along `axis`.
    dt : float
        Sampling interval in seconds (documenting the input rate; the
        output interval is ``factor * dt``).
    factor : int
        Decimation factor (>= 1). ``factor=1`` returns a copy.
    axis : int, optional
        Time axis (default last).

    Returns
    -------
    np.ndarray
        Decimated traces with ``ceil(nt / factor)`` time samples, same
        dtype as `data`.
    """
    if dt <= 0:
        raise ValueError(f"dt must be > 0, got {dt}")
    if factor != int(factor) or int(factor) < 1:
        raise ValueError(f"factor must be a positive integer, got {factor!r}")
    factor = int(factor)
    if factor == 1:
        return np.array(data)
    out = scipy.signal.resample_poly(data, up=1, down=factor, axis=axis)
    return np.asarray(out).astype(data.dtype, copy=False)


def interpolate_time(
    data: np.ndarray, dt: float, dt_new: float, axis: int = -1
) -> np.ndarray:
    """Resample traces from sampling interval `dt` to `dt_new`.

    ``dt / dt_new`` must reduce to a small integer ratio ``p/q`` (checked
    to relative precision 1e-9, denominator <= 10000); the data are then
    polyphase-resampled by ``p/q``. Downsampling applies a zero-phase FIR
    anti-alias filter at the output Nyquist (see module docstring).

    Parameters
    ----------
    data : np.ndarray
        Traces with time along `axis`.
    dt : float
        Input sampling interval in seconds.
    dt_new : float
        Output sampling interval in seconds.
    axis : int, optional
        Time axis (default last).

    Returns
    -------
    np.ndarray
        Resampled traces with ``ceil(nt * dt / dt_new)`` time samples,
        same dtype as `data`.

    Raises
    ------
    ValueError
        If the intervals are non-positive or their ratio is not a simple
        rational number.

    Examples
    --------
    >>> w = np.zeros(100); w[10] = 1.0
    >>> interpolate_time(w, dt=0.002, dt_new=0.001).shape
    (200,)
    """
    up, down = _as_ratio(dt, dt_new)
    if up == down:
        return np.array(data)
    out = scipy.signal.resample_poly(data, up=up, down=down, axis=axis)
    return np.asarray(out).astype(data.dtype, copy=False)


def resample_traces(
    data: np.ndarray,
    dt: float,
    dt_new: float,
    nt_new: int | None = None,
    axis: int = -1,
) -> np.ndarray:
    """Resample traces to a new `dt` and fit them to a target trace length.

    Convenience wrapper around :func:`interpolate_time` for matching
    acquisition sampling to a modeling grid: after resampling, traces are
    zero-padded (at the end) or truncated along `axis` to `nt_new`.

    Parameters
    ----------
    data : np.ndarray
        Traces with time along `axis`.
    dt : float
        Input sampling interval in seconds.
    dt_new : float
        Output sampling interval in seconds.
    nt_new : int, optional
        Target number of time samples. Default keeps the natural
        resampled length ``ceil(nt * dt / dt_new)``.
    axis : int, optional
        Time axis (default last).

    Returns
    -------
    np.ndarray
        Resampled traces with ``nt_new`` time samples along `axis`, same
        dtype as `data`.
    """
    out = interpolate_time(data, dt, dt_new, axis=axis)
    if nt_new is None:
        return out
    if nt_new < 1:
        raise ValueError(f"nt_new must be >= 1, got {nt_new}")
    nt = out.shape[axis]
    if nt_new <= nt:
        index = [slice(None)] * out.ndim
        index[axis] = slice(0, nt_new)
        return out[tuple(index)]
    pad = [(0, 0)] * out.ndim
    pad[axis] = (0, nt_new - nt)
    return np.pad(out, pad, mode="constant")
