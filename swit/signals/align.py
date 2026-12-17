r"""Cross-correlation lags, trace alignment, moveout, and static shifts.

Off-loop QC and alignment tools. All functions are pure
``f(ndarray, ...) -> ndarray``
with time along the last axis.

Lag sign convention (:func:`xcorr_lag`): a *positive* lag means ``b`` is
delayed relative to ``a``, i.e. $b(t) \approx a(t - lag)$. The time-lapse
convention of :func:`swit.signals.matching.xcorr_timelag` is the opposite
(baseline/monitor ordering); see that docstring.
"""

from __future__ import annotations

import numpy as np

__all__ = [
    "align_peak",
    "align_traces",
    "align_two_traces",
    "linear_moveout",
    "shift_traces",
    "xcorr_lag",
]


def _parabolic_delta(c: np.ndarray, i: int) -> float:
    """Sub-sample offset of the peak of ``c`` around integer index ``i``.

    Standard three-point parabolic interpolation; returns 0.0 when the
    peak sits on the array edge or the curvature vanishes.
    """
    if i <= 0 or i >= len(c) - 1:
        return 0.0
    denom = c[i - 1] - 2.0 * c[i] + c[i + 1]
    if denom == 0.0:
        return 0.0
    return float(0.5 * (c[i - 1] - c[i + 1]) / denom)


def xcorr_lag(a: np.ndarray, b: np.ndarray, dt: float, subsample: bool = True) -> float:
    r"""Time lag of trace ``b`` relative to trace ``a`` by cross-correlation.

    Parameters
    ----------
    a : np.ndarray
        Reference trace, shape (nt,).
    b : np.ndarray
        Trace to compare, shape (nt,).
    dt : float
        Sampling interval in seconds.
    subsample : bool, optional
        Refine the integer peak with three-point parabolic interpolation
        (default True).

    Returns
    -------
    float
        Lag in seconds such that $b(t) \approx a(t - lag)$; positive when
        ``b`` arrives later than ``a``.

    Raises
    ------
    ValueError
        If the traces are not 1-D of equal length.
    """
    a = np.asarray(a)
    b = np.asarray(b)
    if a.ndim != 1 or a.shape != b.shape:
        raise ValueError("a and b must be 1-D traces of equal length.")
    c = np.correlate(b, a, mode="full")
    i = int(np.argmax(c))
    lag = i - (a.shape[0] - 1)
    if subsample:
        lag = lag + _parabolic_delta(c, i)
    return float(lag * dt)


def align_two_traces(ref_trace: np.ndarray, target_trace: np.ndarray) -> np.ndarray:
    """Align a target trace to a reference trace by cross-correlation.

    Uses the integer lag from the
    'same'-mode correlation peak, removed with a circular ``np.roll``.

    Parameters
    ----------
    ref_trace : np.ndarray
        Reference trace, shape (nt,).
    target_trace : np.ndarray
        Trace to be aligned, shape (nt,).

    Returns
    -------
    np.ndarray
        The aligned target trace (circularly shifted).

    Raises
    ------
    ValueError
        If the two traces differ in length.
    """
    if ref_trace.size != target_trace.size:
        raise ValueError("The two traces must have the same length.")

    nt = ref_trace.shape[0]
    correlation = np.correlate(target_trace, ref_trace, mode="same")
    lag = np.argmax(correlation) - (nt // 2)
    return np.roll(target_trace, -lag)


def align_traces(data: np.ndarray, ref_id: int = 0) -> np.ndarray:
    """Align all traces in a gather to a reference trace.

    Parameters
    ----------
    data : np.ndarray
        Shot gather, shape (nrec, nt) with time last.
    ref_id : int, optional
        Index of the reference trace (default 0).

    Returns
    -------
    np.ndarray
        Aligned gather, same shape; relative cross-correlation lags to
        the reference trace are removed (circular shifts).

    Raises
    ------
    ValueError
        If ``ref_id`` is out of bounds.
    """
    nrec, _nt = data.shape
    if not (0 <= ref_id < nrec):
        raise ValueError(f"ref_id {ref_id} is out of bounds for nrec={nrec}")

    aligned = np.zeros_like(data)
    ref_trace = data[ref_id, :]
    for i in range(nrec):
        if i == ref_id:
            aligned[i, :] = ref_trace
        else:
            aligned[i, :] = align_two_traces(ref_trace, data[i, :])
    return aligned


def align_peak(
    data: np.ndarray, dt: float = 0.001, target_time: float = 0.2
) -> np.ndarray:
    """Shift each trace so its peak absolute amplitude sits at ``target_time``.

    Integer shifts with zero fill; the output is squeezed by a
    trailing ``squeeze``, so a single-trace input comes back 1-D.

    Parameters
    ----------
    data : np.ndarray
        Gather of shape (nrec, nt) or a single trace (nt,).
    dt : float, optional
        Sampling interval in seconds (default 0.001).
    target_time : float, optional
        Time in seconds where peaks should align (default 0.2).

    Returns
    -------
    np.ndarray
        Aligned data (squeezed, see above).

    Raises
    ------
    ValueError
        If ``target_time`` falls outside the trace duration.
    """
    if data.ndim == 1:
        data = data.reshape(1, -1)

    nrec, nt = data.shape
    target_idx = int(target_time / dt)
    if not (0 <= target_idx < nt):
        raise ValueError(f"Target time {target_time}s is outside trace duration.")

    aligned = np.zeros_like(data)
    for i in range(nrec):
        trace = data[i]
        peak_idx = np.argmax(np.abs(trace))
        shift = target_idx - peak_idx
        if shift == 0:
            aligned[i, :] = trace
        elif shift > 0:
            if shift < nt:
                aligned[i, shift:] = trace[:-shift]
        else:
            s = abs(shift)
            if s < nt:
                aligned[i, :-s] = trace[s:]
    return aligned.squeeze()


def linear_moveout(
    data: np.ndarray, dt: float, offsets: np.ndarray, velocity: float
) -> np.ndarray:
    """Linear moveout (LMO) correction of a shot gather.

    Each trace is advanced by ``int((offsets[i] - offsets[0]) / velocity
    / dt)`` samples (truncation, not rounding) and zero-padded at the
    tail. Traces closer than ``offsets[0]`` (negative relative shift)
    are delayed with zero fill at the front.

    Parameters
    ----------
    data : np.ndarray
        Shot gather, shape (nrec, nt).
    dt : float
        Sampling interval in seconds.
    offsets : np.ndarray
        Source-receiver offsets (or receiver depths for VSP geometries)
        in meters, shape (nrec,). Shifts are relative to ``offsets[0]``.
    velocity : float
        Moveout velocity in m/s.

    Returns
    -------
    np.ndarray
        LMO-corrected gather, same shape as ``data``.
    """
    data = np.asarray(data)
    offsets = np.asarray(offsets)
    nrec, nt = data.shape
    if offsets.shape != (nrec,):
        raise ValueError("offsets must have shape (nrec,).")

    out = np.zeros_like(data)
    for irec in range(nrec):
        t_shift = (offsets[irec] - offsets[0]) / velocity
        t_idx = int(t_shift / dt)
        if t_idx >= 0:
            if t_idx < nt:
                out[irec, : nt - t_idx] = data[irec, t_idx:]
        else:
            s = -t_idx
            if s < nt:
                out[irec, s:] = data[irec, : nt - s]
    return out


def shift_traces(data: np.ndarray, shifts, dt: float) -> np.ndarray:
    """Apply (sub-sample) static time shifts via FFT phase ramps.

    Implements ``out(t) = data(t - shift)``: a *positive* shift delays
    the trace. The shift is circular (band-limited sinc interpolation on
    the FFT grid), so energy leaving one end re-enters the other —
    taper or pad data whose edges carry energy.

    Parameters
    ----------
    data : np.ndarray
        Traces with time along the last axis, shape (..., nt).
    shifts : float or np.ndarray
        Shift(s) in seconds; scalar or array broadcastable to
        ``data.shape[:-1]``.
    dt : float
        Sampling interval in seconds.

    Returns
    -------
    np.ndarray
        Shifted traces, same shape as ``data`` (float output).

    Examples
    --------
    >>> pulse = np.zeros(64); pulse[20] = 1.0
    >>> moved = shift_traces(pulse, 4 * 0.002, 0.002)
    >>> int(np.argmax(moved))
    24
    """
    data = np.asarray(data)
    nt = data.shape[-1]
    shifts = np.asarray(shifts, dtype=float)
    if shifts.ndim > 0:
        shifts = shifts.reshape((*shifts.shape, 1))  # broadcast over freq
    freqs = np.fft.rfftfreq(nt, d=dt)
    spec = np.fft.rfft(data, axis=-1)
    spec = spec * np.exp(-2j * np.pi * freqs * shifts)
    return np.fft.irfft(spec, n=nt, axis=-1)
