"""Time-lapse cross-equalization: matching filters, balancing, time shifts.

Off-loop monitor-data preparation for time-lapse (4-D) workflows.
The matching filter is a *frequency-domain* (spectral division)
Wiener filter — one global filter, least-squares
under a circular-convolution model; no Levinson recursion.
The :func:`xcorr_timelag` baseline/monitor sign convention is stated in
its docstring. All functions are pure numpy, time along the last axis.
"""

from __future__ import annotations

import numpy as np

from swit.signals.align import _parabolic_delta, shift_traces

__all__ = [
    "apply_matching_filter",
    "balance_amplitude",
    "estimate_matching_filter",
    "remove_timeshift",
    "xcorr_timelag",
]


def estimate_matching_filter(baseline: np.ndarray, monitor: np.ndarray) -> np.ndarray:
    """Estimate the Wiener matching filter mapping monitor onto baseline.

    With trace spectra ``BL`` and
    ``ML`` (full FFT along time), the filter spectrum is::

        H = sum(conj(ML) * BL) / sum(conj(ML) * ML)      # sums over traces

    with the power spectrum floored at 1e-20 for stability, returned as
    the real time-domain filter ``ifft(H)``. Filtering the monitor with
    it (circular convolution, :func:`apply_matching_filter`)
    approximates the baseline in the least-squares sense.

    Parameters
    ----------
    baseline : np.ndarray
        Baseline traces, shape (..., nt); leading axes are stacked.
    monitor : np.ndarray
        Monitor traces, same shape as ``baseline``.

    Returns
    -------
    np.ndarray
        Time-domain matching filter, shape (nt,). Zero lag is at sample
        0 and negative lags wrap to the end (circular convention).

    Raises
    ------
    ValueError
        If the two arrays differ in shape.

    Examples
    --------
    >>> rng = np.random.default_rng(0)
    >>> mon = rng.standard_normal((8, 64))
    >>> flt = estimate_matching_filter(mon, mon)  # identity filter
    >>> bool(np.isclose(flt[0], 1.0))
    True
    """
    baseline = np.asarray(baseline)
    monitor = np.asarray(monitor)
    if baseline.shape != monitor.shape:
        raise ValueError("Input arrays must have the same shape.")

    nt = baseline.shape[-1]
    bl2d = baseline.reshape(-1, nt)
    ml2d = monitor.reshape(-1, nt)

    bl_f = np.fft.fft(bl2d, axis=-1)
    ml_f = np.fft.fft(ml2d, axis=-1)

    cross_spectrum = np.sum(np.conj(ml_f) * bl_f, axis=0)
    power_spectrum = np.sum(np.conj(ml_f) * ml_f, axis=0)
    power_spectrum[np.abs(power_spectrum) < 1e-20] = 1e-20

    return np.real(np.fft.ifft(cross_spectrum / power_spectrum))


def apply_matching_filter(data: np.ndarray, filt: np.ndarray) -> np.ndarray:
    """Apply a time-domain matching filter to traces.

    Circular convolution via FFT — the exact inverse operation assumed
    by :func:`estimate_matching_filter`.

    Parameters
    ----------
    data : np.ndarray
        Traces to filter, shape (..., nt).
    filt : np.ndarray
        Filter coefficients, shape (nt,), as returned by
        :func:`estimate_matching_filter`.

    Returns
    -------
    np.ndarray
        Filtered traces, same shape as ``data``.

    Raises
    ------
    ValueError
        If filter and data time lengths differ.
    """
    data = np.asarray(data)
    filt = np.asarray(filt)
    if filt.ndim != 1:
        raise ValueError("filt must be a 1-D filter of shape (nt,).")
    if filt.shape[-1] != data.shape[-1]:
        raise ValueError("Filter and data must have the same number of time samples.")

    out = np.fft.ifft(np.fft.fft(data, axis=-1) * np.fft.fft(filt), axis=-1)
    return np.real(out)


def balance_amplitude(
    baseline: np.ndarray,
    monitor: np.ndarray,
    axis: int = -1,
    per_trace: bool = True,
) -> np.ndarray:
    """Scale monitor amplitudes to the baseline RMS level.

    Parameters
    ----------
    baseline : np.ndarray
        Baseline traces, shape (..., nt).
    monitor : np.ndarray
        Monitor traces, same shape as ``baseline``.
    axis : int, optional
        Time axis over which RMS is measured (default last).
    per_trace : bool, optional
        If True (default) scale every trace by its own RMS ratio;
        otherwise apply one global scalar over the full arrays.

    Returns
    -------
    np.ndarray
        The monitor scaled by ``rms(baseline) / rms(monitor)``
        (per trace or globally). All-zero monitor traces are returned
        unscaled.
    """
    baseline = np.asarray(baseline)
    monitor = np.asarray(monitor)
    if baseline.shape != monitor.shape:
        raise ValueError("Input arrays must have the same shape.")

    if per_trace:
        rms_bl = np.sqrt(np.mean(baseline**2, axis=axis, keepdims=True))
        rms_ml = np.sqrt(np.mean(monitor**2, axis=axis, keepdims=True))
    else:
        rms_bl = np.sqrt(np.mean(baseline**2))
        rms_ml = np.sqrt(np.mean(monitor**2))
    scale = np.where(rms_ml == 0, 1.0, rms_bl / np.where(rms_ml == 0, 1.0, rms_ml))
    return monitor * scale


def xcorr_timelag(
    baseline: np.ndarray,
    monitor: np.ndarray,
    dt: float,
    subsample: bool = True,
) -> np.ndarray:
    r"""Per-trace time lag between baseline and monitor.

    The lag is the peak of the 'same'-mode
    cross-correlation ``correlate(baseline, monitor)``. Sign convention:
    $monitor(t) \approx baseline(t + lag)$ — a *positive* lag means
    the monitor event arrives **earlier** than the baseline; a monitor
    delayed by ``s`` seconds yields ``lag = -s``.

    Parameters
    ----------
    baseline : np.ndarray
        Baseline traces, shape (..., nt).
    monitor : np.ndarray
        Monitor traces, same shape.
    dt : float
        Sampling interval in seconds.
    subsample : bool, optional
        Refine each integer peak by three-point parabolic interpolation
        (default True; pass False for the integer estimate).

    Returns
    -------
    np.ndarray
        Lags in seconds, shape ``baseline.shape[:-1]``.

    Raises
    ------
    ValueError
        If the two arrays differ in shape.
    """
    baseline = np.asarray(baseline)
    monitor = np.asarray(monitor)
    if baseline.shape != monitor.shape:
        raise ValueError("Input traces must have the same shape.")

    nt = baseline.shape[-1]
    bl2d = baseline.reshape(-1, nt)
    ml2d = monitor.reshape(-1, nt)
    lags = np.zeros(bl2d.shape[0])
    for itrace in range(bl2d.shape[0]):
        xcorr = np.correlate(bl2d[itrace], ml2d[itrace], mode="same")
        ipeak = int(np.argmax(xcorr))
        lag = ipeak - nt // 2
        if subsample:
            lag = lag + _parabolic_delta(xcorr, ipeak)
        lags[itrace] = lag
    return lags.reshape(baseline.shape[:-1]) * dt


def remove_timeshift(data: np.ndarray, lags, dt: float) -> np.ndarray:
    """Remove measured time shifts from monitor traces.

    Applies the FFT/sinc shifter so that, with
    ``lags = xcorr_timelag(baseline, monitor, dt)``, the output
    approximates the baseline timing: ``out(t) = data(t - lag)`` per
    trace — i.e. each trace is shifted by the negative of its arrival
    advance. Sub-sample lags are honored; the shift is circular (see
    :func:`swit.signals.align.shift_traces`).

    Parameters
    ----------
    data : np.ndarray
        Monitor traces, shape (..., nt).
    lags : float or np.ndarray
        Lags in seconds from :func:`xcorr_timelag`; scalar or shape
        ``data.shape[:-1]``.
    dt : float
        Sampling interval in seconds.

    Returns
    -------
    np.ndarray
        Time-aligned traces, same shape as ``data``.
    """
    return shift_traces(data, lags, dt)
