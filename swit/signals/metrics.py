"""Time-lapse and inversion QC metrics: NRMS, predictability, SNR.

Repeatability metrics per Kragh & Christie (2002) — :func:`nrms`
and :func:`predictability` (PRED), both
returned as fractions (multiply by 100 for percent) — plus a windowed
:func:`snr` power ratio in dB. Formulas and conventions are in the
function docstrings. Pure numpy, time along ``axis`` (default last).
"""

from __future__ import annotations

import numpy as np

__all__ = ["nrms", "predictability", "snr"]


def nrms(baseline: np.ndarray, monitor: np.ndarray, axis: int = -1) -> np.ndarray:
    """Normalized RMS difference between two datasets.

    ``nrms = 2 * rms(monitor - baseline) / (rms(baseline) +
    rms(monitor) + 1e-12)`` with RMS taken along ``axis`` — the
    time-lapse repeatability standard. Returned as a fraction:
    identical data give 0, sign-flipped data give 2.0 (200%);
    uncorrelated data of equal power give about 1.41 (141%).

    Parameters
    ----------
    baseline : np.ndarray
        Baseline data, shape (..., nt) — e.g. (nsrc, nrec, nt).
    monitor : np.ndarray
        Monitor data, same shape as ``baseline``.
    axis : int, optional
        Time axis (default last).

    Returns
    -------
    np.ndarray
        NRMS fraction per trace, shape of the inputs with ``axis``
        removed — e.g. (nsrc, nrec).

    Raises
    ------
    ValueError
        If the two arrays differ in shape.

    Examples
    --------
    >>> a = np.random.default_rng(0).standard_normal((3, 5, 64))
    >>> float(np.max(nrms(a, a)))
    0.0
    >>> bool(np.allclose(nrms(a, -a), 2.0))
    True
    """
    baseline = np.asarray(baseline)
    monitor = np.asarray(monitor)
    if baseline.shape != monitor.shape:
        raise ValueError(f"Shape mismatch: {baseline.shape} vs {monitor.shape}")

    rms_diff = np.sqrt(np.mean((monitor - baseline) ** 2, axis=axis))
    rms_bl = np.sqrt(np.mean(baseline**2, axis=axis))
    rms_ml = np.sqrt(np.mean(monitor**2, axis=axis))

    return (2.0 * rms_diff) / (rms_bl + rms_ml + 1e-12)


def predictability(
    baseline: np.ndarray,
    monitor: np.ndarray,
    dt: float,
    max_lag: float | None = None,
    axis: int = -1,
) -> np.ndarray:
    """PRED repeatability metric (Kragh & Christie, 2002).

    ``PRED = sum_tau cc_ab(tau)^2 / sum_tau (ac_a(tau) * ac_b(tau))``
    where ``cc``/``ac`` are linear cross-/auto-correlations and the sum
    runs over lags ``|tau| <= max_lag``. With the default
    ``max_lag=None`` only the zero lag is used, which reduces to the
    squared correlation coefficient ``<ab>^2 / (<aa> <bb>)``. Identical
    traces give 1 regardless of scaling or polarity (the metric is
    quadratic); a time shift lowers PRED only once it pushes
    correlation energy outside the lag window. Returned as a fraction
    (multiply by 100 for percent).

    Note: a window spanning all lags (``max_lag >= (nt-1)*dt``) makes
    PRED identically 1 by Parseval's theorem — keep ``max_lag`` well
    below the trace length for a discriminating metric.

    Parameters
    ----------
    baseline : np.ndarray
        Baseline data, shape (..., nt).
    monitor : np.ndarray
        Monitor data, same shape.
    dt : float
        Sampling interval in seconds (converts ``max_lag`` to samples).
    max_lag : float, optional
        Half-width of the lag window in seconds (default: zero lag
        only).
    axis : int, optional
        Time axis (default last).

    Returns
    -------
    np.ndarray
        PRED fraction per trace, input shape with ``axis`` removed.

    Raises
    ------
    ValueError
        If the two arrays differ in shape.
    """
    baseline = np.asarray(baseline)
    monitor = np.asarray(monitor)
    if baseline.shape != monitor.shape:
        raise ValueError("Input traces must have the same shape.")

    a = np.moveaxis(baseline, axis, -1)
    b = np.moveaxis(monitor, axis, -1)
    nt = a.shape[-1]

    nfft = 2 * nt  # zero padding -> linear (not circular) correlations
    fa = np.fft.rfft(a, n=nfft, axis=-1)
    fb = np.fft.rfft(b, n=nfft, axis=-1)
    cc_ab = np.fft.irfft(np.conj(fa) * fb, n=nfft, axis=-1)
    ac_a = np.fft.irfft(np.conj(fa) * fa, n=nfft, axis=-1)
    ac_b = np.fft.irfft(np.conj(fb) * fb, n=nfft, axis=-1)

    if max_lag is None:
        nlag = 0
    else:
        nlag = min(round(max_lag / dt), nt - 1)
    # lags 0..nlag sit at [0:nlag+1]; lags -nlag..-1 wrap to the end.
    idx = np.r_[0 : nlag + 1, nfft - nlag : nfft]

    num = np.sum(cc_ab[..., idx] ** 2, axis=-1)
    den = np.sum(ac_a[..., idx] * ac_b[..., idx], axis=-1)
    return num / (den + 1e-12)


def snr(
    data: np.ndarray,
    dt: float,
    signal_window: tuple,
    noise_window: tuple,
    axis: int = -1,
) -> np.ndarray:
    """Signal-to-noise ratio between two time windows, in decibels.

    Convention: ``snr = 10 * log10(P_signal / P_noise)`` with ``P`` the
    mean-square amplitude (power) inside each window — +20 dB for a
    10x amplitude ratio, 0 dB for equal power, ``+inf`` when the noise
    window is exactly zero.

    Parameters
    ----------
    data : np.ndarray
        Traces with time along ``axis``, shape (..., nt).
    dt : float
        Sampling interval in seconds.
    signal_window : tuple of float
        ``(t0, t1)`` of the signal window in seconds (``t1`` exclusive
        after rounding to samples).
    noise_window : tuple of float
        ``(t0, t1)`` of the noise window in seconds.
    axis : int, optional
        Time axis (default last).

    Returns
    -------
    np.ndarray
        SNR in dB per trace, input shape with ``axis`` removed.

    Raises
    ------
    ValueError
        If a window is empty or falls outside the trace.
    """
    data = np.moveaxis(np.asarray(data), axis, -1)
    nt = data.shape[-1]

    def _window(name: str, window: tuple) -> np.ndarray:
        t0, t1 = window
        i0 = round(t0 / dt)
        i1 = round(t1 / dt)
        if not (0 <= i0 < i1 <= nt):
            raise ValueError(
                f"{name} window {window} is empty or outside the trace "
                f"(nt={nt}, dt={dt})."
            )
        return np.mean(data[..., i0:i1] ** 2, axis=-1)

    p_signal = _window("signal", signal_window)
    p_noise = _window("noise", noise_window)
    with np.errstate(divide="ignore"):
        return 10.0 * np.log10(p_signal / p_noise)
