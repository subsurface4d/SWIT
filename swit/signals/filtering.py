"""Zero-phase frequency filtering and stabilized spectral division.

Butterworth filters are designed as second-order sections and applied
forward-backward with :func:`scipy.signal.sosfiltfilt`, giving zero phase
distortion and squared magnitude response (an order-4 design acts as an
order-8 magnitude filter). This is the single band-pass implementation
of the package. All functions
are pure ``f(ndarray, ...) -> ndarray`` with explicit ``dt``/axis
arguments (time defaults to the last axis); filtering computes in double
precision and returns the input dtype.
"""

from __future__ import annotations

import numpy as np
import scipy.signal

__all__ = [
    "bandpass",
    "highpass",
    "lowpass",
    "notch",
    "spectral_division",
    "wiener",
]


def _normalized_corner(freq: float, nyquist: float, name: str) -> float:
    """Validate a corner frequency and return it normalized to Nyquist."""
    if freq <= 0:
        raise ValueError(f"{name} must be > 0 Hz, got {freq}")
    if freq >= nyquist:
        raise ValueError(f"{name} ({freq} Hz) must be below Nyquist ({nyquist} Hz)")
    return freq / nyquist


def _sosfiltfilt(sos: np.ndarray, data: np.ndarray, axis: int) -> np.ndarray:
    """Forward-backward SOS filtering, returned in the input dtype."""
    out = scipy.signal.sosfiltfilt(sos, data, axis=axis)
    return np.ascontiguousarray(out).astype(data.dtype, copy=False)


def bandpass(
    data: np.ndarray,
    dt: float,
    fmin: float,
    fmax: float,
    order: int = 4,
    axis: int = -1,
) -> np.ndarray:
    """Zero-phase Butterworth band-pass filter.

    Parameters
    ----------
    data : np.ndarray
        Traces with time along `axis`.
    dt : float
        Sampling interval in seconds.
    fmin, fmax : float
        Corner frequencies in Hz.
    order : int, optional
        Filter order (default 4; applied forward-backward).
    axis : int, optional
        Time axis (default last).

    Returns
    -------
    np.ndarray
        Filtered traces, same shape and dtype as `data`.

    Raises
    ------
    ValueError
        If the corner frequencies are non-positive, unordered, or at/above
        Nyquist.
    """
    if dt <= 0:
        raise ValueError(f"dt must be > 0, got {dt}")
    nyquist = 0.5 / dt
    low = _normalized_corner(fmin, nyquist, "fmin")
    high = _normalized_corner(fmax, nyquist, "fmax")
    if low >= high:
        raise ValueError(f"fmin ({fmin} Hz) must be below fmax ({fmax} Hz)")
    sos = scipy.signal.butter(order, [low, high], btype="bandpass", output="sos")
    return _sosfiltfilt(sos, data, axis)


def lowpass(
    data: np.ndarray, dt: float, fmax: float, order: int = 4, axis: int = -1
) -> np.ndarray:
    """Zero-phase Butterworth low-pass filter.

    Parameters
    ----------
    data : np.ndarray
        Traces with time along `axis`.
    dt : float
        Sampling interval in seconds.
    fmax : float
        Cut-off frequency in Hz.
    order : int, optional
        Filter order (default 4; applied forward-backward).
    axis : int, optional
        Time axis (default last).

    Returns
    -------
    np.ndarray
        Filtered traces, same shape and dtype as `data`.
    """
    if dt <= 0:
        raise ValueError(f"dt must be > 0, got {dt}")
    corner = _normalized_corner(fmax, 0.5 / dt, "fmax")
    sos = scipy.signal.butter(order, corner, btype="lowpass", output="sos")
    return _sosfiltfilt(sos, data, axis)


def highpass(
    data: np.ndarray, dt: float, fmin: float, order: int = 4, axis: int = -1
) -> np.ndarray:
    """Zero-phase Butterworth high-pass filter.

    Parameters
    ----------
    data : np.ndarray
        Traces with time along `axis`.
    dt : float
        Sampling interval in seconds.
    fmin : float
        Cut-off frequency in Hz.
    order : int, optional
        Filter order (default 4; applied forward-backward).
    axis : int, optional
        Time axis (default last).

    Returns
    -------
    np.ndarray
        Filtered traces, same shape and dtype as `data`.
    """
    if dt <= 0:
        raise ValueError(f"dt must be > 0, got {dt}")
    corner = _normalized_corner(fmin, 0.5 / dt, "fmin")
    sos = scipy.signal.butter(order, corner, btype="highpass", output="sos")
    return _sosfiltfilt(sos, data, axis)


def notch(
    data: np.ndarray,
    dt: float,
    f0: float,
    width: float | None = None,
    order: int = 2,
    axis: int = -1,
) -> np.ndarray:
    """Zero-phase Butterworth notch (band-stop) filter.

    Removes a narrow band around `f0` — e.g. a power-line component —
    while leaving neighboring frequencies essentially untouched.

    Parameters
    ----------
    data : np.ndarray
        Traces with time along `axis`.
    dt : float
        Sampling interval in seconds.
    f0 : float
        Center frequency of the notch in Hz.
    width : float, optional
        Full stop-band width in Hz between the Butterworth corners
        ``f0 - width/2`` and ``f0 + width/2``. Default ``f0 / 30``
        (quality factor of roughly 30).
    order : int, optional
        Filter order (default 2; applied forward-backward).
    axis : int, optional
        Time axis (default last).

    Returns
    -------
    np.ndarray
        Filtered traces, same shape and dtype as `data`.
    """
    if dt <= 0:
        raise ValueError(f"dt must be > 0, got {dt}")
    if width is None:
        width = f0 / 30.0
    if width <= 0:
        raise ValueError(f"width must be > 0 Hz, got {width}")
    nyquist = 0.5 / dt
    low = _normalized_corner(f0 - 0.5 * width, nyquist, "f0 - width/2")
    high = _normalized_corner(f0 + 0.5 * width, nyquist, "f0 + width/2")
    sos = scipy.signal.butter(order, [low, high], btype="bandstop", output="sos")
    return _sosfiltfilt(sos, data, axis)


def spectral_division(
    num: np.ndarray | complex,
    den: np.ndarray | complex,
    water_level: float = 1e-2,
) -> np.ndarray:
    """Water-level stabilized spectral division ``num / den``.

    Computes ``num * conj(den) / (|den|**2 + lam)`` with
    ``lam = water_level * (max(|den|**2) + 1e-12) + 1e-12`` — the
    shared stabilization helper of
    the designature and matching workflows. With ``num=1`` it yields the
    stabilized inverse of `den`.

    Parameters
    ----------
    num : np.ndarray or complex
        Numerator spectrum (broadcastable against `den`).
    den : np.ndarray or complex
        Denominator spectrum.
    water_level : float, optional
        Stabilization as a fraction of the maximum denominator power
        (default 1e-2).

    Returns
    -------
    np.ndarray
        Stabilized ratio, complex, with the broadcast shape of
        ``num * den``.
    """
    if water_level < 0:
        raise ValueError(f"water_level must be >= 0, got {water_level}")
    den = np.asarray(den)
    power = (den * np.conj(den)).real
    lam = water_level * (power.max() + 1e-12) + 1e-12
    return np.asarray(num) * np.conj(den) / (power + lam)


def wiener(
    data: np.ndarray,
    desired: np.ndarray,
    water_level: float = 1e-3,
    axis: int = -1,
    return_filter: bool = False,
) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
    """Generic frequency-domain Wiener matching filter.

    Estimates the least-squares filter ``H`` that maps `data` onto
    `desired` and applies it: ``H = sum(conj(X) * S) / (sum(|X|**2) +
    lam)``, with the sums taken over all axes except `axis` (one shared
    filter per call) and ``lam =
    water_level * (max(power) + 1e-12) + 1e-12``. The time-lapse
    cross-equalization entry points built on this idea live in
    :mod:`swit.signals.matching`.

    Parameters
    ----------
    data : np.ndarray
        Input traces with time along `axis`.
    desired : np.ndarray
        Target traces, same shape as `data`.
    water_level : float, optional
        Stabilization as a fraction of the maximum input power spectrum
        (default 1e-3).
    axis : int, optional
        Time axis (default last).
    return_filter : bool, optional
        If True, also return the filter spectrum (default False).

    Returns
    -------
    np.ndarray
        Filtered traces ``irfft(rfft(data) * H)``, same shape and dtype
        as `data`.
    np.ndarray, optional
        The complex filter ``H`` of shape ``(nt // 2 + 1,)``, only when
        `return_filter` is True.
    """
    data = np.asarray(data)
    desired = np.asarray(desired)
    if data.shape != desired.shape:
        raise ValueError(
            f"data and desired must have the same shape, got {data.shape} "
            f"and {desired.shape}"
        )
    if water_level < 0:
        raise ValueError(f"water_level must be >= 0, got {water_level}")
    nt = data.shape[axis]
    axis_norm = axis % data.ndim
    spec_in = np.fft.rfft(data, axis=axis_norm)
    spec_out = np.fft.rfft(desired, axis=axis_norm)
    agg = tuple(i for i in range(data.ndim) if i != axis_norm)
    num = np.sum(np.conj(spec_in) * spec_out, axis=agg, keepdims=True)
    power = np.sum((spec_in * np.conj(spec_in)).real, axis=agg, keepdims=True)
    lam = water_level * (power.max() + 1e-12) + 1e-12
    filt = num / (power + lam)
    out = np.fft.irfft(spec_in * filt, n=nt, axis=axis_norm)
    out = out.astype(data.dtype, copy=False)
    if return_filter:
        return out, filt.reshape(-1)
    return out
