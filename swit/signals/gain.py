"""Amplitude conditioning: AGC, tpow, normalization, 3D-to-2D.

Amplitude tools; each function's docstring states the exact
formula it uses. All functions are pure ``f(ndarray, ...) -> ndarray``
with explicit ``dt``/axis arguments; time defaults to the last axis and
outputs keep the input dtype.
"""

from __future__ import annotations

import numpy as np

__all__ = [
    "agc",
    "balance_traces",
    "correct_3d_to_2d",
    "normalize_traces",
    "tpow",
]


def agc(data: np.ndarray, dt: float, window: float = 0.2, axis: int = -1) -> np.ndarray:
    """Automatic gain control by sliding-window energy equalization.

    Each trace is divided by ``sqrt(conv(trace**2, boxcar))``, where the
    boxcar has ``max(1, int(window / dt))`` samples and the convolution
    uses centered (``mode='same'``) alignment.
    Note the window is a plain sum (not a
    mean) of squared amplitudes; zero-energy samples get unit gain.

    Parameters
    ----------
    data : np.ndarray
        Traces with time along `axis`.
    dt : float
        Sampling interval in seconds.
    window : float, optional
        AGC window length in seconds (default 0.2).
    axis : int, optional
        Time axis (default last).

    Returns
    -------
    np.ndarray
        Gain-corrected traces, same shape and dtype as `data`.
    """
    if dt <= 0:
        raise ValueError(f"dt must be > 0, got {dt}")
    if window <= 0:
        raise ValueError(f"window must be > 0 s, got {window}")
    out = np.array(np.moveaxis(np.asarray(data), axis, -1))
    nt = out.shape[-1]
    flat = out.reshape(-1, nt)
    kernel = np.ones(max(1, int(window / dt)))
    for i in range(flat.shape[0]):
        trace = flat[i]
        energy = np.convolve(trace**2, kernel, mode="same")
        gain = np.sqrt(energy)
        gain[gain == 0] = 1
        flat[i] = trace / gain
    return np.moveaxis(out, -1, axis)


def tpow(data: np.ndarray, dt: float, power: float = 2.0, axis: int = -1) -> np.ndarray:
    """Time-power gain ``data * t**power``.

    ``t = arange(nt) * dt`` starts at zero,
    so the first sample is zeroed for positive powers. For negative
    powers the first sample reuses ``t[1]`` to avoid division by zero.

    Parameters
    ----------
    data : np.ndarray
        Traces with time along `axis`.
    dt : float
        Sampling interval in seconds.
    power : float, optional
        Exponent of the gain curve (default 2.0).
    axis : int, optional
        Time axis (default last).

    Returns
    -------
    np.ndarray
        Gain-corrected traces, same shape and dtype as `data`.
    """
    if dt <= 0:
        raise ValueError(f"dt must be > 0, got {dt}")
    data = np.asarray(data)
    nt = data.shape[axis]
    t = np.arange(nt) * dt
    if power < 0 and nt > 1:
        t[0] = t[1]
    shape = [1] * data.ndim
    shape[axis] = nt
    out = data * (t**power).reshape(shape)
    return out.astype(data.dtype, copy=False)


def normalize_traces(data: np.ndarray, axis: int = -1) -> np.ndarray:
    """Normalize each trace by its maximum absolute amplitude.

    ``data / max(|data|)`` along `axis`; all-zero traces are returned
    unchanged (their maximum is replaced by 1).

    Parameters
    ----------
    data : np.ndarray
        Traces with time along `axis`.
    axis : int, optional
        Time axis (default last).

    Returns
    -------
    np.ndarray
        Normalized traces, same shape and dtype as `data`.
    """
    data = np.asarray(data)
    peak = np.amax(np.abs(data), axis=axis, keepdims=True)
    peak = np.where(peak == 0, 1.0, peak)
    return (data / peak).astype(data.dtype, copy=False)


def balance_traces(data: np.ndarray, axis: int = -1) -> np.ndarray:
    """Equalize trace strength to the median RMS of the live traces.

    Each trace is scaled by ``median_rms / rms(trace)``, where the median
    is taken over traces with nonzero energy. Unlike
    :func:`normalize_traces` this preserves the overall amplitude level
    of the gather while removing trace-to-trace strength variations.
    Dead (all-zero) traces are left untouched.

    Parameters
    ----------
    data : np.ndarray
        Traces with time along `axis`.
    axis : int, optional
        Time axis (default last).

    Returns
    -------
    np.ndarray
        Balanced traces, same shape and dtype as `data`.
    """
    data = np.asarray(data)
    rms = np.sqrt(np.mean(np.square(data, dtype=np.float64), axis=axis, keepdims=True))
    live = rms > 0
    if not live.any():
        return np.array(data)
    target = np.median(rms[live])
    scale = np.where(live, target / np.where(live, rms, 1.0), 1.0)
    return (data * scale).astype(data.dtype, copy=False)


def correct_3d_to_2d(
    data: np.ndarray, dt: float, phase_deg: float = -45.0, axis: int = -1
) -> np.ndarray:
    """Asymptotic 3D-to-2D amplitude and phase correction.

    Applies a constant phase rotation of `phase_deg` (default -45
    degrees, i.e. ``-pi/4``) in the frequency domain, then the
    ``sqrt(t)`` geometrical-spreading gain in the time domain with the
    first sample reusing ``t[1]``.
    Used to compare point-source (3D) field data with
    line-source (2D) synthetics.

    Parameters
    ----------
    data : np.ndarray
        Traces with time along `axis`.
    dt : float
        Sampling interval in seconds.
    phase_deg : float, optional
        Phase rotation in degrees (default -45.0).
    axis : int, optional
        Time axis (default last).

    Returns
    -------
    np.ndarray
        Corrected traces, same shape and dtype as `data`.
    """
    if dt <= 0:
        raise ValueError(f"dt must be > 0, got {dt}")
    data = np.asarray(data)
    moved = np.moveaxis(data, axis, -1)
    nt = moved.shape[-1]

    # Constant phase rotation (frequency domain).
    spec = np.fft.rfft(moved, axis=-1)
    spec *= np.exp(1j * np.deg2rad(phase_deg))
    out = np.fft.irfft(spec, n=nt, axis=-1)

    # sqrt(t) spreading gain (time domain), with first-sample guard.
    t = np.arange(nt) * dt
    if nt > 1:
        t[0] = t[1]
    out *= np.sqrt(t)
    return np.moveaxis(out, -1, axis).astype(data.dtype, copy=False)
