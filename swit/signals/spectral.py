"""Spectra, spectrograms, and dominant frequency for QC.

Spectral QC entry points for any array shape with an
explicit time `axis` (default last): :func:`amplitude_spectrum` and
:func:`phase_spectrum` (one-sided FFT spectra with their frequency axis),
:func:`spectrogram` (thin wrapper over :func:`scipy.signal.spectrogram`),
and :func:`dominant_frequency` (spectral-peak pick, used e.g. for
multiscale frequency-band selection).

All functions are pure ``f(ndarray, ...) -> ndarray`` (or tuples of
arrays for spectra plus axes) with explicit ``dt``/axis arguments.
"""

from __future__ import annotations

import numpy as np
import scipy.signal

__all__ = [
    "amplitude_spectrum",
    "dominant_frequency",
    "phase_spectrum",
    "spectrogram",
]


def amplitude_spectrum(
    data: np.ndarray, dt: float, axis: int = -1
) -> tuple[np.ndarray, np.ndarray]:
    """One-sided amplitude spectrum ``|rfft(data)|``.

    Parameters
    ----------
    data : np.ndarray
        Traces with time along `axis`.
    dt : float
        Sampling interval in seconds.
    axis : int, optional
        Time axis (default last).

    Returns
    -------
    freqs : np.ndarray
        Frequency axis in Hz, shape ``(nt // 2 + 1,)``.
    amp : np.ndarray
        Amplitude spectrum; the time axis is replaced by the frequency
        axis (e.g. ``(nrec, nt) -> (nrec, nf)``).
    """
    if dt <= 0:
        raise ValueError(f"dt must be > 0, got {dt}")
    nt = data.shape[axis]
    freqs = np.fft.rfftfreq(nt, d=dt)
    amp = np.abs(np.fft.rfft(data, axis=axis))
    return freqs, amp


def phase_spectrum(
    data: np.ndarray, dt: float, axis: int = -1, unwrap: bool = False
) -> tuple[np.ndarray, np.ndarray]:
    """One-sided phase spectrum ``angle(rfft(data))``.

    Parameters
    ----------
    data : np.ndarray
        Traces with time along `axis`.
    dt : float
        Sampling interval in seconds.
    axis : int, optional
        Time axis (default last).
    unwrap : bool, optional
        Unwrap the phase along the frequency axis (default False, i.e.
        principal values in ``[-pi, pi]``).

    Returns
    -------
    freqs : np.ndarray
        Frequency axis in Hz, shape ``(nt // 2 + 1,)``.
    phase : np.ndarray
        Phase spectrum in radians; the time axis is replaced by the
        frequency axis.
    """
    if dt <= 0:
        raise ValueError(f"dt must be > 0, got {dt}")
    nt = data.shape[axis]
    freqs = np.fft.rfftfreq(nt, d=dt)
    phase = np.angle(np.fft.rfft(data, axis=axis))
    if unwrap:
        phase = np.unwrap(phase, axis=axis)
    return freqs, phase


def spectrogram(
    data: np.ndarray,
    dt: float,
    window: str | tuple | np.ndarray = "hann",
    nperseg: int = 256,
    noverlap: int | None = None,
    axis: int = -1,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Time-frequency power spectrogram via :func:`scipy.signal.spectrogram`.

    Parameters
    ----------
    data : np.ndarray
        Traces with time along `axis`.
    dt : float
        Sampling interval in seconds.
    window : str, tuple, or np.ndarray, optional
        Window passed to scipy (default ``"hann"``).
    nperseg : int, optional
        Segment length in samples (default 256, clipped to the trace
        length).
    noverlap : int, optional
        Overlap in samples. Default is scipy's ``nperseg // 8``.
    axis : int, optional
        Time axis (default last).

    Returns
    -------
    freqs : np.ndarray
        Segment frequency axis in Hz, shape ``(nf,)``.
    times : np.ndarray
        Segment center times in seconds, shape ``(nseg,)``.
    sxx : np.ndarray
        Power spectrogram; the time axis of `data` is replaced by the
        frequency axis and a trailing segment-time axis is appended
        (e.g. ``(nrec, nt) -> (nrec, nf, nseg)`` for ``axis=-1``).
    """
    if dt <= 0:
        raise ValueError(f"dt must be > 0, got {dt}")
    nperseg = int(min(nperseg, data.shape[axis]))
    freqs, times, sxx = scipy.signal.spectrogram(
        data,
        fs=1.0 / dt,
        window=window,
        nperseg=nperseg,
        noverlap=noverlap,
        axis=axis,
    )
    return freqs, times, sxx


def dominant_frequency(data: np.ndarray, dt: float, axis: int = -1) -> np.ndarray:
    """Frequency of the amplitude-spectrum peak, per trace.

    Parameters
    ----------
    data : np.ndarray
        Traces with time along `axis`.
    dt : float
        Sampling interval in seconds.
    axis : int, optional
        Time axis (default last).

    Returns
    -------
    np.ndarray
        Peak frequency in Hz with the time axis removed — a scalar array
        for a single trace, ``(nrec,)`` for a gather. Resolution is one
        FFT bin, ``1 / (nt * dt)``.

    Examples
    --------
    >>> t = np.arange(1000) * 0.001
    >>> float(dominant_frequency(np.sin(2 * np.pi * 30.0 * t), dt=0.001))
    30.0
    """
    freqs, amp = amplitude_spectrum(data, dt, axis=axis)
    return freqs[np.argmax(amp, axis=axis)]
