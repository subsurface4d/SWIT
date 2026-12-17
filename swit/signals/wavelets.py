"""Source wavelets and wavelet utilities.

The single home for source signals, plus phase-shift, scaling, and
resampling utilities. Generators are
``f(frequencies..., nt, dt, t0=None, ...) -> (nt,) ndarray`` on the time
grid ``t = arange(nt) * dt``. The default delay is ``t0 = 1.2 / f0``
(``1.2 / f1`` for band-defined wavelets), Ricker/Gaussian peak amplitude
is ``amp0`` at ``t = t0``, and Ormsby/Klauder have unit peak amplitude.
"""

from __future__ import annotations

import numpy as np
import scipy.signal

from swit.signals.resample import interpolate_time

__all__ = [
    "gaussian",
    "klauder",
    "ormsby",
    "phase_shift_wavelet",
    "resample_wavelet",
    "ricker",
    "scale_wavelet",
]


def _time_axis(nt: int, dt: float) -> np.ndarray:
    """Validated time grid ``arange(nt) * dt``."""
    if nt < 1:
        raise ValueError(f"nt must be >= 1, got {nt}")
    if dt <= 0:
        raise ValueError(f"dt must be > 0, got {dt}")
    return np.arange(nt) * dt


def ricker(
    f0: float,
    nt: int,
    dt: float,
    t0: float | None = None,
    amp0: float = 1.0,
) -> np.ndarray:
    r"""Ricker wavelet (second derivative of a Gaussian).

    ``w(t) = amp0 * (1 - 2 a tau**2) * exp(-a tau**2)`` with
    ``a = (pi * f0)**2`` and ``tau = t - t0``.
    The amplitude spectrum peaks at `f0`; the wavelet peaks with value
    `amp0` at ``t = t0``.

    Parameters
    ----------
    f0 : float
        Peak (central) frequency in Hz.
    nt : int
        Number of time samples.
    dt : float
        Sampling interval in seconds.
    t0 : float, optional
        Peak time in seconds. Default ``1.2 / f0``, which pushes the
        onset after zero so the wavelet is causal.
    amp0 : float, optional
        Peak amplitude (default 1.0).

    Returns
    -------
    np.ndarray
        Wavelet samples on ``t = arange(nt) * dt``, shape ``(nt,)``,
        float64.

    Examples
    --------
    >>> w = ricker(f0=10.0, nt=1001, dt=0.001)
    >>> round(float(w[120]), 12)   # peak amp0 at default t0 = 1.2 / f0
    1.0
    """
    if f0 <= 0:
        raise ValueError(f"f0 must be > 0 Hz, got {f0}")
    t = _time_axis(nt, dt)
    if t0 is None:
        t0 = 1.2 / f0
    a = (np.pi * f0) ** 2
    tau = t - t0
    return amp0 * (1 - 2 * a * tau**2) * np.exp(-a * tau**2)


def gaussian(
    f0: float,
    nt: int,
    dt: float,
    t0: float | None = None,
    amp0: float = 1.0,
) -> np.ndarray:
    r"""Gaussian (unipolar) pulse.

    ``w(t) = amp0 * exp(-(pi * f0)**2 * (t - t0)**2)``.
    `f0` controls the pulse width (the Ricker wavelet is its
    second time derivative up to sign/scale).

    Parameters
    ----------
    f0 : float
        Width-controlling frequency in Hz.
    nt : int
        Number of time samples.
    dt : float
        Sampling interval in seconds.
    t0 : float, optional
        Peak time in seconds. Default ``1.2 / f0``.
    amp0 : float, optional
        Peak amplitude (default 1.0).

    Returns
    -------
    np.ndarray
        Wavelet samples on ``t = arange(nt) * dt``, shape ``(nt,)``,
        float64.
    """
    if f0 <= 0:
        raise ValueError(f"f0 must be > 0 Hz, got {f0}")
    t = _time_axis(nt, dt)
    if t0 is None:
        t0 = 1.2 / f0
    a = (np.pi * f0) ** 2
    tau = t - t0
    return amp0 * np.exp(-a * tau**2)


def ormsby(
    f1: float,
    f2: float,
    f3: float,
    f4: float,
    nt: int,
    dt: float,
    t0: float | None = None,
) -> np.ndarray:
    r"""Ormsby wavelet from a trapezoidal amplitude spectrum.

    Frequency-domain construction: the spectrum
    ramps up with ``cos**2`` tapers over ``[f1, f2)``, is flat over
    ``[f2, f3)``, ramps down over ``[f3, f4)``, and is delayed by a
    linear phase ``exp(-2j pi f t0)``. The time-domain wavelet is
    normalized to unit peak amplitude.

    Parameters
    ----------
    f1, f2, f3, f4 : float
        Trapezoid corners in Hz: low-cut, low-pass, high-pass, high-cut,
        with ``f1 < f2 <= f3 < f4``.
    nt : int
        Number of time samples.
    dt : float
        Sampling interval in seconds.
    t0 : float, optional
        Delay (wavelet center) in seconds. Default ``1.2 / f1``.

    Returns
    -------
    np.ndarray
        Wavelet samples on ``t = arange(nt) * dt``, shape ``(nt,)``,
        float64, unit peak amplitude.

    Raises
    ------
    ValueError
        If the corners are not increasing or `f4` exceeds Nyquist.
    """
    if not (f1 < f2 <= f3 < f4):
        raise ValueError(
            f"corner frequencies must satisfy f1 < f2 <= f3 < f4, got "
            f"({f1}, {f2}, {f3}, {f4})"
        )
    if f1 <= 0:
        raise ValueError(f"f1 must be > 0 Hz, got {f1}")
    _time_axis(nt, dt)  # validates nt/dt
    nyquist = 0.5 / dt
    if f4 > nyquist:
        raise ValueError(f"f4 ({f4} Hz) exceeds Nyquist ({nyquist} Hz) for dt={dt}")
    if t0 is None:
        t0 = 1.2 / f1

    freqs = np.fft.rfftfreq(nt, d=dt)
    spec = np.zeros(freqs.shape, dtype=complex)
    up = (freqs >= f1) & (freqs < f2)
    flat = (freqs >= f2) & (freqs < f3)
    down = (freqs >= f3) & (freqs < f4)
    spec[up] = np.cos(0.5 * np.pi * (f2 - freqs[up]) / (f2 - f1)) ** 2
    spec[flat] = 1.0
    spec[down] = np.cos(0.5 * np.pi * (freqs[down] - f3) / (f4 - f3)) ** 2
    spec *= np.exp(-2j * np.pi * freqs * t0)

    wavelet = np.fft.irfft(spec, n=nt)
    peak = np.max(np.abs(wavelet))
    if peak > 0:
        wavelet /= peak
    return wavelet


def klauder(
    f1: float,
    f2: float,
    nt: int,
    dt: float,
    t0: float | None = None,
    duration: float = 6.0,
) -> np.ndarray:
    r"""Klauder wavelet: autocorrelation of a linear sweep.

    The zero-phase autocorrelation of a linear chirp from `f1` to `f2`
    over `duration` seconds, centered at ``t0``:

    ``w(tau) = (T - |tau|) * sinc(kappa * tau * (T - |tau|))
    * cos(2 pi fm tau)`` for ``|tau| < T`` (zero outside), with
    ``tau = t - t0``, sweep rate ``kappa = (f2 - f1) / T``, and
    mid-frequency ``fm = (f1 + f2) / 2``; ``sinc`` is the normalized
    :func:`numpy.sinc`. Normalized to unit peak amplitude.

    Parameters
    ----------
    f1, f2 : float
        Sweep start and end frequencies in Hz (``0 < f1 < f2``).
    nt : int
        Number of time samples.
    dt : float
        Sampling interval in seconds.
    t0 : float, optional
        Peak (center) time in seconds. Default ``1.2 / f1``, matching
        the family convention — note the wavelet is symmetric about `t0`
        and its left tail is truncated at ``t = 0``.
    duration : float, optional
        Sweep length ``T`` in seconds (default 6.0).

    Returns
    -------
    np.ndarray
        Wavelet samples on ``t = arange(nt) * dt``, shape ``(nt,)``,
        float64, unit peak amplitude.
    """
    if not 0 < f1 < f2:
        raise ValueError(f"need 0 < f1 < f2, got f1={f1}, f2={f2}")
    if duration <= 0:
        raise ValueError(f"duration must be > 0 s, got {duration}")
    t = _time_axis(nt, dt)
    nyquist = 0.5 / dt
    if f2 >= nyquist:
        raise ValueError(
            f"f2 ({f2} Hz) must be below Nyquist ({nyquist} Hz) for dt={dt}"
        )
    if t0 is None:
        t0 = 1.2 / f1

    tau = t - t0
    abs_tau = np.abs(tau)
    rate = (f2 - f1) / duration
    fm = 0.5 * (f1 + f2)
    support = (duration - abs_tau).clip(min=0.0)
    wavelet = support * np.sinc(rate * tau * support) * np.cos(2 * np.pi * fm * tau)
    peak = np.max(np.abs(wavelet))
    if peak > 0:
        wavelet /= peak
    return wavelet


def phase_shift_wavelet(
    wavelet: np.ndarray, phase_deg: float = -45.0, amp_scale: float = 1.0
) -> np.ndarray:
    """Constant phase rotation and amplitude scaling of a wavelet.

    Rotates via the analytic signal — ``real(h) * cos(phi) + imag(h) *
    sin(phi)`` with ``h = hilbert(wavelet)``.
    ``phase_deg=0`` returns the wavelet unchanged;
    ``phase_deg=90`` returns its Hilbert transform.

    Parameters
    ----------
    wavelet : np.ndarray
        Wavelet samples, shape ``(nt,)``.
    phase_deg : float, optional
        Phase rotation in degrees (default -45.0, the 2D line-source
        phase).
    amp_scale : float, optional
        Scalar amplitude multiplier (default 1.0).

    Returns
    -------
    np.ndarray
        Rotated and scaled wavelet, shape ``(nt,)``, float64.
    """
    wavelet = np.asarray(wavelet)
    if wavelet.ndim != 1:
        raise ValueError(f"wavelet must be 1-D, got shape {wavelet.shape}")
    phi = np.deg2rad(phase_deg)
    analytic = scipy.signal.hilbert(wavelet)
    rotated = np.real(analytic) * np.cos(phi) + np.imag(analytic) * np.sin(phi)
    return rotated * amp_scale


def scale_wavelet(
    wavelet: np.ndarray, target: float = 1.0, mode: str = "peak"
) -> np.ndarray:
    """Scale a wavelet's amplitude to a target value.

    Parameters
    ----------
    wavelet : np.ndarray
        Wavelet samples, shape ``(nt,)``.
    target : float, optional
        Target value (default 1.0); its meaning depends on `mode`.
    mode : {'peak', 'rms', 'energy', 'factor'}, optional
        ``'peak'`` sets ``max(|w|) = target`` (default); ``'rms'`` sets
        the RMS amplitude to `target`; ``'energy'`` sets ``sum(w**2) =
        target``; ``'factor'`` multiplies by `target`.

    Returns
    -------
    np.ndarray
        Scaled wavelet, same shape as `wavelet`. All-zero wavelets are
        returned unchanged (nothing to scale).
    """
    wavelet = np.asarray(wavelet)
    if mode == "factor":
        return wavelet * target
    if mode == "peak":
        norm = np.max(np.abs(wavelet))
        scale = 0.0 if norm == 0 else target / norm
    elif mode == "rms":
        norm = np.sqrt(np.mean(np.square(wavelet, dtype=np.float64)))
        scale = 0.0 if norm == 0 else target / norm
    elif mode == "energy":
        norm = np.sum(np.square(wavelet, dtype=np.float64))
        if target < 0:
            raise ValueError(f"energy target must be >= 0, got {target}")
        scale = 0.0 if norm == 0 else np.sqrt(target / norm)
    else:
        raise ValueError(
            f"mode must be 'peak', 'rms', 'energy', or 'factor', got {mode!r}"
        )
    if norm == 0:
        return np.array(wavelet)
    return wavelet * scale


def resample_wavelet(wavelet: np.ndarray, dt: float, dt_new: float) -> np.ndarray:
    """Resample a wavelet to a new sampling interval.

    Thin wrapper over :func:`swit.signals.resample.interpolate_time`
    (anti-aliased polyphase FIR; see that module for the aliasing
    policy). Typical use: matching a field-measured signature to the
    modeling ``dt``.

    Parameters
    ----------
    wavelet : np.ndarray
        Wavelet samples, shape ``(nt,)``.
    dt : float
        Input sampling interval in seconds.
    dt_new : float
        Output sampling interval in seconds.

    Returns
    -------
    np.ndarray
        Resampled wavelet, shape ``(ceil(nt * dt / dt_new),)``, same
        dtype as `wavelet`.
    """
    wavelet = np.asarray(wavelet)
    if wavelet.ndim != 1:
        raise ValueError(f"wavelet must be 1-D, got shape {wavelet.shape}")
    return interpolate_time(wavelet, dt, dt_new, axis=-1)
