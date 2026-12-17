"""Phase-shift dispersion transforms and dispersion-curve picking.

Surface-wave dispersion machinery (Park et al., 1998): per frequency,
the unit-amplitude trace spectra are phase-shifted with trial slownesses and
summed over offset. All quantities are SI — seconds, meters, m/s, Hz.

The inner integration is ``sum(dx * exp(+i k x) * u)``
with ``u = spectrum / |spectrum|`` and ``k = 2*pi*f / v`` (inner
velocity loop vectorized). For robustness,
exactly-zero spectral samples are left as zeros instead of producing
NaNs from ``0/0``.
"""

from __future__ import annotations

import numpy as np

from swit.signals._ndimage import median_smooth

__all__ = [
    "dispersion_image",
    "frequency_axis",
    "phase_shift_transform",
    "pick_dispersion_curve",
    "velocity_axis",
]


def velocity_axis(vmin: float, vmax: float, dv: float = 10.0) -> np.ndarray:
    """Trial phase-velocity axis ``arange(vmin, vmax, dv)`` in m/s.

    Parameters
    ----------
    vmin, vmax : float
        Scan bounds in m/s (``vmax`` exclusive).
    dv : float, optional
        Velocity step in m/s (default 10).

    Returns
    -------
    np.ndarray
        Velocity axis, shape (nv,).
    """
    return np.arange(vmin, vmax, dv)


def frequency_axis(
    nt: int,
    dt: float,
    fmin: float | None = None,
    fmax: float | None = None,
    pad_factor: float = 1.0,
) -> np.ndarray:
    """Band-limited rfft frequency axis used by the transform.

    Parameters
    ----------
    nt : int
        Number of time samples.
    dt : float
        Sampling interval in seconds.
    fmin, fmax : float, optional
        Inclusive band limits in Hz (defaults: full rfft band).
    pad_factor : float, optional
        FFT padding factor (>= 1 refines the frequency spacing to
        ``1 / (pad_factor * nt * dt)``; default 1.0).

    Returns
    -------
    np.ndarray
        Frequencies in Hz within ``[fmin, fmax]``, shape (nf,).
    """
    npts = int(nt * pad_factor)
    f_all = np.fft.rfftfreq(npts, dt)
    if fmin is None:
        fmin = f_all[0]
    if fmax is None:
        fmax = f_all[-1]
    return f_all[(f_all >= fmin) & (f_all <= fmax)]


def _phase_integration(
    f_axis: np.ndarray,
    v_axis: np.ndarray,
    x_axis: np.ndarray,
    dx_axis: np.ndarray,
    rfft_data: np.ndarray,
    theta: float,
) -> np.ndarray:
    """Phase-shift integration over traces for each (velocity, frequency).

    ``fv[j, i] = sum(dx * exp(1j*k*x*cos(theta)) * u)``
    with ``k = 2*pi*f_i / v_j`` and unit spectra ``u``; the velocity
    loop is vectorized. Zero-magnitude spectral samples contribute 0.
    """
    fv_data = np.empty((len(v_axis), len(f_axis)), dtype=complex)
    cos_theta = np.cos(theta * np.pi / 180.0)

    for i in range(len(f_axis)):
        mag = np.abs(rfft_data[:, i])
        u = np.where(mag > 0, rfft_data[:, i] / np.where(mag > 0, mag, 1.0), 0.0)
        k = 2.0 * np.pi * f_axis[i] / v_axis  # (nv,)
        phase = np.exp(1.0j * np.outer(k, x_axis * cos_theta))  # (nv, nx)
        fv_data[:, i] = (phase * dx_axis) @ u

    return fv_data


def phase_shift_transform(
    data: np.ndarray,
    dt: float,
    offsets: np.ndarray,
    vmin: float,
    vmax: float,
    dv: float = 10.0,
    fmin: float | None = None,
    fmax: float | None = None,
    theta: float = 0.0,
    amp: str = "abs",
    pad_factor: float = 1.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Frequency-velocity dispersion panel by the phase-shift method.

    The phase-shift method (Park et al., 1998): rfft along time,
    band cut, phase-shift integration over offsets for every trial
    velocity, and normalization of the panel to unit maximum.

    Parameters
    ----------
    data : np.ndarray
        Gather of shape (nrec, nt), time last, one-sided offsets.
    dt : float
        Sampling interval in seconds.
    offsets : np.ndarray
        Source-receiver distances in meters, shape (nrec,).
    vmin, vmax : float
        Trial phase-velocity range in m/s (``vmax`` exclusive).
    dv : float, optional
        Velocity step in m/s (default 10).
    fmin, fmax : float, optional
        Frequency band in Hz (defaults: full band).
    theta : float, optional
        Plane-wave incidence angle in degrees (default 0).
    amp : str, optional
        Panel component: 'abs' (default), 'real', or 'imag'.
    pad_factor : float, optional
        FFT padding factor (default 1.0).

    Returns
    -------
    fv_data : np.ndarray
        Dispersion panel, shape (nv, nf), normalized to max |value| 1.
    f_axis : np.ndarray
        Frequency axis in Hz, shape (nf,).
    v_axis : np.ndarray
        Velocity axis in m/s, shape (nv,).

    Raises
    ------
    ValueError
        If ``data`` is not 2-D or ``amp`` is unknown.
    """
    if data.ndim != 2:
        raise ValueError("Input data must be a 2D array")

    npts = int(data.shape[1] * pad_factor)
    rfft_data_raw = np.fft.rfft(data, n=npts, axis=1)
    v_axis = velocity_axis(vmin, vmax, dv)

    f_axis_raw = np.fft.rfftfreq(npts, dt)
    if fmin is None:
        fmin = f_axis_raw[0]
    if fmax is None:
        fmax = f_axis_raw[-1]
    mask = (f_axis_raw >= fmin) & (f_axis_raw <= fmax)
    f_axis = f_axis_raw[mask]
    rfft_data = rfft_data_raw[:, mask]

    offsets = np.asarray(offsets, dtype=float)
    dx_axis = np.gradient(offsets)
    fv_data = _phase_integration(f_axis, v_axis, offsets, dx_axis, rfft_data, theta)

    if amp == "abs":
        fv_data = np.abs(fv_data)
    elif amp == "real":
        fv_data = np.real(fv_data)
    elif amp == "imag":
        fv_data = np.imag(fv_data)
    else:
        raise ValueError("Invalid amp option")

    fv_data = fv_data / np.max(np.abs(fv_data))
    return fv_data, f_axis, v_axis


def dispersion_image(
    data: np.ndarray,
    dt: float,
    offsets: np.ndarray,
    vmin: float = 200.0,
    vmax: float = 4000.0,
    dv: float = 10.0,
    fmin: float = 0.1,
    fmax: float = 50.0,
    normalize: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Two-sided dispersion image.

    Dead (all-zero) traces are dropped; positive- and negative-offset
    sides are transformed separately (the negative side is flipped and
    negated) whenever a side has more than 3 live
    traces, and the panels are summed. Uses an FFT padding factor of 5.

    Parameters
    ----------
    data : np.ndarray
        Gather of shape (nrec, nt) with signed offsets.
    dt : float
        Sampling interval in seconds.
    offsets : np.ndarray
        Signed offsets in meters, shape (nrec,).
    vmin, vmax : float, optional
        Velocity scan range in m/s (defaults 200-4000).
    dv : float, optional
        Velocity step in m/s (default 10).
    fmin, fmax : float, optional
        Frequency band in Hz (defaults 0.1-50).
    normalize : bool, optional
        Normalize each frequency column to unit maximum (default True).

    Returns
    -------
    fv_data : np.ndarray
        Dispersion image, shape (nv, nf).
    f_axis : np.ndarray
        Frequency axis in Hz, shape (nf,).
    v_axis : np.ndarray
        Velocity axis in m/s, shape (nv,).

    Raises
    ------
    ValueError
        On shape mismatches, or when neither offset side has more than
        3 live traces.
    """
    nrec, _nt = data.shape
    offsets = np.asarray(offsets, dtype=float)
    if offsets.shape != (nrec,):
        raise ValueError("Offset shape must be (nrec,)")

    traces_use = np.where(np.any(data != 0, axis=1))[0]
    data_use = data[traces_use, :]
    offset_use = offsets[traces_use]

    pos_idx = offset_use > 0
    neg_idx = offset_use < 0

    fv_data_pos = 0.0
    fv_data_neg = 0.0
    f_axis = v_axis = None

    if np.sum(pos_idx) > 3:
        fv_data_pos, f_axis, v_axis = phase_shift_transform(
            data_use[pos_idx, :],
            dt,
            offset_use[pos_idx],
            vmin,
            vmax,
            dv,
            fmin,
            fmax,
            pad_factor=5,
        )
    if np.sum(neg_idx) > 3:
        data_neg = np.flipud(data_use[neg_idx, :])
        offset_neg = -np.flip(offset_use[neg_idx])
        fv_data_neg, f_axis, v_axis = phase_shift_transform(
            data_neg,
            dt,
            offset_neg,
            vmin,
            vmax,
            dv,
            fmin,
            fmax,
            pad_factor=5,
        )

    if f_axis is None:
        raise ValueError(
            "dispersion_image needs more than 3 live traces on at least "
            "one offset side."
        )

    fv_data = fv_data_pos + fv_data_neg
    if normalize:
        max_val = np.max(fv_data, axis=0, keepdims=True)
        max_val[max_val == 0] = 1.0
        fv_data = fv_data / max_val

    return fv_data, f_axis, v_axis


def pick_dispersion_curve(
    fv_data: np.ndarray,
    f_axis: np.ndarray,
    v_axis: np.ndarray,
    smooth: int = 5,
) -> np.ndarray:
    """Pick the fundamental dispersion curve as the panel's energy ridge.

    Maximum-amplitude picking along the velocity axis for every
    frequency, followed by median smoothing of the picked curve across
    frequency (simple, robust to isolated outliers).

    Parameters
    ----------
    fv_data : np.ndarray
        Dispersion panel, shape (nv, nf) — velocity by frequency.
    f_axis : np.ndarray
        Frequency axis, shape (nf,) (used for validation only).
    v_axis : np.ndarray
        Velocity axis in m/s, shape (nv,).
    smooth : int, optional
        Median window (in frequency samples) applied to the picked
        velocities (default 5; <=1 disables).

    Returns
    -------
    np.ndarray
        Picked phase velocities in m/s, shape (nf,).

    Raises
    ------
    ValueError
        If panel and axis shapes are inconsistent.
    """
    fv_data = np.asarray(fv_data)
    if fv_data.shape != (len(v_axis), len(f_axis)):
        raise ValueError("fv_data must have shape (len(v_axis), len(f_axis)).")

    picks = np.asarray(v_axis, dtype=float)[np.argmax(fv_data, axis=0)]
    if smooth > 1:
        picks = median_smooth(picks, smooth, axis=-1)
    return picks
