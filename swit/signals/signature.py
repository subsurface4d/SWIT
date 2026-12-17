r"""Source-signature estimation, offline and between-stage.

Estimate a source wavelet from recorded near-offset traces
(:func:`estimate_source`), remove it from the data before inversion
(:func:`deconvolve_source`), and QC the estimate (:func:`wavelet_qc`) —
pure numpy with explicit ``dt`` arguments; gathers are ``(nrec, nt)``
with time along the last axis.

:func:`estimate_wavelet` / :func:`update_wavelet` solve the same problem
from an observed/synthetic pair rather than from raw traces: the current
wavelet is multiplied in the frequency domain by the water-level
stabilized matching filter $\langle D, S\rangle / (\langle S, S\rangle
+ \varepsilon)$ that maps synthetics to observations (Pratt, 1999).
These two take and return ``torch`` tensors — they consume propagator
output directly — but they are off-loop like the rest of the module: the
caller re-estimates *between* inversion stages and no gradient flows
through them.

Per-shot vs stacked estimates (:func:`update_wavelet`): per shot, each
source keeps its own filtered wavelet (tapered); stacked, the per-shot
estimates are robustly stacked (top-k coherent traces), tapered, and
broadcast back to all sources.
"""

from __future__ import annotations

import numpy as np
import torch

from swit.signals.filtering import spectral_division
from swit.signals.spectral import dominant_frequency

__all__ = [
    "deconvolve_source",
    "estimate_source",
    "estimate_wavelet",
    "update_wavelet",
    "wavelet_qc",
]

# Width (Hz) of the cosine band-edge ramps of `deconvolve_source`.
_BAND_TAPER_HZ = 8.0


def _ramp_up(freqs: np.ndarray, f0: float, width: float) -> np.ndarray:
    """Cosine ramp 0 -> 1 over ``[f0 - width, f0]`` (hard edge if degenerate)."""
    if f0 <= 0 or width <= 0:
        return (freqs >= f0).astype(float)
    x = np.clip((freqs - (f0 - width)) / width, 0.0, 1.0)
    return 0.5 - 0.5 * np.cos(np.pi * x)


def _ramp_down(freqs: np.ndarray, f0: float, width: float) -> np.ndarray:
    """Cosine ramp 1 -> 0 over ``[f0 - width, f0]`` (hard edge if degenerate)."""
    if not np.isfinite(f0) or width <= 0:
        return (freqs <= f0).astype(float)
    x = np.clip((freqs - (f0 - width)) / width, 0.0, 1.0)
    return 1.0 - (0.5 - 0.5 * np.cos(np.pi * x))


def estimate_source(
    data: np.ndarray, keep_percent: float = 1.0, return_mask: bool = False
) -> np.ndarray | tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Estimate a source wavelet by robustly stacking near-offset traces.

    A pilot stack (plain mean) is correlated with every trace; only the
    ``max(1, int(keep_percent * nrec))`` traces most similar to the pilot
    (Pearson correlation) enter the final mean. With
    ``keep_percent >= 1`` the plain mean stack is returned, and
    `return_mask` is honored with an all-True mask and unit
    similarities.

    Parameters
    ----------
    data : np.ndarray
        Near-offset traces, shape ``(nrec, nt)`` with time last.
    keep_percent : float, optional
        Fraction of traces to keep, in ``(0, 1]`` (default 1.0 — plain
        mean stack).
    return_mask : bool, optional
        Also return the selection mask and per-trace similarities
        (default False).

    Returns
    -------
    stacked : np.ndarray
        The stacked wavelet estimate, shape ``(nt,)``.
    mask : np.ndarray, optional
        Boolean mask of traces used, shape ``(nrec,)`` (only when
        `return_mask` is True).
    similarities : np.ndarray, optional
        Pearson correlation of each trace with the pilot stack, shape
        ``(nrec,)`` (only when `return_mask` is True).
    """
    data = np.asarray(data)
    if data.ndim != 2:
        raise ValueError(f"data must be (nrec, nt), got shape {data.shape}")
    if not 0.0 < keep_percent <= 1.0:
        raise ValueError(f"keep_percent must be in (0, 1], got {keep_percent}")
    nrec = data.shape[0]
    pilot = np.mean(data, axis=0)

    if keep_percent >= 1.0:
        if return_mask:
            return (
                pilot,
                np.ones(nrec, dtype=bool),
                np.ones(nrec, dtype=float),
            )
        return pilot

    # Pearson correlation of each trace against the pilot.
    traces_centered = data - np.mean(data, axis=1, keepdims=True)
    pilot_centered = pilot - np.mean(pilot)
    trace_norms = np.linalg.norm(traces_centered, axis=1) + 1e-12
    pilot_norm = np.linalg.norm(pilot_centered) + 1e-12
    similarities = traces_centered @ pilot_centered / (trace_norms * pilot_norm)

    n_keep = max(1, int(keep_percent * nrec))
    top = np.argsort(similarities)[-n_keep:]
    mask = np.zeros(nrec, dtype=bool)
    mask[top] = True
    stacked = np.mean(data[mask], axis=0)

    if return_mask:
        return stacked, mask, similarities
    return stacked


def deconvolve_source(
    data: np.ndarray,
    wavelet: np.ndarray,
    dt: float,
    water_level: float = 1e-2,
    fband: tuple[float | None, float | None] | None = (5.0, 120.0),
    t0: float | None = None,
    return_filter: bool = False,
) -> np.ndarray | tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Designature: deconvolve a known source wavelet from a gather.

    The inverse filter is the water-level stabilized
    spectral inverse of the wavelet
    (:func:`swit.signals.filtering.spectral_division` with unit
    numerator), band-limited by cosine ramps of width 8 Hz inside
    `fband`, DC-killed, and normalized so the effective spike
    ``irfft(H * W)`` carries the wavelet's energy (spiking
    normalization). The phase-correcting inverse advances events from
    recorded time (impulse time plus wavelet delay) to impulse time;
    passing the wavelet peak time as `t0` delays the output back onto
    the recording clock.

    Parameters
    ----------
    data : np.ndarray
        Shot gather, shape ``(nrec, nt)`` with time last.
    wavelet : np.ndarray
        Source wavelet on the same time grid, shape ``(nt,)``.
    dt : float
        Sampling interval in seconds.
    water_level : float, optional
        Stabilization as a fraction of the maximum wavelet power
        (default 1e-2).
    fband : tuple of (float or None), optional
        ``(fmin, fmax)`` band limits in Hz for the inverse filter;
        ``None`` entries (or non-finite values) disable that edge and
        ``fband=None`` disables band-limiting entirely. Default
        ``(5.0, 120.0)``; pass ``None`` explicitly for
        low-frequency work.
    t0 : float, optional
        Known wavelet peak time in seconds; when given, the output is
        delayed by `t0` (sub-sample linear phase ``exp(-2j pi f t0)``)
        so deconvolved events stay at their recorded
        times. Default None: events land at their impulse times.
    return_filter : bool, optional
        Also return the inverse filter spectrum and its frequency axis
        (default False).

    Returns
    -------
    decon : np.ndarray
        Deconvolved gather, shape ``(nrec, nt)``, float64.
    filt : np.ndarray, optional
        Inverse filter spectrum ``H``, shape ``(nt // 2 + 1,)``, complex
        (only when `return_filter` is True).
    freqs : np.ndarray, optional
        Frequency axis in Hz, shape ``(nt // 2 + 1,)`` (only when
        `return_filter` is True).

    Examples
    --------
    >>> from swit.signals.wavelets import ricker
    >>> w = ricker(f0=20.0, nt=500, dt=0.001, t0=0.06)
    >>> refl = np.zeros((1, 500)); refl[0, 250] = 1.0
    >>> d = np.array([np.convolve(refl[0], w)[:500]])   # event at 310
    >>> out = deconvolve_source(d, w, dt=0.001, fband=None)
    >>> int(np.argmax(np.abs(out[0])))                  # impulse time
    250
    >>> out = deconvolve_source(d, w, dt=0.001, fband=None, t0=0.06)
    >>> int(np.argmax(np.abs(out[0])))                  # recorded time
    310
    """
    data = np.asarray(data)
    wavelet = np.asarray(wavelet)
    if data.ndim != 2:
        raise ValueError(f"data must be (nrec, nt), got shape {data.shape}")
    nt = data.shape[1]
    if wavelet.shape != (nt,):
        raise ValueError(
            f"wavelet must have shape ({nt},) matching the gather time "
            f"length, got {wavelet.shape}"
        )
    if dt <= 0:
        raise ValueError(f"dt must be > 0, got {dt}")

    # Water-level stabilized inverse filter.
    spec_w = np.fft.rfft(wavelet)
    freqs = np.fft.rfftfreq(nt, d=dt)
    filt = spectral_division(1.0, spec_w, water_level=water_level)

    # Smooth band limit (8 Hz cosine ramps).
    if fband is not None:
        fmin, fmax = fband
        band = np.ones_like(freqs, dtype=float)
        if fmin is not None and np.isfinite(fmin) and fmin > 0.0:
            band *= _ramp_up(freqs, fmin, _BAND_TAPER_HZ)
        if fmax is not None and np.isfinite(fmax):
            band *= _ramp_down(freqs, fmax, _BAND_TAPER_HZ)
        filt = filt * band

    filt[0] = 0.0  # kill DC

    # Spiking normalization: the effective spike carries wavelet energy.
    effective = np.fft.irfft(filt * spec_w, n=nt)
    num = np.sum(effective**2) + 1e-12
    den = np.sum(wavelet**2) + 1e-12
    filt = filt / np.sqrt(num / den)

    spec_d = np.fft.rfft(data, axis=-1) * filt
    if t0 is not None and t0 != 0.0:
        spec_d = spec_d * np.exp(-2j * np.pi * freqs * float(t0))
    decon = np.fft.irfft(spec_d, n=nt, axis=-1)

    if return_filter:
        return decon, filt, freqs
    return decon


def wavelet_qc(wavelet: np.ndarray, dt: float) -> dict[str, float]:
    """Scalar QC metrics of a (estimated) source wavelet.

    Parameters
    ----------
    wavelet : np.ndarray
        Wavelet samples, shape ``(nt,)``.
    dt : float
        Sampling interval in seconds.

    Returns
    -------
    dict of str to float
        ``peak_time`` (time of ``max |w|``, s), ``peak_amplitude``
        (signed value there), ``dominant_frequency`` (spectral peak,
        Hz), ``centroid_frequency`` (amplitude-weighted mean frequency,
        Hz), and ``f_low``/``f_high`` (edges of the band where the
        amplitude spectrum exceeds half its peak, i.e. the -6 dB band,
        Hz).
    """
    wavelet = np.asarray(wavelet)
    if wavelet.ndim != 1:
        raise ValueError(f"wavelet must be 1-D, got shape {wavelet.shape}")
    if dt <= 0:
        raise ValueError(f"dt must be > 0, got {dt}")

    ipeak = int(np.argmax(np.abs(wavelet)))
    freqs = np.fft.rfftfreq(wavelet.size, d=dt)
    amp = np.abs(np.fft.rfft(wavelet))
    amp_sum = amp.sum()
    centroid = float(freqs @ amp / amp_sum) if amp_sum > 0 else 0.0
    inband = np.nonzero(amp >= 0.5 * amp.max())[0] if amp.max() > 0 else [0]
    return {
        "peak_time": ipeak * dt,
        "peak_amplitude": float(wavelet[ipeak]),
        "dominant_frequency": float(dominant_frequency(wavelet, dt)),
        "centroid_frequency": centroid,
        "f_low": float(freqs[inband[0]]),
        "f_high": float(freqs[inband[-1]]),
    }


# ---------------------------------------------------------------------------
# Data-domain Wiener update (torch): estimate from an obs/syn pair.
# ---------------------------------------------------------------------------


def estimate_wavelet(
    d_obs: torch.Tensor,
    d_syn: torch.Tensor,
    wavelet: torch.Tensor,
    eps: float = 1e-2,
) -> torch.Tensor:
    r"""Wiener source-signature update.

    Computes, per source, the frequency-domain matching filter
    $A(\omega) = \sum \overline{S} D / (\sum \overline{S} S +
    \mathrm{water\ level})$ — energy aggregated over components and
    receivers — and applies it to the current wavelet: $W' = A \cdot W$.
    Each trace pair is balanced by one common factor (the observed peak
    amplitude), so receivers contribute evenly while the obs/syn
    amplitude ratio — the source strength — is preserved.

    Parameters
    ----------
    d_obs : torch.Tensor
        Observed gathers ``(ncomp, nsrc, nrec, nt)``.
    d_syn : torch.Tensor
        Synthetic gathers, same shape.
    wavelet : torch.Tensor
        Current source wavelets ``(nsrc, nt)``.
    eps : float, optional
        Water level as a fraction of the peak synthetic power spectrum
        per source (default ``1e-2``); the stabilizer is floored at
        1e-16. Damps the filter where the synthetics carry no energy.

    Returns
    -------
    torch.Tensor
        Updated wavelets ``(nsrc, nt)``.

    Raises
    ------
    ValueError
        If the data are not 4-D or every trace pair is dead.
    """
    if d_obs.ndim != 4 or d_syn.ndim != 4:
        raise ValueError(
            f"data must be 4D tensors (ncomp, nsrc, nrec, nt), got {tuple(d_obs.shape)}"
        )

    # One common per-trace factor (observed peak); a pair with a dead
    # trace on either side is dropped from both sums.
    max_obs = torch.amax(torch.abs(d_obs), dim=3, keepdim=True)
    max_syn = torch.amax(torch.abs(d_syn), dim=3, keepdim=True)
    live = (max_obs > 0) & (max_syn > 0)
    scale = torch.where(live, 1.0 / torch.where(live, max_obs, 1.0), 0.0)

    dobs_norm = d_obs * scale
    dsyn_norm = d_syn * scale

    if not bool(live.any()):
        raise ValueError(
            "input data contains only dead traces; cannot perform Wiener filtering"
        )

    # Spectra (ncomp, nsrc, nrec, nf)
    spec_obs = torch.fft.rfft(dobs_norm, dim=-1)
    spec_syn = torch.fft.rfft(dsyn_norm, dim=-1)

    # Cross- and auto-correlation aggregated over components and receivers
    cross_spectrum = torch.sum(spec_syn.conj() * spec_obs, dim=(0, 2))
    power_spectrum = torch.sum(spec_syn.conj() * spec_syn, dim=(0, 2)).real

    # Matching filter A(w) = cross / (auto + water level)
    max_power = torch.max(power_spectrum, dim=1, keepdim=True).values
    stabilizer = max_power * eps
    stabilizer = torch.where(
        stabilizer > 1e-16,
        stabilizer,
        torch.tensor(1e-16, device=d_obs.device),
    )
    match_filter = cross_spectrum / (power_spectrum + stabilizer)

    # Apply to the wavelet in the frequency domain: (nsrc, nf) * (nsrc, nf)
    spec_w = torch.fft.rfft(wavelet, dim=-1)
    spec_new = match_filter * spec_w

    return torch.fft.irfft(spec_new, n=wavelet.shape[-1], dim=-1)


def update_wavelet(
    d_obs: torch.Tensor,
    d_syn: torch.Tensor,
    wavelet: torch.Tensor,
    *,
    stack_all: bool = False,
    stack_percent: float = 1.0,
    taper_percent: float = 0.1,
    eps: float = 1e-2,
) -> torch.Tensor:
    """Full wavelet-update recipe: Wiener + per-shot/stacked finish.

    Per shot (``stack_all=False``): each source keeps its own Wiener
    estimate, cosine-tapered at both ends. Stacked (``stack_all=True``):
    the per-shot estimates are robustly stacked (keeping the
    ``stack_percent`` most coherent), tapered, and repeated for every
    source — one common signature per survey.

    Parameters
    ----------
    d_obs, d_syn : torch.Tensor
        Observed / synthetic gathers ``(ncomp, nsrc, nrec, nt)``.
    wavelet : torch.Tensor
        Current source wavelets ``(nsrc, nt)``.
    stack_all : bool, optional
        Stack the per-shot estimates into one signature (default False).
    stack_percent : float, optional
        Fraction of the most coherent estimates kept in the stack
        (default 1.0 — plain mean).
    taper_percent : float, optional
        Fraction of the trace length cosine-tapered on each side
        (default 0.1).
    eps : float, optional
        Water-level fraction of :func:`estimate_wavelet` (default 1e-2).

    Returns
    -------
    torch.Tensor
        Updated wavelets ``(nsrc, nt)``.
    """
    w_new = estimate_wavelet(d_obs, d_syn, wavelet, eps=eps)
    if stack_all:
        stacked = _stack_traces(w_new, keep_percent=stack_percent)
        stacked = _taper(stacked, percentage=taper_percent)
        w_new = stacked.repeat(wavelet.shape[0], 1)
    else:
        w_new = _taper(w_new, percentage=taper_percent)
    return w_new


def _stack_traces(data: torch.Tensor, keep_percent: float = 1.0) -> torch.Tensor:
    """Robust mean stack of the most coherent traces.

    Correlates each trace with the pilot (mean) stack and averages only
    the top ``keep_percent`` fraction. ``keep_percent >= 1`` is a plain
    mean stack.

    Parameters
    ----------
    data : torch.Tensor
        Traces ``(ntrace, nt)``.
    keep_percent : float, optional
        Fraction of traces retained, in ``(0, 1]``.

    Returns
    -------
    torch.Tensor
        Stacked trace ``(nt,)``.
    """
    ntrace, _ = data.shape
    pilot_stack = torch.mean(data, dim=0)
    if keep_percent >= 1.0:
        return pilot_stack

    # Pearson correlation of each trace against the pilot
    traces_centered = data - torch.mean(data, dim=1, keepdim=True)
    pilot_centered = pilot_stack - torch.mean(pilot_stack)
    trace_norms = torch.norm(traces_centered, dim=1) + 1e-12
    pilot_norm = torch.norm(pilot_centered) + 1e-12
    similarities = torch.matmul(traces_centered, pilot_centered) / (
        trace_norms * pilot_norm
    )

    n_keep = max(1, int(keep_percent * ntrace))
    _, top_indices = torch.topk(similarities, k=n_keep)
    return torch.mean(data[top_indices], dim=0)


def _taper(data: torch.Tensor, percentage: float = 0.1) -> torch.Tensor:
    """Cosine (Hann) taper at both ends of the last axis.

    Parameters
    ----------
    data : torch.Tensor
        Input ``(..., nt)``.
    percentage : float, optional
        Fraction of the length tapered on each side, in ``[0, 0.5]``.

    Returns
    -------
    torch.Tensor
        Tapered data, same shape as ``data``.
    """
    n = data.shape[-1]
    n_taper = int(n * percentage)
    if n_taper == 0:
        return data

    window = torch.hann_window(
        2 * n_taper, periodic=False, dtype=data.dtype, device=data.device
    )
    taper = torch.ones(n, dtype=data.dtype, device=data.device)
    taper[:n_taper] = window[:n_taper]
    taper[-n_taper:] = window[n_taper:]
    return data * taper
