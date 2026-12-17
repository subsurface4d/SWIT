"""First-break picks, mutes, tapers, and trace-weight design.

The design half of the *design-in-numpy → apply-in-torch* pipeline:
every function returns a plain float ndarray of multiplicative weights in
``[0, 1]`` which the workflow factory hands to the torch ``Diagonal`` /
``TraceWeighter`` preprocessors. Nothing here touches torch.

Shape conventions
-----------------
Gathers are ``(nsrc, nrec, nt)`` with time last; per-trace quantities
(picks, offsets, receiver masks) are ``(nsrc, nrec)``;
:func:`build_trace_weights` returns ``(nsrc, nrec)`` or
``(nsrc, nrec, nt)``.

Taper geometry: masks are 1 on a flat
window ``[t_min, t_max)`` and roll off with a raised-cosine ramp of
duration ``taper_win`` *outside* the window on each side, so the window
boundary samples themselves keep full amplitude.
"""

from __future__ import annotations

import numpy as np

from swit.signals._ndimage import median_smooth

__all__ = [
    "build_trace_weights",
    "design_taper",
    "mute_above",
    "mute_below",
    "mute_offset",
    "mute_time_window",
    "pick_first_breaks",
]


def pick_first_breaks(
    data: np.ndarray, dt: float, threshold: float = 0.1, smooth: int = 11
) -> np.ndarray:
    """Pick first-arrival times by amplitude threshold.

    Traces are normalized to unit peak absolute amplitude, the first sample
    whose absolute amplitude exceeds ``threshold`` is taken, and the picks are
    median-smoothed along the receiver axis. Traces that never exceed
    the threshold pick t=0.

    Parameters
    ----------
    data : np.ndarray
        Gather(s) of shape (..., nrec, nt) — at least 2-D, time last.
    dt : float
        Sampling interval in seconds.
    threshold : float, optional
        Fraction (0-1) of each trace's peak absolute amplitude (default 0.1).
    smooth : int, optional
        Median-filter window (in traces) applied to the picks along the
        receiver axis (default 11; <=1 disables).

    Returns
    -------
    np.ndarray
        Picked times in seconds, shape ``data.shape[:-1]``.

    Examples
    --------
    >>> gather = np.zeros((4, 100)); gather[:, 30:] = 1.0
    >>> picks = pick_first_breaks(gather, dt=0.002, smooth=3)
    >>> np.allclose(picks, 30 * 0.002)
    True
    """
    data = np.asarray(data)
    if data.ndim < 2:
        raise ValueError("data must be at least 2-D: (..., nrec, nt).")

    peak = np.amax(np.abs(data), axis=-1, keepdims=True)
    peak = np.where(peak == 0, 1.0, peak)
    normed = np.abs(data / peak)

    picks = np.argmax(normed > threshold, axis=-1)
    if smooth > 1:
        picks = median_smooth(picks, smooth, axis=-1)
    return picks * dt


def design_taper(t: np.ndarray, t_min, t_max, taper_win: float = 0.15) -> np.ndarray:
    """Cosine-tapered window mask(s) on a time axis.

    The mask is 1 on ``[t_min, t_max)``, rises from
    0 with a raised-cosine ramp of duration ``taper_win`` ending at
    ``t_min``, and falls back to 0 over ``taper_win`` starting at
    ``t_max``. Window times are clamped to ``[0, t[-1]]`` and rounded to
    the sample grid. (A percentage edge taper of fraction ``p`` is
    ``design_taper(t, p*T, (1-p)*T, taper_win=p*T)`` for duration ``T``.)

    Parameters
    ----------
    t : np.ndarray
        Uniformly sampled time vector, shape (nt,), in seconds.
    t_min, t_max : float or np.ndarray
        Start/end of the flat (all-pass) window in seconds; scalars or
        1-D arrays of a common per-trace length.
    taper_win : float, optional
        Ramp duration in seconds on each side (default 0.15).

    Returns
    -------
    np.ndarray
        Mask values in ``[0, 1]``: shape (nt,) for scalar windows, else
        (ntrace, nt).

    Raises
    ------
    ValueError
        If ``t_min > t_max`` for any trace.
    """
    t = np.asarray(t)
    scalar_window = np.ndim(t_min) == 0 and np.ndim(t_max) == 0
    t_min_all, t_max_all = np.broadcast_arrays(
        np.atleast_1d(np.asarray(t_min, dtype=float)),
        np.atleast_1d(np.asarray(t_max, dtype=float)),
    )
    if t_min_all.ndim != 1:
        raise ValueError("t_min and t_max must be scalars or 1-D arrays.")

    dt = t[1] - t[0]
    nt = len(t)
    ntrace = len(t_max_all)
    taper_all = np.zeros((ntrace, nt))

    for itrace in range(ntrace):
        tmin = t_min_all[itrace]
        tmax = t_max_all[itrace]
        if tmin > tmax:
            raise ValueError("t_min must be less than t_max.")
        if tmin > t[-1] or tmax < 0.0:
            continue  # window outside the record: the trace passes nothing
        tmin = max(tmin, 0.0)
        tmax = min(tmax, t[-1])

        itmin = int(np.round(tmin / dt))
        itmax = int(np.round(tmax / dt))
        length = int(np.round(taper_win / dt))

        taper = np.zeros(nt)
        win = 0.5 - 0.5 * np.cos(np.linspace(0, np.pi, length))

        left_start = max(itmin - length, 0)
        left_end = itmin
        if left_end > left_start:
            taper[left_start:left_end] = win[-(left_end - left_start) :]

        taper[itmin:itmax] = 1.0

        right_start = itmax
        right_end = min(itmax + length, nt)
        if right_end > right_start:
            taper[right_start:right_end] = 1 - win[: right_end - right_start]

        taper_all[itrace, :] = taper

    return taper_all[0] if scalar_window else taper_all


def mute_above(
    picks: np.ndarray, dt: float, nt: int, taper_win: float = 0.15
) -> np.ndarray:
    """Mask muting everything *above* (earlier than) the pick times.

    The mask is 0 well before each pick, ramps up over ``taper_win``
    ending exactly at the pick sample, and is 1 from the pick onward —
    the standard first-break mute that removes pre-arrival noise.

    Parameters
    ----------
    picks : np.ndarray
        Pick times in seconds, shape (...) — typically (nsrc, nrec).
    dt : float
        Sampling interval in seconds.
    nt : int
        Number of time samples of the target gather.
    taper_win : float, optional
        Raised-cosine ramp duration in seconds (default 0.15).

    Returns
    -------
    np.ndarray
        Weights in ``[0, 1]``, shape ``picks.shape + (nt,)``.
    """
    picks = np.asarray(picks, dtype=float)
    t = np.arange(nt) * dt
    flat = np.atleast_1d(picks).ravel()
    mask = design_taper(t, flat, np.full(flat.shape, t[-1]), taper_win)
    return mask.reshape((*picks.shape, nt))


def mute_below(
    picks: np.ndarray, dt: float, nt: int, taper_win: float = 0.15
) -> np.ndarray:
    """Mask muting everything *below* (later than) the pick times.

    The mask is 1 up to and including each pick sample, then rolls off
    to 0 over ``taper_win`` — e.g. to keep only early arrivals.

    Parameters
    ----------
    picks : np.ndarray
        Pick times in seconds, shape (...) — typically (nsrc, nrec).
    dt : float
        Sampling interval in seconds.
    nt : int
        Number of time samples of the target gather.
    taper_win : float, optional
        Raised-cosine ramp duration in seconds (default 0.15).

    Returns
    -------
    np.ndarray
        Weights in ``[0, 1]``, shape ``picks.shape + (nt,)``.
    """
    picks = np.asarray(picks, dtype=float)
    t = np.arange(nt) * dt
    flat = np.atleast_1d(picks).ravel()
    mask = design_taper(t, np.zeros(flat.shape), flat, taper_win)
    return mask.reshape((*picks.shape, nt))


def mute_offset(
    offsets: np.ndarray,
    min_offset: float | None = None,
    max_offset: float | None = None,
    taper: float = 0.0,
) -> np.ndarray:
    """Per-trace weights keeping absolute offset in ``[min_offset, max_offset]``.

    Weights are 1 inside the band, roll off with a raised cosine over
    the ``taper`` distance outside each active bound, and are 0 beyond.

    Parameters
    ----------
    offsets : np.ndarray
        Signed source-receiver offsets in meters, any shape — typically
        (nsrc, nrec). The absolute value is compared to the bounds.
    min_offset : float, optional
        Near-offset limit in meters (None disables the near mute).
    max_offset : float, optional
        Far-offset limit in meters (None disables the far mute).
    taper : float, optional
        Cosine roll-off width in meters outside each bound (default 0.0
        — hard mute).

    Returns
    -------
    np.ndarray
        Weights in ``[0, 1]``, same shape as ``offsets``.
    """
    aoff = np.abs(np.asarray(offsets, dtype=float))
    w = np.ones_like(aoff)

    if min_offset is not None:
        if taper > 0:
            x = np.clip((aoff - (min_offset - taper)) / taper, 0.0, 1.0)
            w *= 0.5 - 0.5 * np.cos(np.pi * x)
        else:
            w *= (aoff >= min_offset).astype(float)
    if max_offset is not None:
        if taper > 0:
            x = np.clip((aoff - max_offset) / taper, 0.0, 1.0)
            w *= 0.5 + 0.5 * np.cos(np.pi * x)
        else:
            w *= (aoff <= max_offset).astype(float)
    return w


def mute_time_window(t0, t1, dt: float, nt: int, taper_win: float = 0.15) -> np.ndarray:
    """Mask muting the time window ``[t0, t1]`` (tapered complement).

    The complement of :func:`design_taper`: weights are 0 inside the
    window and ramp back to 1 over ``taper_win`` outside it.

    Parameters
    ----------
    t0, t1 : float or np.ndarray
        Window start/end in seconds; scalars or per-trace 1-D arrays.
    dt : float
        Sampling interval in seconds.
    nt : int
        Number of time samples.
    taper_win : float, optional
        Raised-cosine ramp duration in seconds (default 0.15).

    Returns
    -------
    np.ndarray
        Weights in ``[0, 1]``, shape (nt,) or (ntrace, nt).
    """
    t = np.arange(nt) * dt
    return 1.0 - design_taper(t, t0, t1, taper_win)


def build_trace_weights(
    rec_mask: np.ndarray | None = None,
    offsets: np.ndarray | None = None,
    *,
    min_offset: float | None = None,
    max_offset: float | None = None,
    offset_taper: float = 0.0,
    picks: np.ndarray | None = None,
    pick_mute: str = "above",
    time_window: tuple | None = None,
    time_window_mute: bool = False,
    nt: int | None = None,
    dt: float | None = None,
    taper_win: float = 0.15,
) -> np.ndarray:
    """Combine mute/weight components into one trace-weight array.

    This is the single array handed to the torch ``Diagonal`` /
    ``TraceWeighter`` preprocessor (design→apply pipeline). All
    provided components are multiplied together.

    Parameters
    ----------
    rec_mask : np.ndarray, optional
        Live-trace mask, shape (nsrc, nrec); bool or 0/1 float.
    offsets : np.ndarray, optional
        Signed offsets in meters, shape (nsrc, nrec); combined with
        ``min_offset`` / ``max_offset`` / ``offset_taper`` via
        :func:`mute_offset`.
    min_offset, max_offset : float, optional
        Offset band limits in meters (see :func:`mute_offset`).
    offset_taper : float, optional
        Offset roll-off width in meters (default 0.0).
    picks : np.ndarray, optional
        First-break times in seconds, shape (nsrc, nrec). Adds a
        time-dependent component via :func:`mute_above` (``pick_mute
        = 'above'``, default) or :func:`mute_below`.
    pick_mute : str, optional
        Which side of the picks to mute: 'above' or 'below'.
    time_window : tuple of float, optional
        ``(t0, t1)`` in seconds. By default the window is *kept* (all
        else muted); with ``time_window_mute=True`` it is muted instead.
    time_window_mute : bool, optional
        Mute (True) rather than keep (False, default) ``time_window``.
    nt : int, optional
        Number of time samples — required with ``picks``/``time_window``.
    dt : float, optional
        Sampling interval in seconds — required with ``picks`` /
        ``time_window``.
    taper_win : float, optional
        Ramp duration in seconds for the time-dependent masks
        (default 0.15).

    Returns
    -------
    np.ndarray
        Float weights in ``[0, 1]``: shape (nsrc, nrec) when no
        time-dependent component is requested, else (nsrc, nrec, nt).

    Raises
    ------
    ValueError
        If no component is given, shapes disagree, ``pick_mute`` is
        unknown, or ``nt``/``dt`` are missing for time-dependent parts.

    Examples
    --------
    >>> mask = np.ones((2, 3)); mask[0, 2] = 0.0
    >>> w = build_trace_weights(rec_mask=mask)
    >>> w.shape
    (2, 3)
    """
    per_trace: list[np.ndarray] = []
    shape: tuple | None = None

    def _check(arr: np.ndarray, name: str) -> np.ndarray:
        nonlocal shape
        arr = np.asarray(arr)
        if arr.ndim != 2:
            raise ValueError(f"{name} must be 2-D (nsrc, nrec), got {arr.shape}.")
        if shape is None:
            shape = arr.shape
        elif arr.shape != shape:
            raise ValueError(f"{name} shape {arr.shape} does not match {shape}.")
        return arr

    if rec_mask is not None:
        per_trace.append(_check(rec_mask, "rec_mask").astype(float))
    if offsets is not None:
        offs = _check(offsets, "offsets")
        per_trace.append(mute_offset(offs, min_offset, max_offset, taper=offset_taper))

    time_dependent = picks is not None or time_window is not None
    if time_dependent and (nt is None or dt is None):
        raise ValueError("picks/time_window components require nt and dt.")
    if not per_trace and not time_dependent:
        raise ValueError("provide at least one weight component.")

    time_parts: list[np.ndarray] = []
    if picks is not None:
        pk = _check(picks, "picks")
        if pick_mute == "above":
            time_parts.append(mute_above(pk, dt, nt, taper_win))
        elif pick_mute == "below":
            time_parts.append(mute_below(pk, dt, nt, taper_win))
        else:
            raise ValueError("pick_mute must be 'above' or 'below'.")
    if time_window is not None:
        t0, t1 = time_window
        win = mute_time_window(t0, t1, dt, nt, taper_win)
        if not time_window_mute:
            win = 1.0 - win
        time_parts.append(win)  # (nt,) or already (nsrc, nrec, nt)

    if shape is None:  # only a scalar time window was given
        raise ValueError(
            "time_window alone cannot define (nsrc, nrec); pass rec_mask, "
            "offsets, or picks as well."
        )

    weights = np.ones(shape)
    for part in per_trace:
        weights = weights * part

    if not time_parts:
        return weights

    out = np.ones((*shape, int(nt))) * weights[..., None]
    for part in time_parts:
        out = out * part  # broadcasts (nt,) or (nsrc, nrec, nt)
    return out
