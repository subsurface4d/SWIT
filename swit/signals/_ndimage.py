"""Private numpy replicas of ``scipy.ndimage`` filters.

These helpers reproduce ``scipy.ndimage`` ``median_filter`` /
``gaussian_filter`` / ``uniform_filter`` (all with the default
``mode='reflect'`` boundary, i.e. half-sample symmetric — ``np.pad``'s
``'symmetric'``) with numpy only, so
the whole mask/f-k design path stays importable without scipy and testable
in minimal environments. Conventions matched:

- window placement for even sizes is left-heavy (offsets
  ``-(size//2) .. size - size//2 - 1``), as in ``scipy.ndimage``;
- ``median`` uses rank ``size//2`` (scipy's ``median_filter`` ==
  ``rank_filter(rank=size//2)``), identical to the true median for odd
  sizes;
- the Gaussian kernel is truncated at ``radius = int(truncate*sigma+0.5)``
  and normalized to unit sum (scipy default ``truncate=4.0``).
"""

from __future__ import annotations

import numpy as np

__all__: list[str] = []  # private module — no public surface


def _correlate1d(x: np.ndarray, w: np.ndarray, axis: int, left: int) -> np.ndarray:
    """Correlate ``x`` with taps ``w`` along ``axis``, reflect boundary.

    ``left`` is the number of taps before the window origin, so
    ``out[i] = sum_j w[j] * x[i + j - left]`` with half-sample symmetric
    padding (scipy.ndimage ``mode='reflect'``).
    """
    x = np.moveaxis(np.asarray(x), axis, -1)
    n = x.shape[-1]
    right = len(w) - left - 1
    pad = [(0, 0)] * (x.ndim - 1) + [(left, right)]
    xp = np.pad(x, pad, mode="symmetric")
    out = np.zeros(x.shape, dtype=np.result_type(x, np.asarray(w)))
    for j, wj in enumerate(w):
        out += wj * xp[..., j : j + n]
    return np.moveaxis(out, -1, axis)


def gaussian_smooth(x: np.ndarray, sigma: float, truncate: float = 4.0) -> np.ndarray:
    """Gaussian smoothing over *all* axes (scipy ``gaussian_filter`` twin)."""
    x = np.asarray(x, dtype=float)
    if sigma <= 0:
        return x.copy()
    radius = int(truncate * float(sigma) + 0.5)
    k = np.arange(-radius, radius + 1)
    w = np.exp(-0.5 * k**2 / float(sigma) ** 2)
    w /= w.sum()
    out = x
    for ax in range(x.ndim):
        out = _correlate1d(out, w, ax, left=radius)
    return out


def uniform_smooth(x: np.ndarray, size: int) -> np.ndarray:
    """Moving-average smoothing over *all* axes (scipy ``uniform_filter``)."""
    x = np.asarray(x, dtype=float)
    size = int(size)
    if size <= 1:
        return x.copy()
    w = np.full(size, 1.0 / size)
    out = x
    for ax in range(x.ndim):
        out = _correlate1d(out, w, ax, left=size // 2)
    return out


def median_smooth(x: np.ndarray, size: int, axis: int = -1) -> np.ndarray:
    """Median smoothing along one axis (scipy 1-D ``median_filter`` twin)."""
    x = np.asarray(x)
    size = int(size)
    if size <= 1 or x.shape[axis] == 0:
        return x.copy()
    xm = np.moveaxis(x, axis, -1)
    n = xm.shape[-1]
    left = size // 2
    right = size - left - 1
    pad = [(0, 0)] * (xm.ndim - 1) + [(left, right)]
    xp = np.pad(xm, pad, mode="symmetric")
    win = np.lib.stride_tricks.sliding_window_view(xp, size, axis=-1)
    out = np.partition(win, size // 2, axis=-1)[..., size // 2]
    return np.moveaxis(out[..., :n], -1, axis)
