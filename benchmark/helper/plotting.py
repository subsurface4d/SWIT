"""Shared plotting utilities for the SWIT benchmark notebooks.

Matplotlib + numpy only, so the helpers can be imported from any benchmark
without pulling in a propagator or a torch runtime.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np


def plot_compare(
    title,
    numerical,
    analytical,
    comps,
    t,
    offsets,
    labels=("Numerical", "Analytical"),
):
    """Overlay a numerical gather on its analytical reference, trace by trace.

    Parameters
    ----------
    title : str
        Figure title.
    numerical : array_like
        Numerically simulated waveforms, shape ``(ncomp, nrec, nt)``.
    analytical : array_like
        Closed-form reference waveforms, same shape as ``numerical``.
    comps : sequence of str
        Component names, one per row of the arrays (row labels).
    t : array_like
        Time axis in seconds, length ``nt``.
    offsets : array_like
        Source-receiver offset in meters of each receiver (column titles).
    labels : (str, str), optional
        Legend labels for the numerical and the analytical curve.

    Returns
    -------
    matplotlib.figure.Figure
        The figure, so callers can save or further annotate it.
    """
    numerical = np.asarray(numerical)
    analytical = np.asarray(analytical)
    nrec = numerical.shape[1]
    ncomp = len(comps)

    fig, axes = plt.subplots(ncomp, nrec, figsize=(4.5 * nrec, 3 * ncomp), sharex=True, squeeze=False, dpi=150,)

    for c in range(ncomp):
        for i in range(nrec):
            ax = axes[c][i]
            a, b = numerical[c, i], analytical[c, i]
            ax.plot(t, b, "k", lw=2.0, label=labels[1])
            ax.plot(t, a, "r--", lw=1.0, label=labels[0])
            ax.set_xlim(t[0], t[-1])
            ax.grid(True, which="major", linestyle="--", linewidth=0.6, color="gray", alpha=0.5)
            ax.tick_params(direction="in", top=True, right=True, labelsize=8)

            if c == 0:
                ax.set_title(f"r = {offsets[i]:.0f} m", fontsize=11, fontweight="bold")

            if i == 0:
                ax.set_ylabel(comps[c], fontsize=9)

            if c == 0 and i == 0:
                ax.legend(fontsize=8, loc="lower right", frameon=True, edgecolor="0.8")

    for i in range(nrec):
        axes[-1][i].set_xlabel("Time (s)", fontsize=10)

    fig.suptitle(title, fontsize=14)
    fig.tight_layout(rect=[0, 0, 1, 0.97])

    plt.show()

    return fig


def plot_fields(
    fields,
    titles,
    dh,
    *,
    suptitle=None,
    cmaps=None,
    units=None,
    row_label=None,
):
    """Show one or more 2-D model fields side by side, in physical coordinates.

    Parameters
    ----------
    fields : sequence of array_like
        Model fields, each of shape ``(nz, nx)``.
    titles : sequence of str
        One title per field.
    dh : float or (float, float)
        Grid spacing in metres — a scalar for an isotropic grid, or
        ``(dz, dx)``.
    suptitle : str, optional
        Figure title.
    cmaps : sequence of str, optional
        One colormap per field (default ``"viridis"`` throughout).
    units : sequence of str, optional
        One colorbar label per field.
    row_label : str, optional
        Label drawn on the y-axis of the leftmost panel instead of "z (m)".

    Returns
    -------
    matplotlib.figure.Figure
    """
    fields = [np.asarray(f) for f in fields]
    n = len(fields)
    dz, dx = (dh, dh) if np.isscalar(dh) else dh
    cmaps = ["viridis"] * n if cmaps is None else list(cmaps)
    units = [""] * n if units is None else list(units)

    nz, nx = fields[0].shape
    extent = [0.0, (nx - 1) * dx, (nz - 1) * dz, 0.0]
    aspect_w = 3.6 * n
    aspect_h = 3.4 * (nz * dz) / (nx * dx) + 0.9

    fig, axes = plt.subplots(1, n, figsize=(aspect_w, aspect_h), squeeze=False, dpi=150)
    for c, (f, title, cmap, unit) in enumerate(zip(fields, titles, cmaps, units)):
        ax = axes[0][c]
        im = ax.imshow(f, extent=extent, cmap=cmap, aspect="equal",
                       interpolation="nearest")
        ax.set_title(title, fontsize=10, fontweight="bold")
        ax.set_xlabel("x (m)", fontsize=9)
        ax.set_ylabel((row_label or "z (m)") if c == 0 else "", fontsize=9)
        ax.tick_params(direction="in", top=True, right=True, labelsize=8)
        cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
        cb.ax.tick_params(labelsize=7)
        if unit:
            cb.set_label(unit, fontsize=8)

    if suptitle:
        fig.suptitle(suptitle, fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.94 if suptitle else 1.0])
    plt.show()
    return fig


def plot_gather_triptych(
    a,
    b,
    t,
    x,
    comps,
    *,
    labels=("A", "B"),
    suptitle=None,
    pclip=99.0,
    cmap="RdBu_r",
    resid_gain=1.0,
):
    """Compare two shot gathers panel by panel: ``A``, ``B``, and ``A - B``.

    One row per recorded component, three columns. All three panels of a row
    share the colour limits, taken from the ``pclip`` percentile of the
    *reference* gather ``b``, so the residual panel is readable on the same
    scale as the data rather than auto-stretched.

    Parameters
    ----------
    a, b : array_like
        Gathers of shape ``(ncomp, nrec, nt)``. ``b`` is the reference.
    t : array_like
        Time axis in seconds, length ``nt``.
    x : array_like
        Receiver coordinate (m) of each trace, length ``nrec``.
    comps : sequence of str
        Component names, one per row.
    labels : (str, str), optional
        Panel labels for ``a`` and ``b``.
    suptitle : str, optional
        Figure title.
    pclip : float, optional
        Percentile of ``|b|`` used for the symmetric colour limits.
    cmap : str, optional
        Diverging colormap (amplitude carries polarity).
    resid_gain : float, optional
        Multiply the residual panel by this before display, so a small
        difference is visible on the data colour scale. The gain is stated in
        the panel title; the reported relative L2 is always ungained.

    Returns
    -------
    matplotlib.figure.Figure
    """
    a = np.asarray(a)
    b = np.asarray(b)
    t = np.asarray(t)
    x = np.asarray(x)
    ncomp = len(comps)
    extent = [x[0], x[-1], t[-1], t[0]]

    fig, axes = plt.subplots(ncomp, 3, figsize=(12.0, 3.4 * ncomp),
                             squeeze=False, dpi=150)
    for r, comp in enumerate(comps):
        lim = np.percentile(np.abs(b[r]), pclip)
        lim = lim if lim > 0 else 1.0
        rms = np.linalg.norm(a[r] - b[r]) / max(np.linalg.norm(b[r]), 1e-300)
        gain = f"  x{resid_gain:g}" if resid_gain != 1.0 else ""
        panels = (
            (a[r], labels[0]),
            (b[r], f"{labels[1]}  (reference)"),
            (resid_gain * (a[r] - b[r]),
             f"{labels[0]} - {labels[1]}{gain}   (rel. L2 = {rms:.2%})"),
        )
        for c, (d, title) in enumerate(panels):
            ax = axes[r][c]
            ax.imshow(d.T, extent=extent, cmap=cmap, vmin=-lim, vmax=lim,
                      aspect="auto", interpolation="nearest")
            ax.set_title(f"{comp} — {title}" if ncomp > 1 else title,
                         fontsize=9, fontweight="bold")
            ax.set_xlabel("receiver x (m)", fontsize=9)
            ax.set_ylabel("t (s)" if c == 0 else "", fontsize=9)
            ax.tick_params(direction="in", top=True, right=True, labelsize=8)

    if suptitle:
        fig.suptitle(suptitle, fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.95 if suptitle else 1.0])
    plt.show()
    return fig
