"""f-k transform, velocity-fan filtering, and wavefield separations.

FFT sign and quadrant conventions (the up/down separation depends
on them):

- forward transform is ``fftshift(fft2(data))`` on ``(nx, nt)`` arrays,
  axes returned as centered ``fftshift(fftfreq(...))`` wavenumber /
  frequency vectors;
- before masking, the spectrum is flipped along the wavenumber axis
  (uniform positive direction left to right) and flipped back
  after, so apparent velocity is ``v = f / k`` on the flipped grid;
- the fan mask zeroes (or keeps) ``vmin <= f/k <= vmax``; ``k = 0``
  columns map to ``v = inf`` (never inside a finite fan).

Mask smoothing (Gaussian / uniform, reflect boundary) is provided by
the numpy filters in ``swit.signals._ndimage``.

An event whose arrival time increases with trace index (downgoing in a
VSP-style gather, positive apparent velocity) is extracted by the
positive fan — see :func:`separate_up_down`.
"""

from __future__ import annotations

import numpy as np

from swit.signals._ndimage import gaussian_smooth, uniform_smooth

__all__ = [
    "fk_filter",
    "fk_forward",
    "fk_inverse",
    "separate_down_p",
    "separate_p_s",
    "separate_up_down",
]


def fk_forward(
    data: np.ndarray,
    dt: float,
    dx: float,
    new_shape: tuple[int, int] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Forward 2-D Fourier (f-k) transform of a gather.

    Parameters
    ----------
    data : np.ndarray
        2-D gather of shape (nx, nt) — space first, time last.
    dt : float
        Time sampling interval in seconds.
    dx : float
        Trace spacing in meters.
    new_shape : tuple of int, optional
        Zero-padded FFT shape ``(nk, nf)`` (default: input shape).

    Returns
    -------
    fk_data : np.ndarray
        Centered complex f-k spectrum, shape ``new_shape``
        (``fftshift(fft2(data))``).
    k_axis : np.ndarray
        Centered wavenumber axis in 1/m (negative to positive).
    f_axis : np.ndarray
        Centered frequency axis in Hz (negative to positive).

    Raises
    ------
    ValueError
        If ``data`` is not 2-D.
    """
    if data.ndim != 2:
        raise ValueError("Input data must be a 2D array")

    if new_shape is None:
        new_shape = data.shape

    fk_data = np.fft.fftshift(np.fft.fft2(data, s=new_shape))

    n_trace, npts = new_shape[0], new_shape[1]
    k_axis = np.fft.fftshift(np.fft.fftfreq(n_trace, dx))
    f_axis = np.fft.fftshift(np.fft.fftfreq(npts, dt))

    return fk_data, k_axis, f_axis


def fk_inverse(
    fk_data: np.ndarray, new_shape: tuple[int, int] | None = None
) -> np.ndarray:
    """Inverse 2-D Fourier transform of a centered f-k spectrum.

    Parameters
    ----------
    fk_data : np.ndarray
        Centered f-k spectrum, shape (nk, nf), as produced by
        :func:`fk_forward`.
    new_shape : tuple of int, optional
        Shape ``(nx, nt)`` to crop the output to (default: no crop) —
        the inverse of ``fk_forward`` zero padding.

    Returns
    -------
    np.ndarray
        Complex space-time data, shape ``new_shape``; take ``.real``
        for real input data.

    Raises
    ------
    ValueError
        If ``fk_data`` is not 2-D.
    """
    if fk_data.ndim != 2:
        raise ValueError("Input data must be a 2D array")

    if new_shape is None:
        new_shape = fk_data.shape

    data = np.fft.ifft2(np.fft.ifftshift(fk_data))
    return data[: new_shape[0], : new_shape[1]]


def fk_filter(
    data: np.ndarray,
    dt: float,
    dx: float,
    vmin: float,
    vmax: float,
    mode: str = "eliminate",
    pad_x: int = 1,
    pad_t: int = 1,
    smooth: str = "no",
    gaussian_sigma: float = 1.0,
    uniform_size: int = 1,
) -> np.ndarray:
    """Apparent-velocity fan filter in the f-k domain.

    Builds a 0/1 mask over the fan ``vmin <= f/k <= vmax`` (on the
    k-flipped grid), optionally smooths it, applies it
    multiplicatively, and inverse transforms. Signed velocities select
    quadrants: a positive fan keeps events dipping toward increasing
    trace index.

    Parameters
    ----------
    data : np.ndarray
        2-D gather, shape (nx, nt).
    dt : float
        Time sampling interval in seconds.
    dx : float
        Trace spacing in meters.
    vmin, vmax : float
        Apparent-velocity fan bounds in m/s (signed; ``vmin < vmax``).
    mode : str, optional
        'eliminate' removes the fan (default), 'extract' keeps only it.
    pad_x, pad_t : int, optional
        Integer FFT padding factors along space/time (default 1).
    smooth : str, optional
        Mask smoothing: 'no' (default), 'gaussian', or 'uniform'.
    gaussian_sigma : float, optional
        Sigma (in f-k samples) for Gaussian mask smoothing (default 1).
    uniform_size : int, optional
        Window (in f-k samples) for uniform mask smoothing (default 1).

    Returns
    -------
    np.ndarray
        Filtered real gather, shape (nx, nt).

    Raises
    ------
    ValueError
        For an unknown ``smooth`` or ``mode`` option.
    """
    raw_shape = data.shape
    new_shape = (pad_x * data.shape[0], pad_t * data.shape[1])
    fk_data, k_axis, f_axis = fk_forward(data, dt, dx, new_shape)

    # Uniform positive direction L to R (quadrant convention).
    fk_data = np.flip(fk_data, axis=0)

    v_filter = np.ones_like(fk_data.real)
    f_grid, k_grid = np.meshgrid(f_axis, k_axis, indexing="xy")

    with np.errstate(divide="ignore", invalid="ignore"):
        v = f_grid / k_grid
        v[k_grid == 0] = np.inf
    v_filter[(v >= vmin) & (v <= vmax)] = 0

    if smooth == "gaussian":
        v_filter = gaussian_smooth(v_filter, gaussian_sigma)
    elif smooth == "uniform":
        v_filter = uniform_smooth(v_filter, uniform_size)
    elif smooth == "no":
        pass
    else:
        raise ValueError("Invalid smooth. Must be 'no', 'gaussian', or 'uniform'.")

    if mode == "eliminate":
        fk_data *= v_filter
    elif mode == "extract":
        fk_data *= 1 - v_filter
    else:
        raise ValueError("Invalid mode. Must be 'eliminate' or 'extract'.")

    fk_data = np.flip(fk_data, axis=0)
    return fk_inverse(fk_data, raw_shape).real


def separate_up_down(
    data: np.ndarray,
    dt: float,
    dx: float,
    vmin: float = 200.0,
    vmax: float = 9000.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Separate up- and down-going waves by f-k fan extraction.

    The downgoing field is the
    positive-velocity fan ``[vmin, vmax]`` (arrival time increasing
    with trace index), the upgoing field the mirrored negative fan
    ``[-vmax, -vmin]``; both use 5x FFT padding and Gaussian mask
    smoothing with sigma 11.

    Parameters
    ----------
    data : np.ndarray
        2-D gather, shape (nx, nt) — e.g. depth-ordered VSP traces.
    dt : float
        Time sampling interval in seconds.
    dx : float
        Trace spacing in meters.
    vmin, vmax : float, optional
        Apparent-velocity band in m/s (defaults 200 and 9000).

    Returns
    -------
    data_up : np.ndarray
        Upgoing wavefield, shape (nx, nt).
    data_dw : np.ndarray
        Downgoing wavefield, shape (nx, nt).
    """
    data_dw = fk_filter(
        data,
        dt,
        dx,
        vmin,
        vmax,
        mode="extract",
        pad_x=5,
        pad_t=5,
        smooth="gaussian",
        gaussian_sigma=11,
    )
    data_up = fk_filter(
        data,
        dt,
        dx,
        -vmax,
        -vmin,
        mode="extract",
        pad_x=5,
        pad_t=5,
        smooth="gaussian",
        gaussian_sigma=11,
    )
    return data_up, data_dw


def separate_p_s(
    data: np.ndarray, dt: float, dx: float, vmin: float
) -> tuple[np.ndarray, np.ndarray]:
    """Separate P and S waves by apparent velocity.

    The P estimate eliminates the slow fan ``[-vmin, vmin]``; the S
    estimate extracts it. The two outputs are exact complements
    (``p + s == data`` up to FFT round-off) since they share one mask.

    Parameters
    ----------
    data : np.ndarray
        2-D gather, shape (nx, nt).
    dt : float
        Time sampling interval in seconds.
    dx : float
        Trace spacing in meters.
    vmin : float
        Velocity threshold in m/s between the slow (S) and fast (P)
        bands.

    Returns
    -------
    data_p : np.ndarray
        P-wave estimate (fast apparent velocities), shape (nx, nt).
    data_s : np.ndarray
        S-wave estimate (slow apparent velocities), shape (nx, nt).
    """
    data_p = fk_filter(
        data,
        dt,
        dx,
        -vmin,
        vmin,
        mode="eliminate",
        pad_x=5,
        pad_t=5,
        smooth="gaussian",
        gaussian_sigma=11,
    )
    data_s = fk_filter(
        data,
        dt,
        dx,
        -vmin,
        vmin,
        mode="extract",
        pad_x=5,
        pad_t=5,
        smooth="gaussian",
        gaussian_sigma=11,
    )
    return data_p, data_s


def separate_down_p(data: np.ndarray, dt: float, dx: float, vmin: float) -> np.ndarray:
    """Extract the downgoing P field by cascaded fans.

    First extract the downgoing
    band (200-9000 m/s), then eliminate energy slower than ``vmin``;
    both stages use 3x padding and Gaussian sigma 11.

    Parameters
    ----------
    data : np.ndarray
        2-D gather, shape (nx, nt).
    dt : float
        Time sampling interval in seconds.
    dx : float
        Trace spacing in meters.
    vmin : float
        Velocity threshold in m/s; slower energy is removed.

    Returns
    -------
    np.ndarray
        Downgoing P-wave estimate, shape (nx, nt).
    """
    data_dw = fk_filter(
        data,
        dt,
        dx,
        200,
        9000,
        mode="extract",
        pad_x=3,
        pad_t=3,
        smooth="gaussian",
        gaussian_sigma=11,
    )
    return fk_filter(
        data_dw,
        dt,
        dx,
        -vmin,
        vmin,
        mode="eliminate",
        pad_x=3,
        pad_t=3,
        smooth="gaussian",
        gaussian_sigma=11,
    )
