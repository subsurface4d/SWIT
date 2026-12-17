"""Fiber-cable geometry helpers (private).

Numerical utilities (arc-length measurement, curve interpolation,
tangent vectors, and duplicate-point handling) used by
:class:`~swit.physics.fibercable.geometry.FiberCableGeometry`. Pure numpy;
the numerics are validated by regression tests — do not modify without
re-baselining.
"""

from __future__ import annotations

import numpy as np


def chord_lengths(p: np.ndarray) -> np.ndarray:
    """Per-segment chord lengths of a polyline.

    Parameters
    ----------
    p : np.ndarray
        Polyline vertices, shape (npts, ndim).

    Returns
    -------
    np.ndarray
        Euclidean length of each segment, shape (npts - 1,).
    """
    return np.sqrt(np.sum(np.diff(p, axis=0) ** 2, axis=1))


def get_length(traj: np.ndarray) -> float:
    """Total polyline (chord) length of the cable trajectory.

    Parameters
    ----------
    traj : np.ndarray
        Trajectory of the cable, shape (npts, 3).

    Returns
    -------
    float
        Length of the cable.

    Raises
    ------
    ValueError
        If ``traj`` is not (npts >= 2, 3).
    """
    if traj.shape[1] != 3 or traj.shape[0] < 2:
        raise ValueError(
            "trajectory must be a 3D array with shape (npts, 3), where npts >= 2"
        )
    return np.sum(chord_lengths(traj))


def select_along_traj(traj: np.ndarray, arc_len: float) -> np.ndarray:
    """Truncate the trajectory to start at a given arc length.

    The point at ``arc_len`` is found by linear interpolation along the
    cable and inserted into the trajectory; the portion of the trajectory
    from that point onward is returned.

    Parameters
    ----------
    traj : np.ndarray
        Trajectory of the cable, shape (npts, 3).
    arc_len : float
        Arc length of the point of interest.

    Returns
    -------
    np.ndarray
        Trajectory starting at the interpolated point of interest,
        followed by the remaining original points, shape
        (npts_remaining, 3).

    Raises
    ------
    ValueError
        If the trajectory shape is invalid or ``arc_len`` is outside
        [0, total_length].
    """
    # convert to np.float32 (the layout is computed in single precision)
    traj = np.array(traj, dtype=np.float32)

    # check the input trajectory
    if traj.shape[1] != 3 or traj.shape[0] < 2:
        raise ValueError(
            "trajectory must be a 3D array with shape (npts, 3), where npts >= 2"
        )

    # calculate the chord length of the das cable
    chord_lens = chord_lengths(traj)
    chord_len_total = np.sum(chord_lens)

    # check the input arclength
    if arc_len < 0 or arc_len > chord_len_total:
        raise ValueError(
            f"arclength must be within the range of [0, {chord_len_total}]"
        )

    # find the segment containing the point of interest; if sequential
    # float accumulation falls short of arc_len by rounding, fall back to
    # the last segment
    accum_len = 0.0
    for ip in range(traj.shape[0] - 1):
        accum_len += chord_lens[ip]
        if accum_len >= arc_len:
            break

    # compute the desired point along the das cable by linear interpolation
    # (r clamped at 0 to guard the rounding-shortfall case above)
    r = max((accum_len - arc_len) / chord_lens[ip], 0.0)
    l = 1.0 - r

    new_point = r * traj[ip, :] + l * traj[ip + 1, :]

    # insert the new point into the trajectory
    new_point = np.array(new_point, dtype=np.float32)
    new_traj = np.insert(traj, ip + 1, new_point, axis=0)
    new_traj = new_traj[ip + 1 :, :]

    # a cut landing exactly on a vertex (r == 0) duplicates that vertex,
    # creating a zero-length first chord -> 0/0 NaN in interpolate_curve;
    # drop the duplicate
    if new_traj.shape[0] > 2 and np.linalg.norm(new_traj[1] - new_traj[0]) < 1e-6:
        new_traj = new_traj[1:, :]

    return new_traj


def interparc(p: np.ndarray, interval: float) -> np.ndarray:
    """Interpolate points along a curve at a fixed arc-length spacing.

    Parameters
    ----------
    p : np.ndarray
        Coordinates of the points defining the curve to be interpolated,
        shape (npts, 2) or (npts, 3). The input is copied; the caller's
        array is never modified.
    interval : float
        Desired arc-length spacing between interpolated points.

    Returns
    -------
    np.ndarray
        Interpolated points spaced ``interval`` apart in arc length,
        shape (nt, ndim), where nt is derived from the curve length.

    Raises
    ------
    ValueError
        On invalid interval/curve.

    Notes
    -----
    The last point of the internal copy of ``p`` is adjusted (assuming a
    straight last segment) so that the total curve length is divisible by
    ``interval``.
    """
    # work on a copy: the last point is adjusted below
    p = np.array(p)

    # check interval
    if interval <= 0:
        raise ValueError("interval must be positive")

    # check p
    npts = p.shape[0]
    ndim = p.shape[1]

    if ndim not in [2, 3]:
        raise ValueError("p must be 2D or 3D")

    if npts < 2:
        raise ValueError("p must have at least 2 points")

    # Calculate the approximated npts
    chordlen_all = chord_lengths(p)
    chordlen = np.sum(chordlen_all)

    if chordlen <= interval:
        raise ValueError(
            f"interval {interval} must be smaller than the length of the "
            f"curve ({chordlen})"
        )

    nt = int(np.floor(chordlen / interval))

    # adjust the last point so that the arc length is divisible by interval

    # length of interval * (nt-1)
    chordlen_desired = interval * nt

    # calculate the distance needed to be adjusted to the last point
    d = chordlen_desired - chordlen + chordlen_all[-1]

    # calculate the unit vector of the last segment
    u = (p[-1] - p[-2]) / chordlen_all[-1]

    # add the distance to the last point, assuming the last segment straight
    p[-1] = p[-2] + d * u

    # calculate the new chord length
    chordlen_all = chord_lengths(p)
    chordlen = np.sum(chordlen_all)

    # chordlen is a multiple of interval by construction (the last point
    # was just adjusted); round rather than floor so float error cannot
    # drop one interval and silently stretch the spacing by nt/(nt-1)
    nt = int(np.round(chordlen / interval)) + 1

    # interpolate the curve with the desired number of points
    pt = interpolate_curve(p, nt)

    return pt


def interpolate_curve(p: np.ndarray, nt: int) -> np.ndarray:
    """Interpolate the curve with the desired number of points.

    Parameters
    ----------
    p : np.ndarray
        Coordinates of the points defining the curve, shape (npts, ndim).
    nt : int
        Desired number of points.

    Returns
    -------
    np.ndarray
        Interpolated points uniformly spaced in normalized arc length,
        shape (nt, ndim).
    """
    npts = p.shape[0]
    t = np.linspace(0, 1, nt)

    chordlen = chord_lengths(p)
    chordlen = np.maximum(chordlen, 1e-12)  # zero-length chords -> 0/0 NaN
    chordlen /= np.sum(chordlen)
    cumarc = np.hstack((0, np.cumsum(chordlen)))

    tbins = np.digitize(t, cumarc)
    tbins[(tbins <= 0) | (t <= 0)] = 1
    tbins[(tbins >= npts) | (t >= 1)] = npts - 1
    s = (t - cumarc[tbins - 1]) / chordlen[tbins - 1]
    pt = p[tbins - 1] + (p[tbins] - p[tbins - 1]) * s[:, np.newaxis]

    return pt


def tangent(traj: np.ndarray) -> np.ndarray:
    """Unit tangent vectors of a space curve, ``T = r' / |r'|``.

    The tangent of the Frenet-Serret frame; the normal, binormal,
    curvature, and torsion of the full frame are not needed by the cable
    layout and are not computed.

    Parameters
    ----------
    traj : np.ndarray
        Trajectory of the curve, shape (npts, 3) with npts >= 2.

    Returns
    -------
    np.ndarray
        Tangent vectors, shape (npts, 3).

    Notes
    -----
    Benchmarked against the MATLAB reference: Daniel Claxton (2023),
    Frenet (MATLAB Central File Exchange, id 11169); the tangent is
    verified accurate.
    """
    # get the x, y, z coordinates of the trajectory
    x = traj[:, 0].flatten()
    y = traj[:, 1].flatten()
    z = traj[:, 2].flatten()

    # Speed of curve
    dx = np.gradient(x)
    dy = np.gradient(y)
    dz = np.gradient(z)
    dr = np.vstack((dx, dy, dz)).T

    # Tangent
    return dr / mag(dr, 3)


def mag(T: np.ndarray, n: int) -> np.ndarray:
    """Row-wise magnitudes of a vector array, tiled over ``n`` columns.

    Parameters
    ----------
    T : np.ndarray
        Vector array, shape (npts, 3).
    n : int
        Number of columns to tile the magnitudes over.

    Returns
    -------
    np.ndarray
        Row magnitudes (zeros replaced by machine epsilon), tiled to
        shape (npts, n) for element-wise division.
    """
    M = np.linalg.norm(T, axis=1)
    d = np.where(M == 0)[0]
    M[d] = np.finfo(float).eps * np.ones_like(d)
    M = M[:, np.newaxis]
    M = np.tile(M, (1, n))

    return M


def remove_duplicates(coords: np.ndarray, threshold: float) -> np.ndarray:
    """Remove near-duplicate coordinates from ``coords``.

    Parameters
    ----------
    coords : np.ndarray
        2-D array of coordinates, shape (npts, ndim).
    threshold : float
        Distance below which two points are considered the same.

    Returns
    -------
    np.ndarray
        2-D array of unique coordinates (first occurrence kept, in input
        order).
    """
    unique_coords: list[np.ndarray] = []
    for coord in coords:
        is_duplicate = False
        for unique_coord in unique_coords:
            if np.linalg.norm(coord - unique_coord) <= threshold:
                is_duplicate = True
                break
        if not is_duplicate:
            unique_coords.append(coord)

    return np.array(unique_coords)


def build_lookup_table(coords: np.ndarray, unique_coords: np.ndarray) -> list[int]:
    """Map each coordinate to the index of its nearest unique coordinate.

    Parameters
    ----------
    coords : np.ndarray
        2-D array of coordinates.
    unique_coords : np.ndarray
        2-D array of unique coordinates.

    Returns
    -------
    list of int
        Index of the nearest unique coordinate for each row of ``coords``.
    """
    lookup_table = []
    for coord in coords:
        nearest_unique_idx = np.argmin(np.linalg.norm(unique_coords - coord, axis=1))
        lookup_table.append(nearest_unique_idx)

    return lookup_table
