"""Fiber-cable geometry for distributed acoustic sensing (DAS).

:class:`FiberCableGeometry` describes the curvilinear trajectory, channel
layout, and gauge-length sampling of a DAS fiber cable. It computes, once,
the wavefield sampling points (the two gauge endpoints of every channel,
deduplicated), the tangent (directionality) vectors at those points, and
the endpoint->unique-point lookup table consumed by
:class:`~swit.physics.fibercable.cable.FiberCable`.

The geometry is attached to an :class:`~swit.core.acquisition.Acquisition`
via ``acq.replace(fiber_cable=geometry)``; ``acq.das_space`` reads the
duck-typed :attr:`FiberCableGeometry.nchann`. This module is torch-free —
pure numpy layout machinery.
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np

from swit.physics.fibercable._helper import (
    build_lookup_table,
    get_length,
    interparc,
    remove_duplicates,
    select_along_traj,
    tangent,
)

__all__ = ["FiberCableGeometry"]

# The shared 'swit' logger; plain logging keeps this module torch-free.
_logger = logging.getLogger("swit")


class FiberCableGeometry:
    """Cable trajectory, channel layout, and gauge sampling for DAS.

    Parameters
    ----------
    traj : np.ndarray
        Trajectory control points, shape (npts, ndim) with npts >= 2 and
        ndim in (2, 3). 2-D input is padded with a zero y column. For the
        3-D form with ``order='zyx'`` (the SWIT convention) rows are
        ``[z, y, x]``; a purely 2-D cable must have all-zero y.
    chann_len : float
        Channel spacing along the cable (m); strictly positive.
    chann_num : int
        Number of DAS channels (integer, at least 2).
    gauge_len : float
        Gauge length (m); strictly positive. Not necessarily equal to
        ``chann_len``.
    chann_beg : float, optional
        Arc-length position of the first channel center. Defaults to
        ``gauge_len / 2``, i.e. the first channel covers ``[0,
        gauge_len]`` in arc length.
    threshold : float, optional
        Distance below which two gauge endpoints are merged into one
        wavefield sampling point (default 0.1 m). Relate it to the
        modeling grid: with a 10 m grid, ~0.1 m is reasonable.
    order : {'zyx', 'xyz'}, optional
        Coordinate order of the input trajectory (default ``'zyx'``, the
        SWIT convention). Internal storage is always ``xyz``; query
        methods return the input order.

    Notes
    -----
    1. ``chann_beg + chann_len * chann_num`` should not exceed the cable
       length; if the last channel would overrun, ``chann_num`` is
       reduced (with a warning) so the last channel's positive gauge
       endpoint stays on the cable.
    2. The channel layout math (arc-length interpolation, tangents,
       endpoint dedup, lookup table) is validated by regression tests;
       do not modify it without re-baselining.

    Examples
    --------
    >>> traj = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 500.0]])  # z, y, x
    >>> cable = FiberCableGeometry(traj, chann_len=10.0, chann_num=40,
    ...                            gauge_len=10.0, order="zyx")
    >>> cable.nchann
    40
    """

    def __init__(
        self,
        traj: np.ndarray,
        chann_len: float,
        chann_num: int,
        gauge_len: float,
        chann_beg: float | None = None,
        threshold: float = 0.1,
        order: str = "zyx",
    ) -> None:
        if order not in ("xyz", "zyx"):
            raise ValueError(f"order must be 'xyz' or 'zyx', got {order!r}")

        traj = np.asarray(traj)

        if traj.ndim != 2:
            raise ValueError(
                f"trajectory must be a 2-D array (npts, ndim), got shape {traj.shape}"
            )
        if traj.shape[1] == 2:
            zeros = np.zeros((traj.shape[0], 1), dtype=traj.dtype)
            traj = np.concatenate((traj[:, :1], zeros, traj[:, 1:]), axis=1)

        self.order = order
        # always convert to xyz order for internal use
        self.traj = traj if order == "xyz" else traj[:, [2, 1, 0]]
        self.chann_len = chann_len
        self.chann_num = chann_num
        self.gauge_len = gauge_len
        self.threshold = threshold
        self.chann_beg = chann_beg if chann_beg is not None else gauge_len / 2.0
        self.chann_end = self.chann_beg + self.chann_len * self.chann_num
        self.traj_len = get_length(self.traj)

        # check the input parameters and set up the cable
        self._check_param()
        self._setup_cable()
        self._check_cable()

    # ------------------------------------------------------------------
    # Contracts
    # ------------------------------------------------------------------
    @property
    def nchann(self) -> int:
        """Number of DAS channels — the duck-typed contract
        :attr:`swit.core.acquisition.Acquisition.das_space` reads."""
        return int(self.chann_num)

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------
    def _to_dict(self) -> dict[str, Any]:
        """Serializable configuration in the original coordinate order.

        A geometry initialized with ``order='zyx'`` is converted back to
        ``'zyx'`` so that ``__init__`` reconstructs an identical object.
        """
        traj = self.traj
        if self.order == "zyx":
            traj = self.traj[:, [2, 1, 0]]
        return {
            "traj": traj,
            "chann_len": float(self.chann_len),
            "chann_num": int(self.chann_num),
            "gauge_len": float(self.gauge_len),
            "chann_beg": float(self.chann_beg),
            "threshold": float(self.threshold),
            "order": self.order,
        }

    @classmethod
    def _from_dict(cls, data: dict[str, Any]) -> FiberCableGeometry:
        """Reconstruct a geometry from a :meth:`_to_dict`-style mapping."""
        return cls(
            traj=np.asarray(data["traj"]),
            chann_len=float(data["chann_len"]),
            chann_num=int(data["chann_num"]),
            gauge_len=float(data["gauge_len"]),
            chann_beg=float(data["chann_beg"]),
            threshold=float(data["threshold"]),
            order=str(data["order"]),
        )

    def save_to_h5(self, group: Any) -> None:
        """Write the geometry into an ``h5py`` group.

        Parameters
        ----------
        group : h5py.Group
            Group to store the geometry data into (dataset ``traj`` in
            the original coordinate order plus scalar attrs).
        """
        data = self._to_dict()
        group.create_dataset("traj", data=data.pop("traj"), compression="gzip")
        for key, value in data.items():
            group.attrs[key] = value

    @classmethod
    def load_from_h5(cls, group: Any) -> FiberCableGeometry:
        """Reconstruct a :class:`FiberCableGeometry` from an h5py group.

        Parameters
        ----------
        group : h5py.Group
            Group written by :meth:`save_to_h5`.

        Returns
        -------
        FiberCableGeometry
            The reconstructed geometry object.
        """
        data = {
            key: group.attrs[key]
            for key in (
                "chann_len",
                "chann_num",
                "gauge_len",
                "chann_beg",
                "threshold",
                "order",
            )
        }
        data["traj"] = group["traj"][()]
        return cls._from_dict(data)

    # ------------------------------------------------------------------
    # Construction internals
    # ------------------------------------------------------------------
    def _check_param(self) -> None:
        """Validate the input parameters."""
        # check the channel count (a float channel count would silently
        # break the layout slicing further down)
        if not isinstance(self.chann_num, int | np.integer):
            raise ValueError(
                f"chann_num must be an integer, got "
                f"{type(self.chann_num).__name__} ({self.chann_num!r})"
            )
        if self.chann_num < 2:
            raise ValueError(f"chann_num must be at least 2, got {self.chann_num}")

        # check existence of duplicate coordinates
        if len({tuple(coord) for coord in self.traj}) != self.traj.shape[0]:
            raise ValueError("trajectory contains duplicate coordinates!")

        # check the input channel length and gauge length
        if self.chann_len <= 0.0 or self.chann_len > self.traj_len:
            raise ValueError(
                f"Channel length must be positive and at most the "
                f"trajectory length ({self.traj_len})"
            )

        if self.gauge_len <= 0.0 or self.gauge_len > self.traj_len:
            raise ValueError(
                f"Gauge length must be positive and at most the trajectory "
                f"length ({self.traj_len})"
            )

        # check the channel range, beginning and ending
        if (
            self.chann_beg < self.gauge_len / 2.0
            or self.chann_beg > self.traj_len - self.gauge_len / 2.0
        ):
            raise ValueError(
                f"First channel length must be between "
                f"{self.gauge_len / 2.0} and "
                f"{self.traj_len - self.gauge_len / 2.0} m, it is "
                f"{self.chann_beg} m"
            )

        if (
            self.chann_end < self.gauge_len / 2.0
            or self.chann_end > self.traj_len - self.gauge_len / 2.0
        ):
            _logger.warning(
                "Last channel length must be between %s and %s m, it is %s m",
                self.gauge_len / 2.0,
                self.traj_len - self.gauge_len / 2.0,
                self.chann_end,
            )

            # shrink the channel count so the last channel ends on the cable
            self.chann_num = int((self.traj_len - self.chann_beg) / self.chann_len) - 1
            # clamp until the last channel's positive gauge endpoint stays
            # on the cable (a no-op wherever the formula above suffices)
            while (
                self.chann_beg
                + (self.chann_num - 1) * self.chann_len
                + self.gauge_len / 2.0
                > self.traj_len
            ):
                self.chann_num -= 1
            if self.chann_num < 2:
                raise ValueError(
                    f"cable too short for the requested layout: shrinking "
                    f"leaves {self.chann_num} channel(s); at least 2 are "
                    f"required (traj_len={self.traj_len}, "
                    f"chann_beg={self.chann_beg}, "
                    f"chann_len={self.chann_len}, "
                    f"gauge_len={self.gauge_len})"
                )
            self.chann_end = self.chann_beg + self.chann_len * self.chann_num

            _logger.warning(
                "Changed the channel number to %d so the last channel ends "
                "at the end of the cable",
                self.chann_num,
            )

    def _setup_cable(self) -> None:
        """Compute channel/gauge-endpoint layout."""
        # set the beginning of the trajectory
        traj_neg = select_along_traj(self.traj, self.chann_beg - self.gauge_len / 2.0)
        traj_pos = select_along_traj(self.traj, self.chann_beg + self.gauge_len / 2.0)
        traj_cha = select_along_traj(self.traj, self.chann_beg)

        # interpolate the trajectory and select the desired channels
        traj_neg = interparc(traj_neg, self.chann_len)[: self.chann_num, :]
        traj_pos = interparc(traj_pos, self.chann_len)[: self.chann_num, :]
        traj_cha = interparc(traj_cha, self.chann_len)[: self.chann_num, :]

        # compute the tangent value of the points on the trajectory
        tan_neg = tangent(traj_neg)
        tan_pos = tangent(traj_pos)

        # collect the points on the trajectory and associated tangents
        rec_locs = []
        tangents = []
        for ic in range(self.chann_num):
            rec_locs.append(traj_neg[ic])
            rec_locs.append(traj_pos[ic])
            tangents.append(tan_neg[ic])
            tangents.append(tan_pos[ic])

        # convert the lists to arrays and round to four decimal places
        self.rec_locs = np.round(np.array(rec_locs), 4)
        self.tangent = np.round(np.array(tangents), 4)
        self.traj_cha = np.round(np.array(traj_cha), 4)

        # exclude close points and set lookup table for later use
        self.rec_locs_unique = remove_duplicates(self.rec_locs, self.threshold)

        # create a look-up table for the cable
        self.lookup_table = np.asarray(
            build_lookup_table(self.rec_locs, self.rec_locs_unique), dtype=int
        )

        # check whether the cable is 2D or 3D
        if np.all(np.isclose(self.traj[:, 1], 0.0)):
            self.ndim = 2
        else:
            self.ndim = 3

    def _check_cable(self) -> None:
        """QC the computed layout (channel/gauge distance errors).

        The Euclidean channel spacing must match ``chann_len`` and the
        two-leg endpoint distance must match ``gauge_len`` in a numerical
        sense; the maximum absolute errors are stored as
        ``dist_cha_err`` / ``dis_gauge_err``.

        Notes
        -----
        Small relative errors are expected near bends: the check uses
        Euclidean distances while the layout is exact in arc length, so
        the discrepancy quantifies curvature, not a layout bug. No hard
        threshold is enforced.
        """
        # compute the error of the channel length
        dist_cha = np.linalg.norm(self.traj_cha[1:] - self.traj_cha[:-1], axis=1)
        dist_cha_err = np.max(abs(dist_cha - self.chann_len))

        # compute the error of the gauge length
        dis_gauge = np.zeros(self.chann_num)
        rec_coords = self.rec_locs_unique
        for ic in range(self.chann_num):
            coord_neg = rec_coords[self.lookup_table[2 * ic]]
            coord_pos = rec_coords[self.lookup_table[2 * ic + 1]]
            coord_cha = self.traj_cha[ic]

            dis_gauge[ic] = np.linalg.norm(coord_cha - coord_neg) + np.linalg.norm(
                coord_pos - coord_cha
            )

        dis_gauge_err = np.max(abs(dis_gauge - self.gauge_len))

        self.dist_cha_err = dist_cha_err
        self.dis_gauge_err = dis_gauge_err

    # ------------------------------------------------------------------
    # Queries (consumed by the FiberCable operator and propagators)
    # ------------------------------------------------------------------
    def query_rec_loc(self) -> np.ndarray:
        """Unique receiver coordinates for the wavefield propagator.

        Returns
        -------
        np.ndarray
            If 2-D: shape (nrec, 2) in ``[z, x]`` (order 'zyx') or
            ``[x, z]`` (order 'xyz'). If 3-D: shape (nrec, 3) in
            ``[z, y, x]`` or ``[x, y, z]`` accordingly. With
            ``order='zyx'`` this matches the
            :class:`~swit.core.acquisition.Acquisition` coordinate
            convention directly.
        """
        # Internal storage is always [x, y, z]
        coords = self.rec_locs_unique.copy()

        if self.ndim == 2:
            # 2D case: strip y (index 1), keep x and z -> [x, z]
            coords_2d = coords[:, [0, 2]]
            if self.order == "zyx":  # actually 'zx' for 2D
                return coords_2d[:, [1, 0]]  # swap to [z, x]
            return coords_2d

        else:
            # 3D case
            if self.order == "zyx":
                return coords[:, [2, 1, 0]]  # swap [x, y, z] -> [z, y, x]
            return coords

    def query_directionality(self) -> np.ndarray:
        """Tangent vectors (directionality) for the DAS operator.

        Returns
        -------
        np.ndarray
            Tangent vectors at the two gauge endpoints of each channel,
            shape (2 * nchann, 2) in 2-D or (2 * nchann, 3) in 3-D,
            matching the dimensionality and ordering of
            :meth:`query_rec_loc`.
        """
        # Internal storage is always [x, y, z]
        t = self.tangent.copy()

        if self.ndim == 2:
            # 2D case: strip ty, keep tx and tz
            t_2d = t[:, [0, 2]]
            if self.order == "zyx":
                return t_2d[:, [1, 0]]  # swap [tx, tz] -> [tz, tx]
            return t_2d

        else:
            # 3D case
            if self.order == "zyx":
                return t[:, [2, 1, 0]]  # swap [tx, ty, tz] -> [tz, ty, tx]
            return t

    def query_lookup_table(self) -> np.ndarray:
        """Endpoint -> unique-receiver lookup table.

        Returns
        -------
        np.ndarray
            One index per gauge endpoint (length ``2 * nchann``), mapping
            each channel's negative/positive gauge end to a row of the
            unique receiver coordinates from :meth:`query_rec_loc`.
        """
        return self.lookup_table.copy()

    def __repr__(self) -> str:
        return (
            f"FiberCableGeometry({self.ndim}D, order={self.order!r}, "
            f"length={self.traj_len:.2f} m, nchann={self.chann_num}, "
            f"chann_len={self.chann_len}, gauge_len={self.gauge_len}, "
            f"coverage=[{self.chann_beg:.1f}, {self.chann_end:.1f}] m)"
        )
