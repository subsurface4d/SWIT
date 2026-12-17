r"""Fiber-cable DAS sensing operator (data domain).

:class:`FiberCable` converts multi-component particle motion sampled at
the fiber's wavefield points into DAS strain or strain-rate channels. It
is a *sensing* operator, not a propagator: it acts purely
in the data domain — ``domain = acquisition.data_space`` (multi-component
velocity/displacement at the fiber sampling points), ``range =
acquisition.das_space`` — and therefore subclasses
:class:`~swit.operators.base.Operator` directly. Compose it with a
propagator whose range is ``acquisition.data_space``:
``D = FiberCable(acq) @ F``. Note that the deepwave backend auto-attaches
this operator when ``acquisition.fiber_cable`` is set (its range is then
already ``das_space``); do not compose a second ``FiberCable`` on top.

Physical model
--------------
The fiber response is the wavefield projected onto the fiber tangent and
differenced over the gauge length. For channel $c$ with gauge endpoints
$r_\pm$ and unit tangents $t_\pm$,

.. math::

    \mathrm{das}_c = (t_+ \cdot u(r_+) - t_- \cdot u(r_-)) / L

with $L$ the gauge length, which is the average axial strain (rate) over
the gauge under the linear-sensor assumption. Temporal integration
(``cumsum * dt``) or differentiation (``diff / dt``) converts between
velocity/displacement input and strain/strain-rate output. The numerics
are validated by regression tests; do not modify them without
re-baselining.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import torch

from swit.core import runtime
from swit.core.acquisition import Acquisition
from swit.operators.base import Operator

__all__ = ["FiberCable"]

_VALID_M_COMP = ("vel", "disp")
_VALID_D_COMP = ("strain", "strain_rate")


class FiberCable(Operator):
    """Distributed acoustic sensing operator: particle motion -> DAS.

    Maps multi-component wavefields recorded at the fiber's unique
    sampling points to per-channel DAS traces via tangent projection,
    gauge differencing, and an optional temporal conversion. The map is
    linear, so the operator passes the dot-product test and exposes an
    exact adjoint through autograd.

    Parameters
    ----------
    acquisition : Acquisition
        Frozen acquisition with a fiber cable attached
        (``acq.replace(fiber_cable=FiberCableGeometry(...))``). Its
        receivers must be the fiber's sampling points: ``rec_coord``
        equal to ``fiber_cable.query_rec_loc()`` and ``rec_comp`` equal
        to ``('vz', 'vx')`` in 2-D or ``('vz', 'vy', 'vx')`` in 3-D — the
        component order matching the tangent columns of the ``'zyx'``
        geometry convention.
    m_comp : {'vel', 'disp'}, optional
        Physical quantity of the input wavefield (default ``'vel'``).
    d_comp : {'strain', 'strain_rate'}, optional
        Physical quantity of the output DAS data (default
        ``'strain_rate'``).
    label : str, optional
        Descriptive name.

    Notes
    -----
    - **Spaces.** ``domain = acquisition.data_space`` with shape
      ``(ncomp, nsrc, nrec_unique, nt)``; ``range =
      acquisition.das_space`` with shape ``(1, nsrc, nchann, nt)``.
    - **Temporal conversion.**
      ``vel -> strain`` integrates (``cumsum * dt``); ``disp ->
      strain_rate`` differentiates (``diff / dt`` with a zero prepend);
      the matching pairs pass through.
    - Geometry buffers (lookup table, tangents) are registered as module
      buffers, so ``.to(device)`` moves them with the operator.

    Examples
    --------
    >>> cable = FiberCableGeometry(traj, 10.0, 40, 10.0)  # doctest: +SKIP
    >>> acq = acq.replace(fiber_cable=cable,
    ...                   rec_coord=cable.query_rec_loc(),
    ...                   rec_comp=("vz", "vx"))          # doctest: +SKIP
    >>> R = FiberCable(acq)                               # doctest: +SKIP
    >>> das = R(d_velocity)                               # doctest: +SKIP
    """

    linearity = "linear"
    batch_dim = 1

    def __init__(
        self,
        acquisition: Acquisition,
        m_comp: str = "vel",
        d_comp: str = "strain_rate",
        *,
        label: str | None = None,
    ):
        if not isinstance(acquisition, Acquisition):
            raise TypeError(
                f"acquisition must be an Acquisition, got {type(acquisition).__name__}"
            )
        fiber = acquisition.fiber_cable
        if fiber is None:
            raise ValueError(
                "FiberCable requires an acquisition with a fiber cable: "
                "acq.replace(fiber_cable=FiberCableGeometry(...))"
            )
        if m_comp not in _VALID_M_COMP:
            raise ValueError(f"m_comp must be one of {_VALID_M_COMP}, got {m_comp!r}")
        if d_comp not in _VALID_D_COMP:
            raise ValueError(f"d_comp must be one of {_VALID_D_COMP}, got {d_comp!r}")
        if fiber.order != "zyx":
            raise ValueError(
                "the fiber geometry must use the 'zyx' coordinate order "
                "(the SWIT convention)"
            )

        ndim = int(fiber.ndim)
        if acquisition.sdim != ndim:
            raise ValueError(
                f"acquisition is {acquisition.sdim}-D but the fiber "
                f"geometry is {ndim}-D"
            )
        expected_comp = ("vz", "vx") if ndim == 2 else ("vz", "vy", "vx")
        if acquisition.rec_comp != expected_comp:
            raise ValueError(
                f"FiberCable requires rec_comp == {expected_comp} (the "
                f"component order matching the fiber tangent columns), got "
                f"{acquisition.rec_comp}"
            )
        rec_loc = np.asarray(fiber.query_rec_loc(), dtype=np.float64)
        if acquisition.rec_coord.ndim != 2:
            raise ValueError(
                "FiberCable requires a shared receiver spread (rec_coord "
                "of shape (nrec, sdim)) holding the fiber sampling points"
            )
        if acquisition.rec_coord.shape != rec_loc.shape or not np.allclose(
            acquisition.rec_coord, rec_loc
        ):
            raise ValueError(
                "acquisition.rec_coord must equal "
                "fiber_cable.query_rec_loc() (the lookup table indexes its "
                "rows); rebuild the acquisition with "
                "rec_coord=cable.query_rec_loc()"
            )

        super().__init__(
            domain=acquisition.data_space,
            range=acquisition.das_space,
            label=label or "FiberCable",
        )

        self.acquisition = acquisition
        self.m_comp = m_comp
        self.d_comp = d_comp
        self.dt = float(acquisition.dt)
        self.ndim = ndim
        self.gauge_len = float(fiber.gauge_len)

        # Geometry metadata as module buffers (move with .to()); created on
        # the runtime default device/dtype like every space factory.
        device = runtime.get_device()
        self.register_buffer(
            "lookup",
            torch.as_tensor(
                np.asarray(fiber.query_lookup_table()),
                dtype=torch.long,
                device=device,
            ),
        )
        self.register_buffer(
            "tangent",
            torch.as_tensor(
                np.asarray(fiber.query_directionality()),
                dtype=runtime.get_dtype(),
                device=device,
            ),
        )

    def forward(
        self,
        data: torch.Tensor,
        shot_idxs: slice | Sequence[int] | None = None,
        **kwargs: Any,
    ) -> torch.Tensor:
        """Apply the forward DAS map.

        Parameters
        ----------
        data : torch.Tensor
            Input wavefield of shape ``(ncomp, nsrc, nrec_unique, nt)``;
            component order ``[z, y, x]`` (3-D) or ``[z, x]`` (2-D),
            matching ``acquisition.rec_comp``.
        shot_idxs : slice or sequence of int, optional
            Accepted for interface compatibility with shot-batched
            evaluation; the map is per-shot independent, so a subset
            tensor along the source axis is transformed as-is.
        **kwargs
            Ignored (reserved).

        Returns
        -------
        torch.Tensor
            DAS data of shape ``(1, nsrc, nchann, nt)``.
        """
        # Vectorized spatial projection
        t = self.tangent.T.view(self.ndim, 1, -1, 1)

        # Vectorized dot product between tangents and wavefield components
        proj_all = (t * data[:, :, self.lookup, :]).sum(dim=0)

        # Gauge differencing (positive minus negative gauge endpoints —
        # the interleaved odd/even rows of the lookup table)
        das = (proj_all[:, 1::2, :] - proj_all[:, 0::2, :]) / self.gauge_len

        # Temporal physics conversion; the matching pairs
        # (vel -> strain_rate, disp -> strain) pass through, and the four
        # combinations are validated exhaustively in __init__.
        if self.m_comp == "vel" and self.d_comp == "strain":
            das = torch.cumsum(das, dim=-1) * self.dt
        elif self.m_comp == "disp" and self.d_comp == "strain_rate":
            das = (
                torch.diff(das, dim=-1, prepend=torch.zeros_like(das[..., :1]))
                / self.dt
            )

        # Add component dimension
        return das.unsqueeze(0)
