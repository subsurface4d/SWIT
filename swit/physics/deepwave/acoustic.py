"""Variable-density acoustic deepwave propagator.

Pairs the deepwave ``acoustic`` engine adapter with the public
:class:`AcousticPropagator`. Shared machinery lives in
:mod:`~swit.physics.deepwave.base`; the shared options are documented in
the package docstring.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch

from swit.core.acquisition import Acquisition
from swit.core.spaces import ModelSpace
from swit.physics.deepwave.base import (
    _deepwave,
    _DeepwavePropagator,
    _EngineBase,
)

__all__ = ["AcousticPropagator"]


class _AcousticEngine(_EngineBase):
    """Deepwave variable-density acoustic propagator wrapper.

    ``m`` is the stacked model: ``m[0]`` = vp and ``m[1]`` = ro on the
    spatial grid.
    """

    _dw_func = "acoustic"

    def _set_model(self, m) -> None:
        self.vp, self.rho = m[0], m[1]

    def __call__(self, *loc_amp_comps):
        """Run the acoustic propagator; z comps are used in 3-D only."""
        rho = self.rho.to(self._device)
        comps = list(loc_amp_comps)
        src_loc_p, src_amp_p = comps[4], comps[8]
        if src_amp_p is not None:
            # SWIT 'pr' convention: the wavelet w is the point-source term
            # of (1/c^2) d2p/dt2 - lap p = w(t) delta(x) — identical to the
            # scalar engine, so at constant density the two propagators
            # return the same traces with no rescaling. Deepwave's acoustic
            # p-source is a per-cell volume-injection *rate* s in
            #     (1/K) dp/dt = -div v + s,        K = rho c^2,
            # and eliminating v gives
            #     (1/c^2) d2p/dt2 - lap p = rho * ds/dt.
            # Matching rho * ds/dt = w * delta therefore requires
            #     s(t) = (1/(rho_src * vol)) * int_0^t w dt',
            # with rho_src the density at the source node (the physical
            # mass-injection coupling; also keeps d(data)/d(rho) exact).
            # The rectangular cumsum lands the running integral on
            # deepwave's s^(t+1/2) sampling (midpoint rule).
            vol = float(np.prod(self.grid_spacing))
            rho_src = rho[src_loc_p.unbind(-1)].unsqueeze(-1)
            comps[8] = torch.cumsum(src_amp_p, dim=-1) * self.dt / (vol * rho_src)
        return self._run_multicomponent(
            _deepwave().acoustic,
            {"v": self.vp.to(self._device), "rho": rho},
            *comps,
        )


class AcousticPropagator(_DeepwavePropagator):
    """Variable-density acoustic wave propagator.

    Requires ``('vp', 'ro')`` model fields; supports pressure and force
    sources and pressure/particle-velocity receivers.

    Parameters
    ----------
    model_space : ModelSpace
        Model grid with ``fields=('vp', 'ro')``.
    acquisition : Acquisition
        Frozen acquisition description.
    **options
        Shared deepwave options — see the package docstring.
    """

    physics = "acoustic"
    _fields = ("vp", "ro")
    _engine_cls = _AcousticEngine

    def __init__(
        self,
        model_space: ModelSpace,
        acquisition: Acquisition,
        *,
        label: str = "Acoustic Propagator",
        **options: Any,
    ):
        super().__init__(model_space, acquisition, label=label, **options)
