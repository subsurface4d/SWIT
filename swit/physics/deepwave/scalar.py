"""Constant-density scalar (acoustic) deepwave propagator.

Pairs the deepwave ``scalar`` engine adapter with the public
:class:`ScalarPropagator`. Shared machinery lives in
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

__all__ = ["ScalarPropagator"]


class _ScalarEngine(_EngineBase):
    """Deepwave scalar (constant-density) propagator wrapper.

    ``m`` is the velocity model ``(1, nz, [ny,] nx)``, forwarded to
    deepwave unchanged — deepwave broadcasts the leading batch dimension
    across shots.
    """

    _dw_func = "scalar"

    def _set_model(self, m) -> None:
        self.v = m

    def __call__(
        self,
        rec_loc_p,
        rec_loc_z,
        rec_loc_y,
        rec_loc_x,
        src_loc_p,
        src_loc_z,
        src_loc_y,
        src_loc_x,
        src_amp_p,
        src_amp_z,
        src_amp_y,
        src_amp_x,
    ):
        """Run the scalar propagator; only the pressure comps are used."""
        if src_amp_p is not None:
            # SWIT 'pr' convention: the wavelet w is the point-source term
            # of (1/c^2) d2p/dt2 - lap p = w(t) delta(x), so the recorded
            # trace matches the analytical Green's-function response with
            # no rescaling (3-D far field: w(t - r/c) / (4 pi r)).
            # Deepwave implements lap u - (1/c^2) d2u/dt2 = f, adding the
            # raw per-cell amplitude as f (no volume normalization), so
            # the equivalent continuous source of amplitude A is
            # A * vol * delta(x) on the *opposite* side of the equation:
            # A = -w / vol.
            src_amp_p = -src_amp_p / float(np.prod(self.grid_spacing))
        pr = _deepwave().scalar(
            self.v.to(self._device),
            source_amplitudes=src_amp_p,
            source_locations=src_loc_p,
            receiver_locations=rec_loc_p,
            **self._propagator_kwargs(),
        )[-1]

        # Velocity comps are empty for scalar physics.
        empty = torch.empty(0, device=self._device)
        return pr, empty, empty, empty


class ScalarPropagator(_DeepwavePropagator):
    """Constant-density scalar (acoustic) wave propagator.

    Requires a single-field ``('vp',)`` model and pressure (``'pr'``)
    sources and receivers. The daily-driver FWI engine.

    Parameters
    ----------
    model_space : ModelSpace
        Model grid with ``fields=('vp',)``.
    acquisition : Acquisition
        Frozen acquisition (geometry, ``nt``/``dt``, wavelet, components).
    **options
        Shared deepwave options — see the package docstring.

    Examples
    --------
    >>> F = ScalarPropagator(space, acq, npml=20)     # doctest: +SKIP
    >>> d = F(m)                                      # doctest: +SKIP
    >>> d_sub = F(m, shot_idxs=[0, 2], wavelet=w)     # doctest: +SKIP
    """

    physics = "scalar"
    _fields = ("vp",)
    _engine_cls = _ScalarEngine

    def __init__(
        self,
        model_space: ModelSpace,
        acquisition: Acquisition,
        *,
        label: str = "Scalar Propagator",
        **options: Any,
    ):
        super().__init__(model_space, acquisition, label=label, **options)
