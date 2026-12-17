"""Linearized scalar (Born) deepwave propagator.

Pairs the deepwave ``scalar_born`` engine adapter with the public
:class:`ScalarBornPropagator`. Shared machinery lives in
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

__all__ = ["ScalarBornPropagator"]


class _ScalarBornEngine(_EngineBase):
    """Deepwave scalar Born (linearized) propagator wrapper.

    Models single-scattered data from a scattering perturbation ``m`` in a
    fixed background velocity ``v`` (the required per-call keyword).
    """

    _dw_func = "scalar_born"

    def _set_model(self, m, v=None) -> None:
        if v is None:
            raise ValueError(
                "Background velocity 'v' must be provided for the Born "
                "operator: F(m, v=background)"
            )
        self.v = v  # background velocity model
        self.scatter = m  # scattering model (inversion unknown)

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
        """Run the scalar Born propagator; only the pressure comps are used."""
        if src_amp_p is not None:
            # Same 'pr' convention as the scalar engine: A = -w / vol
            # (see _ScalarEngine.__call__).
            src_amp_p = -src_amp_p / float(np.prod(self.grid_spacing))
        pr = _deepwave().scalar_born(
            self.v.to(self._device),
            self.scatter.to(self._device),
            source_amplitudes=src_amp_p,
            source_locations=src_loc_p,
            receiver_locations=rec_loc_p,
            **self._propagator_kwargs(),
        )[-1]

        empty = torch.empty(0, device=self._device)
        return pr, empty, empty, empty


class ScalarBornPropagator(_DeepwavePropagator):
    """Linearized constant-density scalar (Born) propagator.

    The operator input ``m`` is the *scattering perturbation* (the
    imaging/LSRTM unknown); the *background* velocity is supplied per call
    as ``F(m, v=background)``. This dedicated deepwave ``scalar_born``
    path is the
    reference Born/migration operator: generic ``Operator.linearize``
    exists, but field-scale imaging uses this class.

    Parameters
    ----------
    model_space : ModelSpace
        Model grid with ``fields=('vp',)`` — the perturbation lives on the
        same grid as the background.
    acquisition : Acquisition
        Frozen acquisition (pressure sources/receivers only).
    **options
        Shared deepwave options — see the package docstring.

    Examples
    --------
    >>> B = ScalarBornPropagator(space, acq)          # doctest: +SKIP
    >>> d_scat = B(dm, v=v0)                          # doctest: +SKIP
    """

    physics = "scalar_born"
    _fields = ("vp",)
    _engine_cls = _ScalarBornEngine

    def __init__(
        self,
        model_space: ModelSpace,
        acquisition: Acquisition,
        *,
        label: str = "Scalar Born Propagator",
        **options: Any,
    ):
        super().__init__(model_space, acquisition, label=label, **options)
