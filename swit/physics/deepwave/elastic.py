"""Isotropic elastic deepwave propagator.

Pairs the deepwave ``elastic`` engine adapter with the public
:class:`ElasticPropagator`. Shared machinery lives in
:mod:`~swit.physics.deepwave.base`; the shared options are documented in
the package docstring.
"""

from __future__ import annotations

from typing import Any

import torch.nn.functional as F

from swit.core.acquisition import Acquisition
from swit.core.spaces import ModelSpace
from swit.physics.deepwave.base import (
    _deepwave,
    _DeepwavePropagator,
    _EngineBase,
)

__all__ = ["ElasticPropagator"]


class _ElasticEngine(_EngineBase):
    """Deepwave isotropic elastic propagator wrapper.

    Converts ``(vp, vs, ro)`` to Lamé parameters and buoyancy per call
    (autograd carries the chain back to the model tensor). ``m`` is the
    stacked model: ``m[0]`` = vp, ``m[1]`` = vs, ``m[2]`` = ro.
    """

    _dw_func = "elastic"

    def _set_model(self, m, n_air: int = 0) -> None:
        lamb, mu, buoyancy = self._to_lambmuro(m)
        if n_air:
            # Free surface by the improved vacuum formulation (Zeng et al.,
            # 2012): ``n_air`` rows of lamb = mu = buoyancy = 0 above the
            # solid. Padding the *derived* parameters keeps the model
            # gradient exact and free of any padding bookkeeping.
            pad = [0, 0] * (lamb.dim() - 1) + [n_air, 0]  # torch pads last dim first
            lamb, mu, buoyancy = (F.pad(t, pad) for t in (lamb, mu, buoyancy))
        self.lamb, self.mu, self.buoyancy = lamb, mu, buoyancy

    def __call__(self, *loc_amp_comps):
        """Run the elastic propagator; z comps are used in 3-D only."""
        return self._run_multicomponent(
            _deepwave().elastic,
            {
                "lamb": self.lamb.to(self._device),
                "mu": self.mu.to(self._device),
                "buoyancy": self.buoyancy.to(self._device),
            },
            *loc_amp_comps,
        )

    @staticmethod
    def _to_lambmuro(m):
        r"""``(vp, vs, ro) -> (lamb, mu, buoyancy)``.

        $\lambda = \rho (v_p^2 - 2 v_s^2)$, $\mu = \rho v_s^2$,
        $b = 1 / (\rho + 10^{-10})$.
        """
        vp, vs, ro = m[0], m[1], m[2]
        lamb = ro * (vp**2 - 2 * vs**2)
        mu = ro * vs**2
        buoyancy = 1.0 / (ro + 1e-10)
        return lamb, mu, buoyancy


class ElasticPropagator(_DeepwavePropagator):
    """Isotropic elastic wave propagator.

    Requires ``('vp', 'vs', 'ro')`` model fields; supports force-vector
    (``'fz'``/``'fy'``/``'fx'``) and moment-tensor (``'mt'``) sources and
    multi-component receivers. Velocities and density are converted to
    Lamé parameters and buoyancy inside the engine (autograd carries the
    chain back to the model).

    With ``free_surface=True`` (the default) the top of the model is a
    traction-free surface implemented by the improved vacuum formulation
    (Zeng et al., 2012): the engine pads ``accuracy // 2`` rows of vacuum
    (``lamb = mu = buoyancy = 0``) above the first model row, so Rayleigh
    waves propagate along ``z = oz``. A zero-width PML alone would be a
    *rigid* edge in deepwave. Source and receiver depths are physical
    coordinates in the model space as always; the padding is internal.

    Parameters
    ----------
    model_space : ModelSpace
        Model grid with ``fields=('vp', 'vs', 'ro')``.
    acquisition : Acquisition
        Frozen acquisition; ``src_comp='mt'`` requires
        ``acquisition.moment_tensor`` (symmetric ``(nsrc, 3, 3)``, indices
        in ``(z, y, x)`` order). In 2-D only the in-plane components are
        injected — ``Mzz = M[0,0]``, ``Mxx = M[2,2]``, and the shear
        ``Mzx = M[0,2]``; the out-of-plane ``My*`` entries do not radiate.
    **options
        Shared deepwave options — see the package docstring.
    """

    physics = "elastic"
    _fields = ("vp", "vs", "ro")
    _engine_cls = _ElasticEngine

    def __init__(
        self,
        model_space: ModelSpace,
        acquisition: Acquisition,
        *,
        label: str = "Elastic Propagator",
        **options: Any,
    ):
        super().__init__(model_space, acquisition, label=label, **options)
