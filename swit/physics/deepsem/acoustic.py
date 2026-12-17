r"""Scalar acoustic spectral-element propagators (2-D quads, 3-D hexes)."""

from __future__ import annotations

import torch

from swit.physics.deepsem.base import _SEM2DPropagator, _SEM3DPropagator

__all__ = [
    "SEMAcousticPropagator2D",
    "SEMAcousticPropagator3D",
]


class SEMAcousticPropagator2D(_SEM2DPropagator):
    """Scalar second-order acoustic SEM propagator.

    Density-consistent weak form: the diagonal mass carries ``ro`` and the
    stiffness carries ``kappa = ro vp**2``, so the propagation speed is
    ``vp``. Domain fields ``("vp",)`` or ``("vp", "ro")`` (``ro`` defaults to
    1). Sources: ``src_comp="pr"``; receivers record the scalar field under
    ``rec_comp=("pr",)``. See the class options (degree, nx/nz_elements, mesh,
    sponge_* damping, checkpoint_segments) documented on
    the base backend.
    """

    _ncomp_state = 1
    _src_map = {"pr": 0}
    _rec_map = {"pr": 0}
    _required_fields = ("vp",)
    _optional_fields = ("ro",)

    def __init__(self, model_space, acquisition, *, label=None, **kwargs):
        super().__init__(
            model_space,
            acquisition,
            label=label or "SEM Acoustic Propagator (2-D)",
            **kwargs,
        )

    def _materials(self, nodal: torch.Tensor) -> dict[str, torch.Tensor]:
        vp = self._node_field(nodal, "vp")
        ro = self._node_field(nodal, "ro", default=1.0)
        kappa = ro * vp**2
        return {"ro": ro, "vp": vp, "kappa": kappa}

    def _prepare_mats(self, mats, geom):
        # march-invariant element-local gather, hoisted out of the timestep loop
        mats = super()._prepare_mats(mats, geom)
        mats["kappa_e"] = mats["kappa"][geom.ibool]
        return mats

    def _source_amplitude(self, w, mats, src_idx, src_w):
        """'pr' convention: nodal force is ``kappa_src * w`` (differentiable).

        ``kappa`` is sampled with the same stencil that injects the source, so
        an off-node source sees the interpolated bulk modulus at its own
        position rather than that of whichever node happened to be nearest.
        """
        kappa_src = self._sample_at_source(mats["kappa"], src_idx, src_w)
        return w * kappa_src.unsqueeze(-1)

    def _stiffness(self, field, mats, geom):
        # K u = int kappa grad(v) . grad(u), assembled matrix-free.
        u_e = self._gather(field, geom.ibool)
        du_dx, du_dz = self._local_gradients(
            u_e, geom.deriv, geom.xix, geom.etax, geom.xiz, geom.etaz
        )
        kappa_e = mats["kappa_e"]
        local = self._weak_action(
            kappa_e * du_dx,
            kappa_e * du_dz,
            geom.deriv,
            geom.wj,
            geom.xix,
            geom.etax,
            geom.xiz,
            geom.etaz,
        )
        return self._scatter_add(local, field, geom.ibool_flat)


class SEMAcousticPropagator3D(_SEM3DPropagator):
    """Scalar second-order acoustic 3-D SEM propagator.

    Density-consistent weak form (mass carries ``ro``, stiffness carries
    ``kappa = ro vp**2``). Domain fields ``("vp",)`` or ``("vp", "ro")``.
    Sources ``src_comp="pr"``; receivers ``rec_comp=("pr",)``.
    """

    _ncomp_state = 1
    _src_map = {"pr": 0}
    _rec_map = {"pr": 0}
    _required_fields = ("vp",)
    _optional_fields = ("ro",)

    def __init__(self, model_space, acquisition, *, label=None, **kwargs):
        super().__init__(
            model_space,
            acquisition,
            label=label or "SEM Acoustic Propagator (3-D)",
            **kwargs,
        )

    def _materials(self, nodal):
        vp = self._node_field(nodal, "vp")
        ro = self._node_field(nodal, "ro", default=1.0)
        return {"ro": ro, "vp": vp, "kappa": ro * vp**2}

    def _prepare_mats(self, mats, geom):
        mats = super()._prepare_mats(mats, geom)
        mats["kappa_e"] = mats["kappa"][geom.ibool]
        return mats

    def _source_amplitude(self, w, mats, src_idx, src_w):
        kappa_src = self._sample_at_source(mats["kappa"], src_idx, src_w)
        return w * kappa_src.unsqueeze(-1)

    def _stiffness(self, field, mats, geom):
        u_e = self._gather(field, geom.ibool)
        dx, dy, dz = self._local_gradients(u_e, geom)
        ke = mats["kappa_e"]
        local = self._weak_action(ke * dx, ke * dy, ke * dz, geom)
        return self._scatter_add(local, field, geom.ibool_flat)
