r"""Isotropic elastic spectral-element propagators (2-D quads, 3-D hexes)."""

from __future__ import annotations

import torch

from swit.physics.deepsem.base import _SEM2DPropagator, _SEM3DPropagator

__all__ = [
    "SEMElasticPropagator2D",
    "SEMElasticPropagator3D",
]


class SEMElasticPropagator2D(_SEM2DPropagator):
    """2-D isotropic elastic displacement SEM propagator.

    Isotropic stress ``sigma = lambda tr(eps) I + 2 mu eps``. Domain fields
    ``("vp", "vs", "ro")``. Sources are point forces (``"fx"``/``"fz"``) or
    moment tensors (``"mt"``); ``rec_comp`` from ``("vx", "vz")`` records
    particle *velocity*.
    """

    _ncomp_state = 2
    _src_map = {"fx": 0, "fz": 1}
    _rec_map = {"vx": 0, "vz": 1}
    _required_fields = ("vp", "vs", "ro")
    _supports_mt = True
    _record_velocity = True

    def __init__(self, model_space, acquisition, *, label=None, **kwargs):
        super().__init__(
            model_space,
            acquisition,
            label=label or "SEM Elastic Propagator (2-D)",
            **kwargs,
        )

    def _materials(self, nodal: torch.Tensor) -> dict[str, torch.Tensor]:
        vp = self._node_field(nodal, "vp")
        vs = self._node_field(nodal, "vs")
        ro = self._node_field(nodal, "ro")
        mu = ro * vs**2
        lam = ro * vp**2 - 2.0 * mu
        return {"ro": ro, "vp": vp, "vs": vs, "lam": lam, "mu": mu}

    def _prepare_mats(self, mats, geom):
        # march-invariant element-local gathers, hoisted out of the march
        mats = super()._prepare_mats(mats, geom)
        ib = geom.ibool
        mats["lam_e"] = mats["lam"][ib]
        mats["mu_e"] = mats["mu"][ib]
        mats["lam2mu_e"] = mats["lam_e"] + 2.0 * mats["mu_e"]
        return mats

    def _stiffness(self, field, mats, geom):
        u_e = self._gather(field, geom.ibool)  # (B, 2, E, p1, p1)
        # both displacement components in one batched call (the einsums
        # broadcast over the leading (B, C) dims)
        du_dx, du_dz = self._local_gradients(
            u_e, geom.deriv, geom.xix, geom.etax, geom.xiz, geom.etaz
        )
        dux_dx, duz_dx = du_dx.unbind(1)
        dux_dz, duz_dz = du_dz.unbind(1)
        lam_e, lam2mu_e, mu_e = mats["lam_e"], mats["lam2mu_e"], mats["mu_e"]
        sigma_xx = lam2mu_e * dux_dx + lam_e * duz_dz
        sigma_zz = lam_e * dux_dx + lam2mu_e * duz_dz
        sigma_xz = mu_e * (dux_dz + duz_dx)
        local = self._weak_action(
            torch.stack((sigma_xx, sigma_xz), dim=1),
            torch.stack((sigma_xz, sigma_zz), dim=1),
            geom.deriv,
            geom.wj,
            geom.xix,
            geom.etax,
            geom.xiz,
            geom.etaz,
        )
        return self._scatter_add(local, field, geom.ibool_flat)


class SEMElasticPropagator3D(_SEM3DPropagator):
    """3-D isotropic elastic displacement SEM propagator.

    Isotropic stress ``sigma = lambda tr(eps) I + 2 mu eps`` with three
    displacement components. Domain fields ``("vp", "vs", "ro")``. Sources are
    point forces (``"fx"``/``"fy"``/``"fz"``) or moment tensors (``"mt"``);
    ``rec_comp`` from ``("vx", "vy", "vz")`` records particle velocity.
    """

    _ncomp_state = 3
    _src_map = {"fx": 0, "fy": 1, "fz": 2}
    _rec_map = {"vx": 0, "vy": 1, "vz": 2}
    _required_fields = ("vp", "vs", "ro")
    _supports_mt = True
    _record_velocity = True

    def __init__(self, model_space, acquisition, *, label=None, **kwargs):
        super().__init__(
            model_space,
            acquisition,
            label=label or "SEM Elastic Propagator (3-D)",
            **kwargs,
        )

    def _materials(self, nodal):
        vp = self._node_field(nodal, "vp")
        vs = self._node_field(nodal, "vs")
        ro = self._node_field(nodal, "ro")
        mu = ro * vs**2
        lam = ro * vp**2 - 2.0 * mu
        return {"ro": ro, "vp": vp, "vs": vs, "lam": lam, "mu": mu}

    def _prepare_mats(self, mats, geom):
        mats = super()._prepare_mats(mats, geom)
        ib = geom.ibool
        mats["lam_e"] = mats["lam"][ib]
        mats["mu_e"] = mats["mu"][ib]
        return mats

    def _stiffness(self, field, mats, geom):
        u_e = self._gather(field, geom.ibool)  # (B, 3, E, p1,p1,p1)
        # all three components in one batched call; dX[:, c] = d u_c / dx etc.
        dX, dY, dZ = self._local_gradients(u_e, geom)
        dxx, dyx, dzx = dX.unbind(1)  # d{ux,uy,uz}/dx
        dxy, dyy, dzy = dY.unbind(1)  # d{ux,uy,uz}/dy
        dxz, dyz, dzz = dZ.unbind(1)  # d{ux,uy,uz}/dz
        lam, mu = mats["lam_e"], mats["mu_e"]
        tr = dxx + dyy + dzz
        sxx = lam * tr + 2.0 * mu * dxx
        syy = lam * tr + 2.0 * mu * dyy
        szz = lam * tr + 2.0 * mu * dzz
        sxy = mu * (dxy + dyx)
        sxz = mu * (dxz + dzx)
        syz = mu * (dyz + dzy)
        local = self._weak_action(
            torch.stack((sxx, sxy, sxz), dim=1),
            torch.stack((sxy, syy, syz), dim=1),
            torch.stack((sxz, syz, szz), dim=1),
            geom,
        )
        return self._scatter_add(local, field, geom.ibool_flat)
