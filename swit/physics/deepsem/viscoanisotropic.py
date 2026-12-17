r"""Spectral-element **visco-anisotropic** elastic propagators (2-D and 3-D).

A seamless join of the two existing families: the memory-variable march /
relaxation model / checkpointing from :mod:`swit.physics.deepsem.viscoelastic`
and the Thomsen (VTI/TTI) -> Voigt stiffness build from
:mod:`swit.physics.deepsem.anisotropic`. The only genuinely new physics is the
*unrelaxed anisotropic* stress ``sigma^U = C^U : eps`` -- everything else (the
isotropic bulk/shear memory variables, their exponential update, the source /
receiver / sponge / checkpoint machinery) is reused verbatim.

Formulation (SPECFEM / Komatitsch & Tromp 1999)
-----------------------------------------------
Visco-anisotropic propagation uses ``sigma = C^U : eps - sum_l R_l`` where
``C^U`` is the **unrelaxed** anisotropic stiffness and ``R_l`` are **isotropic**
memory variables (bulk driven by Qkappa on the dilatation, deviatoric by Qmu on
the deviatoric strain) -- attenuation is shear/bulk-isotropic, all anisotropy
lives in ``C^U``. This is the standard production choice: "attenuation is mainly
controlled by the shear quality factor, such that only the time dependence of
the isotropic shear modulus need be accommodated."

Unrelaxed stiffness
-------------------
The reference Voigt tensor ``C_ref`` is built from the Thomsen parameters at the
reference frequency ``f_ref``. Only its *isotropic* part is made frequency
dependent: with ``mu_ref = ro vs^2``, ``kappa_ref = ro vp^2 - c_mu ro vs^2``
and the unrelaxed ``kappa_U, mu_U`` from the shared relaxation model,

    C^U = C_ref + iso_increment(dLambda, dMu),
    dMu = mu_U - mu_ref,  dKappa = kappa_U - kappa_ref,  dLambda = dKappa - (2/d) dMu.

The isotropic increment is rotation-invariant, so it is added directly in the
physical (post-rotation) frame. This reduces exactly: ``Q -> inf`` gives the
anisotropic elastic propagator; isotropic Thomsen params give the isotropic
viscoelastic propagator. Modeling choice: the attenuating isotropic moduli are
the axial ``vp/vs`` (the SPECFEM-style simplification).

Fields
------
Required ``("vp", "vs", "ro")``; optional Thomsen (2-D: ``epsilon, delta,
theta``; 3-D: ``+ gamma, phi``) and attenuation (``qp, qs`` or ``qkappa, qmu``).
Constructor mirrors the viscoelastic one (``f_ref`` required, ``n_sls``,
``freq_band``). Fully differentiable in the Thomsen params and Q; GPU-ready and
checkpoint-compatible via the inherited machinery. The unrelaxed stiffness is
gathered to element layout once per forward (``_prepare_mats``) and contracted
against the engineering strain with a single batched Voigt GEMM per step.
"""

from __future__ import annotations

import torch

from swit.physics.deepsem.anisotropic import _AnisoBuild2DMixin, _AnisoBuild3DMixin
from swit.physics.deepsem.base import _SEM2DPropagator, _SEM3DPropagator
from swit.physics.deepsem.viscoelastic import (
    _Visco2DKernelMixin,
    _Visco3DKernelMixin,
    _ViscoMixin,
)

__all__ = [
    "SEMViscoAnisotropicElasticPropagator2D",
    "SEMViscoAnisotropicElasticPropagator3D",
]


# ===========================================================================
# 2-D visco-anisotropic physics (unrelaxed C^U + C^U:eps stress)
# ===========================================================================
class _ViscoAniso2DMixin:
    """2-D ``_materials`` (build ``C^U``) + anisotropic ``_unrelaxed_stress``."""

    def _materials(self, nodal: torch.Tensor) -> dict[str, torch.Tensor]:
        ro = self._node_field(nodal, "ro")
        vp = self._node_field(nodal, "vp")
        vs = self._node_field(nodal, "vs")
        t = self._attenuation_terms(vp, vs, ro, nodal)
        C = self._build_stiffness_2d(nodal)  # C_ref (rotated)
        d_mu = t["mu_U"] - t["mu_ref"]
        d_kappa = t["kappa_U"] - t["kappa_ref"]
        d_lambda = d_kappa - d_mu  # 2-D: 2/d = 1
        C = self._iso_increment_2d(C, d_lambda, d_mu)  # -> C^U
        return {
            "ro": ro,
            "vp": vp,
            **C,
            "drive_kappa": t["drive_kappa"],
            "drive_mu2": t["drive_mu2"],
        }

    def _prepare_mats(self, mats, geom):
        mats = super()._prepare_mats(mats, geom)  # memory drives
        # unrelaxed Voigt 3x3, element-local, gathered once per forward
        mats["C_e"] = self._voigt3_matrix(mats)[geom.ibool]
        return mats

    def _unrelaxed_stress(self, strains, theta, dev, mats):
        exx, ezz, exz = strains
        # engineering strain vector (xx, zz, 2xz) -> one batched Voigt GEMM;
        # the shot axis becomes the GEMM's N dimension (the broadcast form
        # ``C_e @ e.unsqueeze(-1)`` may materialise a B-fold copy of C_e).
        e = torch.stack((exx, ezz, 2.0 * exz), dim=-1)
        sig = (mats["C_e"] @ e.movedim(0, -1)).movedim(-1, 0)
        s_xx, s_zz, s_xz = sig.unbind(-1)
        return (s_xx, s_zz, s_xz)  # sigma^U components


class SEMViscoAnisotropicElasticPropagator2D(
    _ViscoAniso2DMixin,
    _Visco2DKernelMixin,
    _ViscoMixin,
    _AnisoBuild2DMixin,
    _SEM2DPropagator,
):
    r"""2-D **visco-anisotropic** elastic displacement SEM propagator.

    Anisotropic (VTI/TTI) unrelaxed stiffness with isotropic Qkappa/Qmu
    attenuation. Mirrors :class:`SEMAnisotropicElasticPropagator2D` for the
    elastic build and :class:`SEMViscoElasticPropagator2D` for the attenuation
    and the constructor. Reduces to the former as ``Q -> inf`` and to the latter
    for isotropic Thomsen parameters.
    """

    _required_fields = ("vp", "vs", "ro")
    _optional_fields = ("epsilon", "delta", "theta", "qp", "qs", "qkappa", "qmu")

    def __init__(self, model_space, acquisition, *, label=None, **kwargs):
        super().__init__(
            model_space,
            acquisition,
            label=label or "SEM Visco-Anisotropic Elastic Propagator (2-D)",
            **kwargs,
        )


# ===========================================================================
# 3-D visco-anisotropic physics
# ===========================================================================
class _ViscoAniso3DMixin:
    """3-D ``_materials`` (build ``C^U``) + anisotropic ``_unrelaxed_stress``."""

    def _materials(self, nodal: torch.Tensor) -> dict[str, torch.Tensor]:
        ro = self._node_field(nodal, "ro")
        vp = self._node_field(nodal, "vp")
        vs = self._node_field(nodal, "vs")
        t = self._attenuation_terms(vp, vs, ro, nodal)
        C = self._build_stiffness_3d(nodal)  # C_ref (rotated)
        d_mu = t["mu_U"] - t["mu_ref"]
        d_kappa = t["kappa_U"] - t["kappa_ref"]
        d_lambda = d_kappa - (2.0 / 3.0) * d_mu  # 3-D: 2/d = 2/3
        C = self._iso_increment_3d(C, d_lambda, d_mu)  # -> C^U
        return {
            "ro": ro,
            "vp": vp,
            "C": C,
            "drive_kappa": t["drive_kappa"],
            "drive_mu2": t["drive_mu2"],
        }

    def _prepare_mats(self, mats, geom):
        mats = super()._prepare_mats(mats, geom)  # memory drives
        # unrelaxed Voigt 6x6, element-local, gathered once per forward — the
        # (E, p1^3, 36) gather this replaces used to run every timestep
        mats["C_e"] = mats["C"][geom.ibool]
        return mats

    def _unrelaxed_stress(self, strains, theta, dev, mats):
        exx, eyy, ezz, exy, exz, eyz = strains
        # engineering strain vector in Voigt order (xx, yy, zz, 2yz, 2xz, 2xy)
        # -> one batched 6x6 GEMM (replaces 36 separate multiply-add kernels);
        # the shot axis becomes the GEMM's N dimension (the broadcast form
        # ``C_e @ e.unsqueeze(-1)`` may materialise a B-fold copy of C_e).
        e = torch.stack((exx, eyy, ezz, 2.0 * eyz, 2.0 * exz, 2.0 * exy), dim=-1)
        sig = (mats["C_e"] @ e.movedim(0, -1)).movedim(-1, 0)
        return tuple(sig.unbind(-1))  # (xx, yy, zz, yz, xz, xy)


class SEMViscoAnisotropicElasticPropagator3D(
    _ViscoAniso3DMixin,
    _Visco3DKernelMixin,
    _ViscoMixin,
    _AnisoBuild3DMixin,
    _SEM3DPropagator,
):
    r"""3-D **visco-anisotropic** elastic displacement SEM propagator.

    The 3-D twin: full per-node Voigt ``C^U`` (VTI/TTI) with isotropic
    Qkappa/Qmu attenuation. Reduces to
    :class:`SEMAnisotropicElasticPropagator3D` as ``Q -> inf`` and to
    :class:`SEMViscoElasticPropagator3D` for isotropic Thomsen parameters.
    """

    _required_fields = ("vp", "vs", "ro")
    _optional_fields = (
        "epsilon",
        "delta",
        "gamma",
        "theta",
        "phi",
        "qp",
        "qs",
        "qkappa",
        "qmu",
    )

    def __init__(self, model_space, acquisition, *, label=None, **kwargs):
        super().__init__(
            model_space,
            acquisition,
            label=label or "SEM Visco-Anisotropic Elastic Propagator (3-D)",
            **kwargs,
        )
