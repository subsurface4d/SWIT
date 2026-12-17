r"""General-anisotropic elastic spectral-element propagators (2-D quads, 3-D hexes).

The Thomsen (VTI/TTI) -> Voigt stiffness build and its differentiable rotation
are factored into :class:`_AnisoBuild2DMixin` / :class:`_AnisoBuild3DMixin`
so the **visco-anisotropic** propagators (see
:mod:`swit.physics.deepsem.viscoanisotropic`) reuse exactly the same stiffness
construction, plus an ``_iso_increment_*`` helper that bumps only the isotropic
part of a stiffness (used to form the unrelaxed tensor ``C^U``).

The rotation is implemented as the Bond transformation ``C' = M(R) C M(R)^T``
(Auld, 1973) — algebraically identical to the 4th-order tensor rotation
``C'_ijkl = R_ia R_jb R_kc R_ld C_abcd`` (verified to machine precision) but
with no rank-4 intermediate: just two batched Voigt-sized GEMMs.
"""

from __future__ import annotations

import torch

from swit.physics.deepsem.base import _SEM2DPropagator, _SEM3DPropagator

__all__ = [
    "SEMAnisotropicElasticPropagator2D",
    "SEMAnisotropicElasticPropagator3D",
]

# Voigt pair orderings used by the Bond transformation below.
_VOIGT_PAIRS_3D = ((0, 0), (1, 1), (2, 2), (1, 2), (0, 2), (0, 1))
_VOIGT_PAIRS_2D = ((0, 0), (1, 1), (0, 1))


def _bond_matrix(R: torch.Tensor, pairs) -> torch.Tensor:
    r"""Bond stress-transformation matrix ``M(R)`` with ``C' = M C M^T``.

    ``R`` is a batch of rotation matrices ``(n, d, d)``; ``pairs`` the Voigt
    index pairs (3 in 2-D, 6 in 3-D). ``M[r, c] = R[i,k] R[j,l] + R[i,l]
    R[j,k]`` (second term only for shear columns ``k != l``) with ``(i, j)`` /
    ``(k, l)`` the row/column pairs. Differentiable in ``R``.
    """
    n = R.shape[0]
    m = len(pairs)
    M = torch.empty(n, m, m, device=R.device, dtype=R.dtype)
    for r, (i, j) in enumerate(pairs):
        for c, (k, l) in enumerate(pairs):
            entry = R[:, i, k] * R[:, j, l]
            if k != l:
                entry = entry + R[:, i, l] * R[:, j, k]
            M[:, r, c] = entry
    return M


def _safe_c13(dta, c33, c_shear):
    r"""Thomsen ``C13 = sqrt(2 delta C33 (C33 - C55) + (C33 - C55)^2) - C55``
    with a floored sqrt argument.

    Clamping the argument at exactly zero poisons gradients: ``d sqrt/dx ->
    inf`` at 0, and ``inf * 0`` (the clamp's zero subgradient) is NaN — and
    inversions over ``delta`` drive nodes to exactly this admissibility
    boundary while the forward pass stays finite. The detached relative floor
    keeps the gradient finite at a negligible (~1e-6 relative) value cost;
    below the boundary the gradient is one-sided (zero).
    """
    gap = c33 - c_shear
    arg = 2.0 * dta * c33 * gap + gap * gap
    floor = 1.0e-12 * (c33 * c33).detach()
    return torch.sqrt(torch.maximum(arg, floor)) - c_shear


# ===========================================================================
# 2-D anisotropic stiffness build (shared)
# ===========================================================================
class _AnisoBuild2DMixin:
    """In-plane monoclinic/TTI stiffness (``c11,c13,c15,c33,c35,c55``) from
    ``(vp,vs,ro)`` (+ Thomsen ``epsilon,delta`` for VTI, + ``theta`` for TTI)."""

    def _build_stiffness_2d(self, nodal) -> dict[str, torch.Tensor]:
        """Reference (frequency-independent) Voigt constants, post-rotation."""
        vp = self._node_field(nodal, "vp")
        vs = self._node_field(nodal, "vs")
        ro = self._node_field(nodal, "ro")
        eps = self._node_field(nodal, "epsilon", default=0.0)
        dta = self._node_field(nodal, "delta", default=0.0)
        c33 = ro * vp**2
        c55 = ro * vs**2
        c11 = (1.0 + 2.0 * eps) * c33
        c13 = _safe_c13(dta, c33, c55)
        c15 = torch.zeros_like(c33)
        c35 = torch.zeros_like(c33)
        if "theta" in self.domain.fields:  # type: ignore[attr-defined]
            theta = self._node_field(nodal, "theta")
            c11, c13, c15, c33, c35, c55 = self._rotate_tti(c11, c13, c33, c55, theta)
        return {
            "c11": c11,
            "c13": c13,
            "c15": c15,
            "c33": c33,
            "c35": c35,
            "c55": c55,
        }

    @staticmethod
    def _iso_increment_2d(
        C: dict[str, torch.Tensor],
        d_lambda: torch.Tensor,
        d_mu: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """Add an isotropic stiffness ``(d_lambda, d_mu)`` to a 2-D Voigt set.

        Isotropic tensors are rotation-invariant (``c15=c35=0`` in every frame),
        so this is exact whether ``C`` is in the crystal or physical frame.
        """
        d_norm = d_lambda + 2.0 * d_mu
        return {
            "c11": C["c11"] + d_norm,
            "c33": C["c33"] + d_norm,
            "c13": C["c13"] + d_lambda,
            "c15": C["c15"],
            "c35": C["c35"],
            "c55": C["c55"] + d_mu,
        }

    @staticmethod
    def _voigt3_matrix(mats: dict[str, torch.Tensor]) -> torch.Tensor:
        """Per-node Voigt ``3x3`` (rows/cols xx, zz, xz) from the six constants."""
        c11 = mats["c11"]
        n = c11.shape[0]
        C = torch.empty(n, 3, 3, device=c11.device, dtype=c11.dtype)
        C[:, 0, 0] = c11
        C[:, 1, 1] = mats["c33"]
        C[:, 2, 2] = mats["c55"]
        C[:, 0, 1] = C[:, 1, 0] = mats["c13"]
        C[:, 0, 2] = C[:, 2, 0] = mats["c15"]
        C[:, 1, 2] = C[:, 2, 1] = mats["c35"]
        return C

    @staticmethod
    def _rotate_tti(c11, c13, c33, c55, theta):
        r"""Rotate a VTI stiffness by tilt ``theta`` -> monoclinic 2-D constants
        via the 2-D Bond transformation ``C' = M C M^T`` (equal to the 4th-order
        tensor rotation, without the rank-4 intermediate).

        ``rot`` is $R_y(\theta)$ restricted to the in-plane axes ``(x, z)``, so
        the symmetry axis lands at ``R e_z = (sin theta, cos theta)``: tilted
        toward **+x**, which is what
        :meth:`_AnisoBuild3DMixin._rotate_voigt` produces at azimuth
        ``phi = 0``. The transposed form ``[[cos, -sin], [sin, cos]]`` tilts it
        toward ``-x`` instead — same ``|C15|``, opposite sign, i.e. a dipping
        medium mirrored about the vertical and a ``theta`` inversion that
        recovers the wrong-sign dip. ``C11, C13, C33, C55`` are unchanged
        either way, so isotropic and VTI runs cannot see the difference.
        """
        n = c11.shape[0]
        dev, dt = c11.device, c11.dtype
        cos, sin = torch.cos(theta), torch.sin(theta)
        rot = torch.zeros(n, 2, 2, device=dev, dtype=dt)
        rot[:, 0, 0] = cos
        rot[:, 0, 1] = sin
        rot[:, 1, 0] = -sin
        rot[:, 1, 1] = cos
        C = torch.zeros(n, 3, 3, device=dev, dtype=dt)
        C[:, 0, 0] = c11
        C[:, 1, 1] = c33
        C[:, 2, 2] = c55
        C[:, 0, 1] = C[:, 1, 0] = c13
        M = _bond_matrix(rot, _VOIGT_PAIRS_2D)
        Cr = M @ C @ M.transpose(-1, -2)
        return (
            Cr[:, 0, 0],
            Cr[:, 0, 1],
            Cr[:, 0, 2],
            Cr[:, 1, 1],
            Cr[:, 1, 2],
            Cr[:, 2, 2],
        )


class SEMAnisotropicElasticPropagator2D(_AnisoBuild2DMixin, _SEM2DPropagator):
    r"""2-D general-anisotropic elastic displacement SEM propagator.

    In-plane monoclinic/TTI stiffness with six constants ``C11, C13, C15, C33,
    C35, C55``; :meth:`_materials` populates them from ``("vp", "vs", "ro")``
    (isotropic), ``+("epsilon", "delta")`` (VTI, Thomsen 1986), and ``+"theta"``
    (TTI via a differentiable Bond rotation). Sources, receivers, moment
    tensors, mesh/sponge options, and checkpointing match
    :class:`SEMElasticPropagator2D`.
    """

    _ncomp_state = 2
    _src_map = {"fx": 0, "fz": 1}
    _rec_map = {"vx": 0, "vz": 1}
    _required_fields = ("vp", "vs", "ro")
    _optional_fields = ("epsilon", "delta", "theta")
    _supports_mt = True
    _record_velocity = True

    def __init__(self, model_space, acquisition, *, label=None, **kwargs):
        super().__init__(
            model_space,
            acquisition,
            label=label or "SEM Anisotropic Elastic Propagator (2-D)",
            **kwargs,
        )

    def _materials(self, nodal: torch.Tensor) -> dict[str, torch.Tensor]:
        ro = self._node_field(nodal, "ro")
        vp = self._node_field(nodal, "vp")
        return {"ro": ro, "vp": vp, **self._build_stiffness_2d(nodal)}

    def _prepare_mats(self, mats, geom):
        # march-invariant element-local gather, hoisted out of the march
        mats = super()._prepare_mats(mats, geom)
        mats["C_e"] = self._voigt3_matrix(mats)[geom.ibool]  # (E, p1, p1, 3, 3)
        return mats

    def _stiffness(self, field, mats, geom):
        u_e = self._gather(field, geom.ibool)  # (B, 2, E, p1, p1)
        # both components in one batched call
        du_dx, du_dz = self._local_gradients(
            u_e, geom.deriv, geom.xix, geom.etax, geom.xiz, geom.etaz
        )
        dux_dx, duz_dx = du_dx.unbind(1)
        dux_dz, duz_dz = du_dz.unbind(1)
        # engineering strain vector (xx, zz, 2xz) -> stress via one batched
        # GEMM. The shot axis is moved into the GEMM's N dimension: the naive
        # broadcast form ``C_e @ e.unsqueeze(-1)`` broadcasts C_e over B,
        # which torch.matmul may materialise as a B-fold copy of the element
        # stiffness every timestep.
        e = torch.stack((dux_dx, duz_dz, dux_dz + duz_dx), dim=-1)
        sig = (mats["C_e"] @ e.movedim(0, -1)).movedim(-1, 0)
        sigma_xx, sigma_zz, sigma_xz = sig.unbind(-1)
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


# ===========================================================================
# 3-D anisotropic stiffness build (shared)
# ===========================================================================
# Voigt index order used here: 0=xx, 1=yy, 2=zz, 3=yz, 4=xz, 5=xy.
class _AnisoBuild3DMixin:
    """Per-node Voigt ``6x6`` stiffness from ``(vp,vs,ro)`` (+ Thomsen
    ``epsilon,delta,gamma`` for VTI, + ``theta,phi`` for TTI)."""

    def _build_stiffness_3d(self, nodal) -> torch.Tensor:
        """Reference (frequency-independent) Voigt ``6x6``, post-rotation."""
        ro = self._node_field(nodal, "ro")
        vp = self._node_field(nodal, "vp")
        vs = self._node_field(nodal, "vs")
        eps = self._node_field(nodal, "epsilon", default=0.0)
        dta = self._node_field(nodal, "delta", default=0.0)
        gam = self._node_field(nodal, "gamma", default=0.0)
        n = ro.shape[0]
        dev, dt = ro.device, ro.dtype
        c33 = ro * vp**2
        c44 = ro * vs**2  # = C55
        c11 = (1.0 + 2.0 * eps) * c33  # = C22
        c66 = (1.0 + 2.0 * gam) * c44
        c13 = _safe_c13(dta, c33, c44)
        c12 = c11 - 2.0 * c66
        C = torch.zeros(n, 6, 6, device=dev, dtype=dt)
        C[:, 0, 0] = c11
        C[:, 1, 1] = c11
        C[:, 2, 2] = c33
        C[:, 3, 3] = c44
        C[:, 4, 4] = c44
        C[:, 5, 5] = c66
        C[:, 0, 1] = C[:, 1, 0] = c12
        C[:, 0, 2] = C[:, 2, 0] = c13
        C[:, 1, 2] = C[:, 2, 1] = c13
        if "theta" in self.domain.fields:  # type: ignore[attr-defined]
            theta = self._node_field(nodal, "theta")
            phi = self._node_field(nodal, "phi", default=0.0)
            C = self._rotate_voigt(C, theta, phi)
        return C

    @staticmethod
    def _iso_increment_3d(
        C: torch.Tensor,
        d_lambda: torch.Tensor,
        d_mu: torch.Tensor,
    ) -> torch.Tensor:
        """Add an isotropic stiffness ``(d_lambda, d_mu)`` to a Voigt ``6x6``.

        Isotropic tensors are rotation-invariant, so this is exact in any frame.
        """
        inc = torch.zeros_like(C)
        d_norm = d_lambda + 2.0 * d_mu
        inc[:, 0, 0] = d_norm
        inc[:, 1, 1] = d_norm
        inc[:, 2, 2] = d_norm
        inc[:, 0, 1] = inc[:, 1, 0] = d_lambda
        inc[:, 0, 2] = inc[:, 2, 0] = d_lambda
        inc[:, 1, 2] = inc[:, 2, 1] = d_lambda
        inc[:, 3, 3] = d_mu
        inc[:, 4, 4] = d_mu
        inc[:, 5, 5] = d_mu
        return C + inc

    @classmethod
    def _rotate_voigt(cls, C, theta, phi):
        r"""Rotate a per-node stiffness by tilt ``theta`` (from vertical) and
        azimuth ``phi`` via the Bond transformation ``C' = M(R) C M(R)^T`` —
        algebraically equal to the 4th-order rotation ``C'_ijkl = R_ia R_jb
        R_kc R_ld C_abcd`` but without the ``(n, 3, 3, 3, 3)`` intermediate.
        ``R`` tilts the symmetry axis ``z`` toward the azimuth ``phi`` in the
        horizontal plane by ``theta``. Differentiable in all inputs.
        """
        n = C.shape[0]
        dev, dt = C.device, C.dtype
        ct, st = torch.cos(theta), torch.sin(theta)
        cp, sp = torch.cos(phi), torch.sin(phi)
        # Rz(phi) @ Ry(theta): tilt z-axis by theta toward azimuth phi.
        R = torch.zeros(n, 3, 3, device=dev, dtype=dt)
        R[:, 0, 0] = cp * ct
        R[:, 0, 1] = -sp
        R[:, 0, 2] = cp * st
        R[:, 1, 0] = sp * ct
        R[:, 1, 1] = cp
        R[:, 1, 2] = sp * st
        R[:, 2, 0] = -st
        R[:, 2, 1] = 0.0
        R[:, 2, 2] = ct
        M = _bond_matrix(R, _VOIGT_PAIRS_3D)
        return M @ C @ M.transpose(-1, -2)


class SEMAnisotropicElasticPropagator3D(_AnisoBuild3DMixin, _SEM3DPropagator):
    r"""3-D general-anisotropic elastic displacement SEM propagator.

    The stress law is the full per-node Voigt stiffness ``sigma = C : eps`` with
    ``C`` a symmetric ``6x6`` (up to 21 independent constants). :meth:`_materials`
    builds ``C`` differentiably from the model fields:

    - **isotropic** — ``("vp", "vs", "ro")``: the Lamé stiffness (bit-for-bit
      the physics of :class:`SEMElasticPropagator3D` up to the material build).
    - **VTI** — add Thomsen ``("epsilon", "delta", "gamma")`` (vertical symmetry
      axis ``z``): ``C33=ro vp^2``, ``C44=C55=ro vs^2``,
      ``C11=C22=(1+2eps)C33``, ``C66=(1+2gamma)C44``,
      ``C13=C23=sqrt(2 delta C33 (C33-C44)+(C33-C44)^2)-C44``, ``C12=C11-2C66``.
    - **TTI** — add ``"theta"`` (tilt from vertical) and optionally ``"phi"``
      (azimuth): the VTI tensor is rotated by a differentiable Bond
      transformation, filling the off-symmetry constants.

    Because the Thomsen build and rotation are plain differentiable torch,
    autograd returns model gradients directly in the chosen parameters.
    Absorbing boundaries use the mass-proportional ``sponge`` (widen it for
    strong anisotropy).
    """

    _ncomp_state = 3
    _src_map = {"fx": 0, "fy": 1, "fz": 2}
    _rec_map = {"vx": 0, "vy": 1, "vz": 2}
    _required_fields = ("vp", "vs", "ro")
    _optional_fields = ("epsilon", "delta", "gamma", "theta", "phi")
    _supports_mt = True
    _record_velocity = True

    def __init__(self, model_space, acquisition, *, label=None, **kwargs):
        super().__init__(
            model_space,
            acquisition,
            label=label or "SEM Anisotropic Elastic Propagator (3-D)",
            **kwargs,
        )

    def _materials(self, nodal):
        ro = self._node_field(nodal, "ro")
        vp = self._node_field(nodal, "vp")
        vs = self._node_field(nodal, "vs")
        return {"ro": ro, "vp": vp, "vs": vs, "C": self._build_stiffness_3d(nodal)}

    def _prepare_mats(self, mats, geom):
        # The single biggest march hoist in the package: gathering the 6x6
        # stiffness to element layout once instead of every timestep (an
        # (E, p1^3, 36) tensor per step, plus its backward scatter).
        mats = super()._prepare_mats(mats, geom)
        mats["C_e"] = mats["C"][geom.ibool]  # (E, p1, p1, p1, 6, 6)
        return mats

    def _stiffness(self, field, mats, geom):
        u_e = self._gather(field, geom.ibool)
        # all three components in one batched call; dX[:, c] = d u_c / dx etc.
        dX, dY, dZ = self._local_gradients(u_e, geom)
        dxx, dyx, dzx = dX.unbind(1)
        dxy, dyy, dzy = dY.unbind(1)
        dxz, dyz, dzz = dZ.unbind(1)
        # engineering strain vector (xx, yy, zz, 2yz, 2xz, 2xy) -> stress via
        # one batched 6x6 GEMM (replaces 36 separate multiply-add kernels).
        # The shot axis is moved into the GEMM's N dimension: the naive
        # broadcast form ``C_e @ e.unsqueeze(-1)`` broadcasts C_e over B,
        # which torch.matmul may materialise as a B-fold copy of the
        # (E, p1^3, 36) stiffness every timestep.
        e = torch.stack(
            (dxx, dyy, dzz, dyz + dzy, dxz + dzx, dxy + dyx), dim=-1
        )  # (B, E, p1, p1, p1, 6)
        sig = (mats["C_e"] @ e.movedim(0, -1)).movedim(-1, 0)
        sxx, syy, szz, syz, sxz, sxy = sig.unbind(-1)
        local = self._weak_action(
            torch.stack((sxx, sxy, sxz), dim=1),
            torch.stack((sxy, syy, syz), dim=1),
            torch.stack((sxz, syz, szz), dim=1),
            geom,
        )
        return self._scatter_add(local, field, geom.ibool_flat)
