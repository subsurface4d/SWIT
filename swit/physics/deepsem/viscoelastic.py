r"""Spectral-element **viscoelastic** propagators (2-D and 3-D).

Self-contained isotropic-viscoelastic backends that sit *alongside* the elastic
propagators without touching them. They reuse the hexa/quad element wiring,
mesh, source/receiver handling, and differentiable model interpolation from the
existing :class:`~swit.physics.deepsem.base._SEMPropagatorBase` /
:class:`_SEM2DPropagator` / :class:`_SEM3DPropagator`, and add:

1. a memory-variable time march (the one piece the elastic march cannot host,
   because :func:`swit.physics.deepsem.assembly.run_march` threads only the two
   displacement levels ``(u_prev, u_cur)`` between checkpoint chunks -- so these
   classes carry their own state through their own :meth:`forward`);
2. the constitutive change from instantaneous Hooke to a **generalized standard
   linear solid** (a.k.a. generalized Maxwell / Zener body) with ``n_sls``
   relaxation mechanisms, applied *separately* to the bulk modulus (Qkappa) and
   the shear modulus (Qmu) -- the SPECFEM-native decoupled kappa/mu scheme
   (Komatitsch & Tromp 1999).

Physics (per modulus M in {kappa, mu}, target quality factor Q_M)
----------------------------------------------------------------
Frequency-domain complex modulus of a generalized Maxwell body::

    M(w) = M_R [ 1 + sum_l y_l (i w tau_l) / (1 + i w tau_l) ]

with relaxation times ``tau_l = 1/w_l`` log-spaced across the target band and
dimensionless anelastic coefficients ``y_l >= 0``. Splitting off the l-th term
as ``i w tau / (1 + i w tau) = 1 - 1 / (1 + i w tau)`` gives the *unrelaxed*
modulus ``M_U = M_R (1 + sum_l y_l)`` and a set of memory variables ``z_l`` with

    sigma = M_U eps - sum_l z_l ,     dz_l/dt = ( M_R y_l eps - z_l ) / tau_l .

The memory ODE is driven by the *strain* (not its rate), which is exactly what a
displacement scheme has on hand. For weak-to-moderate attenuation the target
``1/Q`` fixes the coefficients linearly: writing ``y_l = (1/Q) c_l`` the unit
coefficients ``c_l`` solve the frequency-independent Emmerich & Korn (1987)
least-squares system ``sum_l c_l g_l(w_k) = 1`` with
``g_l(w) = w tau_l / (1 + (w tau_l)^2)`` -- so ``c_l`` is computed once at build
time and every per-node ``Q`` just rescales it (this keeps the whole build
differentiable in ``Q`` for viscoelastic FWI).

The input velocities ``vp, vs`` are taken as the phase velocities at the
reference frequency ``f_ref``; the relaxed modulus is scaled so that
``Re[M(w_ref)] = ro v^2`` there, leaving kinematics unchanged at ``f_ref`` and
introducing physical dispersion away from it.

Time integration
-----------------
Each memory variable is advanced with the exponential (exact-for-piecewise-
constant-strain) rule ``z <- a_l z + (1 - a_l) M_R y_l eps`` with
``a_l = exp(-dt/tau_l) in (0, 1)`` -- unconditionally stable, so the memory
recursion adds no time-step limit of its own. Note, however, that the unrelaxed
modulus ``M_U`` is a few percent stiffer than ``ro v^2`` (up to ~4 % at Q~20),
so the maximum wave speed -- and hence the CFL limit -- is set by the (slightly
higher) *unrelaxed* velocity; a ``dt`` sitting exactly at the elastic stability
edge may need a small reduction at low Q.
The displacement update is the same explicit central-difference (Newmark
beta=0) step as the elastic solver, with the viscoelastic stress replacing the
Hooke stress inside the matrix-free stiffness action.

Architecture
------------
The dimension-agnostic memory machinery lives in :class:`_ViscoMixin` (relaxation
build, the memory march, checkpointing, the effective-modulus/attenuation build,
and the generic memory subtract/update helpers). The per-dimension element kernel
(strains -> unrelaxed stress -> subtract memory -> weak action -> advance memory)
lives in :class:`_Visco2DKernelMixin` / :class:`_Visco3DKernelMixin` and calls two
physics hooks: :meth:`_materials` and :meth:`_unrelaxed_stress`. The isotropic
physics is supplied here (:class:`_IsoViscoMaterialMixin` + the concrete classes'
``_unrelaxed_stress``); the **visco-anisotropic** propagators reuse *all* of this
machinery and only swap in an anisotropic ``C^U : eps`` unrelaxed stress (see
:mod:`swit.physics.deepsem.viscoanisotropic`).

The march reuses the elastic :class:`~swit.physics.deepsem.base.MarchInputs`
bundle (sparse ``dt^2 M^{-1}``-pre-scaled source injection, hoisted reciprocal
damping scales) and the shared per-call helpers on the base
(``_shot_selection`` / ``_march_invariants`` / ``_geometry_cached`` /
``_prepare_mats`` / ``_warn_if_unstable``), so both forward paths stay in sync.

Fields
------
Required: ``("vp", "vs", "ro")``. Attenuation is supplied as *either*
``("qp", "qs")`` (converted internally to ``Qkappa, Qmu``) *or*
``("qkappa", "qmu")`` (used directly, SPECFEM-native). With no attenuation field
the classes reduce exactly to the elastic solver (a useful ``Q -> inf`` check).
"""

from __future__ import annotations

import itertools

import numpy as np
import torch

from swit.core import runtime
from swit.physics.deepsem.assembly import checkpoint
from swit.physics.deepsem.base import (
    MarchInputs,
    _mark_step_begin,
    _SEM2DPropagator,
    _SEM3DPropagator,
)

__all__ = [
    "SEMViscoElasticPropagator2D",
    "SEMViscoElasticPropagator3D",
    "gsls_unit_coefficients",
    "qp_qs_to_qkappa_qmu",
]


# ===========================================================================
# Relaxation-model helpers (pure, no autograd state)
# ===========================================================================
def gsls_unit_coefficients(
    n_sls: int,
    f_min: float,
    f_max: float,
    *,
    n_freq: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    r"""Generalized-Maxwell relaxation times and *unit* anelastic coefficients.

    Returns ``(tau_l, c_l)`` (both ``(n_sls,)``, float64). ``tau_l = 1/w_l`` are
    the relaxation times of ``n_sls`` mechanisms with relaxation frequencies
    log-spaced over ``[f_min, f_max]``; ``c_l`` solves the Emmerich & Korn
    least-squares system so that, for any target quality factor ``Q``, the
    coefficients ``y_l = (1/Q) c_l`` reproduce a nearly constant ``Q`` across the
    band. ``c_l`` is independent of ``Q`` -- the per-node ``Q`` scaling happens
    later in :meth:`_ViscoMixin._attenuation_terms`.
    """
    if n_sls < 1:
        raise ValueError(f"n_sls must be >= 1, got {n_sls}")
    if not (0.0 < f_min < f_max):
        raise ValueError(f"need 0 < f_min < f_max, got ({f_min}, {f_max})")
    w_l = 2.0 * np.pi * np.logspace(np.log10(f_min), np.log10(f_max), n_sls)
    tau_l = 1.0 / w_l
    # sample frequencies for the LS fit: denser than the mechanisms, same band.
    nf = n_freq or max(2 * n_sls + 1, 20)
    w_k = 2.0 * np.pi * np.logspace(np.log10(f_min), np.log10(f_max), nf)
    # g_l(w_k) = w_k tau_l / (1 + (w_k tau_l)^2)
    wt = np.outer(w_k, tau_l)  # (nf, n_sls)
    A = wt / (1.0 + wt**2)
    c_l, *_ = np.linalg.lstsq(A, np.ones(nf), rcond=None)
    return tau_l.astype(np.float64), np.asarray(c_l, dtype=np.float64)


def qp_qs_to_qkappa_qmu(
    vp: torch.Tensor,
    vs: torch.Tensor,
    qp: torch.Tensor,
    qs: torch.Tensor,
    *,
    c_mu: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    r"""Convert ``(Qp, Qs)`` to the decoupled ``(Qkappa, Qmu)``.

    Uses the standard split of the P-wave modulus ``M = kappa + c_mu * mu``
    (``c_mu = 1`` in 2-D plane strain, ``4/3`` in 3-D)::

        1/Qp = (kappa/M) (1/Qkappa) + (c_mu mu/M) (1/Qs) ,   Qmu = Qs .

    Solving for ``1/Qkappa`` and clamping it at zero (a negative value means the
    S attenuation alone already over-explains the P attenuation, i.e. no bulk
    loss). Differentiable in all inputs.
    """
    mu = vs**2  # density cancels in the ratios
    M = vp**2
    kappa = M - c_mu * mu
    kappa = kappa.clamp_min(1e-12 * M)  # keep positive (Poisson solids)
    inv_qk = (M / kappa) * (1.0 / qp) - (c_mu * mu / kappa) * (1.0 / qs)
    inv_qk = inv_qk.clamp_min(0.0)
    qkappa = 1.0 / inv_qk.clamp_min(1e-9)  # inv=0 -> Qkappa ~ 1e9 (~inf)
    return qkappa, qs


# ===========================================================================
# Shared viscoelastic machinery (dimension-agnostic)
# ===========================================================================
class _ViscoMixin:
    r"""Viscoelastic relaxation build + memory-variable march (dimension-agnostic).

    Mixed in *before* a concrete ``_SEM{2,3}DPropagator`` so the element wiring,
    mesh and source/receiver handling come from the elastic base unchanged. Two
    physics hooks are supplied by the composed subclass:

    - :meth:`_materials` -- build the per-node material dict (unrelaxed moduli /
      stiffness plus the isotropic memory drive coefficients);
    - :meth:`_unrelaxed_stress` -- the instantaneous stress ``sigma^U`` from the
      strains (isotropic Hooke, or anisotropic ``C^U : eps``).

    The per-dimension element kernel (:meth:`_visco_element`) and the memory
    layout (:meth:`_init_memory`) come from :class:`_Visco2DKernelMixin` /
    :class:`_Visco3DKernelMixin`.
    """

    # -- filled by the dimension kernel mixins --------------------------
    _n_dev: int = 0  # independent deviatoric stress channels
    _c_mu: float = 1.0  # P-modulus shear weight (1 in 2-D, 4/3 in 3-D)

    # ------------------------------------------------------------------
    def __init__(
        self,
        model_space,
        acquisition,
        *,
        f_ref: float | None = None,
        n_sls: int = 3,
        freq_band: tuple[float, float] | None = None,
        f_band_ratio: float = 10.0,
        label: str | None = None,
        **kwargs,
    ):
        if f_ref is None or f_ref <= 0.0:
            raise ValueError(
                f"[{type(self).__name__}] f_ref (reference frequency, Hz) is "
                "required: it is the frequency at which vp/vs equal the phase "
                "velocities. Pass e.g. f_ref=<source peak frequency>."
            )
        if freq_band is None:
            freq_band = (f_ref / f_band_ratio, f_ref * f_band_ratio)
        f_min, f_max = float(freq_band[0]), float(freq_band[1])

        self.f_ref = float(f_ref)
        self.n_sls = int(n_sls)
        self.freq_band = (f_min, f_max)
        self._ckpt_warned = False

        super().__init__(model_space, acquisition, label=label, **kwargs)

        # -- precompute constants (relaxation times + unit coefficients) --
        tau_np, c_np = gsls_unit_coefficients(self.n_sls, f_min, f_max)
        w_ref = 2.0 * np.pi * self.f_ref
        r_np = (w_ref * tau_np) ** 2 / (1.0 + (w_ref * tau_np) ** 2)  # Re-scale term
        a_np = np.exp(-self.dt / tau_np)  # decay per step

        if bool((c_np < 0.0).any()):
            runtime.logger.warning(
                "%s | %d-SLS fit produced negative anelastic coefficients "
                "(c=%s) over band [%g, %g] Hz -- this can break passivity. "
                "Prefer n_sls=3, or narrow freq_band.",
                self.label,
                self.n_sls,
                np.round(c_np, 4),
                f_min,
                f_max,
            )
        dt_ = runtime.get_dtype()
        self.register_buffer("relax_tau", torch.as_tensor(tau_np, dtype=dt_))
        self.register_buffer("relax_c", torch.as_tensor(c_np, dtype=dt_))
        self.register_buffer("relax_r", torch.as_tensor(r_np, dtype=dt_))
        self.register_buffer("relax_decay", torch.as_tensor(a_np, dtype=dt_))
        self.register_buffer("relax_1m_decay", torch.as_tensor(1.0 - a_np, dtype=dt_))
        self.register_buffer(
            "relax_sum_c", torch.as_tensor(float(c_np.sum()), dtype=dt_)
        )
        runtime.logger.info(
            "%s | viscoelastic: %d SLS | f_ref=%g Hz | band=[%g, %g] Hz",
            self.label,
            self.n_sls,
            self.f_ref,
            f_min,
            f_max,
        )

    # ------------------------------------------------------------------
    # Relaxation model: relaxed/unrelaxed moduli + memory driving coefficients
    # ------------------------------------------------------------------
    def _visco_moduli(self, m_ref: torch.Tensor, inv_q: torch.Tensor):
        r"""Given a reference modulus ``m_ref`` (n_nodes,) and per-node ``1/Q``,
        return ``(m_U, drive)`` where ``m_U`` (n_nodes,) is the unrelaxed modulus
        and ``drive`` (n_nodes, n_sls) is ``m_R * y_l`` (the steady-state memory
        coefficient, per mechanism)."""
        dev = inv_q.device
        c = self.relax_c.to(dev)  # (L,)
        r = self.relax_r.to(dev)  # (L,)
        sum_c = self.relax_sum_c.to(dev)  # scalar
        y = inv_q.unsqueeze(-1) * c  # (n_nodes, L) = y_l
        s_ref = (y * r).sum(dim=-1)  # (n_nodes,)
        m_R = m_ref / (1.0 + s_ref)  # relaxed modulus
        m_U = m_R * (1.0 + inv_q * sum_c)  # unrelaxed modulus
        drive = m_R.unsqueeze(-1) * y  # (n_nodes, L)
        return m_U, drive

    def _attenuation_terms(
        self,
        vp: torch.Tensor,
        vs: torch.Tensor,
        ro: torch.Tensor,
        nodal: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        r"""Isotropic effective moduli and memory drive coefficients.

        Reads the attenuation fields (``qkappa/qmu`` direct, else ``qp/qs``
        converted, else the ``Q -> inf`` elastic limit), forms the reference
        shear/bulk moduli from the axial ``vp/vs``, and returns their unrelaxed
        values and per-mechanism memory drives. Shared by the isotropic and the
        anisotropic viscoelastic material builds.
        """
        fields = self.domain.fields  # type: ignore[attr-defined]
        if "qkappa" in fields or "qmu" in fields:
            qkappa = self._node_field(nodal, "qkappa", default=1.0e9)
            qmu = self._node_field(nodal, "qmu", default=1.0e9)
        elif "qp" in fields or "qs" in fields:
            qp = self._node_field(nodal, "qp", default=1.0e9)
            qs = self._node_field(nodal, "qs", default=1.0e9)
            qkappa, qmu = qp_qs_to_qkappa_qmu(vp, vs, qp, qs, c_mu=self._c_mu)
        else:  # no attenuation field -> elastic limit
            qkappa = torch.full_like(vp, 1.0e9)
            qmu = torch.full_like(vp, 1.0e9)

        mu_ref = ro * vs**2
        kappa_ref = ro * vp**2 - self._c_mu * mu_ref  # 2-D: c=1, 3-D: 4/3
        mu_U, drive_mu = self._visco_moduli(mu_ref, 1.0 / qmu)
        kappa_U, drive_k = self._visco_moduli(kappa_ref, 1.0 / qkappa)
        return {
            "kappa_ref": kappa_ref,
            "mu_ref": mu_ref,
            "kappa_U": kappa_U,
            "mu_U": mu_U,
            # bulk memory driven by kappa_R y_l * theta;
            # deviatoric memory driven by 2 mu_R y_l * e_ij.
            "drive_kappa": drive_k,
            "drive_mu2": 2.0 * drive_mu,
        }

    def _mem_dev_indices(self) -> tuple[int, ...]:
        """Indices (into the ``dev`` strain tuple) of the *stored* deviatoric
        memory channels.

        The deviatoric strain is trace-free and every deviatoric channel shares
        the same linear update with the same decay coefficients, so with zero
        initial conditions the memory variables inherit the trace identity for
        all time: the last *normal* deviatoric memory equals minus the sum of
        the other normal ones (2-D: ``R_zz = -R_xx``; 3-D: ``R_zz = -(R_xx +
        R_yy)`` — the classical SPECFEM 5-component ``epsilondev`` layout).
        Dropping it saves one full memory channel in state, update cost, tape,
        and every checkpoint boundary (-25 % in 2-D, -14 % in 3-D).
        """
        d = self._spatial_ndim  # type: ignore[attr-defined]
        return tuple(i for i in range(self._n_dev) if i != d - 1)

    def _prepare_mats(self, mats, geom):
        """March-invariant element-local terms shared by every viscoelastic
        physics, hoisted out of the timestep loop:

        - ``mem_coef_bulk`` / ``mem_coef_dev`` — the memory drive coefficients
          with a singleton leading channel axis and the mechanism axis second:
          ``kappa_R y_l`` (bulk, driven by the dilatation) and ``2 mu_R y_l``
          (shared by every deviatoric channel). Kept as *two* tensors rather
          than concatenated into one ``(1 + n_dev_mem, L, E, p1...)`` block:
          all deviatoric channels share the one coefficient, so materialising
          the block stores ``n_dev_mem`` byte-identical copies of it — five in
          3-D — and keeps them alive for the whole forward *and* the whole
          backward tape, on exactly the large 3-D runs ``offload_checkpoint``
          exists to rescue. Broadcasting expands them for free instead.
        - ``relax_a`` / ``relax_oma`` — the exponential decay coefficients,
          cast to the compute device/dtype *once* (previously re-cast inside
          the march every step).

        The composed material mixins add their stress-side gathers on top.
        """
        mats = super()._prepare_mats(mats, geom)
        ib = geom.ibool
        # (1, L, E, p1...) each
        mats["mem_coef_bulk"] = mats["drive_kappa"][ib].movedim(-1, 0).unsqueeze(0)
        mats["mem_coef_dev"] = mats["drive_mu2"][ib].movedim(-1, 0).unsqueeze(0)
        shape = (1, 1, self.n_sls) + (1,) * (self._spatial_ndim + 1)
        coef = mats["mem_coef_bulk"]
        mats["relax_a"] = self.relax_decay.to(
            device=coef.device, dtype=coef.dtype
        ).reshape(shape)
        mats["relax_oma"] = self.relax_1m_decay.to(
            device=coef.device, dtype=coef.dtype
        ).reshape(shape)
        return mats

    # ------------------------------------------------------------------
    # Physics hooks (supplied by the composed subclass)
    # ------------------------------------------------------------------
    def _materials(self, nodal: torch.Tensor) -> dict[str, torch.Tensor]:
        raise NotImplementedError

    def _unrelaxed_stress(self, strains, theta, dev, mats):
        r"""Instantaneous (unrelaxed) stress components ``sigma^U`` from the
        strains, in the dimension's stress-component order (normals first, then
        shears). Isotropic Hooke or anisotropic ``C^U : eps``; reads the
        element-local materials pre-gathered by :meth:`_prepare_mats`."""
        raise NotImplementedError

    def _visco_element(self, u_cur, mem, mats, geom):
        """One explicit step -> ``(stiff, mem_next)``; per-dimension kernel."""
        raise NotImplementedError

    def _init_memory(self, nsrc, device, dtype):
        """Zero memory tensor, element-local; shape set by the kernel mixin."""
        raise NotImplementedError

    def _stiffness(self, field, mats, geom):  # pragma: no cover - guard only
        raise RuntimeError(
            "viscoelastic propagators advance stress through _visco_element(); "
            "_stiffness is not part of their march"
        )

    # ------------------------------------------------------------------
    # Generic memory helpers (shared by every dimension / physics)
    # ------------------------------------------------------------------
    def _subtract_memory(self, sigma_U, mem):
        r"""``sigma_ij = sigma^U_ij - delta_ij sum_l R^kappa_l - sum_l R^mu_ij_l``.

        ``mem`` channel 0 is the (scalar) bulk memory subtracted from the
        normal components only; the remaining channels are the *stored*
        deviatoric memories (see :meth:`_mem_dev_indices`) — the dropped
        normal channel is reconstructed from the trace-free identity. All
        mechanism sums run in one fused reduction. Uniform in ``sigma^U`` --
        identical for isotropic and anisotropic unrelaxed stress.
        """
        d = self._spatial_ndim  # type: ignore[attr-defined]
        sums = mem.sum(dim=2)  # (B, 1 + n_dev_mem, E, ...)
        bulk = sums[:, 0]
        # per-stress-component deviatoric memory sums, reconstructing the
        # dropped normal (index d-1) as -(sum of the other normals)
        R: list = [None] * self._n_dev
        for k, i in enumerate(self._mem_dev_indices()):
            R[i] = sums[:, 1 + k]
        acc = R[0]
        for j in range(1, d - 1):
            acc = acc + R[j]
        R[d - 1] = -acc
        out = []
        for i, sU_i in enumerate(sigma_U):
            s = sU_i - R[i]
            if i < d:  # normal component
                s = s - bulk
            out.append(s)
        return out

    def _update_memory(self, mem, theta, dev, mats):
        r"""Advance every stored memory channel in one fused broadcast:
        ``mem <- a_l mem + (1 - a_l) * coef_c,l * strain_c`` with channel 0 the
        bulk (driven by the dilatation ``theta``) and the rest the stored
        deviatoric strains. Replaces the former per-channel Python loop
        (~2 launches per channel plus a full-tensor ``stack``) with a handful
        of kernels, and reads the decay coefficients pre-cast by
        :meth:`_prepare_mats` instead of ``.to()``-ing them every step.

        The bulk and deviatoric drives are formed separately and joined only
        once they are full size, so the shared deviatoric coefficient is
        broadcast rather than stored ``n_dev_mem`` times (see
        :meth:`_prepare_mats`).
        """
        idx = self._mem_dev_indices()
        # (B, 1, 1, E, ...) and (B, n_dev_mem, 1, E, ...)
        bulk = theta.unsqueeze(1).unsqueeze(1)
        dev_s = torch.stack([dev[i] for i in idx], dim=1).unsqueeze(2)
        drive = torch.cat(
            (mats["mem_coef_bulk"] * bulk, mats["mem_coef_dev"] * dev_s), dim=1
        )  # (B, 1 + n_dev_mem, L, E, ...)
        return mats["relax_a"] * mem + mats["relax_oma"] * drive

    # ------------------------------------------------------------------
    # Time march (own driver -- carries the memory state)
    # ------------------------------------------------------------------
    def _step(self, u_prev, u_cur, mem, w_it, c: MarchInputs):
        """Memory-variable twin of :meth:`~...base._SEMPropagatorBase._step`;
        ``-> (u_next, mem_next, samples)``.

        The compiled unit for the viscoelastic families. It carries one extra
        state (the memory variables) and is otherwise the same pure,
        step-index-free function, so it compiles once and is reused for every
        step — which matters more here than in the elastic case, since these
        runs are effectively always checkpointed.
        """
        stiff, mem_next = self._visco_element(u_cur, mem, c.mats, c.geom)
        # None damping sentinels: undamped runs skip both multiplies
        damped_prev = u_prev if c.prev_scale is None else c.prev_scale * u_prev
        u_next = 2.0 * u_cur - damped_prev - c.minv2 * stiff
        u_next = self._inject_source(u_next, w_it, c)
        if c.inv_next is not None:
            u_next = u_next * c.inv_next
        out_field = (u_next - u_prev) / (2.0 * self.dt)  # particle velocity
        return u_next, mem_next, self._record_receivers(out_field, c)

    def _march(self, it0, it1, u_prev, u_cur, mem, w, c: MarchInputs):
        """Run :meth:`_step` over ``[it0, it1)``, threading the memory state
        through checkpoint chunks. Eager loop, compiled body — see
        :meth:`~...base._SEMPropagatorBase._step_callable`."""
        step = self._step_callable()
        pooled = self._cudagraph_pooled(u_cur)
        if pooled and _mark_step_begin is not None:
            _mark_step_begin()
        samples = []
        for w_it in w.narrow(1, it0, it1 - it0).unbind(1):
            u_next, mem, rec = step(u_prev, u_cur, mem, w_it, c)
            if pooled:  # see the note in the base march
                u_next, mem, rec = u_next.clone(), mem.clone(), rec.clone()
            u_prev, u_cur = u_cur, u_next
            samples.append(rec)
        return u_prev, u_cur, mem, torch.stack(samples, dim=-1)

    def _run_march(self, u_prev, u_cur, mem, w, c, model_grad):
        # Gradient flows through the model-derived materials in ``c`` (typical
        # FWI: only ``m`` requires grad, wavelet fixed), NOT through the zero
        # initial state -- so gate on the model, not on u_prev/w.
        segments = self._resolved_segments()
        grad_on = torch.is_grad_enabled() and bool(model_grad)
        march = self._march
        if segments < 1 or not grad_on:
            if grad_on and not getattr(self, "_ckpt_warned", False):
                self._ckpt_warned = True
                runtime.logger.warning(
                    "%s: differentiable viscoelastic march without gradient "
                    "checkpointing — the tape holds ~nt memory-variable-sized "
                    "activations and grows very quickly. Pass "
                    "checkpoint_segments='auto' (and consider "
                    "offload_checkpoint=True for large 3-D runs).",
                    self.label,
                )
            _, _, _, data = march(0, self.nt, u_prev, u_cur, mem, w, c)
            return data
        segments = min(segments, self.nt)
        device = u_cur.device
        call = march
        if self.offload_checkpoint and device.type != "cpu":
            # Stage the chunk-boundary states — crucially including the memory
            # tensor, the dominant state — through host memory. The moves run
            # inside the checkpointed call, so between forward and backward
            # only CPU copies of the boundaries stay alive (non-reentrant
            # checkpointing holds boundaries as closure inputs, which plain
            # save_on_cpu hooks would not catch).
            def call(it0, it1, up, uc, mm, w_, c_):
                up_o, uc_o, mm_o, part = march(
                    it0,
                    it1,
                    up.to(device, non_blocking=True),
                    uc.to(device, non_blocking=True),
                    mm.to(device, non_blocking=True),
                    w_,
                    c_,
                )
                return up_o.to("cpu"), uc_o.to("cpu"), mm_o.to("cpu"), part

            u_prev, u_cur, mem = u_prev.cpu(), u_cur.cpu(), mem.cpu()
        edges = [self.nt * k // segments for k in range(segments + 1)]
        chunks = []
        for it0, it1 in itertools.pairwise(edges):
            if it1 == it0:
                continue
            u_prev, u_cur, mem, part = checkpoint(
                call,
                it0,
                it1,
                u_prev,
                u_cur,
                mem,
                w,
                c,
                use_reentrant=False,
                preserve_rng_state=False,
            )
            chunks.append(part)
        return torch.cat(chunks, dim=-1)

    # ------------------------------------------------------------------
    def _warmup_march(self, steps, w, c, u_prev, u_cur):
        """Memory-carrying twin of the base warm-up runner."""
        mem = self._init_memory(w.shape[0], u_cur.device, u_cur.dtype)
        return self._march(0, steps, u_prev, u_cur, mem, w, c)[-1]

    def forward(self, m, *, shot_idxs=None, wavelet=None):
        """Differentiable viscoelastic simulate; ``(ncomp, nsrc, nrec, nt)``."""
        w, c, u_prev, u_cur = self._prepare_call(m, shot_idxs, wavelet)
        mem = self._init_memory(w.shape[0], m.device, m.dtype)
        model_grad = bool(m.requires_grad or w.requires_grad)
        data = self._run_march(u_prev, u_cur, mem, w, c, model_grad)
        return data.permute(1, 0, 2, 3)


# ===========================================================================
# Isotropic material build (shared by the 2-D and 3-D isotropic classes)
# ===========================================================================
class _IsoViscoMaterialMixin:
    """Isotropic viscoelastic ``_materials``: unrelaxed kappa/mu + memory drives."""

    def _materials(self, nodal: torch.Tensor) -> dict[str, torch.Tensor]:
        vp = self._node_field(nodal, "vp")
        vs = self._node_field(nodal, "vs")
        ro = self._node_field(nodal, "ro")
        t = self._attenuation_terms(vp, vs, ro, nodal)
        return {
            "ro": ro,
            "vp": vp,
            "vs": vs,
            "kappa_U": t["kappa_U"],
            "mu_U": t["mu_U"],
            "drive_kappa": t["drive_kappa"],
            "drive_mu2": t["drive_mu2"],
        }

    def _prepare_mats(self, mats, geom):
        mats = super()._prepare_mats(mats, geom)
        ib = geom.ibool
        mats["kappa_U_e"] = mats["kappa_U"][ib]
        mats["mu2_U_e"] = 2.0 * mats["mu_U"][ib]
        return mats


# ===========================================================================
# Per-dimension element kernels (shared by isotropic and anisotropic visco)
# ===========================================================================
class _Visco2DKernelMixin:
    """2-D memory-variable element kernel (quad); calls the physics hooks."""

    _spatial_ndim = 2
    _ncomp_state = 2
    _src_map = {"fx": 0, "fz": 1}
    _rec_map = {"vx": 0, "vz": 1}
    _supports_mt = True
    _record_velocity = True
    _n_dev = 3  # deviatoric stress channels: (xx, zz, xz)
    _c_mu = 1.0  # M = kappa + mu in 2-D plane strain

    def _init_memory(self, nsrc, device, dtype):
        # channels: 0 = bulk (isotropic), then the *stored* deviatoric
        # channels (xx, xz) — R_zz is reconstructed as -R_xx (trace-free)
        E, p1 = self.ibool.shape[0], self.ibool.shape[1]
        return torch.zeros(
            nsrc,
            1 + len(self._mem_dev_indices()),
            self.n_sls,
            E,
            p1,
            p1,
            device=device,
            dtype=dtype,
        )

    def _visco_element(self, u_cur, mem, mats, geom):
        u_e = self._gather(u_cur, geom.ibool)  # (B, 2, E, p1, p1)
        # both components in one batched call
        du_dx, du_dz = self._local_gradients(
            u_e, geom.deriv, geom.xix, geom.etax, geom.xiz, geom.etaz
        )
        dux_dx, duz_dx = du_dx.unbind(1)
        dux_dz, duz_dz = du_dz.unbind(1)
        exx = dux_dx
        ezz = duz_dz
        exz = 0.5 * (dux_dz + duz_dx)  # tensor shear strain
        theta = exx + ezz
        dev = (exx - 0.5 * theta, ezz - 0.5 * theta, exz)  # (xx, zz, xz)

        sigma_U = self._unrelaxed_stress((exx, ezz, exz), theta, dev, mats)
        sigma_xx, sigma_zz, sigma_xz = self._subtract_memory(sigma_U, mem)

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
        stiff = self._scatter_add(local, u_cur, geom.ibool_flat)

        mem_next = self._update_memory(mem, theta, dev, mats)
        return stiff, mem_next


class _Visco3DKernelMixin:
    """3-D memory-variable element kernel (hex); calls the physics hooks."""

    _spatial_ndim = 3
    _ncomp_state = 3
    _src_map = {"fx": 0, "fy": 1, "fz": 2}
    _rec_map = {"vx": 0, "vy": 1, "vz": 2}
    _supports_mt = True
    _record_velocity = True
    _n_dev = 6  # (xx, yy, zz, yz, xz, xy)
    _c_mu = 4.0 / 3.0  # M = kappa + 4/3 mu in 3-D

    def _init_memory(self, nsrc, device, dtype):
        # channels: 0 = bulk, then the *stored* deviatoric channels
        # (xx, yy, yz, xz, xy) — R_zz is reconstructed as -(R_xx + R_yy)
        # (the SPECFEM 5-component epsilondev layout)
        E, p1 = self.ibool.shape[0], self.ibool.shape[1]
        return torch.zeros(
            nsrc,
            1 + len(self._mem_dev_indices()),
            self.n_sls,
            E,
            p1,
            p1,
            p1,
            device=device,
            dtype=dtype,
        )

    def _visco_element(self, u_cur, mem, mats, geom):
        u_e = self._gather(u_cur, geom.ibool)  # (B, 3, E, p1,p1,p1)
        # all three components in one batched call; dX[:, c] = d u_c / dx etc.
        dX, dY, dZ = self._local_gradients(u_e, geom)
        dxx, dyx, dzx = dX.unbind(1)
        dxy, dyy, dzy = dY.unbind(1)
        dxz, dyz, dzz = dZ.unbind(1)
        exx, eyy, ezz = dxx, dyy, dzz
        exy = 0.5 * (dxy + dyx)
        exz = 0.5 * (dxz + dzx)
        eyz = 0.5 * (dyz + dzy)
        theta = exx + eyy + ezz
        t3 = theta / 3.0
        dev = (exx - t3, eyy - t3, ezz - t3, eyz, exz, exy)  # (xx,yy,zz,yz,xz,xy)

        sigma_U = self._unrelaxed_stress(
            (exx, eyy, ezz, exy, exz, eyz), theta, dev, mats
        )
        sxx, syy, szz, syz, sxz, sxy = self._subtract_memory(sigma_U, mem)

        local = self._weak_action(
            torch.stack((sxx, sxy, sxz), dim=1),
            torch.stack((sxy, syy, syz), dim=1),
            torch.stack((sxz, syz, szz), dim=1),
            geom,
        )
        stiff = self._scatter_add(local, u_cur, geom.ibool_flat)

        mem_next = self._update_memory(mem, theta, dev, mats)
        return stiff, mem_next


# ===========================================================================
# 2-D isotropic viscoelastic
# ===========================================================================
class SEMViscoElasticPropagator2D(
    _IsoViscoMaterialMixin, _Visco2DKernelMixin, _ViscoMixin, _SEM2DPropagator
):
    r"""2-D isotropic **viscoelastic** displacement SEM propagator.

    Same discretization, sources, receivers, moment tensors, mesh/sponge
    options and checkpointing as :class:`SEMElasticPropagator2D`; the Hooke
    stress is replaced by the generalized-standard-linear-solid stress with
    ``n_sls`` bulk (Qkappa) and shear (Qmu) memory variables. Domain fields
    ``("vp", "vs", "ro")`` plus attenuation ``("qp", "qs")`` **or**
    ``("qkappa", "qmu")``. Constructor adds ``f_ref`` (required, Hz), ``n_sls``
    (default 3) and ``freq_band`` (default ``(f_ref/10, f_ref*10)``).
    """

    _required_fields = ("vp", "vs", "ro")
    _optional_fields = ("qp", "qs", "qkappa", "qmu")

    def __init__(self, model_space, acquisition, *, label=None, **kwargs):
        super().__init__(
            model_space,
            acquisition,
            label=label or "SEM Viscoelastic Propagator (2-D)",
            **kwargs,
        )

    def _unrelaxed_stress(self, strains, theta, dev, mats):
        kappa_U = mats["kappa_U_e"]
        mu2_U = mats["mu2_U_e"]
        dev_xx, dev_zz, dev_xz = dev
        return (
            kappa_U * theta + mu2_U * dev_xx,
            kappa_U * theta + mu2_U * dev_zz,
            mu2_U * dev_xz,
        )


# ===========================================================================
# 3-D isotropic viscoelastic
# ===========================================================================
class SEMViscoElasticPropagator3D(
    _IsoViscoMaterialMixin, _Visco3DKernelMixin, _ViscoMixin, _SEM3DPropagator
):
    r"""3-D isotropic **viscoelastic** displacement SEM propagator.

    The 3-D twin of :class:`SEMViscoElasticPropagator2D`, mirroring
    :class:`SEMElasticPropagator3D`. Bulk (Qkappa) plus deviatoric (Qmu)
    memory variables; only the five independent deviatoric channels
    ``(xx, yy, yz, xz, xy)`` are stored — ``R_zz`` is reconstructed from the
    trace-free identity (SPECFEM's 5-component layout). Domain fields
    ``("vp", "vs", "ro")`` plus ``("qp", "qs")`` or ``("qkappa", "qmu")``.
    """

    _required_fields = ("vp", "vs", "ro")
    _optional_fields = ("qp", "qs", "qkappa", "qmu")

    def __init__(self, model_space, acquisition, *, label=None, **kwargs):
        super().__init__(
            model_space,
            acquisition,
            label=label or "SEM Viscoelastic Propagator (3-D)",
            **kwargs,
        )

    def _unrelaxed_stress(self, strains, theta, dev, mats):
        kappa_U = mats["kappa_U_e"]
        mu2_U = mats["mu2_U_e"]
        p = kappa_U * theta
        # normals get kappa*theta + 2 mu dev; shears get 2 mu dev
        return (
            p + mu2_U * dev[0],
            p + mu2_U * dev[1],
            p + mu2_U * dev[2],
            mu2_U * dev[3],
            mu2_U * dev[4],
            mu2_U * dev[5],
        )
