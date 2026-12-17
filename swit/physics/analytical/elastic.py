"""Analytical elastic wave propagator.

Closed-form displacement solution for a moment-tensor point source in a
homogeneous, isotropic elastic medium, including the near-, intermediate-,
and far-field terms of Aki & Richards (2002). Serves as a reference
solution for validating the numerical propagators in the SWIT framework.

The constructor follows the standard contract
``Propagator(model_space, acquisition)``: ``dt``, ``nt``, receiver
coordinates, and recorded components come from the
:class:`~swit.core.acquisition.Acquisition`. The acquisition's
``(z, [y,] x)`` coordinate columns are mapped onto the kernel's fixed
internal ``(x, y, z)`` frame (2-D surveys get ``y = 0``).

The event is fully parameterized by the 14-element model vector (medium,
source location, Ricker ``f0``/``t0``, moment tensor), so the range has
shape ``(ncomp, nrec, nt)`` — no source axis — via the
``range_space`` hook, and the acquisition's source table and wavelet are
not consulted (``_resolve_wavelet`` is unused; ``wavelet=None`` is fine).
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import torch

from swit.core import runtime
from swit.core.acquisition import Acquisition
from swit.core.spaces import Axis, VectorSpace
from swit.physics.base import BasePropagator

__all__ = ["AnalyticalPropagator"]

#: Acquisition component -> displacement-axis index in the (x, y, z) frame.
_COMP_MAP = {"vx": 0, "vy": 1, "vz": 2}


class AnalyticalPropagator(BasePropagator):
    """Analytical displacement solution for a moment-tensor point source.

    Computes the full (near-, intermediate-, and far-field) displacement
    solution of the 3D/2D wave equation due to a moment tensor source in a
    homogeneous, isotropic elastic medium, based on Aki & Richards (2002).
    The 2D response is obtained by integrating 3D point sources along the
    y-axis. The domain is a 14-element parameter vector collecting medium,
    source-location, wavelet, and moment-tensor parameters; the range is a
    seismogram of shape ``(ncomp, nrec, nt)``.

    Parameters
    ----------
    model_space : VectorSpace
        The 14-element analytical parameter space (see
        :meth:`parameter_space` for the canonical layout).
    acquisition : Acquisition
        Supplies ``dt``, ``nt``, the receiver coordinates, and the
        recorded components (``rec_comp`` from ``('vx', 'vy', 'vz')``,
        mapped to x/y/z displacement). The source table and wavelet are
        not consulted: location, mechanism, and Ricker parameters all
        live in the model vector.
    M0 : float, optional
        Scalar moment used to scale the output. Default ``1.0e14``.
    dim : str, optional
        Simulation dimension ('2D' or '3D'). Default: derived from the
        acquisition — '3D' for 3-D coordinates, '2D' for 2-D. The override
        may disagree with the acquisition's dimensionality: ``dim='2D'``
        with a 3-D acquisition models a line source (3-D point sources
        integrated along y; the line-source response is invariant under
        receiver y-translation, so nonzero receiver y offsets are
        retained but redundant), and ``dim='3D'`` with a 2-D acquisition
        models a point source with receivers in the ``y = 0`` plane.
    label : str, optional
        Descriptive label. Default ``"Analytical Elastic Propagator"``.

    Raises
    ------
    ValueError
        If ``model_space`` is not the 14-element vector, a component is
        not a vector displacement, or ``dim`` is invalid.

    Notes
    -----
    The source time function is a Ricker wavelet parameterized by the
    central frequency ``f0`` and time shift ``t0``, both part of the model
    vector; the per-call ``wavelet=`` override is accordingly ignored.
    """

    # The inherited ``batch_dim = 1`` is inert for this class: the range
    # has no source axis, and forward() rejects proper shot subsets.

    def __init__(
        self,
        model_space: VectorSpace,
        acquisition: Acquisition,
        *,
        M0: float = 1.0e14,
        dim: str | None = None,
        label: str = "Analytical Elastic Propagator",
    ):
        if not isinstance(acquisition, Acquisition):
            raise TypeError(
                f"[{label}] acquisition must be an Acquisition, got "
                f"{type(acquisition).__name__}"
            )
        if acquisition.rec_coord.ndim == 3:
            raise ValueError(
                f"[{label}] a shared receiver spread is required; "
                "per-shot rec_coord tables are not supported."
            )
        if not isinstance(model_space, VectorSpace) or (
            tuple(model_space.shape) != (14,)
        ):
            raise ValueError(
                f"[{label}] model_space must be the 14-parameter analytical "
                "vector [vp, vs, rho, src_xyz, f0, t0, 6 moment-tensor "
                "entries]; see AnalyticalPropagator.parameter_space()."
            )

        self.dt = float(acquisition.dt)
        self.nt = int(acquisition.nt)
        self.M0 = float(M0)

        if dim is None:
            self.dim = "3D" if acquisition.sdim == 3 else "2D"
        else:
            self.dim = str(dim).upper()
        if self.dim not in ["2D", "3D"]:
            raise ValueError(
                f"[{label}] Invalid dimension '{self.dim}'. Must be '2D' or '3D'."
            )

        # Component mapping: recorded acquisition components -> indices of
        # the kernel's (x, y, z) displacement axes.
        try:
            self.rec_comp_indices = [_COMP_MAP[c] for c in acquisition.rec_comp]
        except KeyError as exc:
            raise ValueError(
                f"[{label}] Invalid component {exc}. The analytical "
                "solution records vector displacement; choose rec_comp "
                "from ['vx', 'vy', 'vz']."
            ) from None

        # Receiver coordinates: acquisition columns (z, [y,] x) -> the
        # kernel's fixed (x, y, z) frame (2-D surveys sit in the y=0
        # plane). Pure axis reordering — the physics is untouched.
        rec = np.asarray(acquisition.rec_coord, dtype=np.float64)
        if acquisition.sdim == 3:
            rec_xyz = rec[:, ::-1].copy()
        else:
            rec_xyz = np.stack([rec[:, 1], np.zeros(rec.shape[0]), rec[:, 0]], axis=1)

        # ---------------------------------------------------------
        # Domain: physical parameters (size 14)
        # ---------------------------------------------------------
        # [0:3]   Medium (Vp, Vs, Rho)
        # [3:6]   Source Loc (x, y, z)
        # [6:8]   Wavelet (f0, t0)
        # [8:14]  Moment Tensor (Mxx, Myy, Mzz, Mxy, Mxz, Myz)
        #
        # Range: seismogram in displacement units — no source axis (the
        # event lives in the model vector), so the waveform data_space is
        # overridden through the range_space hook.
        ncomp = len(self.rec_comp_indices)
        nrec = rec_xyz.shape[0]
        range_space = VectorSpace(
            axes=[
                Axis("comp", ncomp),
                Axis("rec", nrec),
                Axis("time", self.nt, self.dt, 0.0, "s"),
            ],
            label=f"Seismogram ({ncomp} comp, {nrec} rec, {self.nt} nt)",
        )
        super().__init__(model_space, acquisition, range_space=range_space, label=label)

        # Time axis generation (fixed buffer, on the runtime device so it
        # always matches ``rec_locs``).
        t_axis = (
            torch.arange(
                0, self.nt, dtype=runtime.get_dtype(), device=runtime.get_device()
            )
            * self.dt
        )
        self.register_buffer("t", t_axis)

        # Receiver registration (kernel (x, y, z) frame).
        self.register_buffer(
            "rec_locs",
            torch.as_tensor(
                rec_xyz, dtype=runtime.get_dtype(), device=runtime.get_device()
            ),
        )

        runtime.logger.info(
            "Initialized %s | Dim: %s | Terms: Full Aki & Richards",
            self.label,
            self.dim,
        )

    @staticmethod
    def parameter_space() -> VectorSpace:
        """The canonical 14-element analytical parameter space.

        Layout: ``[vp, vs, rho, src_x, src_y, src_z, f0, t0, Mxx, Myy,
        Mzz, Mxy, Mxz, Myz]`` — SI units, source coordinates in the
        kernel's (x, y, z) frame.

        Returns
        -------
        VectorSpace
            Flat 14-element space usable as the ``model_space`` argument.
        """
        return VectorSpace(shape=(14,), label="PhysicalParams (vp,vs,ro,src,f0,t0,M)")

    def _require_full_shots(self, shot_idxs: Sequence[int] | slice | None) -> None:
        """Reject proper shot subsets for this single-event operator.

        The event is parameterized by the model vector, so the range has
        no source axis and shot batching is meaningless. ``None`` and the
        full index set are accepted (``BasePropagator.simulate`` always
        passes the complete list).

        Raises
        ------
        ValueError
            If ``shot_idxs`` selects a proper subset of the sources.
        """
        if shot_idxs is None:
            return
        nsrc = self.acquisition.nsrc
        if self._normalize_shot_idxs(shot_idxs) != list(range(nsrc)):
            raise ValueError(
                f"[{self.label}] shot batching is not supported: the range "
                "has no source axis (the event is parameterized by the "
                "model vector); pass shot_idxs=None"
            )

    def forward(
        self,
        m: torch.Tensor,
        *,
        shot_idxs: Sequence[int] | slice | None = None,
        wavelet: torch.Tensor | None = None,
        **kwargs: Any,
    ) -> torch.Tensor:
        """Compute analytical waveforms for the parameter vector ``m``.

        Parameters
        ----------
        m : torch.Tensor
            Parameter vector of shape ``(14,)``:

            - ``m[0:3]``  : Vp, Vs, rho (m/s, m/s, kg/m^3)
            - ``m[3:6]``  : source location (x, y, z)
            - ``m[6]``    : central frequency f0 (Hz). The kernel uses
              ``|m[6]|`` — the sign is discarded, so the gradient with
              respect to ``m[6]`` flips sign for negative values (and is
              undefined at 0).
            - ``m[7]``    : time shift t0 (s)
            - ``m[8:14]`` : moment tensor independent components
              [Mxx, Myy, Mzz, Mxy, Mxz, Myz]
        shot_idxs : sequence of int or slice, optional
            Must be ``None`` or the full source set — the event location
            is a model parameter, so there is nothing to batch over.
        wavelet : torch.Tensor, optional
            Ignored — the Ricker source is parameterized by ``m[6:8]``.
        **kwargs
            Accepted for interface compatibility; unused.

        Returns
        -------
        torch.Tensor
            Data of shape ``(ncomp, nrec, nt)`` in displacement units,
            scaled by ``M0``.

        Raises
        ------
        ValueError
            If Vp is not greater than Vs, or if ``shot_idxs`` selects a
            proper source subset.
        """
        self._require_full_shots(shot_idxs)

        # Medium Parameters
        vp = m[0]
        vs = m[1]
        rho = m[2]

        # Source Location
        src_loc = m[3:6]

        # Wavelet Parameters
        f0 = torch.abs(m[6])
        t0 = m[7]

        # Moment Tensor
        # Input order: Mxx, Myy, Mzz, Mxy, Mxz, Myz
        mxx, myy, mzz = m[8], m[9], m[10]
        mxy, mxz, myz = m[11], m[12], m[13]

        # Build 3x3 moment-tensor matrix in the kernel's (x, y, z) frame
        row0 = torch.stack([mxx, mxy, mxz])
        row1 = torch.stack([mxy, myy, myz])
        row2 = torch.stack([mxz, myz, mzz])
        M = torch.stack([row0, row1, row2])

        if not vp > vs:
            raise ValueError(
                f"[{self.label}] Vp must be greater than Vs for physical "
                f"validity (got vp={float(vp):g}, vs={float(vs):g})."
            )

        # Physics Kernel
        if self.dim == "3D":
            u_full = self._physics_3d(M, self.rec_locs, vp, vs, rho, f0, t0, src_loc)
        else:
            u_full = self._integrate_2d(M, vp, vs, rho, f0, t0, src_loc)

        # Permute (N, Nt, 3) -> (3, N, Nt) and Slice
        u_permuted = u_full.permute(2, 0, 1)

        # Return Selected Components
        return u_permuted[self.rec_comp_indices, ...] * self.M0

    def _physics_3d(self, M, receivers, vp, vs, rho, f0, t0, src):
        """Evaluate the core 3D analytical physics kernel.

        Sums the near-field, intermediate-field (P and S), and far-field
        (P and S) contributions for all receivers, returning displacements
        of shape ``(nrec, nt, 3)``.
        """
        # Geometry
        r_vec = receivers - src.unsqueeze(0)
        r0 = torch.norm(r_vec, dim=1, keepdim=True).clamp(min=1e-5)
        n = r_vec / r0

        # Tensor Contractions (Radiation Patterns)
        # A = n.T M n
        A = torch.einsum("jk,nj,nk->n", M, n, n).unsqueeze(1)
        # b = M n
        b = torch.einsum("jk,nj->nk", M, n)
        # tr = Trace(M)
        tr_M = torch.trace(M)

        # Radiation-pattern coefficients of the near-, intermediate-, and
        # far-field terms for a moment-tensor point source.
        AN = 15.0 * A * n - 3.0 * tr_M * n - 6.0 * b
        AIP = 6.0 * A * n - tr_M * n - 2.0 * b
        AIS = -6.0 * A * n + tr_M * n + 3.0 * b
        AFP = A * n
        AFS = b - A * n

        # Scalar Coefficients
        pi = torch.pi
        CN = 1.0 / (4.0 * pi * rho)
        CIP = 1.0 / (4.0 * pi * rho * vp**2)
        CIS = 1.0 / (4.0 * pi * rho * vs**2)
        CFP = 1.0 / (4.0 * pi * rho * vp**3)
        CFS = 1.0 / (4.0 * pi * rho * vs**3)

        # Source Time Functions
        tau_p = r0 / vp
        tau_s = r0 / vs

        t_grid = self.t.unsqueeze(0)

        # Shifted time arguments. t0 is the caller's full time shift: any
        # causal delay (e.g. a 1.2/f0-style onset) must already be in it.
        u_p = t_grid - tau_p - t0
        u_s = t_grid - tau_s - t0

        # STF1 (Far Field) -> First Derivative
        stf1_p = self._stf1(u_p, f0)
        stf1_s = self._stf1(u_s, f0)

        # STF (Intermediate Field) -> Ricker
        stf_p = self._stf(u_p, f0)
        stf_s = self._stf(u_s, f0)

        # STF0 (Near Field) -> Integral Difference
        # The integral is Int_{r/vp}^{r/vs} tau * Ricker(t - t0 - tau) dtau
        # This is exactly [ (t-t0) * P1(u) - P2(u) ] evaluated at limits
        t_ref = t_grid - t0

        prim_p = self._calc_primitive_term(t_ref, u_p, f0)
        prim_s = self._calc_primitive_term(t_ref, u_s, f0)
        stf0_mix = prim_p - prim_s

        # Assembly
        inv_r = (1.0 / r0).unsqueeze(2)
        inv_r2 = inv_r**2
        inv_r4 = inv_r**4

        # Near Field
        U_N = CN * inv_r4 * AN.unsqueeze(1) * stf0_mix.unsqueeze(2)

        # Intermediate Field
        U_IP = CIP * inv_r2 * AIP.unsqueeze(1) * stf_p.unsqueeze(2)
        U_IS = CIS * inv_r2 * AIS.unsqueeze(1) * stf_s.unsqueeze(2)

        # Far Field
        U_FP = CFP * inv_r * AFP.unsqueeze(1) * stf1_p.unsqueeze(2)
        U_FS = CFS * inv_r * AFS.unsqueeze(1) * stf1_s.unsqueeze(2)

        return U_N + U_IP + U_IS + U_FP + U_FS

    def _integrate_2d(self, M, vp, vs, rho, f0, t0, src):
        """Simulate the 2D response via y-axis integration."""
        tmax = self.t[-1]

        # Quadrature spacing dy = vs / (20 * f0): 20 points per S
        # wavelength at f0. f0 is clamped to avoid division by zero.
        f0_safe = f0.clamp(min=1e-3)
        dy = (1.0 / (4.0 * f0_safe)) * (vs / 5.0)

        # Integration limit 1.5 * vp * tmax: point sources beyond this
        # offset cannot influence the record within [0, tmax] (with
        # margin).
        limit_val = vp * tmax * 1.5

        ny = torch.ceil(limit_val / dy).int()

        # Symmetric quadrature grid of source y-offsets, centered at 0,
        # on the same device as the receiver buffer.
        ys = (
            torch.arange(
                -ny, ny + 1, dtype=self.rec_locs.dtype, device=self.rec_locs.device
            )
            * dy
        )

        # Unit y-vector: a source y-offset shifts only the source's
        # y-coordinate (src + ey * y_offset).
        ey = torch.tensor(
            [0.0, 1.0, 0.0], dtype=self.rec_locs.dtype, device=self.rec_locs.device
        )

        u_accum = 0.0
        for y_offset in ys:
            u_slice = self._physics_3d(
                M, self.rec_locs, vp, vs, rho, f0, t0, src + ey * y_offset
            )
            u_accum = u_accum + u_slice

        return u_accum * dy

    # --- Analytical Source Time Functions ---

    def _stf(self, t, f0):
        """Ricker Wavelet (Velocity Source)."""
        z = (torch.pi * f0 * t) ** 2
        return (1.0 - 2.0 * z) * torch.exp(-z)

    def _stf1(self, t, f0):
        """Derivative of Ricker (Far Field)."""
        z = (torch.pi * f0 * t) ** 2
        term1 = -2.0 * (torch.pi * f0) ** 2 * t
        term2 = 3.0 - 2.0 * z
        return term1 * term2 * torch.exp(-z)

    def _calc_primitive_term(self, t_ref, u, f0):
        r"""Near-field primitive: ``t_ref * P1(u) - P2(u)``.

        $P_1 = \int \mathrm{Ricker}\,d\tau$ and
        $P_2 = \int \tau\,\mathrm{Ricker}\,d\tau$ — the exact
        evaluation of the near-field integral at its limits.
        """
        k = (torch.pi * f0) ** 2
        z = k * (u**2)
        exp_z = torch.exp(-z)

        P1 = u * exp_z
        P2 = (1.0 / (2.0 * k)) * (2.0 * z + 1.0) * exp_z

        return t_ref * P1 - P2
