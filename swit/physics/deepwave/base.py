"""Shared machinery for the deepwave finite-difference propagators.

:class:`_EngineBase` fixes the uniform deepwave call signature and
:class:`_DeepwavePropagator` holds everything the four public propagators
have in common: construction-time validation, execution resources and
batching, PML / free-surface setup, receiver gridding, source-term
construction (including moment-tensor dipoles and quadrupoles), the
differentiable :meth:`_DeepwavePropagator.forward`, and the no-tape
:meth:`_DeepwavePropagator.simulate`.

Each physics pairs its engine adapter with its public propagator in a
sibling module -- :mod:`~swit.physics.deepwave.scalar`,
:mod:`~swit.physics.deepwave.acoustic`,
:mod:`~swit.physics.deepwave.elastic`, and
:mod:`~swit.physics.deepwave.born`. The options shared by all four are
documented in the package docstring.

The deepwave call arguments, source/receiver gridding (including
moment-tensor force dipoles and quadrupoles), coordinate transforms,
batching arithmetic, and every default that affects numbers are validated
by regression tests -- do not modify them without re-baselining.

Notes
-----
- **Lazy deepwave.** Importing deepwave JIT-compiles its extension, so it
  is imported inside the engines on first use — importing this module (or
  ``swit.physics``) stays cheap.
- **Adjoint.** There is deliberately no hand-written adjoint: deepwave's
  autograd *is* the adjoint-state method (validated by its own tests and
  by the operator Jacobian test).
- **rec_mask.** The propagator never applies the acquisition's trace mask;
  simulated data are dense ``(ncomp, nsrc, nrec, nt)`` and the mask flows
  to the misfit through ``Problem``.
- **No mutation.** The frozen ``Acquisition`` is never modified; per-call
  source signatures go through ``forward(m, wavelet=...)``, which is also
  differentiable w.r.t. the wavelet.
"""

from __future__ import annotations

import functools
import os
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import numpy as np
import torch

from swit.core import runtime
from swit.core.acquisition import Acquisition
from swit.core.spaces import ModelSpace, VectorSpace
from swit.physics.base import BasePropagator

#: Source-force / receiver-component comps in deepwave argument order.
_SRC_COMPS = ("pr", "fz", "fy", "fx")
_REC_COMPS = ("pr", "vz", "vy", "vx")

#: Fixed deepwave taper/pad fractions (frozen numeric defaults).
_FREQ_TAPER_FRAC = 0.1
_TIME_PAD_FRAC = 0.1


@functools.lru_cache(maxsize=1)
def _deepwave():
    """Import deepwave lazily (its import JIT-compiles the extension)."""
    try:
        import deepwave
    except ImportError as exc:  # pragma: no cover - environment dependent
        raise ImportError(
            "deepwave is required for swit.physics.deepwave (pip install deepwave)"
        ) from exc
    return deepwave


# =====================================================================
# Deepwave engine wrappers (private)
#
# Thin callables around the deepwave propagators, one instance per forward
# call (per shot on the CPU path). The uniform 12-argument call signature
# (rec p/z/y/x, src-loc p/z/y/x, src-amp p/z/y/x) is fixed so all engines
# are interchangeable; every engine returns ``(pr, vz, vy, vx)`` with
# empty tensors in the components its physics does not support.
# =====================================================================
class _EngineBase:
    """Shared deepwave propagator wrapper state.

    Parameters
    ----------
    m : torch.Tensor
        Model tensor as passed to the propagator; interpretation is
        engine-specific (see ``_set_model`` of each subclass).
    grid_spacing, dt, accuracy, pml_width, pml_freq, origin, grad_interval,
    python_backend, storage_mode, storage_path, storage_compression
        Deepwave arguments, passed through verbatim.
    device : torch.device
        Compute device.
    **model_kwargs
        Extra per-call model inputs (e.g. the Born background ``v=``).
    """

    #: Name of the backing ``deepwave`` propagator, set by each engine and
    #: used to introspect which arguments the installed version accepts.
    _dw_func: str = ""

    def __init__(
        self,
        m,
        grid_spacing,
        dt,
        accuracy,
        pml_width,
        pml_freq,
        origin,
        grad_interval,
        python_backend,
        storage_mode,
        storage_path,
        storage_compression,
        *,
        device,
        **model_kwargs,
    ):
        self.grid_spacing = grid_spacing
        self.dt = dt
        self.accuracy = accuracy
        self.pml_width = pml_width
        self.pml_freq = pml_freq
        self.origin = origin
        self.grad_interval = grad_interval
        self.python_backend = python_backend
        self.storage_mode = storage_mode
        self.storage_path = storage_path
        self.storage_compression = storage_compression
        self._device = device
        self._set_model(m, **model_kwargs)

    # -- hooks -----------------------------------------------------------
    def _set_model(self, m, **model_kwargs) -> None:
        """Unpack the model tensor(s) for this physics."""
        raise NotImplementedError

    # -- shared deepwave plumbing ------------------------------------------
    def _propagator_kwargs(self) -> dict:
        """Deepwave arguments shared by every propagator."""
        return {
            "grid_spacing": self.grid_spacing,
            "dt": self.dt,
            "accuracy": self.accuracy,
            "pml_width": self.pml_width,
            "pml_freq": self.pml_freq,
            "origin": self.origin,
            "model_gradient_sampling_interval": self.grad_interval,
            "freq_taper_frac": _FREQ_TAPER_FRAC,
            "time_pad_frac": _TIME_PAD_FRAC,
            "python_backend": self.python_backend,
            "storage_mode": self.storage_mode,
            "storage_path": self.storage_path,
            "storage_compression": self.storage_compression,
        }

    def _run_multicomponent(
        self,
        propagator,
        model_kwargs,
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
        """Run a p/z/y/x-comp propagator (acoustic or elastic).

        The z comps are forwarded in 3-D only — in 2-D deepwave's y axis
        plays the role of SWIT's z axis and the z comps stay unused.
        """
        kwargs = dict(
            **model_kwargs,
            source_amplitudes_p=src_amp_p,
            source_amplitudes_y=src_amp_y,
            source_amplitudes_x=src_amp_x,
            source_locations_p=src_loc_p,
            source_locations_y=src_loc_y,
            source_locations_x=src_loc_x,
            receiver_locations_p=rec_loc_p,
            receiver_locations_y=rec_loc_y,
            receiver_locations_x=rec_loc_x,
            **self._propagator_kwargs(),
        )
        # 3D propagators use the z component; 2D uses y as the depth axis.
        if len(self.grid_spacing) == 3:
            kwargs.update(
                source_amplitudes_z=src_amp_z,
                source_locations_z=src_loc_z,
                receiver_locations_z=rec_loc_z,
            )
            pr, vz, vy, vx = propagator(**kwargs)[-4:]
        else:
            pr, vy, vx = propagator(**kwargs)[-3:]
            vz = torch.empty(0, device=self._device)
        return pr, vz, vy, vx


# =====================================================================
# Shared propagator machinery (private base of the four public classes)
# =====================================================================
class _DeepwavePropagator(BasePropagator):
    """Shared deepwave propagator machinery (see the package docstring).

    Subclasses pin the physics (``physics``), the required model fields
    (``_fields``), and the engine class. Construction validates the
    physics/geometry, configures boundaries and batching, and grids the
    receivers; source terms are (re)built per call from the resolved
    wavelet so the acquisition is never mutated.

    Notes
    -----
    Multi-device execution uses multi-process shot sharding
    (``core/distributed``); each process drives a single device. On CPU a
    thread pool parallelizes shots, and ``nsrc_per_batch`` controls
    gradient-accumulation batching (``Problem`` consumes
    ``nsrc_per_batch``).
    """

    physics: str = ""
    _fields: tuple[str, ...] = ()
    _engine_cls: type[_EngineBase] = _EngineBase

    def __init__(
        self,
        model_space: ModelSpace,
        acquisition: Acquisition,
        *,
        npml: int = 20,
        free_surface: bool = True,
        accuracy: int = 4,
        grad_interval: int = 4,
        f0: float = 10.0,
        python_backend: bool | str = False,
        storage_mode: str = "device",
        storage_path: str = ".",
        storage_compression: bool = False,
        nsrc_per_rank: int = 1,
        tasks_parallel: int = 1,
        threads_per_task: int = 1,
        label: str | None = None,
    ):
        if not isinstance(model_space, ModelSpace):
            raise TypeError(
                f"model_space must be a ModelSpace, got {type(model_space).__name__}"
            )
        range_space: VectorSpace | None = None
        if acquisition.fiber_cable is not None:
            range_space = acquisition.das_space  # DAS output
        super().__init__(model_space, acquisition, range_space=range_space, label=label)

        # Options
        if nsrc_per_rank <= 0:
            raise ValueError(
                f"[{self.label}] nsrc_per_rank must be a positive "
                f"integer, got {nsrc_per_rank}"
            )
        self.npml = npml
        self.free_surface = free_surface
        self.accuracy = accuracy
        self.grad_interval = grad_interval
        self.python_backend = python_backend
        self.storage_mode = storage_mode
        self.storage_path = storage_path
        self.storage_compression = storage_compression
        self.nsrc_per_rank = nsrc_per_rank
        self.tasks_parallel = tasks_parallel
        self.threads_per_task = threads_per_task
        self.nsrc_per_batch: int | None = None  # set by _setup_system

        # Compute placement, captured at construction (runtime overrides
        # are scoped here).
        self._device = runtime.get_device()
        self._dtype = runtime.get_dtype()

        # Grid and origin (z first)
        ms = model_space
        self.ndim = ms.spatial_ndim
        if self.ndim == 2:
            self.grid_spacing = [ms.dz, ms.dx]
            self.origin = [ms.oz, ms.ox]
        else:
            self.grid_spacing = [ms.dz, ms.dy, ms.dx]
            self.origin = [ms.oz, ms.oy, ms.ox]

        # Elastic free surface. Deepwave treats a zero-width PML as a
        # *rigid* (reflective) edge; its free surface is the improved vacuum
        # formulation (Zeng et al., 2012): cells with lamb = mu = buoyancy
        # = 0 above the solid. The elastic engine therefore pads ``n_air``
        # rows of vacuum above the model, and every z index derived from a
        # physical coordinate shifts down by that many rows. Scalar and
        # acoustic physics need no padding: their zero-width top PML is the
        # pressure-free (Dirichlet) surface already.
        self.n_air = (
            accuracy // 2 if (free_surface and self.physics == "elastic") else 0
        )
        self.index_origin = list(self.origin)
        self.index_origin[0] -= self.n_air * self.grid_spacing[0]
        self.padded_shape = (ms.spatial_shape[0] + self.n_air, *ms.spatial_shape[1:])

        # Temporal parameters and PML reference frequency
        self.dt = acquisition.dt
        self.f0 = float(f0)

        self._check()
        self._setup_system()
        self._setup_boundary()
        self._setup_receiver()

        if acquisition.fiber_cable is not None:
            self._set_fiber_cable()

    # ------------------------------------------------------------------
    # Construction-time validation
    # ------------------------------------------------------------------
    def _check(self) -> None:
        """Validate fields, components, dimensionality, and bounds."""
        acq = self.acquisition
        ms: ModelSpace = self.domain  # type: ignore[assignment]

        if ms.fields != self._fields:
            raise ValueError(
                f"[{self.label}] {self.physics!r} physics requires model "
                f"fields {self._fields}, got {ms.fields}"
            )
        if self.physics in ("scalar", "scalar_born"):
            if acq.src_comp != "pr":
                raise ValueError(
                    f"[{self.label}] {self.physics!r} physics supports only "
                    f"pressure ('pr') sources, got {acq.src_comp!r}"
                )
            if acq.rec_comp != ("pr",):
                raise ValueError(
                    f"[{self.label}] {self.physics!r} physics supports only "
                    f"pressure ('pr') receivers, got {acq.rec_comp}"
                )
        else:  # acoustic / elastic component sets
            valid_rec = {"pr", "vz", "vy", "vx"}
            valid_src = {"pr", "fz", "fy", "fx", "mt"}
            for comp in acq.rec_comp:
                if comp not in valid_rec:
                    raise ValueError(
                        f"[{self.label}] invalid receiver component "
                        f"{comp!r} for {self.physics!r} physics"
                    )
            if acq.src_comp not in valid_src:
                raise ValueError(
                    f"[{self.label}] invalid source component "
                    f"{acq.src_comp!r} for {self.physics!r} physics"
                )
            # 2-D uses SWIT's in-plane (z, x) convention; out-of-plane y
            # components cannot be modeled (deepwave's y axis is
            # repurposed as SWIT's z axis internally).
            if self.ndim == 2:
                if acq.src_comp == "fy":
                    raise ValueError(
                        f"[{self.label}] out-of-plane source 'fy' is not "
                        "supported in 2-D; use 'fz' or 'fx'"
                    )
                if "vy" in acq.rec_comp:
                    raise ValueError(
                        f"[{self.label}] out-of-plane receiver 'vy' is "
                        "not supported in 2-D; use 'vz' or 'vx'"
                    )

        # Moment-tensor sources: elastic only, and each tensor must be
        # symmetric.
        if acq.src_comp == "mt":
            if self.physics != "elastic":
                raise ValueError(
                    f"[{self.label}] unsupported source type 'mt' for "
                    f"physics {self.physics!r} (moment tensors require "
                    "elastic physics)"
                )
            for i in range(acq.nsrc):
                if not np.allclose(acq.moment_tensor[i], acq.moment_tensor[i].T):
                    raise ValueError(
                        f"[{self.label}] moment tensor for source {i} is not symmetric"
                    )
            if self.ndim == 2:
                # In 2-D only the in-plane components radiate; a tensor
                # with none would inject no source at all.
                for i in range(acq.nsrc):
                    M = acq.moment_tensor[i]
                    if abs(M[0, 0]) + abs(M[2, 2]) + abs(M[0, 2]) == 0.0:
                        raise ValueError(
                            f"[{self.label}] moment tensor for source {i} "
                            "has no in-plane component: in 2-D only "
                            "Mzz=M[0,0], Mxx=M[2,2], and Mzx=M[0,2] radiate"
                        )

        # Dimensionality
        if acq.sdim != self.ndim:
            raise ValueError(
                f"[{self.label}] acquisition is {acq.sdim}-D but the model "
                f"space is {self.ndim}-D"
            )

        # Spatial bounds (applied to all source/receiver coords)
        zmin, zmax = float(ms.z.min()), float(ms.z.max())
        xmin, xmax = float(ms.x.min()), float(ms.x.max())
        rec = acq.rec_coord.reshape(-1, acq.sdim)
        for coords, name in ((acq.src_coord, "source"), (rec, "receiver")):
            if np.any(coords[:, 0] < zmin) or np.any(coords[:, 0] > zmax):
                raise ValueError(
                    f"[{self.label}] {name} z-locations outside the model "
                    f"space [{zmin}, {zmax}] m"
                )
            if np.any(coords[:, -1] < xmin) or np.any(coords[:, -1] > xmax):
                raise ValueError(
                    f"[{self.label}] {name} x-locations outside the model "
                    f"space [{xmin}, {xmax}] m"
                )
            if self.ndim == 3:
                ymin, ymax = float(ms.y.min()), float(ms.y.max())
                if np.any(coords[:, 1] < ymin) or np.any(coords[:, 1] > ymax):
                    raise ValueError(
                        f"[{self.label}] {name} y-locations outside the "
                        f"model space [{ymin}, {ymax}] m"
                    )

    # ------------------------------------------------------------------
    # Execution resources and batch size
    # ------------------------------------------------------------------
    def _setup_system(self) -> None:
        """Validate resources and set ``nsrc_per_batch``."""
        nsrc = self.acquisition.nsrc

        if self._device.type == "cuda":
            # Single-device process; nsrc_per_rank sets the batch size
            # (default: 1 shot per batch).
            self.nsrc_per_batch = self.nsrc_per_rank
            if self.nsrc_per_batch > nsrc:
                runtime.logger.warning(
                    "[%s] nsrc_per_batch %d exceeds number of shots %d; using %d",
                    self.label,
                    self.nsrc_per_batch,
                    nsrc,
                    nsrc,
                )
                self.nsrc_per_batch = nsrc
            runtime.logger.info(
                "[%s] CUDA device %s, nsrc_per_batch=%d",
                self.label,
                self._device,
                self.nsrc_per_batch,
            )
        else:
            # CPU thread-pool path
            available_cores = os.cpu_count() or 1
            if nsrc < self.tasks_parallel:
                runtime.logger.warning(
                    "[%s] oversubscription: requested %d tasks but only %d "
                    "shots available; using %d tasks",
                    self.label,
                    self.tasks_parallel,
                    nsrc,
                    nsrc,
                )
                self.tasks_parallel = nsrc

            total_threads = self.tasks_parallel * self.threads_per_task
            if total_threads > available_cores:
                runtime.logger.warning(
                    "[%s] oversubscription: requested %d total threads "
                    "(%d tasks x %d threads) but only %d cores available",
                    self.label,
                    total_threads,
                    self.tasks_parallel,
                    self.threads_per_task,
                    available_cores,
                )
                self.tasks_parallel = max(1, available_cores // self.threads_per_task)

            # Threading for the FD stencils. torch's thread count is
            # process-global: the most recently constructed propagator
            # wins.
            torch.set_num_threads(self.threads_per_task)

            self.nsrc_per_batch = self.tasks_parallel
            runtime.logger.info(
                "[%s] CPU: %d parallel tasks, %d threads/task, nsrc_per_batch=%d",
                self.label,
                self.tasks_parallel,
                self.threads_per_task,
                self.nsrc_per_batch,
            )

    # ------------------------------------------------------------------
    # Boundaries
    # ------------------------------------------------------------------
    def _setup_boundary(self) -> None:
        """PML widths (deepwave ordering; free surface = zero top PML)."""
        z_min_pml = 0 if self.free_surface else self.npml
        if self.ndim == 2:
            self.pml_width = [z_min_pml, self.npml, self.npml, self.npml]
        else:
            self.pml_width = [
                z_min_pml,
                self.npml,
                self.npml,
                self.npml,
                self.npml,
                self.npml,
            ]

    # ------------------------------------------------------------------
    # Receivers
    # ------------------------------------------------------------------
    def _setup_receiver(self) -> None:
        """Grid indices per receiver component (nearest-node rounding).

        Pressure receivers live on the integer (stress/model) grid.
        Particle-velocity receivers live on deepwave's staggered grids,
        shifted +h/2 along their own axis (the v_i node with index n sits
        at physical (n + 1/2) * h_i), so their normalized coordinates are
        shifted by -1/2 on that axis before rounding to pick the nearest
        node of the component's own grid.
        """
        self.rec_loc: dict[str, torch.Tensor | None] = dict.fromkeys(_REC_COMPS)
        acq = self.acquisition
        spacing = np.array(self.grid_spacing)
        origin = np.array(self.index_origin)  # shifted by the vacuum rows

        # Staggered axis per velocity component (SWIT names; 2-D has no
        # out-of-plane 'vy', which _check rejects).
        if self.ndim == 3:
            vel_axis = {"vz": 0, "vy": 1, "vx": 2}
        else:
            vel_axis = {"vz": 0, "vx": 1}

        for comp in acq.rec_comp:
            # All components share one receiver table.
            coords = acq.rec_coord
            norm_coords = (coords - origin) / spacing
            if comp in vel_axis:
                norm_coords = norm_coords.copy()
                norm_coords[..., vel_axis[comp]] -= 0.5

            if self.ndim == 2 and comp == "vz":
                comp = "vy"  # 2-D: SWIT z maps to deepwave's y axis

            # floor(x + 1/2), not np.round: the half-cell shift above lands
            # node-aligned receivers exactly on .5, which round-half-to-even
            # would snap onto alternating nodes.
            ind = torch.tensor(
                np.floor(norm_coords + 0.5), dtype=torch.long, device=self._device
            )
            if ind.ndim == 2:  # shared spread -> (nsrc, nrec, ndim) view
                ind = ind.expand(acq.nsrc, -1, -1)
            self.rec_loc[comp] = ind

    # ------------------------------------------------------------------
    # Fiber cable (DAS projection; optional)
    # ------------------------------------------------------------------
    def _set_fiber_cable(self) -> None:
        """Attach the DAS sensing operator (lazy import)."""
        if self.physics in ("scalar", "scalar_born"):
            raise NotImplementedError(
                "Fiber-optic cable modeling is not implemented for "
                f"{self.physics!r} physics (DAS needs particle-velocity "
                "receivers)"
            )
        try:
            from swit.physics.fibercable.cable import FiberCable
        except ImportError as exc:
            raise ImportError(
                "acquisition carries a fiber cable but "
                "swit.physics.fibercable is not available"
            ) from exc
        runtime.logger.debug(
            "[%s] fiber-optic cable attached for DAS modeling", self.label
        )
        self.fiber_cable = FiberCable(self.acquisition)

    # ------------------------------------------------------------------
    # Source terms (rebuilt per call from the resolved wavelet so the
    # acquisition is never mutated)
    # ------------------------------------------------------------------
    def _build_sources(
        self, w: torch.Tensor, idxs: list[int]
    ) -> tuple[dict[str, torch.Tensor | None], dict[str, torch.Tensor | None]]:
        """Grid locations and amplitudes per force component.

        Parameters
        ----------
        w : torch.Tensor
            Resolved source signatures ``(len(idxs), nt)`` on the compute
            device/dtype (rows follow ``idxs``).
        idxs : list of int
            Global shot indices to build.

        Returns
        -------
        (dict, dict)
            ``src_loc[c]`` of shape ``(n_sel, max_nodes, ndim)`` (long) and
            ``src_amp[c]`` of shape ``(n_sel, max_nodes, nt)``, or ``None``
            for inactive components. Building per selection pads to the
            selection's own node maximum; pad nodes carry zero amplitude,
            so injected fields do not depend on the padding width.

        Notes
        -----
        Deepwave's velocity sources take *force densities* (units
        force/volume; the update is ``v += buoyancy * dt * (div sigma +
        f)``), and each velocity component lives on a staggered grid
        shifted +h/2 along its own axis: the v_i node with index ``n``
        sits at physical position ``(n + 1/2) * h_i`` on axis i (deepwave
        elastic docs, v0.0.26). The conventions here follow from that:

        - ``'pr'``: the wavelet ``w`` is the point-source term of the
          pressure wave equation ``(1/c^2) p_tt - lap p = w(t) delta(x)``
          (3-D far field ``w(t - r/c) / (4 pi r)``), injected at the
          nearest stress/pressure node (integer grid). The scalar/Born
          and acoustic *engines* convert ``w`` to deepwave's native
          amplitude (``-w/vol`` and the running time-integral over
          ``rho_src * vol``, respectively), so recorded traces match the
          analytical solution with no rescaling. The elastic engine
          passes ``w`` through unchanged (deepwave pressure rate).
        - Force vectors: a point force ``w(t)`` becomes the force density
          ``w / vol`` at the nearest node *of that component's staggered
          grid* (index shifted by -1/2 on the force axis before
          rounding).
        - ``'mt'``: body-force equivalent ``f_i = -M_ij d_j delta``,
          centered on the stress node ``b``. Diagonal ``M_ii``: the two
          v_i nodes straddling ``b`` (indices ``b - e_i`` and ``b``, arm
          ``h_i``) with force densities ``-/+ M_ii w / (vol * h_i)`` —
          deepwave's own explosion recipe (negative immediately before
          the source, positive immediately after). Shear ``M_ij``: v_i is
          on-grid along j, so the j-arm is the centered ``b +/- e_j``
          (length ``2 h_j``), split evenly over the two straddling
          i-positions: four nodes ``+/- M_ij w / (4 vol h_j)``, and the
          mirrored quadrupole drives comp j. Each couple then injects
          exactly the moment ``M_ij w(t)``, independent of grid spacing.
          In 2-D only the in-plane z/x block radiates (SWIT z maps to
          deepwave's 'fy' comp).
        """
        acq = self.acquisition
        n_sel = len(idxs)
        nt = acq.nt
        device, dtype = self._device, self._dtype

        comp_type = acq.src_comp
        if self.ndim == 2 and comp_type == "fz":
            comp_type = "fy"  # 2-D: SWIT 'fz' maps to deepwave's 'fy'

        max_nodes = 32 if (self.physics == "elastic") else 1
        src_loc = {
            c: torch.zeros(
                (n_sel, max_nodes, self.ndim), dtype=torch.long, device=device
            )
            for c in _SRC_COMPS
        }
        src_amp = {
            c: torch.zeros((n_sel, max_nodes, nt), dtype=dtype, device=device)
            for c in _SRC_COMPS
        }

        spacing = np.array(self.grid_spacing)
        origin = np.array(self.index_origin)  # shifted by the vacuum rows
        vol = float(np.prod(spacing))

        # Staggered axis of each force comp (the axis along which that
        # velocity component's grid is shifted by +h/2).
        if self.ndim == 3:
            force_axis = {"fz": 0, "fy": 1, "fx": 2}
        else:
            force_axis = {"fy": 0, "fx": 1}

        def _axis_vec(axis: int) -> torch.Tensor:
            e = torch.zeros(self.ndim, dtype=torch.long, device=device)
            e[axis] = 1
            return e

        for k, gi in enumerate(idxs):
            wavelet = w[k]
            coords = acq.src_coord[gi]
            base_idx = torch.tensor(
                np.round((coords - origin) / spacing),
                dtype=torch.long,
                device=device,
            )

            if comp_type == "pr":  # --- pressure ---
                src_loc[comp_type][k, 0] = base_idx
                src_amp[comp_type][k, 0] = wavelet

            elif comp_type in ("fz", "fy", "fx"):  # --- force vectors ---
                # Index on the force component's *own* staggered grid:
                # the node with index n sits at (n + 1/2) h on the force
                # axis, so shift by -1/2 there before rounding.
                shift = np.zeros(self.ndim)
                shift[force_axis[comp_type]] = 0.5
                stag_idx = torch.tensor(
                    np.floor((coords - origin) / spacing - shift + 0.5),
                    dtype=torch.long,
                    device=device,
                )
                src_loc[comp_type][k, 0] = stag_idx
                src_amp[comp_type][k, 0] = wavelet / vol

            elif comp_type == "mt":  # --- moment tensors (elastic only) ---
                M = torch.tensor(acq.moment_tensor[gi], dtype=dtype, device=device)
                # Body-force equivalent f_i = -M_ij d_j delta on the
                # staggered grid, centered on the stress node
                # ``base_idx`` (see the docstring). All amplitudes are
                # normalized by the dipole arm so each couple injects
                # exactly the moment M_ij * w(t).
                #
                # M is indexed (z, y, x). In 2-D only the in-plane z/x
                # block radiates: the out-of-plane y row/col is dropped,
                # and SWIT z maps to deepwave's 'fy' comp (grid axis 0),
                # SWIT x to 'fx' (grid axis 1).
                fill = dict.fromkeys(_SRC_COMPS, 0)

                def _add_pair(comp, loc_neg, loc_pos, amp, *, k=k, fill=fill):
                    """One -/+ force pair (- at loc_neg, + at loc_pos)."""
                    n0 = fill[comp]
                    src_loc[comp][k, n0] = loc_neg
                    src_loc[comp][k, n0 + 1] = loc_pos
                    src_amp[comp][k, n0] = -amp
                    src_amp[comp][k, n0 + 1] = amp
                    fill[comp] += 2

                # Diagonal components (dipoles):
                # (force_comp, grid_axis, m_index)
                if self.ndim == 3:
                    diag_map = [("fz", 0, 0), ("fy", 1, 1), ("fx", 2, 2)]
                    shear_map = [
                        ("fz", "fy", 0, 1, 0, 1),  # Mzy
                        ("fz", "fx", 0, 2, 0, 2),  # Mzx
                        ("fy", "fx", 1, 2, 1, 2),  # Myx
                    ]
                else:
                    diag_map = [("fy", 0, 0), ("fx", 1, 2)]
                    shear_map = [("fy", "fx", 0, 2, 0, 1)]  # Mzx

                for c, axis, midx in diag_map:
                    # v_c nodes at indices (b - e, b) straddle the stress
                    # node at -/+ h/2: a centered dipole with arm h.
                    e_i = _axis_vec(axis)
                    amp = M[midx, midx] * wavelet / (vol * spacing[axis])
                    _add_pair(c, base_idx - e_i, base_idx, amp)

                # Shear components (quadrupoles):
                # (comp_i, comp_j, m_row, m_col, grid_axis_i, grid_axis_j)
                for ci, cj, mi, mj, ax_i, ax_j in shear_map:
                    e_i, e_j = _axis_vec(ax_i), _axis_vec(ax_j)
                    zero = torch.zeros_like(e_i)

                    # comp i: j-derivative of M_ij — centered arm 2 h_j,
                    # split over the two i-straddling rows (b - e_i, b).
                    amp_i = M[mi, mj] * wavelet / (4.0 * vol * spacing[ax_j])
                    for shift_i in (zero, -e_i):
                        _add_pair(
                            ci,
                            base_idx + shift_i - e_j,
                            base_idx + shift_i + e_j,
                            amp_i,
                        )

                    # comp j: i-derivative of M_ji (= M_ij, symmetric).
                    amp_j = M[mj, mi] * wavelet / (4.0 * vol * spacing[ax_i])
                    for shift_j in (zero, -e_j):
                        _add_pair(
                            cj,
                            base_idx + shift_j - e_i,
                            base_idx + shift_j + e_i,
                            amp_j,
                        )
            else:
                raise ValueError(
                    f"[{self.label}] unsupported source type {comp_type!r} "
                    f"for physics {self.physics!r}"
                )

        # --- compact tensors; merge duplicate nodes; pad --------------
        out_loc: dict[str, torch.Tensor | None] = {}
        out_amp: dict[str, torch.Tensor | None] = {}

        for c in _SRC_COMPS:
            if not src_amp[c].any():
                out_loc[c] = out_amp[c] = None
                continue

            shot_locs_final = []
            shot_amps_final = []
            for j in range(n_sel):
                # Filter out nodes that never contribute
                mask = src_amp[c][j].abs().sum(dim=-1) > 0
                active_locs = src_loc[c][j][mask]
                active_amps = src_amp[c][j][mask]

                if active_locs.shape[0] == 0:
                    shot_locs_final.append(
                        torch.zeros((0, self.ndim), dtype=torch.long, device=device)
                    )
                    shot_amps_final.append(
                        torch.zeros((0, nt), dtype=dtype, device=device)
                    )
                    continue

                # Merge duplicate coordinates (crucial for moment tensors)
                unique_coords, inverse_indices = torch.unique(
                    active_locs, dim=0, return_inverse=True
                )
                summed_amps = torch.zeros(
                    (unique_coords.shape[0], nt), dtype=dtype, device=device
                )
                expanded_indices = inverse_indices.unsqueeze(-1).expand(-1, nt)
                summed_amps.scatter_add_(0, expanded_indices, active_amps)

                shot_locs_final.append(unique_coords)
                shot_amps_final.append(summed_amps)

            # Stack and pad for deepwave
            max_act = max(len(locs) for locs in shot_locs_final)
            if max_act == 0:
                out_loc[c] = out_amp[c] = None
                continue

            final_stacked_locs = []
            final_stacked_amps = []
            for j in range(n_sel):
                n_active = len(shot_locs_final[j])
                n_pad = max_act - n_active
                s_l, s_a = shot_locs_final[j], shot_amps_final[j]

                if n_pad > 0:
                    # Pad with the first location (safe) but zero amplitude
                    ref_loc = (
                        s_l[0]
                        if n_active > 0
                        else torch.zeros(self.ndim, dtype=torch.long, device=device)
                    )
                    pad_loc = ref_loc.repeat(n_pad, 1)
                    pad_amp = torch.zeros((n_pad, nt), dtype=dtype, device=device)
                    s_l = torch.cat([s_l, pad_loc], dim=0)
                    s_a = torch.cat([s_a, pad_amp], dim=0)

                final_stacked_locs.append(s_l)
                final_stacked_amps.append(s_a)

            out_loc[c] = torch.stack(final_stacked_locs)
            out_amp[c] = torch.stack(final_stacked_amps)

        # Staggered dipole nodes extend one cell around the source; catch
        # anything that landed outside the grid with a clear message
        # (deepwave would reject it less helpfully).
        shape = torch.tensor(self.padded_shape, dtype=torch.long, device=device)
        for c, locs in out_loc.items():
            if locs is None:
                continue
            if (locs < 0).any() or (locs >= shape).any():
                raise ValueError(
                    f"[{self.label}] source nodes for component {c!r} "
                    "fall outside the model grid; staggered force and "
                    "moment-tensor sources need the source location at "
                    "least one cell inside every model boundary"
                )

        return out_loc, out_amp

    # ------------------------------------------------------------------
    # Forward (differentiable)
    # ------------------------------------------------------------------
    def forward(
        self,
        m: torch.Tensor,
        *,
        shot_idxs: Sequence[int] | slice | torch.Tensor | None = None,
        wavelet: torch.Tensor | np.ndarray | None = None,
        **kwargs: Any,
    ) -> torch.Tensor:
        """Simulate data for all (or a subset of) shots.

        Parameters
        ----------
        m : torch.Tensor
            Model tensor in the ``ModelSpace`` layout ``(nfields, nz,
            [ny,] nx)`` (e.g. ``m[0]`` = vp, ``m[1]`` = ro for acoustic).
        shot_idxs : sequence of int, slice, or 1-D tensor, optional
            Shots to simulate (default: all). Keyword-only so space
            validation can subset the range.
        wavelet : torch.Tensor or np.ndarray, optional
            Per-call source-signature override, ``(nt,)``, ``(nsrc, nt)``,
            or pre-sliced ``(len(shot_idxs), nt)``; defaults to
            ``acquisition.wavelet``. The acquisition is never mutated, and
            gradients flow to a differentiable override.
        **kwargs
            Forwarded to the engine. ``ScalarBornPropagator`` requires the
            background velocity as ``v=...``.

        Returns
        -------
        torch.Tensor
            Data ``(ncomp, nsrc_sel, nrec, nt)`` with components ordered as
            ``acquisition.rec_comp``; DAS data ``(1, nsrc_sel, nchann, nt)``
            when a fiber cable is attached. The acquisition ``rec_mask`` is
            *not* applied here — masking flows to the misfit via
            ``Problem``.
        """
        idxs = self._normalize_shot_idxs(shot_idxs)
        w = self._resolve_wavelet(wavelet, idxs, device=self._device, dtype=self._dtype)
        src_loc, src_amp = self._build_sources(w, idxs)

        # Propagate (single-device CUDA call, or CPU thread pool)
        if self._device.type == "cuda":
            data_raw = self._forward_gpu(m, idxs, src_loc, src_amp, **kwargs)
        else:
            data_raw = self._forward_cpu(m, idxs, src_loc, src_amp, **kwargs)

        # Extract requested components in acquisition order
        comp_map = dict(zip(_REC_COMPS, data_raw, strict=True))
        data = []
        for comp in self.acquisition.rec_comp:
            if self.ndim == 2 and comp == "vz":
                comp = "vy"  # 2-D: 'vz' recorded via deepwave's y axis
            data.append(comp_map[comp])

        out = torch.stack(data, dim=0)  # (ncomp, nsrc_sel, nrec, nt)

        # Optional projection to DAS axial strain rate
        if self.acquisition.fiber_cable is not None:
            out = self.fiber_cable(out, shot_idxs=idxs)
        return out

    # ------------------------------------------------------------------
    def _make_engine(self, m: torch.Tensor, **kwargs: Any) -> _EngineBase:
        """One engine instance carrying the frozen deepwave arguments."""
        if self.n_air:
            kwargs = {**kwargs, "n_air": self.n_air}
        return self._engine_cls(
            m,
            self.grid_spacing,
            self.dt,
            self.accuracy,
            self.pml_width,
            self.f0,
            self.origin,
            self.grad_interval,
            self.python_backend,
            self.storage_mode,
            self.storage_path,
            self.storage_compression,
            device=self._device,
            **kwargs,
        )

    def _forward_gpu(self, m, idxs, src_loc, src_amp, **kwargs):
        """One engine call for the whole batch (single-device GPU path;
        multi-device runs use multi-process shot sharding).
        """
        engine = self._make_engine(m, **kwargs)
        rl, sl, sa = self.rec_loc, src_loc, src_amp
        return engine(
            rl["pr"][idxs] if rl["pr"] is not None else None,
            rl["vz"][idxs] if rl["vz"] is not None else None,
            rl["vy"][idxs] if rl["vy"] is not None else None,
            rl["vx"][idxs] if rl["vx"] is not None else None,
            sl["pr"],
            sl["fz"],
            sl["fy"],
            sl["fx"],
            sa["pr"],
            sa["fz"],
            sa["fy"],
            sa["fx"],
        )

    def _forward_cpu(self, m, idxs, src_loc, src_amp, **kwargs):
        """Task parallelism on CPU: one engine per shot in a thread pool
        (per-shot deepwave calls, concatenated over shots).
        """

        grad_enabled = torch.is_grad_enabled()

        def run_source(k: int):
            """Propagate selection-local shot ``k`` and return its traces."""
            gi = idxs[k]
            rl, sl, sa = self.rec_loc, src_loc, src_amp
            # Grad mode is thread-local: mirror the caller's so a no_grad
            # simulate() stays tape-free inside the pool workers.
            with torch.set_grad_enabled(grad_enabled):
                engine = self._make_engine(m, **kwargs)
                return engine(
                    rl["pr"][[gi]] if rl["pr"] is not None else None,
                    rl["vz"][[gi]] if rl["vz"] is not None else None,
                    rl["vy"][[gi]] if rl["vy"] is not None else None,
                    rl["vx"][[gi]] if rl["vx"] is not None else None,
                    sl["pr"][[k]] if sl["pr"] is not None else None,
                    sl["fz"][[k]] if sl["fz"] is not None else None,
                    sl["fy"][[k]] if sl["fy"] is not None else None,
                    sl["fx"][[k]] if sl["fx"] is not None else None,
                    sa["pr"][[k]] if sa["pr"] is not None else None,
                    sa["fz"][[k]] if sa["fz"] is not None else None,
                    sa["fy"][[k]] if sa["fy"] is not None else None,
                    sa["fx"][[k]] if sa["fx"] is not None else None,
                )

        runtime.logger.debug(
            "[%s] CPU parallelism: %d tasks, %d threads/task",
            self.label,
            self.tasks_parallel,
            self.threads_per_task,
        )
        with ThreadPoolExecutor(max_workers=self.tasks_parallel) as executor:
            results = list(executor.map(run_source, range(len(idxs))))

        # Unzip [(pr, vz, vy, vx), ...] and concatenate along shots
        pr, vz, vy, vx = zip(*results, strict=True)
        return (
            torch.cat(pr, dim=0),
            torch.cat(vz, dim=0),
            torch.cat(vy, dim=0),
            torch.cat(vx, dim=0),
        )

    # ------------------------------------------------------------------
    # No-autograd path (tuned override of BasePropagator.simulate)
    # ------------------------------------------------------------------
    def simulate(
        self,
        m: torch.Tensor,
        *,
        shot_idxs: Sequence[int] | slice | torch.Tensor | None = None,
        nsrc_per_batch: int | None = None,
        **kwargs: Any,
    ) -> torch.Tensor:
        """Forward modeling without an autograd tape, in shot batches.

        The data volume is preallocated and filled batch by batch under
        ``torch.no_grad`` to bound memory.

        Parameters
        ----------
        m : torch.Tensor
            Model tensor in the ``ModelSpace`` layout.
        shot_idxs : sequence of int, slice, or 1-D tensor, optional
            Shots to simulate (default: all).
        nsrc_per_batch : int, optional
            Shots per no-grad batch; defaults to the propagator's
            configured ``nsrc_per_batch``, *not* one pass.
        **kwargs
            Forwarded to :meth:`forward` per batch (e.g. ``v=`` for Born).
            A ``wavelet=`` override should be ``(nt,)`` or ``(nsrc, nt)``
            so every batch can slice it consistently.

        Returns
        -------
        torch.Tensor
            Detached data ``(ncomp, nsrc_sel, nrec, nt)`` (``grad_fn`` is
            ``None`` — the no-tape guarantee).
        """
        idxs = self._normalize_shot_idxs(shot_idxs)
        batch = self.nsrc_per_batch if nsrc_per_batch is None else int(nsrc_per_batch)
        if batch is None or batch < 1:
            raise ValueError(f"[{self.label}] nsrc_per_batch must be >= 1, got {batch}")

        shape = list(self.range.shape)
        shape[self.batch_dim] = len(idxs)
        data = torch.empty(shape, device=self._device, dtype=self._dtype)

        width = len(str(len(idxs) - 1))
        with torch.no_grad():
            for start in range(0, len(idxs), batch):
                sel = idxs[start : start + batch]
                runtime.logger.info(
                    "[%s] propagating shots %*d to %*d (of %d)",
                    self.label,
                    width,
                    start,
                    width,
                    start + len(sel) - 1,
                    len(idxs),
                )
                data.narrow(self.batch_dim, start, len(sel)).copy_(
                    self(m, shot_idxs=sel, **kwargs)
                )
        return data
