r"""Spectral-element propagator base.

:class:`_SEMPropagatorBase` implements the parts of the spectral-element solve
shared by every physics: model-field validation, the diagonal-mass explicit
Newmark march, gradient checkpointing, point/force/moment-tensor source
injection, receiver gathering, and the differentiable regular-grid -> GLL-node
model interpolation. Concrete backends fill a small set of hooks:

- mesh construction and geometry buffers (four metric terms for quadrilateral
  elements, nine for hexahedra);
- the physical-gradient contraction :meth:`_local_gradients` and its weak-form
  transpose :meth:`_weak_action`;
- the model->node interpolation stencil (the sponge and the source/receiver
  point stencils are dimension-generic and live in the base);
- the material build :meth:`_materials`, the march-invariant element-local
  material gathers :meth:`_prepare_mats`, and the matrix-free stiffness
  :meth:`_stiffness`.
"""

from __future__ import annotations

from abc import abstractmethod
from collections.abc import Sequence
from typing import Any, NamedTuple

import numpy as np
import torch

import swit.physics.deepsem.assembly as assembly
from swit.core import runtime
from swit.core.acquisition import Acquisition
from swit.core.spaces import ModelSpace
from swit.physics.base import BasePropagator
from swit.physics.deepsem.element import (
    lagrange_derivatives,
    lagrange_interpolants,
)
from swit.physics.deepsem.mesh import SpectralMesh2D, SpectralMesh3D

# The underscored classes are semi-public *extension points*: new physics
# backends subclass them (see acoustic/elastic/anisotropic/viscoelastic).
__all__ = [
    "COMPILE_MODES",
    "MarchInputs",
    "_SEM2DPropagator",
    "_SEM3DPropagator",
    "_SEMPropagatorBase",
]

#: Accepted ``compile_march`` modes (``True`` is an alias for ``"default"``).
#: These are ``torch.compile``'s own ``mode=`` strings; ``notes/
#: TORCH_COMPILE_NOTES.md`` covers which to pick.
COMPILE_MODES: tuple[str, ...] = (
    "default",
    "reduce-overhead",
    "max-autotune",
    "max-autotune-no-cudagraphs",
)

#: The two modes that make inductor capture the step into a CUDA graph. Their
#: outputs live in a static memory pool that the next replay reclaims, so the
#: march must clone anything it keeps past the following step.
_CUDAGRAPH_MODES = frozenset({"reduce-overhead", "max-autotune"})

#: ``torch.compiler.cudagraph_mark_step_begin`` where the installed torch has
#: it, else ``None``. Called once per march *chunk* — per step would invalidate
#: the wavefield state the march is still carrying.
#:
#: The whole ``torch.compiler`` namespace only exists from torch 2.1, so the
#: lookup goes through ``getattr(torch, "compiler", None)``: reaching for the
#: attribute directly raises at *import* time on an older stack (the pinned
#: cluster environments), taking the entire ``swit.physics.deepsem`` package
#: down with it rather than just disabling a compile-only feature.
_mark_step_begin = getattr(
    getattr(torch, "compiler", None), "cudagraph_mark_step_begin", None
)


def _parse_compile_mode(mode: Any, cls: str) -> str | None:
    """``compile_march`` -> a :data:`COMPILE_MODES` string, or ``None`` (off).

    Accepts a bool (``True`` -> ``"default"``), the ints / ``numpy.bool_`` a
    config file hands back, or an explicit mode string.
    """
    if isinstance(mode, str):
        if mode not in COMPILE_MODES:
            raise ValueError(
                f"[{cls}] compile_march must be a bool or one of "
                f"{COMPILE_MODES}, got {mode!r}"
            )
        return mode
    return "default" if bool(mode) else None


class MarchInputs(NamedTuple):
    """Per-call invariants of the time march (built once in ``forward``).

    Everything the march consumes besides the evolving two-level state, so a
    checkpoint chunk replays deterministically during backward. ``geom`` is the
    per-element geometry bundle, treated opaquely here and unpacked only by the
    subclass ``_stiffness``. The source terms are pre-scaled by
    ``dt^2 * M^{-1}`` (and the force one-hot component), so the march injects
    them with a single ``scatter_add`` instead of materialising a dense
    wavefield-sized force tensor every step.

    Sources and receivers carry a stencil of ``k`` nodes with weights: ``k`` is
    ``(degree+1)**ndim`` for Lagrange point interpolation and ``1`` (weight
    one) for nearest-node snapping, so both modes run the identical march.
    """

    mats: dict[str, torch.Tensor]
    geom: Any
    minv2: torch.Tensor  # (1, 1, n_nodes) dt^2 * M^{-1}
    prev_scale: torch.Tensor | None  # (1, 1, n_nodes) damping; None = no sponge
    inv_next: torch.Tensor | None  # (1, 1, n_nodes) 1/next_scale; None = 1
    src_scatter: torch.Tensor  # (nsrc, C, k) source node ids
    src_inject: torch.Tensor  # (nsrc, C, k) dt^2 M^{-1} nodal weights
    rec_flat: torch.Tensor | None  # (nrec*k,) shared-receiver node ids
    rec_gather: torch.Tensor | None  # (nsrc, C, nrec*k) per-shot node ids
    rec_weight: torch.Tensor  # (1|nsrc, 1, nrec, k) receiver weights
    rec_shape: tuple[int, int]  # (nrec, k)
    rec_comp: torch.Tensor


class _SEMPropagatorBase(BasePropagator):
    """Common machinery for the spectral-element backends.

    Subclasses set the number of spatial axes, the wavefield components, the
    legal source/receiver components, the model-field requirements, and fill
    the hooks documented on each ``NotImplementedError`` stub.
    """

    # -- element / physics descriptors (overridden by subclasses) --------
    _spatial_ndim: int = 2
    _ncorners: int = 4  # interpolation stencil corners (2**ndim)
    _ncomp_state: int = 1
    _src_map: dict[str, int] = {}
    _rec_map: dict[str, int] = {}
    _required_fields: tuple[str, ...] = ()
    _optional_fields: tuple[str, ...] = ()
    _supports_mt: bool = False
    _record_velocity: bool = False

    def __init__(
        self,
        model_space: ModelSpace,
        acquisition: Acquisition,
        *,
        mesh: Any | None = None,
        sponge_width: float = 0.0,
        sponge_strength: float = 0.0,
        sponge_power: float = 2.0,
        sponge_include_top: bool = False,
        checkpoint_segments: int | str | None = None,
        compile_march: bool | str = False,
        compile_fullgraph: bool = True,
        compile_dynamic: bool | None = False,
        offload_checkpoint: bool = False,
        validate_mass: bool = True,
        point_interp: str = "lagrange",
        label: str | None = None,
        **auto_mesh_kw: Any,
    ):
        cls = type(self).__name__
        nd = self._spatial_ndim
        if point_interp not in ("lagrange", "nearest"):
            raise ValueError(
                f"[{cls}] point_interp must be 'lagrange' or 'nearest', "
                f"got {point_interp!r}"
            )
        if not isinstance(model_space, ModelSpace):
            raise TypeError(
                f"model_space must be a ModelSpace, got {type(model_space).__name__}"
            )
        if model_space.spatial_ndim != nd:
            raise ValueError(f"[{cls}] {nd}-D grids only")
        if not isinstance(acquisition, Acquisition):
            raise TypeError(
                f"acquisition must be an Acquisition, got {type(acquisition).__name__}"
            )
        if acquisition.sdim != nd:
            raise ValueError(f"[{cls}] {nd}-D acquisitions only")
        if checkpoint_segments is None:
            segments: int | str = 0
        elif checkpoint_segments == "auto":
            segments = "auto"  # resolved to ~sqrt(nt) per forward call
        else:
            segments = int(checkpoint_segments)
            if segments < 0:
                raise ValueError(
                    f"[{cls}] checkpoint_segments must be >= 0 or 'auto', "
                    f"got {checkpoint_segments!r}"
                )

        allowed = set(self._required_fields) | set(self._optional_fields)
        missing = [f for f in self._required_fields if f not in model_space.fields]
        extra = [f for f in model_space.fields if f not in allowed]
        if missing or extra:
            raise ValueError(
                f"[{cls}] model fields must be {self._required_fields} "
                f"(+ optional {self._optional_fields}); got {model_space.fields}"
            )
        self._mt = acquisition.src_comp == "mt"
        if self._mt:
            if not self._supports_mt:
                raise ValueError(
                    f"[{cls}] moment-tensor source (src_comp='mt') is elastic-only"
                )
        elif acquisition.src_comp not in self._src_map:
            raise ValueError(
                f"[{cls}] src_comp {acquisition.src_comp!r} unsupported; "
                f"choose from {sorted(self._src_map)} or 'mt'"
            )
        bad = [c for c in acquisition.rec_comp if c not in self._rec_map]
        if bad:
            raise ValueError(
                f"[{cls}] rec_comp {bad} unsupported; "
                f"choose from {sorted(self._rec_map)}"
            )

        super().__init__(model_space, acquisition, label=label)

        self.dt = float(acquisition.dt)
        self.nt = int(acquisition.nt)
        #: Time chunks for gradient checkpointing (0 disables, "auto" ~ sqrt(nt)).
        self.checkpoint_segments = segments
        #: ``torch.compile`` mode for the *timestep* (:meth:`_step`), or
        #: ``None`` when off. The step is static-shaped and launch-bound, so
        #: compilation — and, on small/medium meshes, CUDA graphs — can give a
        #: large speedup. One compiled artefact serves every step of every
        #: checkpoint chunk, forward and backward recompute alike.
        self.compile_march: str | None = _parse_compile_mode(compile_march, cls)
        #: A graph break inside the step is an error rather than a silent loss
        #: of the speedup.
        self.compile_fullgraph = bool(compile_fullgraph)
        #: ``False`` specialises on the shot-batch size; ``None`` lets dynamo
        #: decide.
        self.compile_dynamic = compile_dynamic
        #: Whether the active mode captures CUDA graphs (see :meth:`_march`).
        self._cudagraphs = self.compile_march in _CUDAGRAPH_MODES
        self._compiled_step: Any = None
        #: Stage checkpoint-boundary states through host memory (opt-in;
        #: effective only with checkpointing on an accelerator). Cuts the
        #: device-resident backward memory to ~one chunk's tape at the price
        #: of PCIe transfers per chunk — the escape hatch for long 3-D
        #: (especially viscoelastic) adjoints.
        self.offload_checkpoint = bool(offload_checkpoint)
        #: Per-call positivity check of the mass vector (one device->host
        #: sync per forward; disable in tight many-small-forwards loops).
        self.validate_mass = bool(validate_mass)
        #: How sources/receivers are tied to the mesh. ``"lagrange"`` (default)
        #: interpolates with the element's own basis, so a point anywhere
        #: inside an element is represented to the full order of the scheme;
        #: ``"nearest"`` selects nearest-GLL-node snapping (and
        #: its O(node spacing) position error) for comparison with old runs.
        self.point_interp = str(point_interp)

        # -- geometry: user mesh, or an auto-built box over the model extent
        if mesh is None:
            mesh = self._build_default_mesh(model_space, **auto_mesh_kw)
        else:
            if auto_mesh_kw:
                # silently dropping these (e.g. degree=6 next to mesh=...)
                # is the classic swallowed-kwargs trap — refuse loudly.
                raise TypeError(
                    f"[{cls}] unexpected keyword arguments with an explicit "
                    f"mesh (auto-mesh options do not apply): "
                    f"{sorted(auto_mesh_kw)}"
                )
            if not isinstance(mesh, self._mesh_class()):
                raise TypeError(
                    f"[{cls}] mesh must be a {self._mesh_class().__name__}, "
                    f"got {type(mesh).__name__}"
                )
        self.mesh = mesh
        self.degree = mesh.degree
        self.n_nodes = mesh.n_nodes
        #: Per-(device, dtype) cache of the cast geometry bundle. Without it a
        #: module left on CPU re-uploads every metric array on *each* forward
        #: to a GPU tensor (hundreds of MB per call for large 3-D meshes).
        self._geom_cache: dict[tuple[torch.device, torch.dtype], Any] = {}
        #: Per-(device, dtype) cache of :meth:`grid_volume` (and the metric
        #: derived from it): pure geometry, so it only changes with ``.to()``.
        self._volume_cache: dict[tuple[torch.device, torch.dtype], Any] = {}
        self._device_warned = False
        self._stability_warned = False
        self._min_gll_dx = float(mesh.min_gll_spacing())

        # -- source/receiver node stencils -----------------------------
        (src_idx, src_w, rec_idx, rec_w, src_loc) = self._source_receiver_stencils(
            acquisition, mesh
        )

        # -- damping sponge on the mesh nodes --------------------------
        eta = self._build_sponge(
            mesh,
            float(sponge_width),
            float(sponge_strength),
            float(sponge_power),
            bool(sponge_include_top),
        )
        # undamped runs skip the two damping multiplies in every march step
        self._has_sponge = bool(np.any(eta))

        # -- regular-grid -> GLL-node interpolation stencil ------------
        corner_idx, corner_w = self._build_interp_stencil(model_space, mesh)

        # -- buffers (dtype-bearing ones at the runtime default) -------
        dt_ = runtime.get_dtype()
        self.register_buffer("ibool", torch.as_tensor(mesh.ibool))
        self.register_buffer("ibool_flat", torch.as_tensor(mesh.ibool.reshape(-1)))
        self.register_buffer("deriv", torch.as_tensor(mesh.deriv, dtype=dt_))
        self.register_buffer("weight_jac", torch.as_tensor(mesh.weight_jac, dtype=dt_))
        self.register_buffer(
            "mass_geometry", torch.as_tensor(mesh.mass_geometry, dtype=dt_)
        )
        self.register_buffer("sponge", torch.as_tensor(eta, dtype=dt_))
        self.register_buffer("corner_idx", torch.as_tensor(corner_idx))
        self.register_buffer("corner_w", torch.as_tensor(corner_w, dtype=dt_))
        self.register_buffer("src_idx", torch.as_tensor(src_idx))
        self.register_buffer("rec_idx", torch.as_tensor(rec_idx))
        # geometry weights are kept at full precision and down-cast per call:
        # storing them at a float32 runtime default would break the partition
        # of unity at ~1e-7 even for a float64 model
        self.register_buffer("src_w", torch.as_tensor(src_w, dtype=torch.float64))
        self.register_buffer("rec_w", torch.as_tensor(rec_w, dtype=torch.float64))
        self.register_buffer(
            "rec_comp_idx",
            torch.as_tensor([self._rec_map[c] for c in acquisition.rec_comp]),
        )
        onehot = torch.zeros(self._ncomp_state, dtype=dt_)
        if not self._mt:
            onehot[self._src_map[acquisition.src_comp]] = 1.0
        self.register_buffer("src_onehot", onehot)
        # element metric + geometry buffers
        self._register_geometry_buffers(mesh, dt_)
        if self._mt:
            if src_loc is None:
                self._build_mt_source(src_idx[:, 0], dt_)
            else:
                self._build_mt_source_interp(src_loc, dt_)

        runtime.logger.info(
            "Initialized %s | %d-D | degree %d | %d elements | %d nodes | "
            "nt=%d dt=%g | boundary=sponge | points=%s",
            self.label,
            nd,
            self.degree,
            mesh.n_elements,
            self.n_nodes,
            self.nt,
            self.dt,
            self.point_interp,
        )
        self._warn_if_underresolved_grid(mesh, model_space)

    # ==================================================================
    # Subclass hooks (abstract: an incomplete backend fails at class
    # *definition/instantiation* time, not at step 40 of a run)
    # ==================================================================
    @staticmethod
    @abstractmethod
    def _mesh_class() -> type: ...

    @abstractmethod
    def _build_default_mesh(self, model_space, **kw): ...

    @abstractmethod
    def _build_interp_stencil(self, model_space, mesh): ...

    @abstractmethod
    def _register_geometry_buffers(self, mesh, dtype) -> None: ...

    @abstractmethod
    def _geometry(self, device: torch.device, dtype: torch.dtype) -> Any:
        """Build the device/dtype-cast geometry bundle (uncached; callers go
        through :meth:`_geometry_cached`)."""

    @abstractmethod
    def _build_mt_source(self, src_idx: np.ndarray, dtype: torch.dtype) -> None:
        """Node-collocated moment-tensor forces — the ``point_interp="nearest"``
        path only. Under the default ``"lagrange"`` the generic
        :meth:`_build_mt_source_interp` is used instead, so a backend with
        bespoke moment-tensor semantics must override *that* one too."""

    def _build_mt_source_interp(self, loc, dtype: torch.dtype) -> None:
        r"""Weak-form nodal forces of a moment-tensor source at an arbitrary
        point — the interpolated counterpart of :meth:`_build_mt_source`.

        A point moment tensor enters the weak form as the nodal force
        $f_i(a) = M_{ij}\, \partial \phi_a / \partial x_j$ evaluated at the
        source. For the tensor-product basis
        $\phi_a = \ell_{a_1}(\xi)\,\ell_{a_2}(\eta)\,[\ell_{a_3}(\zeta)]$ the
        reference derivative along one axis replaces that axis' factor by
        $\ell'$; the metric then maps it to physical space.

        Two things differ from the node-collocated builder beyond the off-node
        evaluation itself, and both are corrections:

        - the metric is taken at the source's own reference coordinate rather
          than at a node. A straight-sided but non-affine element (any sheared
          or graded quad/hex) has a Jacobian that varies within the element, so
          the nodal metric is the wrong one off-node.
        - the forces come from *one* owning element instead of being averaged
          over every element sharing the node. Basis derivatives are
          discontinuous across element boundaries, so that average was never a
          consistent stencil; a single element is the standard choice and still
          gives zero net force, as a moment tensor requires.
        """
        mesh = self.mesh
        d = self._spatial_ndim
        m = len(loc)
        elements, ref = loc.element, loc.ref
        # the acquisition moment tensor is indexed (z, y, x); map each physical
        # axis (x, [y,] z) onto its tensor index
        taxis = [2, 0] if d == 2 else [2, 1, 0]
        mt = np.asarray(self.acquisition.moment_tensor, dtype=np.float64)
        moment = np.stack(
            [
                np.stack([mt[:, taxis[p], taxis[q]] for q in range(d)], axis=1)
                for p in range(d)
            ],
            axis=1,
        )  # (nsrc, d, d)

        vals = [lagrange_interpolants(mesh.nodes, ref[:, a]) for a in range(d)]
        ders = [lagrange_derivatives(mesh.nodes, ref[:, a]) for a in range(d)]

        # d(phi_a)/d(ref_axis), laid out on the element's local node grid and
        # flattened in ibool order
        dphi_dref = []
        for axis in range(d):
            block = None
            for a in range(d):
                factor = ders[a] if a == axis else vals[a]
                factor = factor.reshape((m,) + (1,) * a + (-1,))
                block = factor if block is None else block[..., None] * factor
            dphi_dref.append(block.reshape(m, -1))  # (nsrc, p1**d)

        inv_jac = mesh.inverse_jacobian(elements, ref)  # [., a, p] dxi_a/dx_p
        dphi_dx = [
            sum(inv_jac[:, a, p, None] * dphi_dref[a] for a in range(d))
            for p in range(d)
        ]
        forces = np.stack(
            [
                sum(moment[:, p, q, None] * dphi_dx[q] for q in range(d))
                for p in range(d)
            ],
            axis=1,
        )  # (nsrc, d, p1**d)
        ids = mesh.ibool[elements].reshape(m, -1)
        self.register_buffer("mt_ids", torch.as_tensor(ids))
        # float64 like src_w/rec_w and down-cast per call in _shot_selection:
        # these per-node forces are O(|M|/h) and must cancel to zero net
        # force, so rounding them to a float32 runtime default leaves a
        # spurious rigid-body excitation a moment tensor must not produce
        self.register_buffer("mt_forces", torch.as_tensor(forces, dtype=torch.float64))

    # ``_local_gradients`` / ``_weak_action`` are the per-element gradient
    # kernels; each subclass defines them with its own explicit-argument
    # signature and calls them from its ``_stiffness``. The base never invokes
    # them directly, so they are intentionally not declared here.

    @abstractmethod
    def _materials(self, nodal: torch.Tensor) -> dict[str, torch.Tensor]: ...

    def _prepare_mats(
        self, mats: dict[str, torch.Tensor], geom: Any
    ) -> dict[str, torch.Tensor]:
        """Hoist march-invariant element-local material gathers out of the march.

        Called once per ``forward`` after :meth:`_materials`. Subclasses add
        pre-gathered element-layout entries (e.g. ``kappa_e = kappa[ibool]``)
        that :meth:`_stiffness` then uses directly. Gathering here instead of
        inside the timestep loop removes one gather kernel per step in forward
        and — more importantly — one ``scatter_add`` of the material gradient
        per step in backward: autograd sums the per-step contributions on the
        pre-gathered tensor and scatters back to the nodes exactly once.
        """
        return mats

    @abstractmethod
    def _stiffness(self, field, mats, geom) -> torch.Tensor: ...

    # ==================================================================
    # Shared machinery
    # ==================================================================
    def _source_receiver_stencils(self, acquisition, mesh):
        """Node stencils and weights tying sources/receivers to the mesh.

        Returns ``(src_idx, src_w, rec_idx, rec_w, src_loc)``. The index/weight
        arrays always carry a trailing stencil axis of width ``k`` so the march
        is identical in both modes:

        - ``point_interp="lagrange"``: ``k = (degree+1)**ndim`` — the owning
          element's nodes with the tensor-product Lagrange weights
          $\\ell_i(\\xi)\\ell_j(\\eta)[\\ell_k(\\zeta)]$ of the point's own
          reference coordinate. Exact for any field the basis can represent,
          and the weights sum to one at every point (including element
          boundaries and the free surface, where the stencil is one-sided —
          the basis simply has no support outside the domain, which is the
          correct treatment, not an approximation).
        - ``point_interp="nearest"``: ``k = 1``, weight one — nearest-node
          snapping.

        Acquisition columns are ``(z, [y,] x)``; the mesh keys on
        ``(x, [y,] z)``, so columns are reversed before the query.

        ``src_loc`` is the source :class:`PointLocation` (``None`` in nearest
        mode), which the moment-tensor builder needs to evaluate basis
        *derivatives* at the true source position.
        """
        nearest_mode = self.point_interp == "nearest"

        def flip(coords: np.ndarray) -> np.ndarray:
            # ascontiguousarray: the reversed view has negative strides, which
            # the KD-tree query would otherwise have to copy per call
            return np.ascontiguousarray(np.asarray(coords, dtype=np.float64)[:, ::-1])

        def stencil(coords: np.ndarray):
            pts = flip(coords)
            if nearest_mode:
                idx = mesh.nearest_nodes(pts).reshape(-1, 1)
                return idx, np.ones_like(idx, dtype=np.float64), None
            idx, w, loc = mesh.interpolation_weights(pts)
            return idx, w, loc

        src_pts = flip(acquisition.src_coord)
        src_idx, src_w, src_loc = stencil(acquisition.src_coord)
        rec = np.asarray(acquisition.rec_coord)
        outside = [] if src_loc is None else [src_loc]
        all_pts = [src_pts]
        if rec.ndim == 3:  # per-shot receiver geometry
            # locate every shot's receivers in one call: the per-point work is
            # vectorized, so a Python loop over shots is pure overhead
            nshot, nrec = rec.shape[0], rec.shape[1]
            stacked = stencil(rec.reshape(-1, rec.shape[2]))
            rec_idx = stacked[0].reshape(nshot, nrec, -1)
            rec_w = stacked[1].reshape(nshot, nrec, -1)
            if stacked[2] is not None:
                outside.append(stacked[2])
            all_pts.append(flip(rec.reshape(-1, rec.shape[2])))
        else:
            rec_idx, rec_w, rec_loc = stencil(rec)
            if rec_loc is not None:
                outside.append(rec_loc)
            all_pts.append(flip(rec))

        self._warn_out_of_mesh(mesh, outside, all_pts, nearest_mode)
        return src_idx, src_w, rec_idx, rec_w, src_loc

    def _warn_out_of_mesh(self, mesh, located, points, nearest_mode) -> None:
        """One-time report of source/receiver points that fall outside the mesh.

        They are projected onto the nearest element — a receiver placed a few
        centimetres above topography is the common, harmless case — but a large
        distance means the acquisition and the mesh disagree, which is worth
        saying once rather than silently modelling the wrong geometry.

        In nearest mode nothing is located, so the check falls back to the
        mesh's bounding box. That catches a grossly misplaced geometry (the
        case worth shouting about) but *not* a point that is inside the box yet
        above topography; the nearest-node path snaps those silently.
        """
        if nearest_mode:
            lo, hi = mesh.coords.min(axis=0), mesh.coords.max(axis=0)
            gaps = [np.maximum(np.maximum(lo - p, p - hi), 0.0) for p in points]
            dist = np.concatenate([np.linalg.norm(g, axis=1) for g in gaps])
            n_out, far = int((dist > 0.0).sum()), float(dist.max(initial=0.0))
            qualifier = " (bounding-box check)"
        else:
            strays = [loc for loc in located if not bool(np.all(loc.inside))]
            if not strays:
                return
            n_out = int(sum((~loc.inside).sum() for loc in strays))
            far = float(max(loc.distance.max() for loc in strays))
            qualifier = ""
        if not n_out:
            return
        runtime.logger.warning(
            "%s: %d source/receiver point(s) fall outside the mesh%s and were "
            "projected onto the nearest element (max distance %.4g m). Check "
            "the acquisition geometry against the mesh extent%s.",
            self.label,
            n_out,
            qualifier,
            far,
            " and topography" if mesh.free_surface_nodes.size else "",
        )

    def _sample_at_source(self, nodal: torch.Tensor, src_idx, src_w):
        """Interpolate a nodal material field at the source points ``(nsrc,)``.

        Differentiable in the model, and consistent with how the source is
        injected: nearest mode reads the one snapped node, Lagrange mode takes
        the same weighted combination used for the injection itself.
        """
        return (nodal[src_idx] * src_w).sum(-1)

    def _build_sponge(self, mesh, width, strength, power, include_top):
        """Side-and-bottom damping profile ``eta`` per mesh node (float64).

        Dimension-generic: distance to the lateral bounding planes and the
        bottom plane (plus the top when ``include_top``), tapered as
        ``strength * ((width - d)/width)^power`` inside the sponge width.
        """
        coords = mesh.coords
        n = coords.shape[0]
        if width <= 0.0 or strength == 0.0:
            return np.zeros(n, dtype=np.float64)
        dist = []
        for ax in range(coords.shape[1] - 1):  # lateral axes
            c = coords[:, ax]
            dist += [c - c.min(), c.max() - c]
        z = coords[:, -1]
        dist.append(z.max() - z)  # bottom
        if include_top:
            dist.append(z - z.min())
        distance = np.minimum.reduce(dist)
        taper = np.clip((width - distance) / width, 0.0, 1.0)
        return float(strength) * taper ** float(power)

    def _geometry_cached(self, device: torch.device, dtype: torch.dtype) -> Any:
        """Device/dtype-cast geometry bundle, cached per ``(device, dtype)``.

        When the module already lives on ``device`` the underlying ``.to``
        calls are no-ops and the cache holds bare buffer references (no extra
        memory). When it does not, the cache prevents re-uploading the full
        metric set on every forward call. Invalidated by ``.to()`` / ``.cuda()``
        via :meth:`_apply`.
        """
        key = (device, dtype)
        geom = self._geom_cache.get(key)
        if geom is None:
            if not self._device_warned and self.ibool.device != device:
                self._device_warned = True
                runtime.logger.info(
                    "%s: forward() on %s but the module's buffers are on %s; "
                    "casting once and caching. Call .to(%s) on the propagator "
                    "to silence this.",
                    self.label,
                    device,
                    self.ibool.device,
                    device,
                )
            geom = self._geometry(device, dtype)
            # single-entry cache: a workflow alternating (device, dtype)
            # combinations would otherwise keep a full cast geometry copy
            # alive per combination ever used
            self._geom_cache.clear()
            self._geom_cache[key] = geom
        return geom

    def _apply(self, fn, *args, **kwargs):
        # nn.Module.to()/cuda()/float() funnel through _apply: the buffers are
        # replaced, so drop any cached cast copies of them.
        for name in ("_geom_cache", "_volume_cache"):
            cache = getattr(self, name, None)
            if cache is not None:
                cache.clear()
        return super()._apply(fn, *args, **kwargs)

    def _warn_if_unstable(self, mats: dict[str, torch.Tensor]) -> None:
        """One-time CFL sanity check: explicit instability otherwise surfaces
        only as NaN traces after the full march (and backward) has run."""
        if self._stability_warned:
            return
        self._stability_warned = True
        vp = mats.get("vp")
        if vp is None or self._min_gll_dx <= 0.0:
            return
        vmax = float(vp.detach().max())  # one host sync, first call only
        cfl = vmax * self.dt / self._min_gll_dx
        if cfl > 0.7:
            runtime.logger.warning(
                "%s: Courant number vmax*dt/min_gll_spacing = %.2f > 0.7 — the "
                "explicit march is likely unstable (silent NaNs). Reduce dt to "
                "<= %.3e or coarsen the mesh (see mesh.check_quality()).",
                self.label,
                cfl,
                0.5 * self._min_gll_dx / vmax,
            )

    def _step_callable(self):
        """The timestep, optionally wrapped in ``torch.compile``.

        The compiled unit is deliberately *one step*, not the march: the step
        carries no step index and no chunk bounds, every shape is identical at
        every ``it``, and all the Python control flow it contains is fixed at
        construction. So a single artefact is valid for the whole run, and the
        graph count stays independent of ``nt`` and of the chunk count.
        (Compiling ``_march`` instead makes dynamo unroll the time loop and
        specialise on ``(it0, it1)`` — one recompile per chunk until
        ``cache_size_limit`` trips and it silently falls back to eager.)
        """
        if not self.compile_march:
            return self._step
        if self._compiled_step is None:
            self._compiled_step = torch.compile(
                self._step,
                mode=self.compile_march,
                fullgraph=self.compile_fullgraph,
                dynamic=self.compile_dynamic,
            )
        return self._compiled_step

    def _cudagraph_pooled(self, ref: torch.Tensor) -> bool:
        """Whether step outputs land in a CUDA-graph memory pool this call.

        Needs an actual CUDA tensor and a compiled step (on CPU the
        graph-capturing modes compile normally and capture nothing). The mode
        string is not the only way graphs get switched on, though:
        ``torch._inductor.config.triton.cudagraphs`` is a global that
        benchmarking scripts flip and whose default has moved between torch
        releases. Missing that case is *silent* — nothing raises, but
        ``u_next`` (read again two steps later as ``u_prev``) and the retained
        trace slices are then read out of a pool the next replay has already
        reclaimed, so traces and gradients are quietly wrong. Hence the second
        check.
        """
        if not (self.compile_march and ref.is_cuda):
            return False
        if self._cudagraphs:
            return True
        try:  # private API, so guarded
            from torch._inductor import config as _inductor_config

            return bool(_inductor_config.triton.cudagraphs)
        except Exception:  # pragma: no cover
            return False

    def warmup(
        self,
        m: torch.Tensor,
        *,
        shot_idxs: Sequence[int] | None = None,
        wavelet: torch.Tensor | None = None,
        steps: int = 2,
        backward: bool | None = None,
    ) -> None:
        """Trigger compilation of the step graphs, outside a timed region.

        Runs ``steps`` timesteps (and, when ``m`` requires grad, one backward
        through them) and throws the result away. Because the compiled unit is
        a *step*, that produces exactly the artefact the full run will use — so
        the whole compile costs two steps instead of landing inside the first
        timed iteration.

        Two graphs get built, because ``torch.is_grad_enabled()`` is a dynamo
        guard and a run hits both: an inference ``forward`` (or ``simulate``)
        runs the step under ``no_grad``, while a differentiated run traces it
        with grad on, in the forward pass and again in every checkpoint
        recompute. Warm-up therefore does one no-grad march and, when
        ``backward`` applies, one grad-enabled march plus its adjoint.

        ``backward`` defaults to whether ``m`` requires grad. Passing it
        explicitly also *enables* the backward warm-up for a detached warm-up
        model — the usual case when the reference model is a plain tensor but
        the real runs differentiate — by warming through a
        ``requires_grad`` copy.

        A no-op when compilation is off, so it is safe to leave in
        unconditionally. It never writes ``m.grad`` (it goes through
        :func:`torch.autograd.grad`), and it re-enables grad for its own
        duration so a warm-up called from inside a ``torch.no_grad()``
        benchmarking block still builds the backward graph.
        """
        if not self.compile_march:
            return
        n = max(1, min(int(steps), self.nt))
        want_bwd = bool(m.requires_grad) if backward is None else bool(backward)
        with torch.no_grad():  # inference-path graph
            state = self._prepare_call(m, shot_idxs, wavelet)
            self._warmup_march(n, *state)
        if not want_bwd:
            return
        with torch.enable_grad():  # traced + adjoint graphs
            mg = m if m.requires_grad else m.detach().clone().requires_grad_(True)
            w, c, u_prev, u_cur = self._prepare_call(mg, shot_idxs, wavelet)
            data = self._warmup_march(n, w, c, u_prev, u_cur)
            if data.requires_grad:
                torch.autograd.grad((data * data).sum(), mg, allow_unused=True)

    def _warmup_march(self, steps, w, c, u_prev, u_cur):
        """Run ``steps`` steps and return only the traces (see :meth:`warmup`).
        Overridden by the viscoelastic families, which carry a memory state."""
        return self._march(0, steps, u_prev, u_cur, w, c)[-1]

    def _resolved_segments(self) -> int:
        """``checkpoint_segments`` with ``"auto"`` resolved to ~sqrt(nt)
        (memory-optimal: boundary states scale with k, per-chunk tape with
        nt/k)."""
        segments = self.checkpoint_segments
        if segments == "auto":
            segments = max(1, round(self.nt**0.5))
        return int(segments or 0)

    def _nodal_fields(self, m: torch.Tensor) -> torch.Tensor:
        """Regular-grid -> GLL-node interpolation, ``(nfields, n_nodes)``.

        A ``2**ndim``-corner gather with precomputed weights — differentiable
        in ``m`` to all orders, so model gradients and Hessian-vector products
        flow back from the mesh to the regular grid.
        """
        idx = self.corner_idx.to(m.device)
        w = self.corner_w.to(device=m.device, dtype=m.dtype)
        flat = m.reshape(m.shape[0], -1)
        out = flat.index_select(1, idx.reshape(-1)).reshape(
            m.shape[0], self._ncorners, -1
        )
        return (out * w.unsqueeze(0)).sum(dim=1)

    # -- parameterization metric ---------------------------------------
    #: Smallest quadrature volume a grid cell may be *divided* by, as a
    #: fraction of the median live cell. Cells straddling a mesh boundary
    #: (the free surface under topography) own a sliver of volume; without
    #: a floor they would receive the largest updates in the model while
    #: being the least constrained cells in it.
    _metric_floor_fraction: float = 0.2

    def grid_volume(
        self,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> torch.Tensor:
        r"""Quadrature volume owned by each regular-grid model parameter.

        ``vol = P^T (w_GLL |J|)``, where ``P`` is the grid -> GLL
        interpolation of :meth:`_nodal_fields` and ``w_GLL |J|`` is the
        assembled nodal quadrature weight (``mesh.mass_geometry``). Shape
        ``domain.spatial_shape``; it sums to the mesh volume, so on a box
        mesh filling the model extent it averages ``dx*dz`` (2-D) or
        ``dx*dy*dz`` (3-D).

        Why it exists
        -------------
        The autograd model gradient on the grid is an *integrated*
        quantity. For a smooth sensitivity kernel ``K``,

        .. math:: g_i = \sum_j P_{ji} K(x_j) w_j |J_j| \approx K(x_i)\,vol_i

        so ``g`` carries whatever pattern ``vol`` has. On a finite-difference
        grid ``vol`` is constant and this is invisible. On a GLL mesh it is
        not: at degree 4 the 1-D quadrature weights span 0.1 to 0.71 and the
        nodes cluster toward element edges, so ``vol`` oscillates with the
        element period — the "checkerboard" seen in raw SEM gradients.
        Dividing by ``vol`` recovers ``K``, which is the quantity SPECFEM
        reports directly (it evaluates the continuous adjoint kernel rather
        than differentiating a discrete objective, so it never acquires the
        factor in the first place).

        Under topography, or with any mesh that does not fill the model box,
        ``vol`` is exactly zero for cells outside the mesh — and there the
        gradient is exactly zero too, because a zero column of ``P`` is what
        made it zero. See :attr:`gradient_metric`, which handles that case,
        and :attr:`active_mask`.

        Parameters
        ----------
        device, dtype : optional
            Defaults to the propagator's own buffers.

        Returns
        -------
        torch.Tensor
            Nonnegative volumes, shape ``domain.spatial_shape``.
        """
        dev = self.corner_w.device if device is None else torch.device(device)
        dt = self.corner_w.dtype if dtype is None else dtype
        cached = self._volume_cache.get((dev, dt))
        if cached is not None:
            return cached[0]

        space: ModelSpace = self.domain  # type: ignore[assignment]
        shape = tuple(space.spatial_shape)
        idx = self.corner_idx.to(dev).reshape(-1)
        w = self.corner_w.to(device=dev, dtype=dt)
        mg = self.mass_geometry.to(device=dev, dtype=dt)
        flat = torch.zeros(int(np.prod(shape)), device=dev, dtype=dt)
        # adjoint of _nodal_fields applied to the nodal quadrature weights
        flat.index_add_(0, idx, (w * mg.unsqueeze(0)).reshape(-1))
        vol = flat.reshape(shape)

        # single-entry cache, like _geom_cache: a workflow alternating
        # (device, dtype) would otherwise keep one copy per combination
        self._volume_cache.clear()
        self._volume_cache[(dev, dt)] = (vol, self._build_metric(vol))
        return vol

    def _build_metric(self, vol: torch.Tensor) -> torch.Tensor | None:
        """``gradient_metric`` from a volume map (see :meth:`grid_volume`)."""
        live = vol > 0
        if not bool(live.any()):  # pragma: no cover
            runtime.logger.warning(
                "%s: no grid cell overlaps the mesh — gradient metric "
                "disabled. Does the ModelSpace extent match the mesh?",
                self.label,
            )
            return None
        # plain float: Tensor bounds in clamp_min are a newer-torch feature,
        # and the pinned cluster environments predate it
        floor = float(self._metric_floor_fraction) * float(vol[live].median())
        w = torch.where(live, vol.clamp_min(floor).reciprocal(), torch.zeros_like(vol))
        # unit mean over the live region: applying the metric reshapes the
        # gradient without rescaling it, so the line-search step-length
        # calibration (alpha=1 against grad_scale) still holds. Normalizing
        # over live cells only keeps the scale independent of how much air
        # the model box happens to contain.
        return w / w[live].mean()

    @property
    def gradient_metric(self) -> torch.Tensor | None:
        """Weight turning ``dJ/dm`` into a sensitivity-kernel density.

        ``mean(1/vol) / vol`` on live cells, ``0`` on cells the mesh does
        not reach, with small (mesh-boundary) cells clamped at
        ``_metric_floor_fraction`` of the median live volume so a sliver of
        quadrature volume cannot turn into an enormous update.

        Applied by :meth:`swit.problem.problem.Problem.value_and_grad`
        ahead of any user preconditioner. It is *not* a preconditioner: it
        has no tuning knob, costs no resolution, and is exact — it undoes a
        known multiplication rather than approximating an inverse Hessian.

        The zeros are free of information loss: ``vol_i == 0`` means column
        ``i`` of the interpolation is zero, hence ``g_i == 0`` already; the
        weight only replaces ``0/0``. See :meth:`grid_volume`.
        """
        self.grid_volume()  # fills the single-entry cache
        ((_, metric),) = self._volume_cache.values()
        return metric

    @property
    def active_mask(self) -> torch.Tensor:
        """Grid cells the mesh actually covers, shape ``spatial_shape``.

        ``grid_volume() > 0``. Everything outside — the air above
        topography, or any part of the model box the mesh does not fill —
        is ``False``, and the data cannot constrain it.

        Muting the gradient there is not enough on its own: regularizers
        and gradient smoothers do not know about the free surface and will
        happily average across it, dragging near-surface velocities toward
        whatever fills the air. Pass this mask to
        ``swit.problem.preconditioners.mask`` (and to a masked regularizer)
        to stop that.
        """
        return self.grid_volume() > 0

    def _warn_if_underresolved_grid(self, mesh, model_space) -> None:
        """One-time note when the model grid is much finer than the mesh.

        The elements, not the grid, set what the data can constrain. A grid
        several times finer than the elements adds parameters the mesh
        cannot resolve independently; :attr:`gradient_metric` removes the
        resulting element imprint from the gradient, but the surplus
        directions remain unconstrained.
        """
        d = [s for s in model_space.d if s]
        if not d or mesh.n_elements <= 0:
            return
        volume = float(self.mass_geometry.sum())
        if volume <= 0.0:
            return  # pragma: no cover
        elem = (volume / mesh.n_elements) ** (1.0 / self._spatial_ndim)
        ratio = elem / min(d)
        if ratio > 2.0:
            runtime.logger.warning(
                "%s: elements are ~%.1fx the model grid spacing (%.1f m vs "
                "%.1f m), so the model is parameterized finer than the mesh "
                "can constrain. Gradients carry the element imprint — "
                "Problem() divides it out via gradient_metric, but for a "
                "well-posed parameterization use a ModelSpace at the "
                "element scale (or Problem(map=...) onto a coarse basis). "
                "F.grid_volume() shows the pattern.",
                self.label,
                ratio,
                elem,
                min(d),
            )

    def _node_field(
        self, nodal: torch.Tensor, name: str, default: float | None = None
    ) -> torch.Tensor:
        """Nodal values of one model field, or a ``default`` constant."""
        space: ModelSpace = self.domain  # type: ignore[assignment]
        if name in space.fields:
            return nodal[space.field_index(name)]
        if default is None:
            raise KeyError(f"[{self.label}] model lacks field {name!r}")
        return torch.full_like(nodal[0], default)

    def _source_amplitude(self, w, mats, src_idx, src_w):
        """Physical wavelet -> weak-form nodal amplitude (identity for point
        forces; overridden by the scalar acoustic 'pr' source)."""
        return w

    # -- source injection / receiver recording (shared by both marches) --
    @staticmethod
    def _inject_source(u_next, w_it, c: MarchInputs):
        """Add this step's source contribution to the updated wavefield.

        One ``scatter_add`` of ``k`` pre-scaled nodal amplitudes per source,
        covering point forces, the acoustic 'pr' source and moment tensors
        alike. ``w_it`` is ``(nsrc,)``; ``reshape`` (not ``view``) because the
        wavelet may be a stride-0 expanded tensor.
        """
        return u_next.scatter_add(
            2, c.src_scatter, c.src_inject * w_it.reshape(-1, 1, 1)
        )

    @staticmethod
    def _record_receivers(out_field, c: MarchInputs):
        """Sample the wavefield at the receivers, ``(nsrc, ncomp_rec, nrec)``.

        A weighted gather over the same ``k``-node stencil that
        :meth:`_inject_source` scatters into. The two use the same weights, so
        autograd's backward pass through this gather *is* the correct adjoint
        source — which is why interpolation has to be applied to both ends or
        neither. (The operators are not literally transposes of each other:
        injection additionally carries ``dt^2 M^{-1}``, the component one-hot,
        and — for a moment tensor — a basis *derivative* stencil.)

        Components are selected *before* the gather: recording one component of
        a 3-D elastic run would otherwise gather all three, and the ``k``-node
        stencil multiplies that waste by ``(degree+1)**3``.
        """
        nrec, k = c.rec_shape
        field = out_field.index_select(1, c.rec_comp)
        if c.rec_gather is None:
            vals = field.index_select(2, c.rec_flat)
        else:
            vals = field.gather(2, c.rec_gather)
        vals = vals.reshape(*vals.shape[:2], nrec, k)
        return (vals * c.rec_weight).sum(-1)

    def _mass(self, mats: dict[str, torch.Tensor]) -> torch.Tensor:
        """Diagonal GLL mass ``(1, n_nodes)``: nodal density times geometry.

        The mass is identical for every wavefield component (density-only), so it
        is kept at ``(1, n)`` and broadcast in the march — reading one row
        instead of C identical ones every step.
        """
        ro = mats["ro"]
        mass = ro * self.mass_geometry.to(device=ro.device, dtype=ro.dtype)
        return mass.unsqueeze(0)

    def _gather(self, field, ibool):
        return assembly.gather(field, ibool)

    @staticmethod
    def _scatter_add(local, like, ibool_flat):
        return assembly.scatter_add(local, like, ibool_flat)

    # -- time march -----------------------------------------------------
    def _step(self, u_prev, u_cur, w_it, c: MarchInputs):
        r"""One explicit Newmark ($\beta=0$) step -> ``(u_next, samples)``.

        The compiled unit (see :meth:`_step_callable`): a pure function of the
        two-level state, this step's source amplitude ``w_it`` ``(nsrc,)``, and
        the march-invariant bundle ``c``. No step index appears in it.

        The update is ``u_next = (2 u - prev_scale u_prev - dt^2 M^{-1} K u
        + dt^2 M^{-1} F) / next_scale`` with the source term applied as a
        single sparse ``scatter_add`` of pre-scaled amplitudes
        (``c.src_inject``) — no dense force field is materialised.

        Recording convention: without ``_record_velocity`` the sample is the
        field *before* this step's update, so ``data[..., 0]`` is zero and the
        trace lags the injection by one step; with it, the central-difference
        particle velocity at this step. Recording lives inside the compiled
        region on purpose — the gather/weight/sum chain fuses with the update
        and the step returns a small trace slice instead of a second
        wavefield-sized tensor.
        """
        stiff = self._stiffness(u_cur, c.mats, c.geom)
        # None damping sentinels: undamped runs skip both multiplies
        damped_prev = u_prev if c.prev_scale is None else c.prev_scale * u_prev
        u_next = 2.0 * u_cur - damped_prev - c.minv2 * stiff
        u_next = self._inject_source(u_next, w_it, c)
        if c.inv_next is not None:
            u_next = u_next * c.inv_next
        if self._record_velocity:
            out_field = (u_next - u_prev) / (2.0 * self.dt)
        else:
            out_field = u_cur
        return u_next, self._record_receivers(out_field, c)

    def _march(self, it0, it1, u_prev, u_cur, w, c: MarchInputs):
        """Run :meth:`_step` over ``[it0, it1)``; eager loop, compiled body.

        The unit of gradient checkpointing: everything besides the evolving
        state lives in ``c`` (or ``w``) and is invariant over the march, so a
        chunk replays deterministically during backward.

        Under a CUDA-graph mode the step's outputs are written into a static
        memory pool that the *next* replay reclaims, so anything the march
        holds past the following step has to be copied out: ``u_next`` (read
        again two steps later as ``u_prev``) and every recorded trace slice
        (kept until the chunk ends). A new graph generation is opened once per
        chunk — per step would invalidate exactly that state.
        """
        step = self._step_callable()
        pooled = self._cudagraph_pooled(u_cur)
        if pooled and _mark_step_begin is not None:
            _mark_step_begin()
        samples = []
        for w_it in w.narrow(1, it0, it1 - it0).unbind(1):
            u_next, rec = step(u_prev, u_cur, w_it, c)
            if pooled:
                u_next, rec = u_next.clone(), rec.clone()
            u_prev, u_cur = u_cur, u_next
            samples.append(rec)
        return u_prev, u_cur, torch.stack(samples, dim=-1)

    def _checkpoint_plan(self, model_grad: bool) -> int:
        """Number of checkpoint chunks for this call (0 = plain march).

        ``checkpoint_segments=1`` is honoured as a single fully-recomputed
        chunk (memory ~ boundary states + traces, compute 2x forward).
        """
        segments = self._resolved_segments()
        if segments < 1 or not torch.is_grad_enabled() or not model_grad:
            return 0
        return min(segments, self.nt)

    # -- per-call invariants (shared with the viscoelastic forward) ------
    def _shot_selection(self, shot_idxs, device, dtype):
        """Slice sources/receivers/moment tensors to the requested shot subset
        and move the index/weight tensors to the compute device."""
        # dtype=long explicitly: an empty shot list would otherwise come back
        # as float32 and blow up inside index_select
        idx = (
            None
            if shot_idxs is None
            else torch.as_tensor(
                list(shot_idxs), dtype=torch.long, device=self.src_idx.device
            )
        )

        def pick(t, per_shot: bool):
            return t if (idx is None or not per_shot) else t.index_select(0, idx)

        src_idx = pick(self.src_idx, True).to(device)
        src_w = pick(self.src_w, True).to(device=device, dtype=dtype)
        # (nrec, k) receivers are shared by every shot; (nsrc, nrec, k) are not
        per_shot = self.rec_idx.ndim == 3
        rec_idx = pick(self.rec_idx, per_shot).to(device)
        rec_w = pick(self.rec_w, per_shot).to(device=device, dtype=dtype)
        rec_comp = self.rec_comp_idx.to(device)
        mt_ids = mt_forces = None
        if self._mt:
            mt_ids = pick(self.mt_ids, True).to(device)
            mt_forces = pick(self.mt_forces, True).to(device=device, dtype=dtype)
        return src_idx, src_w, rec_idx, rec_w, rec_comp, mt_ids, mt_forces

    def _march_invariants(
        self,
        mats,
        geom,
        w,
        src_idx,
        src_w,
        rec_idx,
        rec_w,
        rec_comp,
        mt_ids,
        mt_forces,
        nsrc,
        device,
        dtype,
    ) -> tuple[torch.Tensor, MarchInputs]:
        """Build the :class:`MarchInputs` bundle (and the possibly
        source-scaled wavelet) shared by the elastic and viscoelastic
        forward paths."""
        C = self._ncomp_state
        mass = self._mass(mats)  # (1, n_nodes)
        if self.validate_mass and bool((mass <= 0).any()):
            raise ValueError(f"[{self.label}] mass vector must be positive")
        dt2_inv_mass = (self.dt * self.dt) / mass  # (1, n_nodes)
        # mass-proportional absorbing sponge (the only absorbing boundary);
        # the division by next_scale is hoisted into a reciprocal so the march
        # multiplies instead of dividing every step, and undamped runs skip
        # both damping factors entirely (None sentinels).
        if self._has_sponge:
            rate = self.sponge.to(device=device, dtype=dtype).view(1, 1, -1)
            inv_next = 1.0 / (1.0 + 0.5 * rate * self.dt)
            prev_scale = 1.0 - 0.5 * rate * self.dt
        else:
            inv_next = prev_scale = None

        # -- source: k weighted nodes, pre-scaled by dt^2 M^{-1} ---------
        if self._mt:
            # the moment-tensor builder already folded the basis derivatives
            # and the moment into per-node weak forces (one row per component)
            src_scatter = mt_ids.unsqueeze(1).expand(-1, C, -1).contiguous()
            src_inject = mt_forces * dt2_inv_mass[:, mt_ids].permute(1, 0, 2)
        else:
            onehot = self.src_onehot.to(device=device, dtype=dtype)  # (C,)
            src_scatter = src_idx.unsqueeze(1).expand(-1, C, -1).contiguous()
            # (nsrc, k) nodal share of the point force, mass-scaled, then
            # steered onto the forced component
            nodal = dt2_inv_mass[0].index_select(0, src_idx.reshape(-1))
            nodal = nodal.reshape(src_idx.shape) * src_w
            src_inject = nodal.unsqueeze(1) * onehot.view(1, C, 1)
            w = self._source_amplitude(w, mats, src_idx, src_w)

        # -- receiver: a weighted gather over the same stencil ------------
        # sized by the *recorded* components, not the state components: the
        # gather runs after the component select in _record_receivers
        nrec, k = rec_idx.shape[-2], rec_idx.shape[-1]
        ncomp_rec = rec_comp.numel()
        if rec_idx.ndim == 3:  # per-shot geometry
            rec_flat = None
            rec_gather = rec_idx.reshape(nsrc, 1, nrec * k).expand(
                nsrc, ncomp_rec, nrec * k
            )
            rec_weight = rec_w.unsqueeze(1)  # (nsrc, 1, nrec, k)
        else:
            rec_flat = rec_idx.reshape(-1)
            rec_gather = None
            rec_weight = rec_w.unsqueeze(0).unsqueeze(0)  # (1, 1, nrec, k)

        march_in = MarchInputs(
            mats=mats,
            geom=geom,
            minv2=dt2_inv_mass.unsqueeze(0),
            prev_scale=prev_scale,
            inv_next=inv_next,
            src_scatter=src_scatter,
            src_inject=src_inject,
            rec_flat=rec_flat,
            rec_gather=rec_gather,
            rec_weight=rec_weight,
            rec_shape=(nrec, k),
            rec_comp=rec_comp,
        )
        return w, march_in

    def _prepare_call(self, m, shot_idxs, wavelet):
        """Everything a march needs for one ``forward``: the (possibly
        source-scaled) wavelet, the :class:`MarchInputs` bundle, and the two
        zero displacement levels. Shared with :meth:`warmup` and with the
        viscoelastic families' own ``forward``."""
        device, dtype = m.device, m.dtype
        sel = self._shot_selection(shot_idxs, device, dtype)
        w = self._resolve_wavelet(wavelet, shot_idxs, device=device, dtype=dtype)
        nsrc = w.shape[0]

        # -- model-dependent terms: materials (nodal + element-local) ---
        geom = self._geometry_cached(device, dtype)
        nodal = self._nodal_fields(m)
        mats = self._materials(nodal)
        mats = self._prepare_mats(mats, geom)
        self._warn_if_unstable(mats)
        w, march_in = self._march_invariants(
            mats,
            geom,
            w,
            *sel,
            nsrc,
            device,
            dtype,
        )
        u_prev = torch.zeros(
            nsrc, self._ncomp_state, self.n_nodes, device=device, dtype=dtype
        )
        return w, march_in, u_prev, torch.zeros_like(u_prev)

    def _run_march(self, u_prev, u_cur, w, c, model_grad):
        """Drive the march, checkpointed when it will actually be traced."""
        return assembly.run_march(
            self._march,
            self.nt,
            self._checkpoint_plan(model_grad),
            u_prev,
            u_cur,
            w,
            c,
            offload=self.offload_checkpoint,
        )

    def forward(
        self,
        m: torch.Tensor,
        *,
        shot_idxs: Sequence[int] | None = None,
        wavelet: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Simulate data for model ``m`` (differentiable).

        Returns data of shape ``(ncomp, nsrc_sel, nrec, nt)``. When gradient
        checkpointing is active the march is split into equal time chunks whose
        interiors are recomputed during backward — the same operations in the
        same order, so results match up to floating-point reduction order (on
        CUDA the assembly ``scatter_add`` uses atomic adds, so bit-exact
        reproducibility across runs is not guaranteed; CPU runs are bitwise
        reproducible).
        """
        w, c, u_prev, u_cur = self._prepare_call(m, shot_idxs, wavelet)
        data = self._run_march(
            u_prev,
            u_cur,
            w,
            c,
            bool(m.requires_grad or w.requires_grad),
        )
        # (nsrc, ncomp, nrec, nt) -> (ncomp, nsrc, nrec, nt)
        return data.permute(1, 0, 2, 3)


# ==========================================================================
# 2-D element wiring: quadrilateral GLL elements
# ==========================================================================


class _Geometry2D(NamedTuple):
    """Device/dtype-cast 2-D mesh constants consumed by the element kernels."""

    deriv: torch.Tensor
    wj: torch.Tensor
    xix: torch.Tensor
    etax: torch.Tensor
    xiz: torch.Tensor
    etaz: torch.Tensor
    ibool: torch.Tensor
    ibool_flat: torch.Tensor


class _SEM2DPropagator(_SEMPropagatorBase):
    """Quadrilateral-element wiring: mesh construction, bilinear interpolation,
    and the element gradient kernels. Physics is fixed by the concrete
    subclasses."""

    _spatial_ndim = 2
    _ncorners = 4

    # -- mesh + geometry hooks -----------------------------------------
    @staticmethod
    def _mesh_class() -> type:
        return SpectralMesh2D

    def _build_default_mesh(
        self,
        model_space,
        *,
        degree=4,
        nx_elements=None,
        nz_elements=None,
    ):
        nz, nx = model_space.nz, model_space.nx
        if nz < 2 or nx < 2:
            raise ValueError(
                f"[{type(self).__name__}] the mesh spans the model extent; "
                f"need at least 2 grid points per axis, got ({nz}, {nx})"
            )
        deg = int(degree)
        nx_el = nx_elements or max(1, round((nx - 1) / deg))
        nz_el = nz_elements or max(1, round((nz - 1) / deg))
        return SpectralMesh2D.structured(
            degree=deg,
            nx_elements=int(nx_el),
            nz_elements=int(nz_el),
            width=(nx - 1) * model_space.dx,
            depth=(nz - 1) * model_space.dz,
            ox=model_space.ox,
            oz=model_space.oz,
        )

    def _build_interp_stencil(self, model_space, mesh):
        nz, nx = model_space.nz, model_space.nx
        ox, oz = model_space.ox, model_space.oz
        node_x, node_z = mesh.coords[:, 0], mesh.coords[:, 1]
        fx = np.clip((node_x - ox) / model_space.dx, 0.0, nx - 1.0)
        fz = np.clip((node_z - oz) / model_space.dz, 0.0, nz - 1.0)
        ix0 = np.minimum(fx.astype(np.int64), nx - 2)
        iz0 = np.minimum(fz.astype(np.int64), nz - 2)
        tx, tz = fx - ix0, fz - iz0
        corner_idx = np.stack(
            [
                iz0 * nx + ix0,
                iz0 * nx + ix0 + 1,
                (iz0 + 1) * nx + ix0,
                (iz0 + 1) * nx + ix0 + 1,
            ]
        )
        corner_w = np.stack(
            [
                (1.0 - tx) * (1.0 - tz),
                tx * (1.0 - tz),
                (1.0 - tx) * tz,
                tx * tz,
            ]
        )
        return corner_idx, corner_w

    def _register_geometry_buffers(self, mesh, dtype) -> None:
        self.register_buffer("xix", torch.as_tensor(mesh.xix, dtype=dtype))
        self.register_buffer("etax", torch.as_tensor(mesh.etax, dtype=dtype))
        self.register_buffer("xiz", torch.as_tensor(mesh.xiz, dtype=dtype))
        self.register_buffer("etaz", torch.as_tensor(mesh.etaz, dtype=dtype))

    def _geometry(self, device, dtype):
        return _Geometry2D(
            deriv=self.deriv.to(device=device, dtype=dtype),
            wj=self.weight_jac.to(device=device, dtype=dtype),
            xix=self.xix.to(device=device, dtype=dtype),
            etax=self.etax.to(device=device, dtype=dtype),
            xiz=self.xiz.to(device=device, dtype=dtype),
            etaz=self.etaz.to(device=device, dtype=dtype),
            ibool=self.ibool.to(device),
            ibool_flat=self.ibool_flat.to(device),
        )

    # -- element kernels (general curvilinear metrics) --------
    def _local_gradients(self, u_e, deriv, xix, etax, xiz, etaz):
        """Physical x/z derivatives at the element GLL points."""
        d_dxi = torch.einsum("ia,...ab->...ib", deriv, u_e)
        d_deta = torch.einsum("jb,...ab->...aj", deriv, u_e)
        d_dx = xix * d_dxi + etax * d_deta
        d_dz = xiz * d_dxi + etaz * d_deta
        return d_dx, d_dz

    def _weak_action(self, flux_x, flux_z, deriv, wj, xix, etax, xiz, etaz):
        """Element weak action ``int grad(phi) . flux``."""
        wj_xi = wj * (xix * flux_x + xiz * flux_z)
        wj_eta = wj * (etax * flux_x + etaz * flux_z)
        return torch.einsum("ai,...ab->...ib", deriv, wj_xi) + torch.einsum(
            "bj,...ab->...aj", deriv, wj_eta
        )

    # -- moment-tensor point source ------------------------------------
    def _mt_2d_components(self) -> np.ndarray:
        """In-plane 2-D moment components ``(nsrc, 3)`` = ``(Mxx, Mzz, Mxz)``."""
        mt = np.asarray(self.acquisition.moment_tensor, dtype=np.float64)
        return np.stack([mt[:, 2, 2], mt[:, 0, 0], mt[:, 0, 2]], axis=1)

    def _build_mt_source(self, src_nodes: np.ndarray, dtype: torch.dtype) -> None:
        """Precompute the weak-form nodal forces of a moment-tensor source.

        A point moment tensor at ``x_s`` enters the weak form as the nodal
        force ``f_i(a) = M_ij d(phi_a)/dx_j``; with the source snapped to a GLL
        node the shape-function derivatives are exact. The per-node forces are
        stored as ``mt_forces[:, 0]=fx`` and ``mt_forces[:, 1]=fz``; the march
        loops over the state components to inject them.
        """
        mesh = self.mesh
        p1 = mesh.p1
        deriv = mesh.deriv
        moments = self._mt_2d_components()
        accums: list[dict[int, list[float]]] = []
        for s, node in enumerate(src_nodes):
            locs = np.argwhere(mesh.ibool == int(node))
            if locs.size == 0:
                raise ValueError(
                    f"[{self.label}] source node {int(node)} is not in any element"
                )
            mxx, mzz, mxz = moments[s]
            share = 1.0 / len(locs)
            accum: dict[int, list[float]] = {}
            for e, i0, j0 in locs:
                e, i0, j0 = int(e), int(i0), int(j0)
                gxi = np.zeros((p1, p1))
                gxi[:, j0] = deriv[i0, :]
                geta = np.zeros((p1, p1))
                geta[i0, :] = deriv[j0, :]
                ddx = mesh.xix[e, i0, j0] * gxi + mesh.etax[e, i0, j0] * geta
                ddz = mesh.xiz[e, i0, j0] * gxi + mesh.etaz[e, i0, j0] * geta
                fxe = (mxx * ddx + mxz * ddz).reshape(-1) * share
                fze = (mxz * ddx + mzz * ddz).reshape(-1) * share
                for g, a, b in zip(mesh.ibool[e].reshape(-1), fxe, fze, strict=False):
                    row = accum.setdefault(int(g), [0.0, 0.0])
                    row[0] += float(a)
                    row[1] += float(b)
            accums.append(accum)
        kmax = max(len(a) for a in accums)
        ids = np.zeros((len(src_nodes), kmax), dtype=np.int64)
        forces = np.zeros((len(src_nodes), 2, kmax), dtype=np.float64)
        for s, accum in enumerate(accums):
            for t, (g, (a, b)) in enumerate(accum.items()):
                ids[s, t] = g
                forces[s, 0, t] = a
                forces[s, 1, t] = b
        self.register_buffer("mt_ids", torch.as_tensor(ids))
        # float64 like src_w/rec_w and down-cast per call in _shot_selection:
        # these per-node forces are O(|M|/h) and must cancel to zero net
        # force, so rounding them to a float32 runtime default leaves a
        # spurious rigid-body excitation a moment tensor must not produce
        self.register_buffer("mt_forces", torch.as_tensor(forces, dtype=torch.float64))


# ==========================================================================
# 3-D element wiring: hexahedral GLL elements
# ==========================================================================


class _Geometry3D(NamedTuple):
    """Device/dtype-cast 3-D mesh constants consumed by the element kernels."""

    deriv: torch.Tensor
    wj: torch.Tensor
    xix: torch.Tensor
    xiy: torch.Tensor
    xiz: torch.Tensor
    etax: torch.Tensor
    etay: torch.Tensor
    etaz: torch.Tensor
    zetax: torch.Tensor
    zetay: torch.Tensor
    zetaz: torch.Tensor
    ibool: torch.Tensor
    ibool_flat: torch.Tensor


class _SEM3DPropagator(_SEMPropagatorBase):
    """Hexahedral-element wiring: mesh construction, trilinear interpolation,
    and the element gradient kernels. Physics is fixed by the concrete
    subclasses."""

    _spatial_ndim = 3
    _ncorners = 8

    # -- mesh + geometry hooks -----------------------------------------
    @staticmethod
    def _mesh_class() -> type:
        return SpectralMesh3D

    def _build_default_mesh(
        self,
        model_space,
        *,
        degree=4,
        nx_elements=None,
        ny_elements=None,
        nz_elements=None,
    ):
        nz, ny, nx = model_space.nz, model_space.ny, model_space.nx
        if min(nz, ny, nx) < 2:
            raise ValueError(
                f"[{type(self).__name__}] the mesh spans the model extent; "
                f"need at least 2 grid points per axis, got ({nz}, {ny}, {nx})"
            )
        deg = int(degree)
        nx_el = nx_elements or max(1, round((nx - 1) / deg))
        ny_el = ny_elements or max(1, round((ny - 1) / deg))
        nz_el = nz_elements or max(1, round((nz - 1) / deg))
        return SpectralMesh3D.structured(
            degree=deg,
            nx_elements=int(nx_el),
            ny_elements=int(ny_el),
            nz_elements=int(nz_el),
            width=(nx - 1) * model_space.dx,
            breadth=(ny - 1) * model_space.dy,
            depth=(nz - 1) * model_space.dz,
            ox=model_space.ox,
            oy=model_space.oy,
            oz=model_space.oz,
        )

    def _build_interp_stencil(self, model_space, mesh):
        # model grid (nfields, nz, ny, nx) flattened as ((iz*ny)+iy)*nx+ix
        nz, ny, nx = model_space.nz, model_space.ny, model_space.nx
        ox, oy, oz = model_space.ox, model_space.oy, model_space.oz
        node_x, node_y, node_z = mesh.coords[:, 0], mesh.coords[:, 1], mesh.coords[:, 2]
        fx = np.clip((node_x - ox) / model_space.dx, 0.0, nx - 1.0)
        fy = np.clip((node_y - oy) / model_space.dy, 0.0, ny - 1.0)
        fz = np.clip((node_z - oz) / model_space.dz, 0.0, nz - 1.0)
        ix0 = np.minimum(fx.astype(np.int64), nx - 2)
        iy0 = np.minimum(fy.astype(np.int64), ny - 2)
        iz0 = np.minimum(fz.astype(np.int64), nz - 2)
        tx, ty, tz = fx - ix0, fy - iy0, fz - iz0

        def lin(iz, iy, ix):
            return (iz * ny + iy) * nx + ix

        corner_idx = np.stack(
            [
                lin(iz0, iy0, ix0),
                lin(iz0, iy0, ix0 + 1),
                lin(iz0, iy0 + 1, ix0),
                lin(iz0, iy0 + 1, ix0 + 1),
                lin(iz0 + 1, iy0, ix0),
                lin(iz0 + 1, iy0, ix0 + 1),
                lin(iz0 + 1, iy0 + 1, ix0),
                lin(iz0 + 1, iy0 + 1, ix0 + 1),
            ]
        )
        corner_w = np.stack(
            [
                (1 - tx) * (1 - ty) * (1 - tz),
                tx * (1 - ty) * (1 - tz),
                (1 - tx) * ty * (1 - tz),
                tx * ty * (1 - tz),
                (1 - tx) * (1 - ty) * tz,
                tx * (1 - ty) * tz,
                (1 - tx) * ty * tz,
                tx * ty * tz,
            ]
        )
        return corner_idx, corner_w

    def _register_geometry_buffers(self, mesh, dtype) -> None:
        for name in (
            "xix",
            "xiy",
            "xiz",
            "etax",
            "etay",
            "etaz",
            "zetax",
            "zetay",
            "zetaz",
        ):
            self.register_buffer(
                name, torch.as_tensor(getattr(mesh, name), dtype=dtype)
            )

    def _geometry(self, device, dtype):
        def g(n):
            return getattr(self, n).to(device=device, dtype=dtype)

        return _Geometry3D(
            deriv=g("deriv"),
            wj=g("weight_jac"),
            xix=g("xix"),
            xiy=g("xiy"),
            xiz=g("xiz"),
            etax=g("etax"),
            etay=g("etay"),
            etaz=g("etaz"),
            zetax=g("zetax"),
            zetay=g("zetay"),
            zetaz=g("zetaz"),
            ibool=self.ibool.to(device),
            ibool_flat=self.ibool_flat.to(device),
        )

    # -- element kernels (three reference-derivative einsums) -----------
    def _local_gradients(self, u_e, geom):
        """Physical x/y/z derivatives at the element GLL points.

        ``u_e`` has shape ``(..., E, p1, p1, p1)`` with local axes (xi, eta,
        zeta); the per-node metric terms map reference to physical derivatives.
        """
        d_dxi = torch.einsum("ia,...abc->...ibc", geom.deriv, u_e)
        d_deta = torch.einsum("jb,...abc->...ajc", geom.deriv, u_e)
        d_dzeta = torch.einsum("kc,...abc->...abk", geom.deriv, u_e)
        dx = geom.xix * d_dxi + geom.etax * d_deta + geom.zetax * d_dzeta
        dy = geom.xiy * d_dxi + geom.etay * d_deta + geom.zetay * d_dzeta
        dz = geom.xiz * d_dxi + geom.etaz * d_deta + geom.zetaz * d_dzeta
        return dx, dy, dz

    def _weak_action(self, fx, fy, fz, geom):
        """Element weak action ``int grad(phi) . flux`` (discrete transpose of
        :meth:`_local_gradients` with GLL quadrature)."""
        wj = geom.wj
        wj_xi = wj * (geom.xix * fx + geom.xiy * fy + geom.xiz * fz)
        wj_eta = wj * (geom.etax * fx + geom.etay * fy + geom.etaz * fz)
        wj_zeta = wj * (geom.zetax * fx + geom.zetay * fy + geom.zetaz * fz)
        out = torch.einsum("ai,...abc->...ibc", geom.deriv, wj_xi)
        out = out + torch.einsum("bj,...abc->...ajc", geom.deriv, wj_eta)
        out = out + torch.einsum("ck,...abc->...abk", geom.deriv, wj_zeta)
        return out

    # -- 3-D moment-tensor point source --------------------------------
    def _build_mt_source(self, src_nodes: np.ndarray, dtype: torch.dtype) -> None:
        r"""Weak-form nodal forces of a 3-D moment-tensor source.

        A point moment tensor at ``x_s`` enters the weak form as the nodal
        force ``f^i(a) = M_ij d(phi_a)/dx_j``. With the source snapped to a GLL
        node the shape-function derivatives are exact rows of the GLL derivative
        matrix mapped through the node metrics, so the per-element-node forces
        (which sum to zero net force) are exact. Stored as
        ``mt_forces[:, {0,1,2}] = (fx, fy, fz)``.
        """
        mesh = self.mesh
        p1 = mesh.p1
        deriv = mesh.deriv
        mt = np.asarray(
            self.acquisition.moment_tensor, dtype=np.float64
        )  # (nsrc,3,3) zyx
        # physical (x,y,z) components from the (z,y,x)-indexed tensor
        Mxx = mt[:, 2, 2]
        Myy = mt[:, 1, 1]
        Mzz = mt[:, 0, 0]
        Mxy = mt[:, 2, 1]
        Mxz = mt[:, 2, 0]
        Myz = mt[:, 1, 0]
        accums: list[dict[int, list[float]]] = []
        for s, node in enumerate(src_nodes):
            locs = np.argwhere(mesh.ibool == int(node))
            if locs.size == 0:
                raise ValueError(
                    f"[{self.label}] source node {int(node)} is not in any element"
                )
            share = 1.0 / len(locs)
            accum: dict[int, list[float]] = {}
            for e, i0, j0, k0 in locs:
                e, i0, j0, k0 = int(e), int(i0), int(j0), int(k0)
                gxi = np.zeros((p1, p1, p1))
                gxi[:, j0, k0] = deriv[i0, :]
                geta = np.zeros((p1, p1, p1))
                geta[i0, :, k0] = deriv[j0, :]
                gzeta = np.zeros((p1, p1, p1))
                gzeta[i0, j0, :] = deriv[k0, :]
                ddx = (
                    mesh.xix[e, i0, j0, k0] * gxi
                    + mesh.etax[e, i0, j0, k0] * geta
                    + mesh.zetax[e, i0, j0, k0] * gzeta
                )
                ddy = (
                    mesh.xiy[e, i0, j0, k0] * gxi
                    + mesh.etay[e, i0, j0, k0] * geta
                    + mesh.zetay[e, i0, j0, k0] * gzeta
                )
                ddz = (
                    mesh.xiz[e, i0, j0, k0] * gxi
                    + mesh.etaz[e, i0, j0, k0] * geta
                    + mesh.zetaz[e, i0, j0, k0] * gzeta
                )
                fxe = (Mxx[s] * ddx + Mxy[s] * ddy + Mxz[s] * ddz).reshape(-1) * share
                fye = (Mxy[s] * ddx + Myy[s] * ddy + Myz[s] * ddz).reshape(-1) * share
                fze = (Mxz[s] * ddx + Myz[s] * ddy + Mzz[s] * ddz).reshape(-1) * share
                for g, a, b, cc in zip(
                    mesh.ibool[e].reshape(-1), fxe, fye, fze, strict=False
                ):
                    row = accum.setdefault(int(g), [0.0, 0.0, 0.0])
                    row[0] += float(a)
                    row[1] += float(b)
                    row[2] += float(cc)
            accums.append(accum)
        kmax = max(len(a) for a in accums)
        ids = np.zeros((len(src_nodes), kmax), dtype=np.int64)
        forces = np.zeros((len(src_nodes), 3, kmax), dtype=np.float64)
        for s, accum in enumerate(accums):
            for t, (g, (a, b, cc)) in enumerate(accum.items()):
                ids[s, t] = g
                forces[s, 0, t] = a
                forces[s, 1, t] = b
                forces[s, 2, t] = cc
        self.register_buffer("mt_ids", torch.as_tensor(ids))
        # float64 like src_w/rec_w and down-cast per call in _shot_selection:
        # these per-node forces are O(|M|/h) and must cancel to zero net
        # force, so rounding them to a float32 runtime default leaves a
        # spurious rigid-body excitation a moment tensor must not produce
        self.register_buffer("mt_forces", torch.as_tensor(forces, dtype=torch.float64))
