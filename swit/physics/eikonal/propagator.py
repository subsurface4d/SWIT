r"""The first-arrival traveltime propagator — one class for 2-D and 3-D.

:class:`EikonalPropagator` owns everything that is not numerics: the
domain/range spaces, geometry validation and stencils, option parsing,
device/dtype handling, ``torch.compile`` plumbing, and the forward call.

Dimensionality is read off the :class:`~swit.core.spaces.ModelSpace` rather
than pinned by the class, because the solver kernels in
:mod:`~swit.physics.eikonal.solver` are dimension-generic: 2-D and 3-D differ
only in how many axis subsets the Godunov cascade enumerates. There is
deliberately no second class and no parallel code path to keep in sync.

Range
-----
First arrivals carry no source signature and no time axis, so the range is a
plain :class:`~swit.core.spaces.VectorSpace` with axes ``(src, rec)`` installed
through :class:`~swit.physics.base.BasePropagator`'s ``range_space`` hook, and
``batch_dim = 0``: a shot-batched call validates against the ``src`` axis. The
acquisition's ``wavelet``, ``nt`` and ``dt`` are ignored (``wavelet`` may be
``None``); they are accepted only for interface compatibility.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, NamedTuple

import numpy as np
import torch

from swit.core import runtime
from swit.core.acquisition import Acquisition
from swit.core.spaces import Axis, ModelSpace, VectorSpace
from swit.physics.base import BasePropagator
from swit.physics.eikonal import solver
from swit.physics.eikonal.interp import (
    check_inside,
    fractional_index,
    gather_points,
    multilinear_stencil,
)

__all__ = ["COMPILE_MODES", "EikonalPropagator"]

#: Accepted ``compile_update`` modes (``True`` is an alias for ``"default"``).
#: These are ``torch.compile``'s own ``mode=`` strings.
COMPILE_MODES: tuple[str, ...] = (
    "default",
    "reduce-overhead",
    "max-autotune",
    "max-autotune-no-cudagraphs",
)


def _parse_compile_mode(mode: Any, cls: str) -> str | None:
    """``compile_update`` -> a :data:`COMPILE_MODES` string, or ``None`` (off).

    Accepts a bool (``True`` -> ``"default"``), the ints / ``numpy.bool_`` a
    config file hands back, or an explicit mode string.
    """
    if isinstance(mode, str):
        if mode not in COMPILE_MODES:
            raise ValueError(
                f"[{cls}] compile_update must be a bool or one of "
                f"{COMPILE_MODES}, got {mode!r}"
            )
        return mode
    return "default" if bool(mode) else None


class _Geometry(NamedTuple):
    """Device/dtype-cast geometry bundle, cached per ``(device, dtype)``.

    ``src_pos`` is origin-relative in meters — the solver's node ``i`` along
    axis ``k`` sits at ``i * h[k]`` — while ``*_idx`` / ``*_w`` are the
    multilinear stencils from :mod:`~swit.physics.eikonal.interp`.
    """

    src_pos: torch.Tensor
    src_idx: torch.Tensor
    src_w: torch.Tensor
    rec_idx: torch.Tensor
    rec_w: torch.Tensor


class EikonalPropagator(BasePropagator):
    r"""Differentiable first-arrival traveltimes on a regular grid (2-D or 3-D).

    Maps a velocity model of shape ``(nfields, nz, nx)`` or
    ``(nfields, nz, ny, nx)`` — carrying a ``vp`` field — to a table of first
    arrivals ``(nsrc, nrec)`` in seconds. Coordinate columns follow the model
    convention: ``(z, x)`` in 2-D, ``(z, y, x)`` in 3-D.

    The forward solve is a factored Godunov relaxation and the backward is an
    implicitly differentiated adjoint whose Jacobians come from autograd; see
    :mod:`~swit.physics.eikonal.solver` for the scheme and its accuracy.

    Parameters
    ----------
    model_space : ModelSpace
        2-D or 3-D model space whose ``fields`` include ``"vp"``. Extra fields
        are allowed and ignored, so the same space can back an elastic
        propagator in a joint problem.
    acquisition : Acquisition
        Survey geometry whose coordinate columns match the model's
        dimensionality. Both a shared receiver spread ``(nrec, sdim)`` and
        per-shot spreads ``(nsrc, nrec, sdim)`` are supported. No wavelet is
        required.
    options : dict, optional
        Solver options:

        - ``factored`` : bool, multiplicative source factorization. Default
          ``True`` — exact for homogeneous media; turn it off only to reproduce
          a plain first-order upwind reference.
        - ``seed_cells`` : float, Dirichlet-ball radius in cells. Default
          ``2.0``. Larger reduces the near-source error of an off-node source
          but imposes the homogeneous solution over a wider region, so keep it
          small relative to the scale of slowness variation.
        - ``tol`` : float, convergence threshold on ``max|dT|`` relative to the
          traveltime upper bound. Default ``1e-8``, raised automatically to
          what the working dtype can resolve (see
          :func:`~swit.physics.eikonal.solver.resolve_tolerance`).
        - ``max_iter`` : int, cap on relaxation passes. Default
          ``2 * sum(n) + 64`` (twice the L1 grid diameter).
        - ``check_every`` : int, passes between convergence tests. Default
          ``4``; each test is one device-host sync.
        - ``grad_mode`` : ``"implicit"`` (default, O(1) memory) or ``"tape"``
          (unrolled, required for Hessians/Newton/Laplace). Implicit mode
          rejects second derivatives; see the solver docstring.
        - ``unroll`` : int, differentiable passes for ``grad_mode="tape"``.
          Default ``max_iter``.
        - ``max_adjoint_iter`` : int, cap on adjoint iterations. Default
          ``max_iter``.
        - ``compile_update`` : bool or mode string, wrap the relaxation pass in
          ``torch.compile``. Default ``False``. The pass is elementwise-heavy,
          static-shaped and launch-bound, so this is where fusion pays; call
          :meth:`warmup` once to move the compile out of a timed region.
        - ``compile_fullgraph``, ``compile_dynamic`` : passed through to
          ``torch.compile``.

    label : str, optional
        Descriptive label; defaults to ``"Eikonal Propagator (2-D)"`` or
        ``"(3-D)"``.

    Raises
    ------
    TypeError
        If ``model_space`` is not a :class:`~swit.core.spaces.ModelSpace` or
        ``acquisition`` is not an :class:`~swit.core.acquisition.Acquisition`.
    ValueError
        If the acquisition's coordinate columns disagree with the model's
        dimensionality, ``"vp"`` is absent, the grid is irregular or has fewer
        than 2 nodes on an axis, any source or receiver lies outside the grid,
        or an option is invalid.

    Examples
    --------
    >>> space = swit.ModelSpace(n=(80, 160), d=(10.0, 10.0), fields=["vp"])
    >>> acq = swit.Acquisition.regular_2d(          # doctest: +SKIP
    ...     nsrc=6, src_x0=100.0, src_dx=250.0, src_z=10.0,
    ...     nrec=80, rec_x0=10.0, rec_dx=20.0, rec_z=10.0,
    ...     nt=1, dt=1e-3,                          # unused by traveltimes
    ... )
    >>> F = swit.physics.EikonalPropagator(space, acq)      # doctest: +SKIP
    >>> t = F(space.to_tensor(vp[None]))    # (6, 80) seconds   doctest: +SKIP

    Notes
    -----
    **Memory.** The solver holds the full traveltime field for every shot in the
    batch: ``nsrc_sel * prod(n)`` elements, plus a handful of temporaries of the
    same shape. Shot-batch with ``shot_idxs=`` (or ``nsrc_per_batch=`` in
    :meth:`~swit.physics.base.BasePropagator.simulate`) when that does not fit;
    the backward adds no per-iteration memory.

    **Cost.** One relaxation pass is $O(2^d N)$ elementwise work over all shots
    at once, and the pass count scales with the grid diameter —
    :meth:`solve_diagnostics` reports what a given model needed. The backward
    costs roughly one forward: the adjoint iteration terminates after the
    longest causal chain.
    """

    batch_dim = 0

    def __init__(
        self,
        model_space: ModelSpace,
        acquisition: Acquisition,
        options: dict | None = None,
        label: str | None = None,
    ):
        cls = type(self).__name__

        # --- domain -----------------------------------------------------
        if not isinstance(model_space, ModelSpace):
            raise TypeError(
                f"{cls} requires a ModelSpace domain, got {type(model_space).__name__}."
            )
        dim = model_space.spatial_ndim
        if "vp" not in model_space.fields:
            raise ValueError(
                f"{cls} requires a 'vp' field in model_space.fields, got "
                f"{tuple(model_space.fields)}."
            )
        if any(v < 2 for v in model_space.n):
            raise ValueError(
                f"{cls} needs at least 2 nodes per spatial axis, got n={model_space.n}."
            )
        if any(d is None for d in model_space.d):
            raise ValueError(
                f"{cls} needs a regular grid; a spatial axis has d=None "
                "(irregular subset)."
            )

        # --- acquisition ------------------------------------------------
        if not isinstance(acquisition, Acquisition):
            raise TypeError(
                f"acquisition must be an Acquisition, got {type(acquisition).__name__}"
            )
        if acquisition.sdim != dim:
            columns = "(z, x)" if dim == 2 else "(z, y, x)"
            raise ValueError(
                f"{cls}: the model is {dim}-D so acquisition coordinates must "
                f"have {dim} columns {columns}, got sdim={acquisition.sdim}."
            )

        range_space = VectorSpace(
            axes=[Axis("src", acquisition.nsrc), Axis("rec", acquisition.nrec)],
            label="traveltime",
        )
        super().__init__(
            model_space,
            acquisition,
            range_space=range_space,
            label=label or f"Eikonal Propagator ({dim}-D)",
        )

        #: Spatial dimensionality of this operator (2 or 3).
        self.dim = dim
        self._vp_index = model_space.field_index("vp")
        self._n = tuple(int(v) for v in model_space.n)
        self._h = tuple(float(v) for v in model_space.d)  # type: ignore[arg-type]

        self._parse_options(dict(options or {}), cls)
        self._build_geometry(model_space, acquisition)

        self._geom_cache: dict[tuple[torch.device, torch.dtype], _Geometry] = {}
        self._compiled_step: Any = None
        self._device_warned = False

        runtime.logger.info(
            "Initialized %s | grid %s | %d src x %d rec | factored=%s, "
            "seed=%.3g m, tol=%.1e, max_iter=%d, grad_mode=%s, compile=%s",
            self.label,
            self._n,
            acquisition.nsrc,
            acquisition.nrec,
            self.factored,
            self._seed_radius,
            self.tol,
            self.max_iter,
            self.grad_mode,
            self.compile_update or "off",
        )

    # ------------------------------------------------------------------
    # construction helpers
    # ------------------------------------------------------------------
    def _parse_options(self, opts: dict, cls: str) -> None:
        """Validate and store the solver options, warning on unknown keys."""

        def pos_float(name: str, value: Any) -> float:
            v = float(value)
            if not v > 0.0:
                raise ValueError(f"[{cls}] {name} must be > 0, got {v}")
            return v

        def pos_int(name: str, value: Any) -> int:
            v = int(value)
            if v < 1:
                raise ValueError(f"[{cls}] {name} must be >= 1, got {v}")
            return v

        self.factored = bool(opts.pop("factored", True))
        self.seed_cells = pos_float("seed_cells", opts.pop("seed_cells", 2.0))
        self._seed_radius = solver.seed_radius_for(self.seed_cells, self._h, self.dim)
        self.tol = pos_float("tol", opts.pop("tol", 1.0e-8))
        self.max_iter = pos_int(
            "max_iter", opts.pop("max_iter", solver.default_max_iter(self._n))
        )
        self.check_every = pos_int("check_every", opts.pop("check_every", 4))
        self.grad_mode = str(opts.pop("grad_mode", "implicit"))
        if self.grad_mode not in solver.GRAD_MODES:
            raise ValueError(
                f"[{cls}] grad_mode must be one of {solver.GRAD_MODES}, "
                f"got {self.grad_mode!r}"
            )
        self.unroll = pos_int("unroll", opts.pop("unroll", self.max_iter))
        self.max_adjoint_iter = pos_int(
            "max_adjoint_iter", opts.pop("max_adjoint_iter", self.max_iter)
        )
        self.compile_update = _parse_compile_mode(
            opts.pop("compile_update", False), cls
        )
        self.compile_fullgraph = bool(opts.pop("compile_fullgraph", False))
        self.compile_dynamic = opts.pop("compile_dynamic", None)

        if opts:
            runtime.logger.warning(
                "[%s] ignoring unknown options: %s", cls, sorted(opts)
            )

    def _build_geometry(
        self, model_space: ModelSpace, acquisition: Acquisition
    ) -> None:
        """Validate the survey against the grid and build the point stencils.

        Stencils are computed once in float64 numpy (survey coordinates are
        UTM-scale and must not adopt the compute dtype) and cast on use by
        :meth:`_geometry_cached`.
        """
        src = np.asarray(acquisition.src_coord, dtype=np.float64)
        rec = np.asarray(acquisition.rec_coord, dtype=np.float64)

        src_frac = fractional_index(src, model_space.o, self._h)
        rec_frac = fractional_index(rec, model_space.o, self._h)
        check_inside("Source locations", src_frac, self._n)
        check_inside("Receiver locations", rec_frac, self._n)

        # Origin-relative physical source positions: the solver's grid starts at
        # 0, so the origin is folded in here once.
        self._src_pos_np = src_frac * np.asarray(self._h, dtype=np.float64)
        self._src_idx_np, self._src_w_np = multilinear_stencil(src_frac, self._n)
        self._rec_idx_np, self._rec_w_np = multilinear_stencil(rec_frac, self._n)
        #: True when the acquisition carries a per-shot receiver spread.
        self.per_shot_receivers = rec.ndim == 3

        # Provenance buffers: they move with ``.to(device)`` and land in the
        # state dict, but the numerics run off the cast geometry cache.
        self.register_buffer("src_locs", torch.tensor(src, dtype=torch.float64))
        self.register_buffer("rec_locs", torch.tensor(rec, dtype=torch.float64))

    # ------------------------------------------------------------------
    # geometry cache / device handling
    # ------------------------------------------------------------------
    def _geometry_cached(self, device: torch.device, dtype: torch.dtype) -> _Geometry:
        """Geometry cast to ``(device, dtype)``, cached single-entry.

        Casting per forward call would re-upload the stencils every time, while
        an unbounded cache would keep a copy alive per combination ever used.
        Invalidated by ``.to()`` via :meth:`_apply`.
        """
        key = (device, dtype)
        geom = self._geom_cache.get(key)
        if geom is None:
            if not self._device_warned and self.src_locs.device != device:
                self._device_warned = True
                runtime.logger.info(
                    "%s: forward() on %s but the module's buffers are on %s; "
                    "casting once and caching. Call .to(%s) on the propagator "
                    "to silence this.",
                    self.label,
                    device,
                    self.src_locs.device,
                    device,
                )
            geom = _Geometry(
                src_pos=torch.as_tensor(self._src_pos_np, device=device, dtype=dtype),
                src_idx=torch.as_tensor(self._src_idx_np, device=device),
                src_w=torch.as_tensor(self._src_w_np, device=device, dtype=dtype),
                rec_idx=torch.as_tensor(self._rec_idx_np, device=device),
                rec_w=torch.as_tensor(self._rec_w_np, device=device, dtype=dtype),
            )
            self._geom_cache.clear()
            self._geom_cache[key] = geom
        return geom

    def _apply(self, fn, *args, **kwargs):
        # nn.Module.to()/cuda()/float() funnel through _apply: the buffers are
        # replaced, so drop cached cast copies of them.
        cache = getattr(self, "_geom_cache", None)
        if cache is not None:
            cache.clear()
        return super()._apply(fn, *args, **kwargs)

    # ------------------------------------------------------------------
    # torch.compile
    # ------------------------------------------------------------------
    def _step_callable(self):
        """The relaxation pass, optionally wrapped in ``torch.compile``.

        The compiled unit is deliberately one *pass*, not the loop: every pass
        has identical shapes and no pass index, so a single artefact serves the
        whole solve and the graph count grows with neither the iteration count
        nor the model. (Compiling the driver instead makes dynamo unroll the
        relaxation loop and specialise on the pass count.)
        """
        if not self.compile_update:
            return None
        if self._compiled_step is None:
            self._compiled_step = torch.compile(
                solver.relax_step,
                mode=self.compile_update,
                fullgraph=self.compile_fullgraph,
                dynamic=self.compile_dynamic,
            )
        return self._compiled_step

    def warmup(
        self,
        m: torch.Tensor,
        *,
        shot_idxs: Sequence[int] | None = None,
        steps: int = 2,
    ) -> None:
        """Trigger compilation of the relaxation pass, outside a timed region.

        Runs ``steps`` passes under ``no_grad`` and throws the result away.
        Because the compiled unit is one pass, that builds exactly the artefact
        the full solve will use. A no-op when ``compile_update`` is off, so it
        is safe to leave in unconditionally.

        Compilation is scoped to the forward pass; the backward runs the
        (uncompiled) differentiable step, so there is no backward graph to warm.
        """
        if not self.compile_update:
            return
        with torch.no_grad():
            s = self._slowness(m.detach())
            cfg = self._config(
                s, self._normalize_shot_idxs(shot_idxs), max_iter=max(1, int(steps))
            )
            solver.solve_traveltime(s, cfg, step=self._step_callable())

    # ------------------------------------------------------------------
    # internals
    # ------------------------------------------------------------------
    def _slowness(self, m: torch.Tensor) -> torch.Tensor:
        r"""Velocity model -> slowness ``(1, *n)``, differentiably.

        The reciprocal is taken in torch so autograd supplies
        $dT/dv_p = -s^2\,dT/ds$ with no sign convention to get wrong here.
        """
        if m.ndim != self.dim + 1 or tuple(m.shape[1:]) != self._n:
            raise ValueError(
                f"[{self.label}] expected a model of shape "
                f"(nfields, {', '.join(str(v) for v in self._n)}), got "
                f"{tuple(m.shape)}"
            )
        vp = m[self._vp_index]
        if runtime.validation() == "strict" and not bool(torch.all(vp.detach() > 0.0)):
            raise ValueError(
                f"[{self.label}] the vp field must be strictly positive "
                "(slowness is 1/vp)."
            )
        return (1.0 / vp).unsqueeze(0)

    def _config(
        self,
        s: torch.Tensor,
        idxs: Sequence[int],
        *,
        max_iter: int | None = None,
    ) -> solver.SolverConfig:
        """Assemble the per-call :class:`~solver.SolverConfig`.

        The traveltime upper bound is derived from the *actual* maximum slowness
        (one device-host sync per call) so the sentinel stays tight instead of a
        hard-coded magic number, then quantized so it does not churn
        ``torch.compile`` guards across an inversion.
        """
        geom = self._geometry_cached(s.device, s.dtype)
        sel = torch.as_tensor(list(idxs), dtype=torch.long, device=s.device)
        return solver.SolverConfig(
            h=self._h,
            n=self._n,
            src_pos=geom.src_pos.index_select(0, sel),
            src_idx=geom.src_idx.index_select(0, sel),
            src_w=geom.src_w.index_select(0, sel),
            seed_radius=self._seed_radius,
            factored=self.factored,
            big=solver.upper_bound(float(s.detach().amax()), self._h, self._n),
            tol=solver.resolve_tolerance(self.tol, s.dtype),
            max_iter=self.max_iter if max_iter is None else int(max_iter),
            check_every=self.check_every,
            max_adjoint_iter=self.max_adjoint_iter,
            grad_mode=self.grad_mode,
            unroll=self.unroll,
        )

    def _rec_stencil(
        self, idxs: Sequence[int], device: torch.device, dtype: torch.dtype
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Receiver gather stencil for a shot subset.

        A shared spread returns the ``(nrec, K)`` table unchanged (broadcast
        over the batch inside
        :func:`~swit.physics.eikonal.interp.gather_points`); per-shot spreads
        are row-selected to the subset.
        """
        geom = self._geometry_cached(device, dtype)
        if not self.per_shot_receivers:
            return geom.rec_idx, geom.rec_w
        sel = torch.as_tensor(list(idxs), dtype=torch.long, device=device)
        return geom.rec_idx.index_select(0, sel), geom.rec_w.index_select(0, sel)

    # ------------------------------------------------------------------
    # public API
    # ------------------------------------------------------------------
    def traveltime_field(
        self,
        m: torch.Tensor,
        *,
        shot_idxs: Sequence[int] | slice | None = None,
    ) -> torch.Tensor:
        """Full first-arrival field(s) ``(nsrc_sel, *n)``, differentiable.

        The whole grid rather than the receiver table — what QC plots,
        traveltime-contour figures and :mod:`~swit.physics.eikonal.raytrace`
        consume. :meth:`forward` is this followed by a multilinear read at the
        receivers.

        Parameters
        ----------
        m : torch.Tensor
            Model of shape ``(nfields, *n)`` with a ``vp`` field, in m/s.
        shot_idxs : sequence of int, slice, tensor, or ndarray, optional
            Source subset (default: all).

        Returns
        -------
        torch.Tensor
            Traveltimes in seconds on the same device/dtype as ``m``.
        """
        idxs = self._normalize_shot_idxs(shot_idxs)
        s = self._slowness(m)
        return solver.traveltime_field(
            s, self._config(s, idxs), step=self._step_callable()
        )

    def solve_diagnostics(
        self,
        m: torch.Tensor,
        *,
        shot_idxs: Sequence[int] | slice | None = None,
    ) -> dict[str, Any]:
        """Relaxation statistics for ``m``, under ``no_grad``.

        Returns ``iterations`` (passes performed), ``change`` (final
        ``max|dT|``), ``tolerance`` (the absolute threshold it was compared
        against), ``converged``, and ``big`` (the traveltime upper bound).
        Useful for tuning ``max_iter`` / ``tol`` and for the benchmark
        notebooks; the forward path itself only logs a warning when the cap is
        hit.
        """
        idxs = self._normalize_shot_idxs(shot_idxs)
        with torch.no_grad():
            s = self._slowness(m.detach())
            cfg = self._config(s, idxs)
            _, iters, change = solver.solve_traveltime(
                s, cfg, step=self._step_callable()
            )
        return {
            "iterations": iters,
            "change": change,
            "tolerance": cfg.tol_abs,
            "converged": bool(change <= cfg.tol_abs),
            "big": cfg.big,
        }

    def forward(
        self,
        m: torch.Tensor,
        *,
        shot_idxs: Sequence[int] | slice | None = None,
        wavelet: torch.Tensor | None = None,
        **kwargs: Any,
    ) -> torch.Tensor:
        """First-arrival traveltimes ``(nsrc_sel, nrec)`` in seconds.

        Parameters
        ----------
        m : torch.Tensor
            Model of shape ``(nfields, *n)`` with a ``vp`` field, in m/s.
        shot_idxs : sequence of int, slice, tensor, or ndarray, optional
            Source subset (default: all).
        wavelet : torch.Tensor, optional
            Ignored — first arrivals carry no source signature. Accepted for
            interface compatibility with
            :class:`~swit.physics.base.BasePropagator`.
        **kwargs
            Ignored, per the ``BasePropagator`` contract.

        Returns
        -------
        torch.Tensor
            Traveltimes on the same device/dtype as ``m``, differentiable with
            respect to ``m``.
        """
        idxs = self._normalize_shot_idxs(shot_idxs)
        s = self._slowness(m)
        T = solver.traveltime_field(
            s, self._config(s, idxs), step=self._step_callable()
        )
        return gather_points(T, *self._rec_stencil(idxs, s.device, s.dtype))
