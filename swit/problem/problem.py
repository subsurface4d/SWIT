"""The assembled inverse problem: forward chain, objective, gradients.

``Problem`` is the composition hub. The forward chain is::

    value:     m_opt -> map(s) -> m_phy -> physics(m_phy, shot_idxs) -> d_syn
                 -> misfit( pre(d_syn), pre(d_obs) ) + lambda * R(m_reg)
    gradient:  g = dJ/dm  ->  P(g)     [explicit linear preconditioner]

with two contracts made explicit: the regularizer evaluates on the
*physical* model by default (``m_reg = map(m)``), and preprocessors are
genuine ``DataSpace -> DataSpace`` operators applied to *both* sides of
the misfit (observed side cached per stage).

Evaluation API — a tape exists only when explicitly requested:

- :meth:`Problem.simulate` / :meth:`Problem.value` never build autograd graphs,
- :meth:`Problem.value_and_grad` / :meth:`Problem.hvp` /
  :meth:`Problem.log_prob` build exactly one tape per shot batch.

Distribution: each rank evaluates its static shot shard through the
``ShotStore`` and all-reduces ``(J, g)``; the regularizer is evaluated
once per rank on the identical full model and added after the reduce.
"""

from __future__ import annotations

import functools
import math
from collections.abc import Callable, Sequence
from typing import Any

import torch
from torch import nn
from torch.distributions import Distribution

from swit.core import distributed, runtime
from swit.core.spaces import VectorSpace
from swit.io.store import ShotStore, as_shot_store
from swit.operators.base import Operator
from swit.problem import misfits as _misfits
from swit.problem.misfits import Misfit

__all__ = ["JointProblem", "Problem"]


def _compose(ops: Operator | Sequence[Operator] | None) -> Operator | None:
    """Chain a sequence of operators into one (None passes through).

    Folds the sequence with the operator algebra's composition (``@``), so
    ``_compose([a, b])`` applies ``a`` first: ``_compose([a, b])(x) ==
    b(a(x))``. A lone operator (or ``None``) is returned unchanged.
    """
    if ops is None or isinstance(ops, Operator):
        return ops
    ops = list(ops)
    if not ops:
        raise ValueError("cannot compose an empty operator sequence")
    return functools.reduce(lambda inner, outer: outer @ inner, ops)


class Problem(nn.Module):
    """A misfit-based inverse problem over a single physics operator.

    Assembles a forward chain — an optional parameter map, the physics
    operator, and optional data preprocessors — with a data misfit and an
    optional regularizer, and exposes one evaluation API (:meth:`simulate`,
    :meth:`value`, :meth:`value_and_grad`, :meth:`hvp`, :meth:`log_prob`).
    The regularizer evaluates on the physical model ``map(m)`` (unless it
    declares ``on = "parameter"``), and the preconditioner is a gradient
    transform applied after the reduce. For a
    weighted sum of several such terms sharing one model, see
    :class:`JointProblem`.

    Parameters
    ----------
    F : Operator
        Physics operator (usually a :class:`~swit.physics.BasePropagator`);
        ``F.domain`` is the *physical* model space.
    d_obs : torch.Tensor or ShotStore or str
        Observed data — a resident tensor (auto-wrapped into an in-memory
        store), a :class:`~swit.io.store.ShotStore`, or a path to a native
        HDF5 file (lazy store). For a non-waveform range (``F.range`` with
        no ``nsrc`` — eikonal/dispersion), only a resident tensor is
        accepted.
    m0 : torch.Tensor, optional
        Initial model in the *parameter* space (``map.domain`` when a map
        is given, else ``F.domain``).
    misfit_fn : Misfit, type, or str, optional
        The one flexibly-resolved slot: a misfit instance, class, or
        registry name (default ``"l2"``, i.e.
        :class:`~swit.problem.misfits.L2`).
    regularizer : Regularizer or callable, optional
        Pre-built model penalty ``R(m) -> 0-dim tensor`` carrying an ``on``
        attribute (``"physical"`` default / ``"parameter"``); see
        :mod:`swit.problem.regularizers`. Assemble it yourself and pass the
        instance — registry names and classes are not resolved here.
    reg_weight : float, optional
        Regularization weight ``lambda`` (default 1.0; stage drivers may
        calibrate it).
    map : Operator, optional
        Parameter->physical map (:mod:`swit.models`); identity when None.
    preprocessor : Operator or sequence of Operators, optional
        Pre-built differentiable ``DataSpace -> DataSpace`` operator(s)
        applied to both misfit sides (chained in order). Pass instances —
        registry names and classes are not resolved here.
    preconditioner : Operator or callable, optional
        Pre-built gradient transform ``g <- P(g)`` on the parameter space,
        applied by :meth:`value_and_grad` (never by :meth:`log_prob`). Pass
        the instance — registry names and classes are not resolved here.
    prior : torch.distributions.Distribution, optional
        Pre-built prior over the parameter vector (see
        :mod:`swit.problem.priors`); required by the Bayesian interface.
        Pass a constructed distribution — registry names and classes are
        not resolved here.
    sigma : float, optional
        Per-sample data-noise standard deviation (data units):
        ``log_lik = -sum(r**2) / (2 sigma**2)`` (default 1.0).
    rec_mask : torch.Tensor, optional
        Live-trace mask or per-trace weights ``(nsrc, nrec)`` — a bool
        mask (all-live batches skip the multiply) or float weights in
        ``[0, 1]`` (always applied). Defaults to the store's mask (which
        the SEG-Y/HDF5 path fills from the acquisition).
    nsrc_per_batch : int, optional
        Shots per gradient-accumulation / simulation batch (default: the
        propagator's ``nsrc_per_batch`` when it defines one, else the
        whole shard).
    cache_obs : bool, optional
        Cache preprocessed observed batches, once per stage (default
        True).
    label : str, optional
        Identifier used in log messages, warnings, and ``repr`` (default
        ``"problem"``).

    Examples
    --------
    >>> prob = swit.Problem(F, d_obs, m0,           # doctest: +SKIP
    ...                     misfit_fn=swit.misfits.L2,
    ...                     regularizer=swit.regularizers.Tikhonov(space, order=2))
    >>> J, g = prob.value_and_grad(m0)              # doctest: +SKIP
    """

    def __init__(
        self,
        F: Operator,
        d_obs: torch.Tensor | ShotStore | str,
        m0: torch.Tensor | None = None,
        *,
        misfit_fn: Misfit | type[Misfit] | str | None = None,
        regularizer: Callable[[torch.Tensor], torch.Tensor] | None = None,
        reg_weight: float = 1.0,
        map: Operator | None = None,
        preprocessor: Operator | Sequence[Operator] | None = None,
        preconditioner: (
            Operator | Callable[[torch.Tensor], torch.Tensor] | None
        ) = None,
        prior: Distribution | None = None,
        sigma: float = 1.0,
        rec_mask: torch.Tensor | None = None,
        nsrc_per_batch: int | None = None,
        cache_obs: bool = True,
        label: str = "problem",
    ):
        super().__init__()
        self.label = label
        self.F = F
        self.map = _compose(map) if map is not None else None
        if self.map is not None:
            self.map.range.check_space(F.domain)
        self.misfit_fn = self._resolve_misfit(misfit_fn)
        self.regularizer = self._require_prebuilt(regularizer, "regularizer")
        self.reg_weight = float(reg_weight)
        self.preprocessor = self._compose_preprocessor(preprocessor)
        self.preconditioner = self._require_prebuilt(preconditioner, "preconditioner")
        self._metric_skip_warned = False
        self.prior = self._require_prebuilt(prior, "prior")
        self.sigma = float(sigma)
        # the propagator's own batch size bounds the autograd tape by default
        self.nsrc_per_batch = (
            nsrc_per_batch
            if nsrc_per_batch is not None
            else getattr(F, "nsrc_per_batch", None)
        )
        self.cache_obs = bool(cache_obs)

        # Two data modes (documented): waveform ranges (DataSpace, has
        # ``nsrc``) consume through the ShotStore protocol with shot
        # sharding/batching; non-waveform ranges (eikonal traveltimes,
        # dispersion curves — plain VectorSpaces) hold d_obs resident
        # and evaluate in one unsharded pass, or in ``nsrc_per_batch``
        # source chunks when the leading range axis is "src".
        self._waveform = hasattr(F.range, "nsrc")
        if self._waveform:
            self.store: ShotStore | None = as_shot_store(d_obs, space=F.range)
            self._resident: torch.Tensor | None = None
        else:
            if not isinstance(d_obs, torch.Tensor):
                raise TypeError(
                    f"[{label}] non-waveform range {F.range!r}: d_obs must "
                    "be a resident tensor"
                )
            if runtime.validation() == "strict":  # heavy full-tensor check
                F.range.check_vector(d_obs)
            self.store = None
            self._resident = d_obs.detach()
        # resident ranges with a leading "src" axis (eikonal traveltime
        # tables) batch over sources like waveform data: the misfit is
        # additive over that axis and F takes shot_idxs
        axes = tuple(getattr(F.range, "axes", ()) or ())
        self._src_batchable = (
            not self._waveform and bool(axes) and axes[0].name == "src"
        )
        self._rec_mask = rec_mask
        self._obs_cache: dict[tuple[int, ...], torch.Tensor] = {}
        self._mask_cache: dict[tuple[int, ...], torch.Tensor | None] = {}

        if m0 is not None:
            space = self.parameter_space
            if runtime.validation() == "strict":  # heavy full-tensor check
                space.check_vector(m0)
            self.register_buffer("m0", m0.detach().clone())
        else:
            self.m0 = None

    # ------------------------------------------------------------------
    # Spaces and shot bookkeeping
    # ------------------------------------------------------------------
    def _resolve_misfit(self, misfit_fn: Misfit | type[Misfit] | str | None) -> Misfit:
        """Resolve the misfit from a name, class, or instance (default L2).

        The misfit is the one slot that still accepts a registry name
        (``str``) or a class for convenience; every other strategy slot
        must be supplied as a pre-built instance.
        """
        if misfit_fn is None:
            return _misfits.get("l2")()
        if isinstance(misfit_fn, str):
            return _misfits.get(misfit_fn)()
        if isinstance(misfit_fn, type):
            return misfit_fn()
        return misfit_fn

    def _require_prebuilt(self, value: Any, slot: str) -> Any:
        """Return a pre-built strategy instance (or ``None``).

        ``Problem`` no longer resolves registry names or classes for
        ``regularizer``, ``preconditioner``, and ``prior`` — assemble the
        object outside (see the matching :mod:`swit.problem` module) and
        pass the instance.
        """
        if value is None:
            return None
        if isinstance(value, (str, type)):
            raise TypeError(
                f"[{self.label}] {slot} must be a pre-built instance (or "
                f"None); got {value!r}. Problem no longer resolves registry "
                "names or classes for this slot — build it explicitly and "
                "pass the object."
            )
        return value

    def _compose_preprocessor(
        self, value: Operator | Sequence[Operator] | None
    ) -> Operator | None:
        """Compose one preprocessor or a chain of pre-built Operators."""
        if value is None:
            return None
        items = list(value) if isinstance(value, (list, tuple)) else [value]
        for v in items:
            if isinstance(v, (str, type)):
                raise TypeError(
                    f"[{self.label}] preprocessor must be a pre-built "
                    f"Operator (or a sequence of them); got {v!r}. Problem "
                    "no longer resolves registry names or classes — build it "
                    "explicitly and pass the object."
                )
        return _compose(items)

    @property
    def parameter_space(self) -> VectorSpace:
        """Optimization-variable space (map domain, else physics domain)."""
        return self.map.domain if self.map is not None else self.F.domain

    @property
    def model_space(self) -> VectorSpace:
        """Physical model space (physics domain)."""
        return self.F.domain

    @property
    def nsrc(self) -> int:
        """Total number of sources in the observed data."""
        if self._waveform:
            return self.store.space.nsrc
        if self._src_batchable:
            return int(self._resident.shape[0])
        raise AttributeError(f"[{self.label}] non-waveform data has no nsrc")

    def _local_batches(
        self, shot_idxs: Sequence[int] | None = None
    ) -> list[list[int] | None]:
        """This rank's shot batches (static shard).

        Resident (non-waveform) mode yields one ``None`` pseudo-batch —
        the full objective, evaluated identically on every rank and
        de-duplicated by a ``1/world_size`` weight before the reduce —
        unless the range is src-batchable and ``nsrc_per_batch`` is set.
        In that case the source axis is sharded and chunked exactly like
        waveform data: sharding gives data parallelism (the eikonal
        propagators reach multi-GPU this way), and chunking bounds the
        autograd memory of the implicit adjoint.
        """
        if not self._waveform:
            if not (self._src_batchable and self.nsrc_per_batch):
                return [None]
            idxs = distributed.shard_shots(self.nsrc)
            nb = self.nsrc_per_batch
            return [idxs[i : i + nb] for i in range(0, len(idxs), nb)]
        idxs = (
            distributed.shard_shots(self.nsrc) if shot_idxs is None else list(shot_idxs)
        )
        if not idxs:
            return []
        nb = self.nsrc_per_batch or len(idxs)
        return [idxs[i : i + nb] for i in range(0, len(idxs), nb)]

    # ------------------------------------------------------------------
    # Data plumbing
    # ------------------------------------------------------------------
    def _obs_batch(self, idxs: list[int] | None) -> torch.Tensor:
        """Preprocessed observed batch (cached per stage)."""
        key = () if idxs is None else tuple(idxs)
        if self.cache_obs and key in self._obs_cache:
            return self._obs_cache[key]
        if idxs is None:
            obs = self._resident
        else:
            obs = (
                self.store.shots(idxs)
                if self.store is not None
                else self._resident[idxs]
            )
        if self.preprocessor is not None:
            with torch.no_grad():
                obs = self.preprocessor(obs, shot_idxs=idxs).detach()
        if self.cache_obs:
            self._obs_cache[key] = obs
        return obs

    def _mask_batch(self, idxs: list[int] | None) -> torch.Tensor | None:
        key = () if idxs is None else tuple(idxs)
        if key in self._mask_cache:
            return self._mask_cache[key]
        if self._rec_mask is not None:
            mask = torch.as_tensor(self._rec_mask)
            if idxs is not None:
                mask = mask[idxs]
        elif idxs is not None and self.store is not None:
            mask = self.store.rec_mask(idxs)
        else:
            mask = None
        if mask is not None and mask.dtype == torch.bool and bool(mask.all()):
            mask = None  # all live — skip the multiply (weights are kept)
        self._mask_cache[key] = mask
        return mask

    def clear_cache(self) -> None:
        """Drop cached preprocessed observations (call at stage changes)."""
        self._obs_cache.clear()
        self._mask_cache.clear()

    # ------------------------------------------------------------------
    # Forward chain
    # ------------------------------------------------------------------
    def _physical(self, m: torch.Tensor) -> torch.Tensor:
        return self.map(m) if self.map is not None else m

    def forward(
        self, m: torch.Tensor, shot_idxs: Sequence[int] | None = None
    ) -> torch.Tensor:
        """Differentiable synthetic data through the full chain."""
        d = self.F(
            self._physical(m),
            shot_idxs=list(shot_idxs) if shot_idxs is not None else None,
        )
        if self.preprocessor is not None:
            d = self.preprocessor(d, shot_idxs=shot_idxs)
        return d

    def simulate(
        self,
        m: torch.Tensor,
        shot_idxs: Sequence[int] | None = None,
        preprocessed: bool = True,
        **kw: Any,
    ) -> torch.Tensor:
        """Synthetic data through the full chain — never builds a tape.

        Parameters
        ----------
        preprocessed : bool, optional
            Apply :attr:`preprocessor` (default True — the misfit's own
            view of the data). Pass ``False`` for the TRUE simulated
            wavefield in physical units: what QC output and a Wiener
            source estimate need, since both are compared against the
            raw observed data. Mixing the two domains silently folds the
            normalization into the comparison.
        """
        if self._waveform and self.nsrc_per_batch:
            kw.setdefault("nsrc_per_batch", self.nsrc_per_batch)
        with torch.no_grad():
            m_phy = self._physical(m)
            d = (
                self.F.simulate(m_phy, shot_idxs=shot_idxs, **kw)
                if hasattr(self.F, "simulate")
                else self.F(m_phy)
            )
            if preprocessed and self.preprocessor is not None:
                d = self.preprocessor(d, shot_idxs=shot_idxs)
        return d.detach()

    def _batch_misfit(
        self, m_phy: torch.Tensor, idxs: list[int] | None
    ) -> torch.Tensor:
        """Weighted data-misfit of one shot batch (differentiable)."""
        if idxs is None:  # resident mode: full objective on every rank
            d_syn = self.F(m_phy)
            w = 1.0 / distributed.world_size()
        else:
            d_syn = self.F(m_phy, shot_idxs=idxs)
            w = len(idxs) / self.nsrc  # batch weights sum to the global mean
        if self.preprocessor is not None:
            d_syn = self.preprocessor(d_syn, shot_idxs=idxs)
        d_obs = self._obs_batch(idxs)
        mask = self._mask_batch(idxs)
        return w * self.misfit_fn(d_syn, d_obs, mask=mask)

    def _reg_term(self, m: torch.Tensor) -> torch.Tensor:
        # Regularizers act on the PHYSICAL model — a smoothness penalty
        # means smooth velocities, not smooth log-velocity — unless they
        # declare ``on = "parameter"`` (e.g. the 4D joint change term).
        on_param = getattr(self.regularizer, "on", "physical") == "parameter"
        return self.reg_weight * self.regularizer(m if on_param else self._physical(m))

    # ------------------------------------------------------------------
    # Evaluation API
    # ------------------------------------------------------------------
    def value(
        self,
        m: torch.Tensor,
        *,
        include_reg: bool = True,
        shot_idxs: Sequence[int] | None = None,
    ) -> float:
        """Objective under ``no_grad`` — QC, screening, design loops."""
        if not self._waveform:
            # Resident mode has no shot axis; ignore shot_idxs so the
            # 1/world_size batch weight is always undone by the reduce.
            shot_idxs = None
        with torch.no_grad():
            m_phy = self._physical(m)
            J = 0.0
            for idxs in self._local_batches(shot_idxs):
                J += float(self._batch_misfit(m_phy, idxs))
            if shot_idxs is None:
                J = distributed.all_reduce_scalar(J)
            if include_reg and self.regularizer is not None:
                J += float(self._reg_term(m))
        return J

    def value_and_grad(
        self,
        m: torch.Tensor,
        *,
        include_reg: bool = True,
        preconditioned: bool = True,
        metric: bool = True,
    ) -> tuple[float, torch.Tensor]:
        """Objective and its gradient — exactly one tape per shot batch.

        Shot batches accumulate gradients; ``(J, g)`` are all-reduced
        across ranks; the propagator's gradient metric (when it has one and
        ``metric``) converts the reduced *data* gradient from an integrated
        quantity to a kernel density; the regularizer is added after that;
        the preconditioner (when set and ``preconditioned``) transforms the
        result.

        Parameters
        ----------
        include_reg : bool, optional
            Add the regularization term to both value and gradient.
        preconditioned : bool, optional
            Apply :attr:`preconditioner` — user heuristics (illumination,
            smoothing, masks).
        metric : bool, optional
            Apply :attr:`swit.physics.base.BasePropagator.gradient_metric`
            (default True; a no-op for backends that do not define one).
            Pass ``False`` for gradient verification: the raw autograd
            gradient is the true derivative of the *discrete* objective and
            is what a finite-difference check reproduces.

        Returns
        -------
        (float, torch.Tensor)
            Objective value and gradient in the parameter space.
        """
        leaf = m.detach().clone().requires_grad_(True)
        J_data = 0.0
        for idxs in self._local_batches():
            with torch.enable_grad():
                m_phy = self._physical(leaf)
                J_b = self._batch_misfit(m_phy, idxs)
            J_b.backward()
            J_data += float(J_b.detach())
        g = (
            leaf.grad.detach().clone()
            if leaf.grad is not None
            else torch.zeros_like(leaf)
        )
        distributed.all_reduce_(g)
        J = distributed.all_reduce_scalar(J_data)

        # Before the regularizer on purpose: the metric converts the
        # *physics* gradient from an integrated quantity into a density.
        # Tricky for SEM propagators.
        if metric:
            g = self._apply_gradient_metric(g)

        if include_reg and self.regularizer is not None:
            leaf_r = m.detach().clone().requires_grad_(True)
            with torch.enable_grad():
                J_r = self._reg_term(leaf_r)
            J_r.backward()
            J += float(J_r.detach())
            if leaf_r.grad is not None:
                g += leaf_r.grad

        if preconditioned and self.preconditioner is not None:
            g = self.precondition(g)
        return J, g

    def gradient(self, m: torch.Tensor, **kw: Any) -> torch.Tensor:
        """Sugar over :meth:`value_and_grad`."""
        return self.value_and_grad(m, **kw)[1]

    @staticmethod
    def _find_gradient_metric(op: Any, _depth: int = 0) -> torch.Tensor | None:
        """The model-side operator's gradient metric, if any.

        Looks through operator compositions: ``Problem(FiberCable @ F, ...)``
        is a supported shape (a DAS survey over any propagator), and the
        metric belongs to whatever touches the *model* — the inner factor
        ``B`` of ``CompositeOperator(A, B)``, whose domain is the
        composition's domain, so the weights line up with the gradient. An
        outer data-domain operator does not change the model-side
        parameterization and so does not affect the metric.

        ``hasattr`` is checked on the *class*: a ``getattr(op, name, None)``
        would swallow an ``AttributeError`` raised *inside* the property
        (``nn.Module`` raises it for missing buffers) and silently drop the
        correction.
        """
        if op is None or _depth > 8:
            return None
        if hasattr(type(op), "gradient_metric"):
            w = op.gradient_metric
            if w is not None:
                return w
        return Problem._find_gradient_metric(getattr(op, "B", None), _depth + 1)

    def _apply_gradient_metric(self, g: torch.Tensor) -> torch.Tensor:
        """Convert the data gradient to a kernel density, when the physics
        publishes a metric (see
        :attr:`swit.physics.base.BasePropagator.gradient_metric`).

        Deliberately *not* routed through :attr:`preconditioner`: that slot
        holds user heuristics, and a user-supplied preconditioner would
        otherwise displace an exact, non-optional correction.

        Skipped when :attr:`map` changes the parameterization's *shape* — a
        coarse basis (RBF, B-spline, DCT) has its own metric, which is not
        the physical one restricted to it. Pointwise maps (``Log``,
        ``Sigmoid``, ``Affine``) keep the model grid, so the per-cell
        density argument carries through unchanged and the metric applies.
        """
        w = self._find_gradient_metric(self.F)
        if w is None:
            return g
        if self.map is not None and (
            tuple(self.map.domain.shape) != tuple(self.map.range.shape)
        ):
            if not self._metric_skip_warned:
                self._metric_skip_warned = True
                runtime.logger.info(
                    "[%s] %s publishes a gradient metric, but map %s "
                    "reparameterizes onto a different space — metric "
                    "skipped (the basis defines its own).",
                    self.label,
                    type(self.F).__name__,
                    self.map.label,
                )
            return g
        return g * w.to(device=g.device, dtype=g.dtype)

    def precondition(self, g: torch.Tensor) -> torch.Tensor:
        """Apply the gradient transform ``g <- P(g)`` (identity when unset)."""
        if self.preconditioner is None:
            return g
        with torch.no_grad():
            out = self.preconditioner(g)
        return out.detach() if isinstance(out, torch.Tensor) else out

    def hvp(self, m: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        """Hessian-vector product via double backward.

        Serves TRN/PTRN's ``FLAG='HESS'`` path. Requires the physics
        backward to support ``create_graph`` (deepwave does); reduced
        across ranks; includes the regularizer term; never preconditioned.

        Notes
        -----
        Also never metric-scaled, while :meth:`value_and_grad` is. The
        Newton step is affine-invariant, so an exactly consistent pair
        would leave both untouched; feeding a metric-scaled gradient to an
        unscaled Hessian gives ``p = -H^-1 D g`` instead of ``-H^-1 g``.
        That remains a descent direction (``H^-1 D`` is similar to the SPD
        ``D^1/2 H^-1 D^1/2``), so it is Newton in a scaled metric rather
        than a broken direction — the same trade the ``ptrn`` path already
        makes with an explicit preconditioner. Pass ``metric=False`` to
        :meth:`value_and_grad` when reproducing an unscaled reference run.
        """
        leaf = m.detach().clone().requires_grad_(True)
        v = v.detach()
        hv = torch.zeros_like(leaf)
        for idxs in self._local_batches():
            with torch.enable_grad():
                m_phy = self._physical(leaf)
                J_b = self._batch_misfit(m_phy, idxs)
                (g_b,) = torch.autograd.grad(J_b, leaf, create_graph=True)
                gv = (g_b * v).sum()
            (hv_b,) = torch.autograd.grad(gv, leaf, retain_graph=False)
            hv += hv_b
        distributed.all_reduce_(hv)
        if self.regularizer is not None:
            with torch.enable_grad():
                leaf_r = m.detach().clone().requires_grad_(True)
                J_r = self._reg_term(leaf_r)
                (g_r,) = torch.autograd.grad(J_r, leaf_r, create_graph=True)
                gv_r = (g_r * v).sum()
            (hv_r,) = torch.autograd.grad(gv_r, leaf_r)
            hv += hv_r
        return hv

    # ------------------------------------------------------------------
    # Bayesian interface — tape managed by the caller
    # ------------------------------------------------------------------
    @property
    def prior_distribution(self) -> Distribution:
        """The prior (alias consumed by ``solver.bayes``)."""
        if self.prior is None:
            raise ValueError(
                f"[{self.label}] no prior set — pass prior=swit.problem."
                "priors.gaussian(space, ...) to the Problem, or set "
                "problem.prior.name (e.g. gaussian) in the YAML config"
            )
        return self.prior

    def log_likelihood(self, m: torch.Tensor) -> torch.Tensor:
        """Differentiable ``-sum(r**2) / (2 sigma**2)`` (globally reduced).

        The misfit is a *mean* over the ``N`` data samples; multiplying by
        ``N`` restores the sum so that ``sigma`` is the per-sample noise
        standard deviation in data units and this is a proper Gaussian
        log-density. Evaluates this rank's full shard in one tape. Under torchrun the
        *value* is all-reduced while the local graph carries only this
        rank's shard — the caller all-reduces parameter gradients
        (``solver.bayes`` installs the hook).
        """
        m_phy = self._physical(m)
        J = None
        for idxs in self._local_batches():
            J_b = self._batch_misfit(m_phy, idxs)
            J = J_b if J is None else J + J_b
        if J is None:
            J = (m * 0).sum()
        n_samples = math.prod(self.F.range.shape)
        loc = -J * n_samples / (2.0 * self.sigma**2)
        return distributed.AllReduceSum.apply(loc)

    def log_prior(self, m: torch.Tensor) -> torch.Tensor:
        """Prior log-density of the parameter vector."""
        return self.prior_distribution.log_prob(m)

    def log_prob(self, m: torch.Tensor) -> torch.Tensor:
        """Posterior potential ``log_lik + log_prior`` (a log density).

        Shard-additive under distribution: the prior enters inside the
        reduce scaled by ``1/world_size`` so a SUM gradient-reduce
        reconstructs each term exactly once.
        """
        w = distributed.world_size()
        prior_term = distributed.AllReduceSum.apply(self.log_prior(m) / w)
        return self.log_likelihood(m) + prior_term

    def sample_prior(self, sample_shape: torch.Size | tuple = ()) -> torch.Tensor:
        """Draw from the prior."""
        return self.prior_distribution.sample(torch.Size(sample_shape))

    # ------------------------------------------------------------------
    # QC
    # ------------------------------------------------------------------
    def residuals(
        self, m: torch.Tensor, shot_idxs: Sequence[int] | None = None
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """(d_syn, d_obs, residual) for QC — no tape, preprocessed sides."""
        if not self._waveform:
            idxs = None
        else:
            idxs = list(range(self.nsrc)) if shot_idxs is None else list(shot_idxs)
        d_syn = self.simulate(m, shot_idxs=idxs)
        d_obs = self._obs_batch(idxs)
        return d_syn, d_obs, d_syn - d_obs

    def misfit_map(
        self, m: torch.Tensor, shot_idxs: Sequence[int] | None = None
    ) -> torch.Tensor:
        """Per-trace misfit map ``(nsrc_sel, nrec)`` via the misfit's QC twin."""
        if not self._waveform:
            idxs = None
        else:
            idxs = list(range(self.nsrc)) if shot_idxs is None else list(shot_idxs)
        d_syn = self.simulate(m, shot_idxs=idxs)  # batched, preprocessed, no tape
        with torch.no_grad():
            return self.misfit_fn.trace_map(
                d_syn, self._obs_batch(idxs), mask=self._mask_batch(idxs)
            ).detach()

    def __repr__(self) -> str:
        parts = [f"F={self.F.label}", f"misfit={type(self.misfit_fn).__name__}"]
        if self.map is not None:
            parts.append(f"map={self.map.label}")
        if self.regularizer is not None:
            parts.append(f"reg={type(self.regularizer).__name__}*{self.reg_weight:g}")
        if self._waveform:
            parts.append(f"nsrc={self.nsrc}")
        return f"Problem({', '.join(parts)})"


class JointProblem(nn.Module):
    """Weighted sum of :class:`Problem` terms sharing one parameter vector.

    Use operator-level structure (``VStack``/``BlockDiagonal`` inside one
    ``Problem``) when a single misfit applies across stacked data; use
    ``JointProblem`` when parts need different misfits, weights,
    preprocessors, or observed datasets.

    Parameters
    ----------
    problems : sequence of Problem
        Component problems; parameter spaces must match.
    weights : sequence of float, optional
        Term weights (default all 1.0).
    label : str, optional
        Identifier used in messages and ``repr`` (default ``"joint"``).
    """

    def __init__(
        self,
        problems: Sequence[Problem],
        weights: Sequence[float] | None = None,
        *,
        label: str = "joint",
    ):
        super().__init__()
        problems = list(problems)
        if not problems:
            raise ValueError("JointProblem needs at least one Problem")
        p0 = problems[0]
        for p in problems[1:]:
            p0.parameter_space.check_space(p.parameter_space)
        self.problems = nn.ModuleList(problems)
        self.weights = (
            [1.0] * len(problems) if weights is None else [float(w) for w in weights]
        )
        if len(self.weights) != len(problems):
            raise ValueError(
                f"{len(self.weights)} weights for {len(problems)} problems"
            )
        self.label = label
        self._reg_scale = 1.0

    @property
    def parameter_space(self) -> VectorSpace:
        """Shared optimization-variable space."""
        return self.problems[0].parameter_space

    @property
    def model_space(self) -> VectorSpace:
        """Physical model space of the first component."""
        return self.problems[0].model_space

    @property
    def m0(self) -> torch.Tensor | None:
        """Initial model (first component's)."""
        return self.problems[0].m0

    @property
    def prior(self) -> Distribution | None:
        """Prior of the first component that has one (``None`` when unset)."""
        for p in self.problems:
            if p.prior is not None:
                return p.prior
        return None

    @property
    def prior_distribution(self) -> Distribution:
        """The prior (raises when no component defines one — same
        contract as :attr:`Problem.prior_distribution`)."""
        prior = self.prior
        if prior is None:
            raise ValueError(
                f"[{self.label}] no component defines a prior — pass "
                "prior=swit.problem.priors.gaussian(space, ...) to a "
                "component Problem"
            )
        return prior

    @property
    def regularizer(self) -> Any:
        """First component's regularizer (driver calibration hook)."""
        for p in self.problems:
            if p.regularizer is not None:
                return p.regularizer
        return None

    @property
    def reg_weight(self) -> float:
        """Common multiplier of the components' regularization weights.

        Setting it rescales every regularized component's ``reg_weight``
        by the same factor, so the driver's ``reg_target_ratio``
        calibration acts on the whole weighted sum (component weights and
        every regularizer included) and the relative strengths are kept.
        """
        return self._reg_scale

    @reg_weight.setter
    def reg_weight(self, value: float) -> None:
        factor = float(value) / self._reg_scale
        for p in self.problems:
            if p.regularizer is not None:
                p.reg_weight *= factor
        self._reg_scale = float(value)

    def _reg_term(self, m: torch.Tensor) -> torch.Tensor:
        """Weighted sum of the component regularization terms."""
        terms = [
            w * p._reg_term(m)
            for w, p in zip(self.weights, self.problems, strict=True)
            if p.regularizer is not None
        ]
        return sum(terms[1:], terms[0]) if terms else torch.zeros((), device=m.device)

    @property
    def preconditioner(self) -> Any:
        """First component's preconditioner (or None)."""
        for p in self.problems:
            if p.preconditioner is not None:
                return p.preconditioner
        return None

    @preconditioner.setter
    def preconditioner(self, value: Any) -> None:
        self.problems[0].preconditioner = value

    def precondition(self, g: torch.Tensor) -> torch.Tensor:
        """Apply the (first defined) gradient transform ``g <- P(g)``."""
        for p in self.problems:
            if p.preconditioner is not None:
                return p.precondition(g)
        return g

    def value(self, m: torch.Tensor, **kw: Any) -> float:
        """Weighted sum of component objectives (no tape)."""
        return math.fsum(
            w * p.value(m, **kw)
            for w, p in zip(self.weights, self.problems, strict=True)
        )

    def value_and_grad(
        self, m: torch.Tensor, *, preconditioned: bool = True, **kw: Any
    ) -> tuple[float, torch.Tensor]:
        """Weighted sum of component ``(J, g)``.

        Components are evaluated *unpreconditioned* and their gradients
        summed; the joint preconditioner (the first component that defines
        one, via :meth:`precondition`) is then applied once to the total
        when ``preconditioned``. So a direct call and the solver driver's
        ``preconditioned=False`` + explicit :meth:`precondition` agree, and
        the preconditioner acts on the joint gradient rather than
        per-component.
        """
        J_total = 0.0
        g_total = torch.zeros_like(m)
        for w, p in zip(self.weights, self.problems, strict=True):
            J, g = p.value_and_grad(m, preconditioned=False, **kw)
            J_total += w * J
            g_total += w * g
        if preconditioned:
            g_total = self.precondition(g_total)
        return J_total, g_total

    def gradient(self, m: torch.Tensor, **kw: Any) -> torch.Tensor:
        """Sugar over :meth:`value_and_grad`."""
        return self.value_and_grad(m, **kw)[1]

    def hvp(self, m: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        """Weighted sum of component Hessian-vector products."""
        out = torch.zeros_like(m)
        for w, p in zip(self.weights, self.problems, strict=True):
            out += w * p.hvp(m, v)
        return out

    def log_likelihood(self, m: torch.Tensor) -> torch.Tensor:
        """Weighted sum of component log-likelihoods."""
        out = None
        for w, p in zip(self.weights, self.problems, strict=True):
            term = w * p.log_likelihood(m)
            out = term if out is None else out + term
        return out

    def log_prior(self, m: torch.Tensor) -> torch.Tensor:
        """Prior log-density (first component's prior)."""
        prior = self.prior
        if prior is None:
            raise ValueError(f"[{self.label}] no component defines a prior")
        return prior.log_prob(m)

    def log_prob(self, m: torch.Tensor) -> torch.Tensor:
        """Joint potential: weighted likelihoods + one prior.

        The prior rides its own value-reduce scaled by ``1/world_size`` so
        both the reduced value and a SUM gradient-reduce count it once.
        """
        w = distributed.world_size()
        prior_term = distributed.AllReduceSum.apply(self.log_prior(m) / w)
        return self.log_likelihood(m) + prior_term

    def simulate(self, m: torch.Tensor, **kw: Any) -> list[torch.Tensor]:
        """Component-wise synthetic data (no tape)."""
        return [p.simulate(m, **kw) for p in self.problems]

    def residuals(
        self, m: torch.Tensor, **kw: Any
    ) -> list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
        """Per-component ``(d_syn, d_obs, residual)`` QC triples (no tape)."""
        return [p.residuals(m, **kw) for p in self.problems]

    def misfit_map(self, m: torch.Tensor, **kw: Any) -> list[torch.Tensor]:
        """Per-component per-trace misfit maps (QC, no tape)."""
        return [p.misfit_map(m, **kw) for p in self.problems]

    def sample_prior(self, sample_shape: torch.Size | tuple = ()) -> torch.Tensor:
        """Draw from the joint prior (first component that defines one)."""
        return self.prior_distribution.sample(torch.Size(sample_shape))

    def clear_cache(self) -> None:
        """Drop every component's observed-data cache."""
        for p in self.problems:
            p.clear_cache()

    def __repr__(self) -> str:
        inner = ", ".join(
            f"{w:g}*{p.label}" for w, p in zip(self.weights, self.problems, strict=True)
        )
        return f"JointProblem([{inner}])"
