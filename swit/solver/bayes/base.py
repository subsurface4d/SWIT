"""Shared machinery for the Bayesian stack.

Contents: the :class:`InferenceStrategy` ABC that every sampler/VI/SVGD
strategy implements, plus the helpers they share — lazy Pyro import
(:func:`_pyro`), tempering (:func:`_tempering_scale`), initialization from
``problem.m0``, flat<->structured bridging, per-chain seeding, the Pyro
generative-model builder (:func:`_pyro_model`), the distributed-aware
potential (:func:`_distributed_potential`), the torch->Pyro distribution
bridge (:func:`_as_pyro_distribution` — problem priors are plain
``torch.distributions`` and are wrapped here before they reach
``pyro.sample``), and the unconsumed-option warning
(:func:`_warn_unconsumed_extras`).

Problem contract
----------------
Strategies consume a duck-typed ``Problem`` through exactly these members:
``log_prob(m)`` (differentiable scalar log-posterior, sigma-scaled),
``log_prior(m)``, ``log_likelihood(m)`` (falls back to
``log_prob - log_prior`` when absent), ``sample_prior()``, ``m0`` (initial
model tensor), ``model_space`` (a :class:`swit.core.spaces.VectorSpace`),
and ``prior`` (a ``torch.distributions.Distribution``; the spelling
``prior_distribution`` is also accepted).

Distributed execution
---------------------
Under ``torchrun``, every rank evaluates its own shot shard inside
``problem.log_prob`` and the *value* is already SUM-all-reduced by
``swit.core.distributed.AllReduceSum``; gradients are all-reduced by the
hook installed in :func:`_distributed_potential`. Every rank therefore
steps the identical chain on the identical reduced potential — chains run
*sequentially*, and per-chain seeds must not vary with rank.
"""

from __future__ import annotations

import copy
import functools
import random
from abc import ABC, abstractmethod
from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, Any, ClassVar

import numpy as np
import torch

from swit.core import distributed, runtime

if TYPE_CHECKING:
    from swit.solver.bayes.posterior import Posterior

__all__ = ["InferenceStrategy"]

_PYRO_HINT = (
    "Bayesian inference requires the optional dependency 'pyro-ppl'. "
    "Install it with: pip install pyro-ppl arviz"
)


# ---------------------------------------------------------------------------
# Optional-dependency policy: Pyro loads on first use only.
# ---------------------------------------------------------------------------
def _pyro() -> Any:
    """Import and return the ``pyro`` module lazily.

    Returns
    -------
    module
        The imported ``pyro`` package (``pyro.poutine`` is available as an
        attribute after import).

    Raises
    ------
    ImportError
        If pyro-ppl is not installed (``pip install pyro-ppl arviz``).
    """
    try:
        import pyro
    except ImportError as exc:  # pragma: no cover - environment-dependent
        raise ImportError(_PYRO_HINT) from exc
    return pyro


#: cache of dynamically created torch-class + TorchDistributionMixin types.
_PYRO_WRAPPER_CACHE: dict[type, type] = {}


def _as_pyro_distribution(dist: Any) -> Any:
    """Bridge a plain ``torch.distributions`` object into Pyro.

    The prior factories in :mod:`swit.problem.priors` return plain torch
    distributions (that module stays torch-only). Pyro's machinery
    (``pyro.sample``, autoguides, ``RandomWalkKernel``) requires
    ``TorchDistributionMixin`` — it provides ``event_dim``, ``__call__``,
    and shape utilities. This helper rebinds a shallow copy of ``dist``
    to a dynamically created subclass mixing in
    ``TorchDistributionMixin`` (cached per torch class); instances that
    already carry the mixin are returned unchanged.
    """
    from pyro.distributions.torch_distribution import TorchDistributionMixin

    if isinstance(dist, TorchDistributionMixin):
        return dist
    cls = type(dist)
    wrapped = _PYRO_WRAPPER_CACHE.get(cls)
    if wrapped is None:
        wrapped = type(cls.__name__, (cls, TorchDistributionMixin), {})
        _PYRO_WRAPPER_CACHE[cls] = wrapped
    clone = copy.copy(dist)
    clone.__class__ = wrapped
    return clone


def _warn_unconsumed_extras(
    extra: dict[str, Any], consumed: Sequence[str], path: str
) -> None:
    """Warn about extra options an execution path silently ignores.

    Unknown keyword arguments are folded into ``options["extra"]`` by
    :meth:`InferenceStrategy._merged`; Pyro-backed paths pass them through
    to the kernel/guide constructor, but the torch-only fallback MH path
    consumes none of them — a typo like
    ``target_accept=0.9`` would vanish silently. Logs one WARNING naming
    the ignored keys; never raises.
    """
    ignored = sorted(k for k in extra if k not in consumed)
    if ignored:
        runtime.logger.warning(
            "bayes.%s: ignoring unsupported option(s) %s — this "
            "execution path does not consume them (check for typos)",
            path,
            ", ".join(ignored),
        )


def _seed_everything(seed: int) -> None:
    """Seed torch/numpy/random for one chain (rank-independent).

    Uses :func:`swit.core.runtime.set_seed`, which covers every RNG Pyro
    draws from (Pyro uses the torch global RNG). Under ``torchrun`` the
    same seed is set on every rank so all ranks step the identical
    chain; do not mix the rank into the seed.
    """
    runtime.set_seed(int(seed))


def _progress_bar(iterable: Any, desc: str, enabled: bool = True) -> Any:
    """Wrap ``iterable`` in a tqdm progress bar on rank 0.

    Returns the iterable unchanged when ``enabled`` is False, on
    non-main ranks, or when tqdm is unavailable. Callers can feed live
    diagnostics via ``set_postfix`` when present:
    ``getattr(bar, "set_postfix", None)``.
    """
    if not enabled or not distributed.is_main():
        return iterable
    try:  # tqdm ships with pyro; guard anyway for pyro-less installs
        from tqdm.auto import tqdm
    except ImportError:  # pragma: no cover
        return iterable
    return tqdm(iterable, desc=desc)


def _restore_rng_state(run: Callable[..., Any]) -> Callable[..., Any]:
    """Wrap ``InferenceStrategy.run`` to leave the global RNGs untouched.

    Strategies reseed the process per chain (:func:`_seed_everything`,
    e.g. ``seed + chain``), which would otherwise leave the whole process
    at the *last chain's* seed after sampling. This wrapper snapshots the
    torch/numpy/random generator states before ``run`` and restores them
    afterwards; when the runtime had a user seed, ``runtime.set_seed`` is
    reapplied first so ``runtime.get_seed()`` (and manifests written
    later) report the user's seed again, then the exact pre-sampling
    stream positions are restored on top.
    """
    if getattr(run, "_swit_restores_rng", False):
        return run

    @functools.wraps(run)
    def wrapper(self: Any, *args: Any, **kwargs: Any) -> Any:
        entry_seed = runtime.get_seed()
        torch_state = torch.get_rng_state()
        numpy_state = np.random.get_state()
        random_state = random.getstate()
        try:
            return run(self, *args, **kwargs)
        finally:
            if entry_seed is not None:
                runtime.set_seed(entry_seed)
            torch.set_rng_state(torch_state)
            np.random.set_state(numpy_state)
            random.setstate(random_state)

    wrapper._swit_restores_rng = True  # type: ignore[attr-defined]
    return wrapper


# ---------------------------------------------------------------------------
# Tempering (`poutine.scale`; calibration lives in the stage driver)
# ---------------------------------------------------------------------------
def _tempering_scale(
    temperature: float | None = None, beta: float | None = None
) -> float:
    r"""Resolve the tempering options into a log-density scale.

    The tempered posterior is $p_T(m|d) \propto (p(d|m)\,p(m))^{\beta}$
    with $\beta = 1/T$; both prior and likelihood are scaled
    (``poutine.scale`` over the whole trace). Objective-scale
    *calibration* — deriving an effective temperature from the initial
    objective value, ``T_eff = T * J_init`` — is applied by the stage
    driver, not by this module.

    Parameters
    ----------
    temperature : float, optional
        Thermodynamic temperature ``T > 0``; ``T > 1`` flattens the
        posterior. Mutually exclusive with ``beta``.
    beta : float, optional
        Inverse temperature ``beta > 0`` applied directly.

    Returns
    -------
    float
        The multiplicative scale on the log density (1.0 by default).

    Raises
    ------
    ValueError
        If both options are given, or the value is not positive.
    """
    if temperature is not None and beta is not None:
        raise ValueError("pass either temperature= or beta=, not both")
    if beta is not None:
        scale = float(beta)
    elif temperature is not None:
        if temperature <= 0:
            raise ValueError(f"temperature must be > 0, got {temperature}")
        scale = 1.0 / float(temperature)
    else:
        scale = 1.0
    if scale <= 0:
        raise ValueError(f"tempering scale must be > 0, got {scale}")
    return scale


# ---------------------------------------------------------------------------
# Problem-contract accessors (duck-typed)
# ---------------------------------------------------------------------------
def _sampling_space(problem: Any) -> Any:
    """The space sampling happens in.

    The parameter space when the problem carries a map (samples are
    coefficients), else the physical model space.
    """
    space = getattr(problem, "parameter_space", None)
    return space if space is not None else problem.model_space


def _initial_model(problem: Any, init: torch.Tensor | None = None) -> torch.Tensor:
    """Initial model for chains/guides/particles: ``init`` or ``problem.m0``.

    Returns a detached clone shaped like the sampling space.
    """
    m = problem.m0 if init is None else init
    if m is None:
        raise ValueError(
            "no initial model: pass init=... or construct the Problem with "
            "an initial model so problem.m0 is set"
        )
    m = torch.as_tensor(m).detach().clone()
    shape = tuple(_sampling_space(problem).shape)
    if tuple(m.shape) != shape:
        m = m.reshape(shape)
    return m


def _prior_distribution(problem: Any) -> Any:
    """The problem's prior as a ``torch.distributions.Distribution``.

    Accepts the attribute spellings ``problem.prior`` and
    ``problem.prior_distribution``.

    Raises
    ------
    ValueError
        If the problem defines no prior — Bayesian inference needs one.
    """
    for name in ("prior", "prior_distribution"):
        prior = getattr(problem, name, None)
        if prior is not None:
            return prior
    raise ValueError(
        "problem has no prior distribution (checked .prior and "
        ".prior_distribution); build one with swit.problem.priors and pass "
        "it to the Problem — Bayesian inference requires a proper prior"
    )


def _log_likelihood(problem: Any, m: torch.Tensor) -> torch.Tensor:
    """Differentiable log-likelihood ``log p(d|m)`` (sigma-scaled).

    Uses ``problem.log_likelihood`` when available, otherwise the identity
    ``log_prob(m) - log_prior(m)``.

    Under ``torchrun`` the fallback must be *shard-additive*: this
    expression sits on the likelihood branch behind
    :class:`_GradAllReduce`, whose backward SUM-reduces the branch
    gradient across ranks. ``log_prob`` pre-scales its internal prior
    term by ``1/world_size`` (shard-additive by contract), so the
    subtracted prior is split the same way — ``1/w`` differentiable plus
    the remaining ``(1 - 1/w)`` share detached. The value equals
    ``log_prob - log_prior`` exactly, while the per-rank branch gradient
    sums across ranks to the pure data gradient (a plain full-weight
    subtraction would instead leave ``(2 - w)`` copies of the prior
    gradient after Pyro's unreduced prior site is added — zero at
    ``w = 2``, sign-flipped beyond).
    """
    fn = getattr(problem, "log_likelihood", None)
    if callable(fn):
        return fn(m)
    prior = problem.log_prior(m)
    w = distributed.world_size()
    if w == 1:
        return problem.log_prob(m) - prior
    return problem.log_prob(m) - prior / w - ((1.0 - 1.0 / w) * prior).detach()


def _unconstrained(prior: Any, value: torch.Tensor) -> torch.Tensor:
    """Map a model tensor to the prior's unconstrained space.

    Pyro's MCMC/SVGD machinery operates in unconstrained coordinates;
    initial values must be transformed with the inverse of
    ``biject_to(prior.support)``. Identity for unbounded priors
    (Normal/Laplace) or when the prior exposes no ``support``.
    """
    support = getattr(prior, "support", None)
    if support is None:
        return value
    from torch.distributions import biject_to

    return biject_to(support).inv(value)


class _GradAllReduce(torch.autograd.Function):
    """Identity forward; backward SUM-all-reduces the gradient.

    Inserted on the *likelihood branch* of the Pyro model: the data term
    inside ``problem.log_likelihood`` is evaluated on this rank's shot
    shard (value already globally reduced by ``AllReduceSum``), so its
    local input-gradient sums across ranks to the global one. The prior
    term is computed identically on every rank by Pyro and must *not* be
    reduced — hence the node wraps only the tensor entering the
    likelihood, not the sample site itself.
    """

    @staticmethod
    def forward(ctx: Any, x: torch.Tensor) -> torch.Tensor:
        return x

    @staticmethod
    def backward(ctx: Any, grad: torch.Tensor) -> torch.Tensor:
        reduced = grad.clone()
        distributed.all_reduce_(reduced)
        return reduced


# ---------------------------------------------------------------------------
# Pyro generative model
# ---------------------------------------------------------------------------
def _pyro_model(
    problem: Any,
    *,
    temperature: float | None = None,
    beta: float | None = None,
) -> Callable[[], None]:
    """Build the parameter-free Pyro model for ``problem``.

    The model is ``m ~ prior; factor(log p(d|m))`` with the whole trace
    scaled by the tempering factor (``poutine.scale``). The single
    latent site is named ``"m"``. The problem's prior is a plain
    ``torch.distributions`` object and is bridged into Pyro here
    (:func:`_as_pyro_distribution`) — the problem layer never imports
    Pyro.

    When the model runs under a vectorizing plate (Pyro SVGD), the sampled
    ``m`` carries extra leading batch dimensions; the likelihood is then
    evaluated *sequentially* per particle — wave physics does not batch
    over models.

    Under torchrun, the tensor entering the likelihood is wrapped in
    :class:`_GradAllReduce` so the shard-local data gradient is summed
    across ranks on backward, while the Pyro-computed prior gradient
    (identical on every rank) is left alone — SVI/SVGD updates then stay
    rank-synchronized. Single-process runs skip the node entirely.

    Parameters
    ----------
    problem : Problem
        Provides the prior distribution and the log-likelihood.
    temperature, beta : float, optional
        Tempering (see :func:`_tempering_scale`).

    Returns
    -------
    callable
        A no-argument Pyro model function.
    """
    pyro = _pyro()
    scale = _tempering_scale(temperature, beta)
    prior = _as_pyro_distribution(_prior_distribution(problem))
    space_ndim = len(tuple(_sampling_space(problem).shape))
    shape = tuple(_sampling_space(problem).shape)
    batch_ndim = len(getattr(prior, "batch_shape", ()))

    def model() -> None:
        with pyro.poutine.scale(scale=scale):
            m = pyro.sample("m", prior)
            if distributed.is_available():
                # Reduce only the likelihood-branch gradient (see
                # _GradAllReduce); the trace keeps the raw site value, so
                # the prior term is untouched.
                m = _GradAllReduce.apply(m)
            if m.dim() == space_ndim:
                ll = _log_likelihood(problem, m)
            else:
                # Vectorized plate (SVGD): leading particle dims. Evaluate
                # the physics one particle at a time and align the factor
                # with the plate dim at -(batch_ndim + 1).
                lead = m.shape[: m.dim() - space_ndim]
                flat = m.reshape(-1, *shape)
                ll = torch.stack([_log_likelihood(problem, mi) for mi in flat])
                ll = ll.reshape(*lead, *([1] * batch_ndim))
            pyro.factor("likelihood", ll, has_rsample=True)

    return model


# ---------------------------------------------------------------------------
# Distributed-aware potential
# ---------------------------------------------------------------------------
def _install_grad_allreduce(m: torch.Tensor) -> None:
    """Install a backward hook that SUM-all-reduces ``m``'s gradient.

    Idempotent per tensor (guarded by an attribute), and a no-op outside
    ``torch.distributed`` runs or when ``m`` does not require grad.
    """
    if not distributed.is_available() or not m.requires_grad:
        return
    if getattr(m, "_swit_grad_allreduce", False):
        return

    def _hook(grad: torch.Tensor) -> torch.Tensor:
        reduced = grad.clone()
        distributed.all_reduce_(reduced)
        return reduced

    m.register_hook(_hook)
    m._swit_grad_allreduce = True  # idempotency sentinel (own attribute)


def _distributed_potential(
    problem: Any,
    *,
    temperature: float | None = None,
    beta: float | None = None,
) -> Callable[[dict[str, torch.Tensor]], torch.Tensor]:
    """Potential function on the flat site ``"m"``, torchrun-correct.

    Returns ``potential(params) = -scale * problem.log_prob(m)`` where
    ``params["m"]`` is the *flat* model vector and ``m`` is its structured
    view in the sampling space. Precisely:

    (a) the potential *value* needs no handling here — ``Problem.log_prob``
        evaluates this rank's shot shard and SUM-all-reduces the scalar via
        ``swit.core.distributed.AllReduceSum``, so every rank sees the
        global log-posterior;
    (b) the potential *gradient* is reduced by the backward hook installed
        on the flat site (:func:`_install_grad_allreduce`): each rank
        backpropagates only its own shard's subgraph (``AllReduceSum``'s
        backward is the identity) and the hook SUM-all-reduces ``m.grad``
        the moment autograd produces it.

    Every rank therefore integrates the identical Hamiltonian trajectory /
    MH walk; consequently multiple chains run *sequentially* under
    torchrun — all ranks serve one chain's gradient at a time.

    Contract note (binding on ``Problem.log_prob``): because the hook
    SUM-reduces the *entire* ``m`` gradient, every term of ``log_prob``
    must be *shard-additive* — terms evaluated identically on all ranks
    (the prior; any regularization folded into it) must be pre-scaled by
    ``1/world_size`` inside ``log_prob`` so that the sum over ranks
    reconstructs them exactly once, mirroring how the deterministic path
    adds the regularizer to the reduced data term. The data term is
    naturally shard-additive. (The model-based paths do not need this:
    they reduce only the likelihood branch, see :class:`_GradAllReduce`.)

    The hook is installed only when the incoming tensor requires grad
    (Pyro's ``potential_grad`` enables grad before differentiating);
    energy-only evaluations skip it.

    Parameters
    ----------
    problem : Problem
        Provides ``log_prob`` (differentiable, sigma-scaled) and
        ``model_space``.
    temperature, beta : float, optional
        Tempering (see :func:`_tempering_scale`); scales prior and
        likelihood together, matching the model-based path.

    Returns
    -------
    callable
        ``potential(params: dict[str, Tensor]) -> Tensor`` for
        ``pyro.infer.mcmc`` kernels (``potential_fn=...``).
    """
    scale = _tempering_scale(temperature, beta)
    shape = tuple(_sampling_space(problem).shape)

    def potential_fn(params: dict[str, torch.Tensor]) -> torch.Tensor:
        m_flat = params["m"]
        _install_grad_allreduce(m_flat)
        m = m_flat.reshape(shape)
        return -scale * problem.log_prob(m)

    return potential_fn


# ---------------------------------------------------------------------------
# Strategy ABC
# ---------------------------------------------------------------------------
class InferenceStrategy(ABC):
    """Abstract base for Bayesian inference strategies.

    Concrete strategies (:class:`~swit.solver.bayes.mcmc.NUTSStrategy`,
    :class:`~swit.solver.bayes.vi.SVIStrategy`,
    :class:`~swit.solver.bayes.svgd.SVGDStrategy`, ...) are configured at
    construction and executed with :meth:`run`, returning a
    :class:`~swit.solver.bayes.posterior.Posterior`. The thin entry points
    ``swit.solver.bayes.sample/fit/svgd`` construct and run them.

    Attributes
    ----------
    kind : str
        Posterior kind produced: ``"mcmc"``, ``"vi"``, or ``"svgd"``.
    options : dict
        Constructor options; :meth:`run` keyword arguments override them
        per call (unknown keys are folded into ``options["extra"]``, the
        kernel/guide passthrough bucket; execution paths that consume no
        extras warn about leftovers via
        :func:`_warn_unconsumed_extras`).
    """

    kind: ClassVar[str] = "mcmc"

    def __init_subclass__(cls, **kwargs: Any) -> None:
        """Auto-wrap every concrete ``run`` with the RNG-state guard.

        Per-chain seeding must not leak: after :meth:`run` returns, the
        process-global RNG state (and ``runtime.get_seed()``) is exactly
        what it was before sampling (see :func:`_restore_rng_state`).
        """
        super().__init_subclass__(**kwargs)
        run = cls.__dict__.get("run")
        if run is not None:
            cls.run = _restore_rng_state(run)  # type: ignore[method-assign]

    def __init__(self, **options: Any) -> None:
        options.setdefault("extra", {})
        self.options: dict[str, Any] = options

    def _merged(self, opts: dict[str, Any]) -> dict[str, Any]:
        """Constructor options overridden by per-call ``opts``."""
        cfg = dict(self.options)
        cfg["extra"] = dict(cfg.get("extra", {}))
        for key, value in opts.items():
            if key in cfg and key != "extra":
                cfg[key] = value
            else:
                cfg["extra"][key] = value
        return cfg

    @abstractmethod
    def run(
        self, problem: Any, init: torch.Tensor | None = None, **opts: Any
    ) -> Posterior:
        """Execute inference on ``problem`` and return the output.

        Parameters
        ----------
        problem : Problem
            The assembled inverse problem (contract in the module notes).
        init : torch.Tensor, optional
            Initial model; defaults to ``problem.m0``.
        **opts
            Per-call overrides of the constructor options.

        Returns
        -------
        Posterior
            Standardized output: samples, metadata, model space.
        """
