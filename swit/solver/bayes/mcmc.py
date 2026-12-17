"""MCMC strategies on ``pyro.infer.mcmc``.

Contents: :class:`NUTSStrategy` (default), :class:`HMCStrategy`, and
:class:`RWMHStrategy`. NUTS/HMC drive Pyro kernels through a *potential
function* on the flat site ``"m"`` (:func:`~swit.solver.bayes.base.
_distributed_potential`), so the same code is torchrun-correct;
random-walk MH is gradient-free and uses Pyro's model-based
``RandomWalkKernel`` when available, else a small documented MH loop.

Multi-chain policy
------------------
Chains always run **sequentially in-process** (a Python loop of
single-chain ``MCMC`` runners with per-chain seeds), never through Pyro's
``num_chains > 1`` multiprocessing:

- forking workers is hazardous with initialized CUDA contexts, and the
  physics state (deepwave modules, ``ShotStore`` handles) does not migrate
  across processes;
- under ``torchrun`` every rank must execute the identical chain sequence
  so the collective all-reduces inside ``Problem.log_prob`` line up —
  chain-parallelism is the *single-process* alternative, never combined
  with distributed sharding.

Coordinates: the potential-based kernels (NUTS/HMC) sample directly in
model space with no reparameterization; with bounded priors the chain
relies on rejection at the support boundary — prefer smooth/unbounded
priors. The model-based RWMH path samples in Pyro's unconstrained
space and returns constrained values.

All strategies accept ``thin`` (keep every thin-th post-warmup draw —
bounds resident memory at ``chains x draws//thin x model``);
:class:`RWMHStrategy` additionally accepts ``init_jitter`` to spread
chain starting points (r-hat is structurally optimistic when every
chain starts at ``m0``).
"""

from __future__ import annotations

import math
from typing import Any, ClassVar

import torch

from swit.core import distributed, runtime
from swit.solver.bayes.base import (
    InferenceStrategy,
    _distributed_potential,
    _initial_model,
    _prior_distribution,
    _progress_bar,
    _pyro,
    _pyro_model,
    _sampling_space,
    _seed_everything,
    _unconstrained,
    _warn_unconsumed_extras,
)
from swit.solver.bayes.posterior import Posterior

__all__ = ["HMCStrategy", "NUTSStrategy", "RWMHStrategy"]


def _pyro_mcmc() -> Any:
    """Return the ``pyro.infer.mcmc`` module (lazy; actionable error)."""
    _pyro()
    import pyro.infer.mcmc as mcmc_module

    return mcmc_module


def _chain_stats(runner: Any) -> dict[str, Any]:
    """Scalar acceptance/divergence statistics for one finished chain.

    ``mean_accept_prob`` is derived from the runner's diagnostics, which
    Pyro captures from the kernel *before* ``kernel.cleanup()`` resets
    its counters — reading a kernel attribute after ``run()`` returns
    always yields 0.0.
    """
    stats: dict[str, Any] = {}
    try:
        diagnostics = runner.diagnostics()
    except Exception:  # pragma: no cover - pyro-version dependent
        return stats
    for key, value in diagnostics.items():
        if isinstance(value, int | float | str):
            stats[key] = value
        elif isinstance(value, dict):
            inner: dict[str, Any] = {}
            for k, v in value.items():
                if isinstance(v, int | float | str):
                    inner[k] = v
                elif isinstance(v, list | tuple):
                    inner[k] = len(v)  # e.g. divergence iteration lists
            if inner:
                stats[key] = inner
    accept = stats.get("acceptance rate")
    if isinstance(accept, dict):  # single-chain runners: {"chain 0": p}
        values = [v for v in accept.values() if isinstance(v, int | float)]
        if values:
            stats["mean_accept_prob"] = float(sum(values) / len(values))
    return stats


def _init_aware_rw_kernel(
    kernel_cls: type,
    model: Any,
    init_params: dict[str, torch.Tensor],
    options: dict[str, Any],
) -> Any:
    """Build a ``RandomWalkKernel`` that honors our initial parameters.

    Pyro wart (verified against pyro 1.9): ``MCMC(initial_params=...)``
    assigns ``kernel.initial_params`` *before* ``kernel.setup()``, and
    ``RandomWalkKernel.setup`` unconditionally overwrites them with
    ``initialize_model``'s init strategy — silently discarding the user's
    initialization (HMC/NUTS honor it; RandomWalkKernel does not). This
    thin subclass reinstates ``init_params`` (unconstrained space) after
    ``setup`` and recomputes the cached initial energy.
    """

    class _InitRandomWalkKernel(kernel_cls):  # type: ignore[misc,valid-type]
        def setup(self, warmup_steps: int, *args: Any, **kwargs: Any) -> None:
            super().setup(warmup_steps, *args, **kwargs)
            self._initial_params = {
                k: v.detach().clone() for k, v in init_params.items()
            }
            self._energy_last = self.potential_fn(self._initial_params)

    return _InitRandomWalkKernel(model, **options)


def _validated_thin(cfg: dict[str, Any]) -> int:
    """The ``thin`` option as a validated positive integer."""
    thin = int(cfg["thin"])
    if thin < 1:
        raise ValueError(f"thin must be >= 1, got {thin}")
    return thin


def _hmc_kwargs(cfg: dict[str, Any]) -> dict[str, Any]:
    """Common NUTS/HMC kernel keywords from a merged config."""
    mass = cfg["mass_matrix"]
    if mass not in (None, "diag", "dense"):
        raise ValueError(f'mass_matrix must be "diag", "dense", or None, got {mass!r}')
    kwargs: dict[str, Any] = {
        "step_size": float(cfg["step_size"]),
        "adapt_step_size": bool(cfg["adapt_step_size"]),
        "adapt_mass_matrix": mass is not None,
        "full_mass": mass == "dense",
        "target_accept_prob": float(cfg["target_accept_prob"]),
    }
    kwargs.update(cfg["extra"])
    return kwargs


class _PotentialMCMC(InferenceStrategy):
    """Shared runner for potential-function kernels (NUTS/HMC).

    Subclasses set :attr:`method` and implement :meth:`_kernel`.
    """

    kind: ClassVar[str] = "mcmc"
    method: ClassVar[str] = ""

    def __init__(
        self,
        *,
        chains: int = 4,
        warmup: int = 500,
        draws: int = 1000,
        thin: int = 1,
        seed: int = 0,
        step_size: float = 1.0,
        adapt_step_size: bool = True,
        mass_matrix: str | None = "diag",
        target_accept_prob: float = 0.8,
        temperature: float | None = None,
        beta: float | None = None,
        progress: bool = True,
        **kernel_options: Any,
    ) -> None:
        super().__init__(
            chains=chains,
            warmup=warmup,
            draws=draws,
            thin=thin,
            seed=seed,
            step_size=step_size,
            adapt_step_size=adapt_step_size,
            mass_matrix=mass_matrix,
            target_accept_prob=target_accept_prob,
            temperature=temperature,
            beta=beta,
            progress=progress,
            extra=dict(kernel_options),
        )

    def _kernel(self, mc: Any, potential_fn: Any, cfg: dict[str, Any]) -> Any:
        raise NotImplementedError

    def run(
        self, problem: Any, init: torch.Tensor | None = None, **opts: Any
    ) -> Posterior:
        """Sample the posterior; see :class:`InferenceStrategy.run`."""
        cfg = self._merged(opts)
        mc = _pyro_mcmc()
        shape = tuple(_sampling_space(problem).shape)
        m0_flat = _initial_model(problem, init).reshape(-1)
        potential_fn = _distributed_potential(
            problem, temperature=cfg["temperature"], beta=cfg["beta"]
        )
        chains = int(cfg["chains"])
        warmup = int(cfg["warmup"])
        draws = int(cfg["draws"])
        thin = _validated_thin(cfg)
        kept = draws // thin
        show = bool(cfg["progress"]) and distributed.is_main()

        per_chain: list[torch.Tensor] = []
        chain_stats: list[dict[str, Any]] = []
        seeds: list[int] = []
        for chain in range(chains):
            chain_seed = int(cfg["seed"]) + chain
            seeds.append(chain_seed)
            _seed_everything(chain_seed)
            kernel = self._kernel(mc, potential_fn, cfg)
            runner = mc.MCMC(
                kernel,
                num_samples=draws,
                warmup_steps=warmup,
                num_chains=1,  # sequential chains — see module notes
                initial_params={"m": m0_flat.clone()},
                disable_progbar=not show,
            )
            if distributed.is_main():
                # Announce with print so the chain context is always
                # visible above Pyro's progress bar.
                print(
                    f"bayes.{self.method}: chain {chain + 1}/{chains} "
                    f"(seed={chain_seed}, warmup={warmup}, draws={draws})",
                    flush=True,
                )
            runner.run()
            samples = runner.get_samples()["m"].detach().cpu()
            samples = samples.reshape(draws, *shape)[thin - 1 :: thin]
            per_chain.append(samples)
            chain_stats.append(_chain_stats(runner))

        metadata = {
            "method": self.method,
            "chains": chains,
            "warmup": warmup,
            "draws": draws,
            "thin": thin,
            "draws_stored": kept,
            "seed": int(cfg["seed"]),
            "chain_seeds": seeds,
            "temperature": cfg["temperature"],
            "beta": cfg["beta"],
            "options": {
                "step_size": cfg["step_size"],
                "adapt_step_size": cfg["adapt_step_size"],
                "mass_matrix": cfg["mass_matrix"],
                "target_accept_prob": cfg["target_accept_prob"],
                **cfg["extra"],
            },
            "chain_stats": chain_stats,
            "runtime": runtime.get_state(),
        }
        return Posterior(
            samples=torch.stack(per_chain),
            kind="mcmc",
            model_space=_sampling_space(problem),
            metadata=metadata,
        )


class NUTSStrategy(_PotentialMCMC):
    """No-U-Turn sampler (adaptive HMC) — the default MCMC method.

    Runs ``pyro.infer.mcmc.NUTS`` through the distributed-aware potential
    on the flat site ``"m"``; chains are sequential with per-chain
    seeds (module notes).

    Parameters
    ----------
    chains, warmup, draws : int, optional
        Chain count (default 4), warmup steps (500), post-warmup
        iterations (1000).
    thin : int, optional
        Keep every ``thin``-th post-warmup draw (default 1 = keep all);
        the stored sample count per chain is ``draws // thin``.
    seed : int, optional
        Base seed; chain ``c`` uses ``seed + c`` (identical on all ranks).
    step_size : float, optional
        Initial leapfrog step size (default 1.0, adapted).
    adapt_step_size : bool, optional
        Dual-averaging step-size adaptation during warmup (default True).
    mass_matrix : {"diag", "dense", None}, optional
        Mass-matrix adaptation: diagonal (default), dense, or fixed
        identity (``None``).
    target_accept_prob : float, optional
        Adaptation target (default 0.8).
    max_tree_depth : int, optional
        NUTS doubling depth limit (default 10).
    temperature, beta : float, optional
        Posterior tempering (mutually exclusive).
    progress : bool, optional
        Pyro progress bar on rank 0 (default True).
    **kernel_options
        Passed through to ``pyro.infer.mcmc.NUTS``.

    Examples
    --------
    >>> post = NUTSStrategy(chains=2, draws=500).run(problem)  # doctest: +SKIP
    """

    method: ClassVar[str] = "nuts"

    def __init__(self, *, max_tree_depth: int = 10, **options: Any) -> None:
        super().__init__(**options)
        self.options["max_tree_depth"] = int(max_tree_depth)

    def _kernel(self, mc: Any, potential_fn: Any, cfg: dict[str, Any]) -> Any:
        return mc.NUTS(
            potential_fn=potential_fn,
            max_tree_depth=int(cfg["max_tree_depth"]),
            **_hmc_kwargs(cfg),
        )


class HMCStrategy(_PotentialMCMC):
    """Hamiltonian Monte Carlo with a fixed leapfrog step count.

    Same machinery and options as :class:`NUTSStrategy`, plus:

    Parameters
    ----------
    num_steps : int, optional
        Leapfrog steps per proposal (default 10).
    """

    method: ClassVar[str] = "hmc"

    def __init__(self, *, num_steps: int = 10, **options: Any) -> None:
        super().__init__(**options)
        self.options["num_steps"] = int(num_steps)

    def _kernel(self, mc: Any, potential_fn: Any, cfg: dict[str, Any]) -> Any:
        return mc.HMC(
            potential_fn=potential_fn,
            num_steps=int(cfg["num_steps"]),
            **_hmc_kwargs(cfg),
        )


class RWMHStrategy(InferenceStrategy):
    """Random-walk Metropolis-Hastings — the gradient-free fallback.

    Uses Pyro's model-based ``RandomWalkKernel`` (isotropic Gaussian walk
    in unconstrained space, step size adapted during warmup) when it is
    importable — through a thin subclass that honors the ``m0``/``init``
    initialization (:func:`_init_aware_rw_kernel`); otherwise — including
    when Pyro itself is absent — a small torch-only MH loop on the flat
    site with the same warmup step-size adaptation scheme, documented as
    such (:meth:`_fallback_chain`). Being
    gradient-free, both paths are torchrun-correct with no gradient hook:
    ``Problem.log_prob`` already all-reduces the value and identical seeds
    keep every rank on the identical walk.

    Parameters
    ----------
    chains, warmup, draws, seed : int, optional
        As in :class:`NUTSStrategy` (defaults 4 / 500 / 1000 / 0).
    thin : int, optional
        Keep every ``thin``-th post-warmup draw (default 1 = keep all);
        the stored sample count per chain is ``draws // thin``.
    init_step_size : float, optional
        Initial proposal standard deviation (default 0.1).
    target_accept_prob : float, optional
        Warmup adaptation target (default 0.234, the RWMH optimum).
    init_jitter : float, optional
        Relative spread of per-chain starting points (default 0.0).
        Chain 0 always starts at ``m0``; chain ``c > 0`` starts at
        ``m0 + init_jitter * scale * N(0, 1)`` with ``scale`` the prior
        standard deviation when available, else ``|m0|``. The default
        keeps every chain at ``m0`` (historical behavior), which makes
        r-hat structurally optimistic — an INFO notes this when
        ``chains > 1``.
    temperature, beta : float, optional
        Posterior tempering (mutually exclusive).
    progress : bool, optional
        Pyro progress bar on rank 0 (default True; Pyro path only).
    **kernel_options
        Passed through to ``RandomWalkKernel`` (Pyro path only; the
        fallback loop consumes none and warns about leftovers).
    """

    kind: ClassVar[str] = "mcmc"
    method: ClassVar[str] = "rwmh"

    def __init__(
        self,
        *,
        chains: int = 4,
        warmup: int = 500,
        draws: int = 1000,
        thin: int = 1,
        seed: int = 0,
        init_step_size: float = 0.1,
        target_accept_prob: float = 0.234,
        init_jitter: float = 0.0,
        temperature: float | None = None,
        beta: float | None = None,
        progress: bool = True,
        **kernel_options: Any,
    ) -> None:
        super().__init__(
            chains=chains,
            warmup=warmup,
            draws=draws,
            thin=thin,
            seed=seed,
            init_step_size=init_step_size,
            target_accept_prob=target_accept_prob,
            init_jitter=init_jitter,
            temperature=temperature,
            beta=beta,
            progress=progress,
            extra=dict(kernel_options),
        )

    def run(
        self, problem: Any, init: torch.Tensor | None = None, **opts: Any
    ) -> Posterior:
        """Sample the posterior; see :class:`InferenceStrategy.run`."""
        cfg = self._merged(opts)
        try:
            mc: Any = _pyro_mcmc()
            kernel_cls = getattr(mc, "RandomWalkKernel", None)
        except ImportError:
            mc, kernel_cls = None, None

        shape = tuple(_sampling_space(problem).shape)
        m0 = _initial_model(problem, init)
        chains = int(cfg["chains"])
        draws = int(cfg["draws"])
        thin = _validated_thin(cfg)
        kept = draws // thin
        seeds = [int(cfg["seed"]) + c for c in range(chains)]
        starts = self._chain_starts(problem, m0, chains, cfg)

        per_chain: list[torch.Tensor] = []
        chain_stats: list[dict[str, Any]] = []
        if kernel_cls is not None:
            implementation = "pyro.RandomWalkKernel"
            model = _pyro_model(
                problem, temperature=cfg["temperature"], beta=cfg["beta"]
            )
            prior = _prior_distribution(problem)
            show = bool(cfg["progress"]) and distributed.is_main()
            for chain, chain_seed in enumerate(seeds):
                _seed_everything(chain_seed)
                u0 = _unconstrained(prior, starts[chain]).detach()
                kernel = _init_aware_rw_kernel(
                    kernel_cls,
                    model,
                    {"m": u0.clone()},
                    {
                        "init_step_size": float(cfg["init_step_size"]),
                        "target_accept_prob": float(cfg["target_accept_prob"]),
                        **cfg["extra"],
                    },
                )
                runner = mc.MCMC(
                    kernel,
                    num_samples=draws,
                    warmup_steps=int(cfg["warmup"]),
                    num_chains=1,  # sequential chains — see module notes
                    disable_progbar=not show,
                )
                if distributed.is_main():
                    print(
                        f"bayes.rwmh: chain {chain + 1}/{chains} (seed={chain_seed})",
                        flush=True,
                    )
                runner.run()
                samples = runner.get_samples()["m"].detach().cpu()
                samples = samples.reshape(draws, *shape)[thin - 1 :: thin]
                per_chain.append(samples)
                chain_stats.append(_chain_stats(runner))
        else:
            implementation = "swit-fallback-mh"
            _warn_unconsumed_extras(cfg["extra"], (), "rwmh(fallback)")
            for chain, chain_seed in enumerate(seeds):
                if distributed.is_main():
                    print(
                        f"bayes.rwmh(fallback): chain {chain + 1}/{chains} "
                        f"(seed={chain_seed})",
                        flush=True,
                    )
                samples, stats = self._fallback_chain(
                    problem, starts[chain], chain_seed, cfg
                )
                per_chain.append(samples.reshape(kept, *shape))
                chain_stats.append(stats)

        metadata = {
            "method": self.method,
            "implementation": implementation,
            "chains": chains,
            "warmup": int(cfg["warmup"]),
            "draws": draws,
            "thin": thin,
            "draws_stored": kept,
            "seed": int(cfg["seed"]),
            "chain_seeds": seeds,
            "temperature": cfg["temperature"],
            "beta": cfg["beta"],
            "options": {
                "init_step_size": cfg["init_step_size"],
                "target_accept_prob": cfg["target_accept_prob"],
                "init_jitter": cfg["init_jitter"],
                **cfg["extra"],
            },
            "chain_stats": chain_stats,
            "runtime": runtime.get_state(),
        }
        return Posterior(
            samples=torch.stack(per_chain),
            kind="mcmc",
            model_space=_sampling_space(problem),
            metadata=metadata,
        )

    def _chain_starts(
        self,
        problem: Any,
        m0: torch.Tensor,
        chains: int,
        cfg: dict[str, Any],
    ) -> list[torch.Tensor]:
        """Per-chain initial models: chain 0 at ``m0``, others jittered.

        With ``init_jitter > 0``, chain ``c > 0`` starts at
        ``m0 + init_jitter * scale * N(0, 1)`` where ``scale`` is the
        prior standard deviation (elementwise) when the prior exposes a
        finite ``stddev``, else ``|m0|``. With the default 0.0 every
        chain starts at ``m0`` and an INFO notes the r-hat limitation.
        """
        jitter = float(cfg["init_jitter"])
        if jitter < 0:
            raise ValueError(f"init_jitter must be >= 0, got {jitter}")
        starts = [m0.detach().clone()]
        if chains <= 1:
            return starts
        if jitter == 0.0:
            if distributed.is_main():
                runtime.logger.info(
                    "bayes.rwmh: all %d chains start at m0 (init_jitter=0) "
                    "— r-hat will be structurally optimistic; set "
                    "init_jitter > 0 to spread chain starts",
                    chains,
                )
            return starts + [m0.detach().clone() for _ in range(chains - 1)]
        scale: torch.Tensor
        try:
            prior = _prior_distribution(problem)
            scale = torch.as_tensor(prior.stddev).to(m0).reshape(m0.shape)
            if not bool(torch.isfinite(scale).all()):
                raise ValueError("non-finite prior stddev")
        except Exception:
            scale = m0.abs()
        _seed_everything(int(cfg["seed"]))
        for _ in range(chains - 1):
            starts.append(m0 + jitter * scale * torch.randn_like(m0))
        return starts

    def _fallback_chain(
        self,
        problem: Any,
        m0: torch.Tensor,
        seed: int,
        cfg: dict[str, Any],
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        """Torch-only random-walk MH used when Pyro is unavailable.

        A deliberate minimal reimplementation of Pyro's
        ``RandomWalkKernel`` adaptation: isotropic Gaussian proposals whose
        log step size is adapted during warmup toward
        ``target_accept_prob`` with speed ``max(1e-3, 0.1/sqrt(1+t))``.
        Proposals live directly in model space (no unconstraining) —
        appropriate for smooth/unbounded priors; non-finite proposal
        energies are rejected. Evaluations run under ``torch.no_grad()``
        (gradient-free sampling never builds a tape). Every ``thin``-th
        post-warmup state is stored (``draws // thin`` total).

        Raises
        ------
        ValueError
            If the log-posterior is non-finite at the starting model —
            the chain could never move (every draw would equal the start
            with acceptance 0); fix ``m0``/``init`` (e.g. move it inside
            the prior support) or the likelihood ``sigma``.
        """
        potential_fn = _distributed_potential(
            problem, temperature=cfg["temperature"], beta=cfg["beta"]
        )

        def energy(flat: torch.Tensor) -> float:
            with torch.no_grad():
                return float(potential_fn({"m": flat}))

        _seed_everything(seed)
        warmup = int(cfg["warmup"])
        draws = int(cfg["draws"])
        thin = int(cfg["thin"])
        target = float(cfg["target_accept_prob"])
        log_step = math.log(float(cfg["init_step_size"]))

        m = m0.reshape(-1).detach().clone()
        e_last = energy(m)
        if not math.isfinite(e_last):
            raise ValueError(
                f"non-finite log-posterior at the initial model "
                f"(potential={e_last}): the MH chain cannot start — check "
                "that m0/init lies inside the prior support and that the "
                "likelihood sigma is sane"
            )
        kept = draws // thin
        out = torch.empty((kept, m.numel()), dtype=m.dtype, device="cpu")
        accepted = 0
        mean_accept = 0.0
        bar = _progress_bar(
            range(warmup + draws),
            desc=f"bayes.rwmh[fallback] (seed={seed})",
            enabled=bool(cfg["progress"]),
        )
        set_postfix = getattr(bar, "set_postfix", None)
        for t in bar:
            proposal = m + math.exp(log_step) * torch.randn_like(m)
            e_prop = energy(proposal)
            if not math.isfinite(e_prop):
                accept_prob = 0.0
            else:
                delta = e_prop - e_last
                accept_prob = 1.0 if delta <= 0 else math.exp(-delta)
            if float(torch.rand(())) < accept_prob:
                m, e_last = proposal, e_prop
                if t >= warmup:
                    accepted += 1
            if t < warmup:
                speed = max(0.001, 0.1 / math.sqrt(1.0 + t))
                log_step += speed * (accept_prob - target)
            elif (t - warmup) % thin == thin - 1:
                out[(t - warmup) // thin] = m.detach().to("cpu")
            mean_accept += (accept_prob - mean_accept) / (t + 1)
            if set_postfix is not None:
                set_postfix(
                    accept=f"{mean_accept:.2f}",
                    phase="warmup" if t < warmup else "sample",
                    refresh=False,
                )

        if accepted == 0 and draws > 0:
            runtime.logger.warning(
                "bayes.rwmh(fallback): acceptance rate is exactly 0 — the "
                "chain never moved after warmup; every draw equals its "
                "starting state (check init_step_size, m0, and sigma)"
            )
        stats = {
            "acceptance rate": accepted / max(1, draws),
            "mean_accept_prob": mean_accept,
            "step size": math.exp(log_step),
        }
        return out, stats
