"""Bayesian stack on Pyro: sample / fit / svgd / laplace -> Posterior.

PyMC-style verbs — :func:`sample` (MCMC: nuts/hmc/rwmh), :func:`fit`
(SVI guides: normal/mvn/lowrank/iaf), :func:`svgd` (Stein particles:
rbf/imq), :func:`laplace` (Gaussian approximation at a MAP model,
reduced spaces only) — all consume the same differentiable,
sigma-scaled ``Problem.log_prob`` (tempered via
``temperature=``/``beta=``) and return the standardized
:class:`Posterior` output (``save()`` writes the on-disk ``posterior/``
directory). The strategy classes are the extensible layer; diagnostics
live in :mod:`swit.solver.bayes.diagnostics`.

Pyro/arviz load lazily on first use — importing this package never
imports them (:func:`laplace` is pure torch and needs neither). Under ``torchrun``,
shot sharding is inherited from ``Problem.log_prob`` and chains run
sequentially.
"""

from __future__ import annotations

from typing import Any

import torch

from swit.solver.bayes.base import InferenceStrategy
from swit.solver.bayes.laplace import LaplaceStrategy
from swit.solver.bayes.mcmc import HMCStrategy, NUTSStrategy, RWMHStrategy
from swit.solver.bayes.posterior import Posterior
from swit.solver.bayes.svgd import SVGDStrategy
from swit.solver.bayes.vi import SVIStrategy

__all__ = [
    "HMCStrategy",
    "InferenceStrategy",
    "LaplaceStrategy",
    "NUTSStrategy",
    "Posterior",
    "RWMHStrategy",
    "SVGDStrategy",
    "SVIStrategy",
    "fit",
    "laplace",
    "sample",
    "svgd",
]

_METHODS: dict[str, type[InferenceStrategy]] = {
    "nuts": NUTSStrategy,
    "hmc": HMCStrategy,
    "rwmh": RWMHStrategy,
    "mh": RWMHStrategy,
}


def sample(
    problem: Any,
    method: str = "nuts",
    *,
    chains: int = 4,
    warmup: int = 500,
    draws: int = 1000,
    thin: int = 1,
    seed: int = 0,
    init: torch.Tensor | None = None,
    **opts: Any,
) -> Posterior:
    """Sample the posterior with MCMC (PyMC-style entry point).

    Parameters
    ----------
    problem : Problem
        The assembled inverse problem; supplies the differentiable,
        sigma-scaled ``log_prob`` and the prior.
    method : {"nuts", "hmc", "rwmh"}, optional
        Kernel (default NUTS; ``"mh"`` is an alias for ``"rwmh"``).
    chains : int, optional
        Number of chains, run sequentially with per-chain seeds
        (``seed + chain``); see :mod:`swit.solver.bayes.mcmc` for why
        chains never multiprocess.
    warmup, draws : int, optional
        Warmup steps discarded per chain / post-warmup iterations per
        chain.
    thin : int, optional
        Keep every ``thin``-th post-warmup draw (default 1 = keep all);
        the stored samples then hold ``draws // thin`` draws per chain.
    seed : int, optional
        Base RNG seed (identical on all torchrun ranks).
    init : torch.Tensor, optional
        Initial model; defaults to ``problem.m0``.
    **opts
        Strategy options (e.g. ``mass_matrix="dense"``,
        ``target_accept_prob=0.9``, ``max_tree_depth=12``,
        ``temperature=2.0``) — see the strategy classes.

    Returns
    -------
    Posterior
        ``kind="mcmc"`` with samples
        ``(chains, draws // thin, *model_shape)``.

    Raises
    ------
    ImportError
        If pyro-ppl is missing (``pip install pyro-ppl arviz``); the
        ``"rwmh"`` fallback loop alone runs without Pyro.
    ValueError
        Unknown ``method``.

    Examples
    --------
    >>> post = swit.solver.bayes.sample(problem, "nuts", chains=2,
    ...                                 warmup=200, draws=500)  # doctest: +SKIP
    """
    key = method.lower()
    if key not in _METHODS:
        raise ValueError(
            f"unknown MCMC method {method!r}; choose from {sorted(set(_METHODS))}"
        )
    strategy = _METHODS[key](
        chains=chains, warmup=warmup, draws=draws, thin=thin, seed=seed, **opts
    )
    return strategy.run(problem, init=init)


def fit(
    problem: Any,
    guide: str = "normal",
    *,
    steps: int = 1000,
    lr: float = 1e-2,
    n_samples: int = 1000,
    seed: int = 0,
    init: torch.Tensor | None = None,
    **opts: Any,
) -> Posterior:
    """Fit a variational posterior with SVI (PyMC-style entry point).

    Parameters
    ----------
    problem : Problem
        The assembled inverse problem.
    guide : {"normal", "mvn", "lowrank", "iaf"}, optional
        Variational family (default mean-field ``"normal"``; ``"iaf"``
        is the normalizing-flow / neural-transport guide).
    steps : int, optional
        SVI optimization steps (default 1000).
    lr : float, optional
        ``ClippedAdam`` learning rate (default 1e-2).
    n_samples : int, optional
        Draws from the trained guide in the returned output.
    seed : int, optional
        RNG seed (identical on all torchrun ranks).
    init : torch.Tensor, optional
        Guide initialization; defaults to ``problem.m0``.
    **opts
        Strategy/guide options (e.g. ``rank=16`` for ``"lowrank"``,
        ``temperature=2.0``) — see :class:`SVIStrategy`.

    Returns
    -------
    Posterior
        ``kind="vi"`` with samples ``(1, n_samples, *model_shape)`` and
        the ELBO history in ``metadata["elbo"]``.

    Raises
    ------
    ImportError
        If pyro-ppl is missing (``pip install pyro-ppl arviz``).

    Examples
    --------
    >>> post = swit.solver.bayes.fit(problem, "lowrank", rank=16,
    ...                              steps=2000)          # doctest: +SKIP
    """
    strategy = SVIStrategy(
        guide=guide, steps=steps, lr=lr, n_samples=n_samples, seed=seed, **opts
    )
    return strategy.run(problem, init=init)


def svgd(
    problem: Any,
    kernel: str = "rbf",
    *,
    n_particles: int = 32,
    steps: int = 500,
    seed: int = 0,
    init: torch.Tensor | None = None,
    **opts: Any,
) -> Posterior:
    """Approximate the posterior with SVGD particles.

    Parameters
    ----------
    problem : Problem
        The assembled inverse problem.
    kernel : {"rbf", "imq"}, optional
        Stein kernel with median-heuristic bandwidth (default RBF).
    n_particles : int, optional
        Particle count (default 32).
    steps : int, optional
        Optimization steps (default 500).
    seed : int, optional
        RNG seed (identical on all torchrun ranks).
    init : torch.Tensor, optional
        Center of the ``particle_init="m0"`` initialization; defaults to
        ``problem.m0``.
    **opts
        Strategy options (e.g. ``lr=5e-3``, ``particle_init="m0"``) —
        see :class:`SVGDStrategy`.

    Returns
    -------
    Posterior
        ``kind="svgd"`` with samples ``(n_particles, *model_shape)``.

    Raises
    ------
    ImportError
        If pyro-ppl is missing (``pip install pyro-ppl arviz``).

    Examples
    --------
    >>> post = swit.solver.bayes.svgd(problem, "imq",
    ...                               n_particles=64)     # doctest: +SKIP
    """
    strategy = SVGDStrategy(
        kernel=kernel, n_particles=n_particles, steps=steps, seed=seed, **opts
    )
    return strategy.run(problem, init=init)


def laplace(
    problem: Any,
    m_map: torch.Tensor | None = None,
    *,
    n_samples: int = 1000,
    seed: int = 0,
    **opts: Any,
) -> Posterior:
    """Gaussian (Laplace) posterior approximation at a MAP model.

    Fits ``N(m_map, H^{-1})`` where ``H`` is the dense Hessian of the
    negative log posterior (the same sigma-scaled ``Problem.log_prob``
    the sampling strategies use) at ``m_map``, then draws samples from
    it. A reduced-space tool: the sampling-space dimension must be small
    (coefficient parametrizations such as ``swit.models.RBFMap``); see
    :mod:`swit.solver.bayes.laplace`. Requires a prior on the problem;
    needs no Pyro.

    Parameters
    ----------
    problem : Problem
        The assembled inverse problem (with a prior).
    m_map : torch.Tensor, optional
        Expansion point — the MAP model, typically ``minimize(...).m``.
        Defaults to ``problem.m0`` with a warning: the approximation is
        only meaningful at a minimum of the negative log posterior.
    n_samples : int, optional
        Draws from the fitted Gaussian (default 1000).
    seed : int, optional
        RNG seed for the draws (identical on all torchrun ranks).
    **opts
        Strategy options (``temperature=``/``beta=`` tempering,
        ``jitter=`` diagonal loading, ``max_dim=`` dimension guard,
        ``progress=``) — see :class:`LaplaceStrategy`.

    Returns
    -------
    Posterior
        ``kind="laplace"`` with samples ``(1, n_samples, *model_shape)``;
        ``metadata`` carries the covariance, Hessian eigenvalues, and
        the stationarity diagnostic ``map_grad_norm``.

    Raises
    ------
    ValueError
        If the Hessian is not positive definite at ``m_map``, or the
        sampling space exceeds ``max_dim``.

    Examples
    --------
    >>> result = swit.minimize(problem, method="trn")     # doctest: +SKIP
    >>> post = swit.solver.bayes.laplace(problem, result.m,
    ...                                  n_samples=2000)  # doctest: +SKIP
    """
    strategy = LaplaceStrategy(n_samples=n_samples, seed=seed, **opts)
    return strategy.run(problem, init=m_map)
