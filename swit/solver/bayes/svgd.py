"""Stein variational gradient descent.

:class:`SVGDStrategy` on ``pyro.infer.svgd.SVGD`` with ``RBFSteinKernel`` /
``IMQSteinKernel`` (median-heuristic bandwidth by default).
"""

from __future__ import annotations

from typing import Any, ClassVar

import torch

from swit.core import distributed, runtime
from swit.solver.bayes.base import (
    InferenceStrategy,
    _initial_model,
    _prior_distribution,
    _progress_bar,
    _pyro,
    _pyro_model,
    _sampling_space,
    _seed_everything,
    _unconstrained,
)
from swit.solver.bayes.posterior import Posterior

__all__ = ["SVGDStrategy"]

_KERNELS = ("rbf", "imq")


class SVGDStrategy(InferenceStrategy):
    """Particle-based posterior approximation via SVGD.

    ``pyro.infer.svgd.SVGD``: kernelized Stein updates on the flat latent.

    Parameters
    ----------
    kernel : {"rbf", "imq"}, optional
        Stein kernel (default ``"rbf"``); both use the median-heuristic
        bandwidth unless ``bandwidth_factor`` is given. IMQ hyperparameters
        are ``kernel_alpha`` / ``kernel_beta`` (named to avoid clashing
        with the tempering option ``beta``).
    n_particles : int, optional
        Number of particles (default 32; Pyro requires at least 2).
    steps : int, optional
        Optimization steps (default 500).
    lr : float, optional
        Adam learning rate for particle updates (default 1e-2).
    seed : int, optional
        RNG seed (identical on all torchrun ranks).
    particle_init : {"prior", "m0"}, optional
        Particle initialization: independent prior draws (default,
        Pyro's native ``init_to_sample``) or ``m0`` plus Gaussian jitter.
    jitter : float, optional
        Standard deviation of the ``"m0"`` initialization noise
        (default 0.1).
    mode : {"multivariate", "univariate"}, optional
        Pyro Stein-discrepancy mode. Default ``"multivariate"`` — one
        kernel on the whole flattened model.
    bandwidth_factor : float, optional
        Scales the median-heuristic bandwidth.
    temperature, beta : float, optional
        Posterior tempering (mutually exclusive).
    log_every : int, optional
        Progress-log period on rank 0 (default: ``steps // 10``).
    **kernel_options
        Extra keywords for the Pyro kernel constructor.

    Notes
    -----
    The likelihood is evaluated particle-by-particle (wave physics does not
    batch over models; see
    :func:`~swit.solver.bayes.base._pyro_model`), so a step costs
    ``n_particles`` forward/adjoint evaluations. Under torchrun each
    particle's data term is shot-sharded and all-reduced inside
    ``Problem.log_prob``; identical seeds keep particle sets in sync
    across ranks. ``run`` clears the global Pyro param store (particles
    are per-run state under the param name ``"svgd_particles"``).

    Examples
    --------
    >>> post = SVGDStrategy(kernel="imq", n_particles=64).run(problem)
    ...     # doctest: +SKIP
    """

    kind: ClassVar[str] = "svgd"

    def __init__(
        self,
        *,
        kernel: str = "rbf",
        n_particles: int = 32,
        steps: int = 500,
        lr: float = 1e-2,
        seed: int = 0,
        particle_init: str = "prior",
        jitter: float = 0.1,
        mode: str = "multivariate",
        bandwidth_factor: float | None = None,
        kernel_alpha: float = 0.5,
        kernel_beta: float = -0.5,
        temperature: float | None = None,
        beta: float | None = None,
        log_every: int | None = None,
        progress: bool = True,
        **kernel_options: Any,
    ) -> None:
        super().__init__(
            kernel=kernel,
            n_particles=n_particles,
            steps=steps,
            lr=lr,
            seed=seed,
            particle_init=particle_init,
            jitter=jitter,
            mode=mode,
            bandwidth_factor=bandwidth_factor,
            kernel_alpha=kernel_alpha,
            kernel_beta=kernel_beta,
            temperature=temperature,
            beta=beta,
            log_every=log_every,
            progress=progress,
            extra=dict(kernel_options),
        )

    def run(
        self, problem: Any, init: torch.Tensor | None = None, **opts: Any
    ) -> Posterior:
        """Transport particles to the posterior; see the ABC docstring."""
        cfg = self._merged(opts)
        if cfg["kernel"] not in _KERNELS:
            raise ValueError(f"kernel must be one of {_KERNELS}, got {cfg['kernel']!r}")
        m0 = _initial_model(problem, init)
        shape = tuple(_sampling_space(problem).shape)
        particles, extras = self._run_pyro(problem, m0, cfg)
        particles = particles.detach().cpu().reshape(-1, *shape)

        metadata = {
            "method": "svgd",
            "kernel": cfg["kernel"],
            "n_particles": int(cfg["n_particles"]),
            "steps": int(cfg["steps"]),
            "lr": cfg["lr"],
            "seed": int(cfg["seed"]),
            "particle_init": cfg["particle_init"],
            "jitter": cfg["jitter"],
            "temperature": cfg["temperature"],
            "beta": cfg["beta"],
            "runtime": runtime.get_state(),
            **extras,
        }
        return Posterior(
            samples=particles,
            kind="svgd",
            model_space=_sampling_space(problem),
            metadata=metadata,
        )

    def _run_pyro(
        self, problem: Any, m0: torch.Tensor, cfg: dict[str, Any]
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        """Run ``pyro.infer.svgd.SVGD`` and return (particles, extras)."""
        pyro = _pyro()
        import pyro.infer.svgd as svgd_module
        import pyro.optim as pyro_optim

        pyro.clear_param_store()  # particles are per-run state
        _seed_everything(int(cfg["seed"]))

        n_particles = int(cfg["n_particles"])
        model = _pyro_model(problem, temperature=cfg["temperature"], beta=cfg["beta"])
        prior = _prior_distribution(problem)

        if cfg["kernel"] == "imq":
            stein_kernel = svgd_module.IMQSteinKernel(
                alpha=float(cfg["kernel_alpha"]),
                beta=float(cfg["kernel_beta"]),
                bandwidth_factor=cfg["bandwidth_factor"],
                **cfg["extra"],
            )
        else:
            stein_kernel = svgd_module.RBFSteinKernel(
                bandwidth_factor=cfg["bandwidth_factor"], **cfg["extra"]
            )

        # The particle plate must sit left of every prior batch dim.
        max_plate_nesting = len(getattr(prior, "batch_shape", ()))
        svgd = svgd_module.SVGD(
            model,
            stein_kernel,
            pyro_optim.Adam({"lr": float(cfg["lr"])}),
            num_particles=n_particles,
            max_plate_nesting=max_plate_nesting,
            mode=cfg["mode"],
        )

        if cfg["particle_init"] == "m0":
            # Pre-seed Pyro's particle parameter (documented param name in
            # pyro.infer.svgd) with m0 + jitter in unconstrained space;
            # pyro.param returns an existing entry, so the guide's lazy
            # init_to_sample is bypassed.
            u0 = _unconstrained(prior, m0).detach().reshape(-1)
            noise = float(cfg["jitter"]) * torch.randn(
                n_particles, u0.numel(), dtype=u0.dtype, device=u0.device
            )
            pyro.param("svgd_particles", (u0.unsqueeze(0) + noise).reshape(-1))
        elif cfg["particle_init"] != "prior":
            raise ValueError(
                f'particle_init must be "prior" or "m0", got {cfg["particle_init"]!r}'
            )

        steps = int(cfg["steps"])
        log_every = cfg["log_every"] or max(1, steps // 10)
        grad_history: list[float] = []
        bar = _progress_bar(
            range(1, steps + 1),
            desc=f"bayes.svgd[{cfg['kernel']}]",
            enabled=bool(cfg["progress"]),
        )
        set_postfix = getattr(bar, "set_postfix", None)
        for step in bar:
            squared = svgd.step()
            value: float | None = None
            if isinstance(squared, dict) and squared:
                value = squared.get("m")
                if value is None:
                    value = sum(float(v) for v in squared.values())
                    value /= len(squared)
            grad_history.append(float(value) if value is not None else float("nan"))
            if set_postfix is not None:
                set_postfix(sq_grad=f"{grad_history[-1]:.3e}", refresh=False)
            if distributed.is_main() and (step % log_every == 0):
                runtime.logger.info(
                    "bayes.svgd[%s]: step %d/%d | mean sq. grad %.3e",
                    cfg["kernel"],
                    step,
                    steps,
                    grad_history[-1],
                )

        particles = svgd.get_named_particles()["m"].detach()
        extras = {
            "mode": cfg["mode"],
            "bandwidth_factor": cfg["bandwidth_factor"],
            "grad_history": grad_history,
            "kernel_options": dict(cfg["extra"]),
        }
        return particles, extras
