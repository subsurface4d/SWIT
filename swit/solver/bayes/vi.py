"""Stochastic variational inference on ``pyro.infer.SVI``.

Contents: :class:`SVIStrategy` — ``SVI`` + ``Trace_ELBO`` with a guide zoo
mapped from a string (``"normal"`` mean-field, ``"mvn"`` full covariance,
``"lowrank"`` low-rank covariance, ``"iaf"`` inverse-autoregressive-flow /
neural transport for non-Gaussian posteriors). The ELBO history is
recorded into the :class:`~swit.solver.bayes.posterior.Posterior`
metadata, and posterior samples are drawn from the *trained guide* (no
physics evaluations per draw).

VI turns inference into optimization; it is typically faster than MCMC
but can underestimate posterior variance (mean-field especially).
"""

from __future__ import annotations

from typing import Any, ClassVar

import torch

from swit.core import distributed, runtime
from swit.solver.bayes.base import (
    InferenceStrategy,
    _initial_model,
    _progress_bar,
    _pyro,
    _pyro_model,
    _sampling_space,
    _seed_everything,
)
from swit.solver.bayes.posterior import Posterior

__all__ = ["SVIStrategy"]

#: guide= string -> pyro.infer.autoguide class name (the guide zoo).
_GUIDES = {
    "normal": "AutoNormal",
    "mvn": "AutoMultivariateNormal",
    "lowrank": "AutoLowRankMultivariateNormal",
    "iaf": "AutoIAFNormal",
}


class SVIStrategy(InferenceStrategy):
    """Stochastic variational inference with an autoguide zoo.

    Parameters
    ----------
    guide : {"normal", "mvn", "lowrank", "iaf"}, optional
        Variational family (default ``"normal"``, mean-field):
        ``"mvn"`` = full covariance (accurate, O(D^2) parameters),
        ``"lowrank"`` = ``AutoLowRankMultivariateNormal`` (pass ``rank=``),
        ``"iaf"`` = ``AutoIAFNormal`` normalizing flow (pass
        ``hidden_dim=`` / ``num_transforms=``).
    steps : int, optional
        Optimization steps (default 1000).
    lr : float, optional
        ``ClippedAdam`` learning rate (default 1e-2; clipping guards
        against exploding gradients).
    n_samples : int, optional
        Draws taken from the trained guide for the returned
        :class:`Posterior` (default 1000).
    seed : int, optional
        RNG seed (identical on all torchrun ranks).
    temperature, beta : float, optional
        Posterior tempering (mutually exclusive).
    log_every : int, optional
        ELBO logging period on rank 0 (default: ``steps // 10``).
    progress : bool, optional
        tqdm progress bar with the live ELBO on rank 0 (default True).
    **guide_options
        Passed to the guide constructor (e.g. ``rank=32`` for
        ``"lowrank"``, ``hidden_dim=[64]`` for ``"iaf"``).

    Notes
    -----
    ``run`` clears the global Pyro param store: guide parameters are
    per-run state, and stale parameters from a previous guide would
    otherwise leak in. The guide is seeded at ``m0`` via
    ``init_to_value`` (except ``"iaf"``, which does not support
    ``init_loc_fn``). Under torchrun, the shard-local likelihood gradient
    is SUM-all-reduced on the likelihood branch of the model
    (:class:`~swit.solver.bayes.base._GradAllReduce`) before it reaches
    the guide parameters, while prior/entropy terms are computed
    identically on every rank — with identical seeds, guide updates stay
    rank-synchronized.

    Examples
    --------
    >>> post = SVIStrategy(guide="lowrank", rank=16).run(problem)
    ...     # doctest: +SKIP
    """

    kind: ClassVar[str] = "vi"

    def __init__(
        self,
        *,
        guide: str = "normal",
        steps: int = 1000,
        lr: float = 1e-2,
        n_samples: int = 1000,
        seed: int = 0,
        temperature: float | None = None,
        beta: float | None = None,
        log_every: int | None = None,
        progress: bool = True,
        **guide_options: Any,
    ) -> None:
        super().__init__(
            guide=guide,
            steps=steps,
            lr=lr,
            n_samples=n_samples,
            seed=seed,
            temperature=temperature,
            beta=beta,
            log_every=log_every,
            progress=progress,
            extra=dict(guide_options),
        )

    def _build_guide(self, model: Any, m0: torch.Tensor, cfg: dict[str, Any]) -> Any:
        """Construct the configured autoguide, seeded at ``m0``."""
        import pyro.infer.autoguide as autoguide

        name = cfg["guide"]
        if name not in _GUIDES:
            raise ValueError(f"unknown guide {name!r}; choose from {sorted(_GUIDES)}")
        guide_cls = getattr(autoguide, _GUIDES[name])
        options = dict(cfg["extra"])
        if name != "iaf":  # AutoIAFNormal does not support init_loc_fn
            options.setdefault("init_loc_fn", autoguide.init_to_value(values={"m": m0}))
        return guide_cls(model, **options)

    def run(
        self, problem: Any, init: torch.Tensor | None = None, **opts: Any
    ) -> Posterior:
        """Fit the guide and sample it; see :class:`InferenceStrategy.run`."""
        cfg = self._merged(opts)
        pyro = _pyro()
        import pyro.infer as pyro_infer
        import pyro.optim as pyro_optim

        pyro.clear_param_store()  # guide params are per-run state
        _seed_everything(int(cfg["seed"]))

        shape = tuple(_sampling_space(problem).shape)
        m0 = _initial_model(problem, init)
        model = _pyro_model(problem, temperature=cfg["temperature"], beta=cfg["beta"])
        guide = self._build_guide(model, m0, cfg)

        optimizer = pyro_optim.ClippedAdam({"lr": float(cfg["lr"])})
        svi = pyro_infer.SVI(model, guide, optimizer, loss=pyro_infer.Trace_ELBO())

        steps = int(cfg["steps"])
        log_every = cfg["log_every"] or max(1, steps // 10)
        elbo_history: list[float] = []
        bar = _progress_bar(
            range(steps),
            desc=f"bayes.fit[{cfg['guide']}]",
            enabled=bool(cfg["progress"]),
        )
        set_postfix = getattr(bar, "set_postfix", None)
        for step in bar:
            loss = float(svi.step())
            elbo_history.append(loss)
            if set_postfix is not None:
                set_postfix(loss=f"{loss:.4e}", refresh=False)
            if distributed.is_main() and (step % log_every == 0):
                runtime.logger.info(
                    "bayes.fit[%s]: step %d/%d | ELBO loss %.4e",
                    cfg["guide"],
                    step,
                    steps,
                    loss,
                )

        n_samples = int(cfg["n_samples"])
        draws: list[torch.Tensor] = []
        with torch.no_grad():
            for _ in range(n_samples):
                trace = pyro.poutine.trace(guide).get_trace()
                draws.append(trace.nodes["m"]["value"].detach())
        samples = torch.stack(draws).cpu().reshape(n_samples, *shape)

        metadata = {
            "method": "svi",
            "guide": cfg["guide"],
            "steps": steps,
            "lr": cfg["lr"],
            "n_samples": n_samples,
            "seed": int(cfg["seed"]),
            "temperature": cfg["temperature"],
            "beta": cfg["beta"],
            "guide_options": {
                k: v for k, v in cfg["extra"].items() if k != "init_loc_fn"
            },
            "elbo": elbo_history,
            "final_loss": elbo_history[-1] if elbo_history else None,
            "runtime": runtime.get_state(),
        }
        return Posterior(
            samples=samples.unsqueeze(0),  # (1, n_samples, *shape)
            kind="vi",
            model_space=_sampling_space(problem),
            metadata=metadata,
        )
