"""Laplace (Gaussian) approximation of the posterior around a MAP model.

Contents: :class:`LaplaceStrategy` — the posterior is approximated by
``N(m_map, H^{-1})`` where ``H`` is the dense Hessian of the negative
log posterior ``U(m) = -scale * problem.log_prob(m)`` at ``m_map``
(``scale`` is the tempering factor, 1 by default). ``H`` is assembled
row by row with Hessian-vector products on one retained autograd graph
(then symmetrized), so the cost is one forward tape plus ``k``
second-order backward passes for a ``k``-dimensional sampling space.

This is a **reduced-space** method: forming a dense ``k x k`` Hessian is
only sensible when the sampling space is small — e.g. when the problem
carries a coefficient parametrization such as
:class:`~swit.models.basis.RBFMap`, so ``k`` is the number of
coefficients, not grid cells. A guard (``max_dim``, default 2000)
rejects larger spaces with a pointer to this note.

Because the same sigma-scaled ``log_prob`` (likelihood + prior) drives
the MCMC/VI/SVGD strategies, the Laplace result is directly comparable
to theirs. Unlike them it needs no Pyro — pure torch. A prior on the
problem is required (``log_prob`` raises without one).

Validity: the approximation is meaningful only at a local minimum of
``U``. The gradient norm at ``m_map`` is recorded in
``metadata["map_grad_norm"]`` as a diagnostic, and a non-positive-
definite Hessian raises (options: pass the true MAP, add ``jitter``, or
revisit ``sigma``/the prior).

Under ``torchrun``, each rank differentiates its own shot shard of
``log_prob`` (the prior term is pre-scaled by ``1/world_size`` inside
``log_prob``) and the assembled Hessian is SUM-all-reduced, mirroring
``Problem.hvp``.
"""

from __future__ import annotations

from typing import Any, ClassVar

import torch

from swit.core import distributed, runtime
from swit.solver.bayes.base import (
    InferenceStrategy,
    _initial_model,
    _progress_bar,
    _sampling_space,
    _seed_everything,
    _tempering_scale,
    _warn_unconsumed_extras,
)
from swit.solver.bayes.posterior import Posterior

__all__ = ["LaplaceStrategy"]

#: Largest sampling-space dimension for which the dense Hessian is
#: assembled without protest (k HVPs + a k x k eigendecomposition).
_DEFAULT_MAX_DIM = 2000


class LaplaceStrategy(InferenceStrategy):
    """Gaussian (Laplace) posterior approximation at a MAP model.

    Parameters
    ----------
    n_samples : int, optional
        Draws taken from the fitted Gaussian for the returned
        :class:`Posterior` (default 1000).
    seed : int, optional
        RNG seed for the draws (identical on all torchrun ranks).
    temperature, beta : float, optional
        Posterior tempering (mutually exclusive); the tempered
        covariance is ``(scale * H)^{-1}``, matching the MCMC stack.
    jitter : float, optional
        Diagonal loading added to the Hessian before the
        eigendecomposition (default 0.0). A stabilization knob, not a
        substitute for expanding at an actual minimum.
    max_dim : int, optional
        Reject sampling spaces larger than this (default 2000) — see
        the module notes on reduced-space usage.
    progress : bool, optional
        tqdm progress bar over the Hessian rows on rank 0
        (default True).

    Notes
    -----
    ``run(problem, init=m_map)`` expands around ``init``; when omitted,
    ``problem.m0`` is used with a warning — ``m0`` is rarely the MAP,
    and a Laplace approximation away from a minimum is not meaningful.
    Metadata: ``covariance`` (k x k, float64, in-memory; ``save()``
    JSON-persists it only up to 10k elements — the ``eigenvalues`` list
    and the samples always persist), ``map_grad_norm``.

    Examples
    --------
    >>> result = swit.minimize(problem, method="trn")     # doctest: +SKIP
    >>> post = LaplaceStrategy(n_samples=2000).run(
    ...     problem, init=result.m)                       # doctest: +SKIP
    """

    kind: ClassVar[str] = "laplace"

    def __init__(
        self,
        *,
        n_samples: int = 1000,
        seed: int = 0,
        temperature: float | None = None,
        beta: float | None = None,
        jitter: float = 0.0,
        max_dim: int = _DEFAULT_MAX_DIM,
        progress: bool = True,
        **extra: Any,
    ) -> None:
        super().__init__(
            n_samples=n_samples,
            seed=seed,
            temperature=temperature,
            beta=beta,
            jitter=jitter,
            max_dim=max_dim,
            progress=progress,
            extra=dict(extra),
        )

    def run(
        self, problem: Any, init: torch.Tensor | None = None, **opts: Any
    ) -> Posterior:
        """Fit the Gaussian at ``init`` (the MAP model) and sample it;
        see :class:`InferenceStrategy.run`."""
        cfg = self._merged(opts)
        _warn_unconsumed_extras(cfg["extra"], (), "laplace")
        scale = _tempering_scale(cfg["temperature"], cfg["beta"])

        space = _sampling_space(problem)
        shape = tuple(space.shape)
        if init is None:
            runtime.logger.warning(
                "bayes.laplace: no MAP model passed (init=None) — "
                "expanding around problem.m0; the Laplace approximation "
                "is only meaningful at a minimum of the negative log "
                "posterior (check metadata['map_grad_norm'])"
            )
        m_map = _initial_model(problem, init)
        k = m_map.numel()
        max_dim = int(cfg["max_dim"])
        if k > max_dim:
            raise ValueError(
                f"sampling space has dimension {k} > max_dim={max_dim}: "
                "the dense Laplace Hessian is a reduced-space tool — "
                "parametrize the problem (e.g. swit.models.RBFMap) or "
                "raise max_dim= explicitly if you accept the cost"
            )

        H, grad_norm = self._dense_hessian(
            problem, m_map, shape, scale, bool(cfg["progress"])
        )

        if not bool(torch.isfinite(H).all()):
            raise ValueError(
                "Laplace Hessian contains non-finite entries "
                f"(map_grad_norm={grad_norm:.3e}) — the physics or its "
                "second derivative blew up at m_map; check the model and "
                "sigma/prior scales"
            )

        # Eigendecomposition in float64 on CPU: exact symmetrization,
        # optional diagonal loading, positive-definiteness check.
        H64 = 0.5 * (H + H.T).to(device="cpu", dtype=torch.float64)
        jitter = float(cfg["jitter"])
        if jitter:
            H64 = H64 + jitter * torch.eye(k, dtype=torch.float64)
        evals, evecs = torch.linalg.eigh(H64)
        n_bad = int((evals <= 0).sum())
        if n_bad:
            raise ValueError(
                f"Laplace Hessian is not positive definite: {n_bad}/{k} "
                f"eigenvalues <= 0 (min={float(evals.min()):.3e}, "
                f"map_grad_norm={grad_norm:.3e}). Expand at the actual "
                "MAP (minimize() result), add jitter=, or revisit "
                "sigma/prior scales."
            )

        # Draw n samples of N(m_map, H^{-1}): x = mu + E diag(1/sqrt(l)) z.
        _seed_everything(int(cfg["seed"]))
        n_samples = int(cfg["n_samples"])
        z = torch.randn(n_samples, k, dtype=torch.float64)
        mu = m_map.detach().reshape(-1).to(device="cpu", dtype=torch.float64)
        draws = mu + (z / evals.sqrt()) @ evecs.T
        samples = draws.to(dtype=m_map.dtype).reshape(n_samples, *shape).unsqueeze(0)

        covariance = evecs @ torch.diag(1.0 / evals) @ evecs.T
        metadata = {
            "method": "laplace",
            "n_samples": n_samples,
            "seed": int(cfg["seed"]),
            "temperature": cfg["temperature"],
            "beta": cfg["beta"],
            "jitter": jitter,
            "map_grad_norm": grad_norm,
            "eigenvalues": evals.tolist(),
            "covariance": covariance,
            "runtime": runtime.get_state(),
        }
        return Posterior(
            samples=samples,
            kind="laplace",
            model_space=space,
            metadata=metadata,
        )

    @staticmethod
    def _dense_hessian(
        problem: Any,
        m_map: torch.Tensor,
        shape: tuple[int, ...],
        scale: float,
        progress: bool,
    ) -> tuple[torch.Tensor, float]:
        """Dense Hessian of ``U = -scale * log_prob`` at ``m_map``.

        One forward tape with ``create_graph=True``, then one HVP per
        unit vector (``retain_graph`` reuses the tape). Both the Hessian
        and the gradient are SUM-all-reduced across torchrun ranks; the
        returned gradient norm is the stationarity diagnostic.
        """
        leaf = m_map.detach().reshape(-1).clone().requires_grad_(True)
        with torch.enable_grad():
            U = -scale * problem.log_prob(leaf.view(shape))
            (g,) = torch.autograd.grad(U, leaf, create_graph=True)

        k = leaf.numel()
        eye = torch.eye(k, dtype=leaf.dtype, device=leaf.device)
        H = torch.empty((k, k), dtype=leaf.dtype, device=leaf.device)
        rows = _progress_bar(
            range(k), desc="bayes.laplace: Hessian rows", enabled=progress
        )
        for i in rows:
            (row,) = torch.autograd.grad(
                g, leaf, grad_outputs=eye[i], retain_graph=True
            )
            H[i] = row.detach()

        g_global = g.detach().clone()
        del g, U  # release the retained double-backward graph

        distributed.all_reduce_(H)
        distributed.all_reduce_(g_global)
        return H, float(g_global.norm())
