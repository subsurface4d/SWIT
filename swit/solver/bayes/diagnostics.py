"""Posterior diagnostics via ArviZ — data only.

Contents: :func:`to_inference_data` (ArviZ bridge), :func:`summarize`
(r-hat / ESS table from ``arviz.summary``), and :func:`summary_maps`
(mean/std/quantile **model maps** as tensors shaped by the problem's
model space — the contract the viewer consumes).

No plotting here: trace/rank/pair plots are the viewer's job — this
module only returns data. ArviZ loads lazily (like Pyro);
:func:`summary_maps` is pure torch and needs neither.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

import torch

from swit.solver.bayes.posterior import Posterior, _arviz, _quantile_name

if TYPE_CHECKING:
    import pandas

__all__ = ["summarize", "summary_maps", "to_inference_data"]


def to_inference_data(posterior: Posterior) -> Any:
    """Convert a :class:`Posterior` to an ``arviz.InferenceData``.

    SVGD particles are exposed as a single chain of ``n_particles``
    draws (rank/ESS statistics are then only indicative — particles are
    interacting, not Markov draws).

    Parameters
    ----------
    posterior : Posterior
        Output returned by ``sample`` / ``fit`` / ``svgd``.

    Returns
    -------
    arviz.InferenceData
        With a ``posterior`` group holding the site ``"m"``.

    Raises
    ------
    ImportError
        If arviz is not installed (``pip install pyro-ppl arviz``).
    """
    return posterior.to_arviz()


def summarize(posterior: Posterior, **kwargs: Any) -> pandas.DataFrame:
    """Convergence table (mean/sd/HDI, ESS, r-hat) via ``arviz.summary``.

    Parameters
    ----------
    posterior : Posterior
        Output returned by ``sample`` / ``fit`` / ``svgd``.
    **kwargs
        Forwarded to ``arviz.summary`` (e.g. ``hdi_prob=0.9``,
        ``var_names``, ``round_to``). Note the table has one row per
        model cell — consider ``summary_maps`` for large models.

    Returns
    -------
    pandas.DataFrame
        The ``arviz.summary`` table (r-hat and ESS require
        ``kind="mcmc"`` with several chains to be meaningful).

    Raises
    ------
    ImportError
        If arviz is not installed (``pip install pyro-ppl arviz``).
    """
    az = _arviz()
    return az.summary(posterior.to_arviz(), **kwargs)


def summary_maps(
    posterior: Posterior,
    quantiles: Sequence[float] = (0.05, 0.5, 0.95),
) -> dict[str, torch.Tensor]:
    """Posterior summary **model maps**, shaped by the model space.

    The deliverable the viewer consumes: every value
    is a tensor with ``posterior.model_space.shape``, renderable exactly
    like any model (and written as swit-h5 files by
    :meth:`Posterior.save`).

    Parameters
    ----------
    posterior : Posterior
        Output returned by ``sample`` / ``fit`` / ``svgd``.
    quantiles : sequence of float, optional
        Quantile levels (default ``(0.05, 0.5, 0.95)``).

    Returns
    -------
    dict of str to torch.Tensor
        Keys ``"mean"``, ``"std"``, and ``"qXX"`` per quantile
        (e.g. ``"q05"``, ``"q50"``, ``"q95"``).
    """
    maps: dict[str, torch.Tensor] = {
        "mean": posterior.mean(),
        "std": posterior.std(),
    }
    if len(quantiles) > 0:
        stacked = posterior.quantile(tuple(quantiles))
        for level, tensor in zip(quantiles, stacked, strict=True):
            maps[_quantile_name(level)] = tensor
    return maps
