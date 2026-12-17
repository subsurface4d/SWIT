r"""Prior factories on ``torch.distributions``.

Each factory returns a ``torch.distributions.Distribution`` whose
``event_shape`` equals ``space.shape`` (via ``Independent``), so
``prior.log_prob(m)`` is a 0-dim log density for a model tensor and
``prior.sample()`` draws a full model. Maximizing these log-priors is
mathematically equivalent to minimizing the corresponding regularizers
(Gaussian $\leftrightarrow$ Tikhonov-0, Laplace $\leftrightarrow$ L1
damping, ...).

Deliberately **no Pyro import**: these are plain ``torch.distributions``
objects, and ``solver/bayes`` wraps them with Pyro's distribution mixin
before they reach ``pyro.sample`` (Pyro rejects unwrapped instances).
The problem layer thus stays inference-framework-agnostic and
``pyro-ppl`` remains an optional extra of ``solver/bayes``.

Parameters may be scalars or tensors broadcastable to the space shape
(e.g. a depth-dependent ``std`` column). Tensors are created on the
runtime default device/dtype.
"""

from __future__ import annotations

from collections.abc import Callable

import torch
from torch.distributions import (
    Distribution,
    Independent,
    Laplace,
    LogNormal,
    Normal,
    Uniform,
)

from swit.core import runtime
from swit.core.spaces import VectorSpace

__all__ = ["available", "gaussian", "get", "laplace", "lognormal", "uniform"]


def _param(value: float | torch.Tensor) -> torch.Tensor:
    """Convert a scalar/tensor parameter to runtime device and dtype."""
    return torch.as_tensor(
        value, dtype=runtime.get_dtype(), device=runtime.get_device()
    )


def _independent(d: Distribution, space: VectorSpace) -> Distribution:
    """Expand ``d`` over the space and declare it one event."""
    try:
        expanded = d.expand(space.shape)
    except (RuntimeError, ValueError) as exc:
        raise ValueError(
            f"prior parameters do not broadcast to the space shape {space.shape}: {exc}"
        ) from None
    return Independent(expanded, len(space.shape))


def gaussian(
    space: VectorSpace,
    mean: float | torch.Tensor,
    std: float | torch.Tensor,
) -> Distribution:
    r"""Independent Gaussian prior $N(\mathrm{mean}, \mathrm{std}^2)$ over a space.

    Parameters
    ----------
    space : VectorSpace
        Model space; the returned ``event_shape`` equals ``space.shape``.
    mean : float or torch.Tensor
        Prior mean $\mu$ (scalar, or broadcastable to the space shape).
    std : float or torch.Tensor
        Standard deviation $\sigma > 0$ — smaller means a stronger
        constraint.

    Returns
    -------
    torch.distributions.Distribution
        ``Independent(Normal(mean, std), space.ndim)``.

    Examples
    --------
    >>> prior = gaussian(space, mean=3000.0, std=200.0)   # doctest: +SKIP
    >>> logp = prior.log_prob(m)                          # doctest: +SKIP
    """
    return _independent(Normal(loc=_param(mean), scale=_param(std)), space)


def uniform(
    space: VectorSpace,
    low: float | torch.Tensor,
    high: float | torch.Tensor,
) -> Distribution:
    r"""Independent uniform prior ``U(low, high)`` (box constraints).

    Parameters
    ----------
    space : VectorSpace
        Model space; the returned ``event_shape`` equals ``space.shape``.
    low : float or torch.Tensor
        Lower bound (scalar, or broadcastable to the space shape).
    high : float or torch.Tensor
        Upper bound, elementwise greater than ``low``.

    Returns
    -------
    torch.distributions.Distribution
        ``Independent(Uniform(low, high), space.ndim)``.

    Notes
    -----
    The support is a hard box: ``log_prob`` is ``-inf`` outside it (never
    raises), so samplers reject such proposals instead of crashing.
    """
    return _independent(
        Uniform(low=_param(low), high=_param(high), validate_args=False), space
    )


def laplace(
    space: VectorSpace,
    loc: float | torch.Tensor,
    scale: float | torch.Tensor,
) -> Distribution:
    r"""Independent Laplace prior — sparsity-promoting damping.

    Parameters
    ----------
    space : VectorSpace
        Model space; the returned ``event_shape`` equals ``space.shape``.
    loc : float or torch.Tensor
        Location $\mu$ (median/mode).
    scale : float or torch.Tensor
        Scale $b > 0$ — smaller enforces tighter sparsity.

    Returns
    -------
    torch.distributions.Distribution
        ``Independent(Laplace(loc, scale), space.ndim)``.
    """
    return _independent(Laplace(loc=_param(loc), scale=_param(scale)), space)


def lognormal(
    space: VectorSpace,
    loc: float | torch.Tensor,
    scale: float | torch.Tensor,
) -> Distribution:
    r"""Independent log-normal prior for positive parameters.

    Parameters
    ----------
    space : VectorSpace
        Model space; the returned ``event_shape`` equals ``space.shape``.
    loc : float or torch.Tensor
        Mean $\mu$ of the underlying normal (of ``ln x``).
    scale : float or torch.Tensor
        Standard deviation $\sigma$ of the underlying normal (of ``ln x``).

    Returns
    -------
    torch.distributions.Distribution
        ``Independent(LogNormal(loc, scale), space.ndim)``.
    """
    return _independent(
        LogNormal(loc=_param(loc), scale=_param(scale), validate_args=False), space
    )


_REGISTRY: dict[str, Callable[..., Distribution]] = {
    "gaussian": gaussian,
    "uniform": uniform,
    "laplace": laplace,
    "lognormal": lognormal,
}


def get(name: str) -> Callable[..., Distribution]:
    """Look up a prior factory by its lowercase name.

    Parameters
    ----------
    name : str
        One of ``"gaussian"``, ``"uniform"``, ``"laplace"``,
        ``"lognormal"`` (case-insensitive).

    Returns
    -------
    Callable[..., Distribution]
        The prior factory — call it with a space and distribution
        parameters, e.g. ``get("gaussian")(space, mean=3000.0, std=200.0)``.

    Raises
    ------
    ValueError
        If ``name`` is unknown.
    """
    try:
        return _REGISTRY[name.lower()]
    except KeyError:
        raise ValueError(
            f"unknown prior {name!r}; available: {sorted(_REGISTRY)}"
        ) from None


def available() -> tuple[str, ...]:
    """Registry names resolvable by :func:`get` (and by the workflow config)."""
    return tuple(sorted(_REGISTRY))
