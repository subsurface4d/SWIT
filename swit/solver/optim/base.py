"""Core abstractions for the optimizer framework.

An :class:`Optimizer` is a generator over accepted iterates. It calls an
``objective`` for values and gradients (and, for Newton-type methods,
Hessian-vector products), runs a line search, and yields one
:class:`IterState` per accepted step. The surrounding driver consumes the
generator and owns the cross-cutting concerns — history, stopping, callbacks,
reporting — so the optimizer itself stays small and free of I/O.

Every concrete optimizer supplies just two hooks, :meth:`Optimizer._init_direction`
(the first search direction) and :meth:`Optimizer._advance_direction` (fold the
accepted iterate, return the next direction); the iteration loop and
line-search plumbing are shared here.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable, Iterator
from dataclasses import dataclass

import torch

__all__ = [
    "IterState",
    "Optimizer",
    "LineSearchFailure",
    "Identity",
    "register",
    "get_optimizer_cls",
]


@dataclass
class IterState:
    """One accepted iterate produced by an optimizer.

    Attributes
    ----------
    x : torch.Tensor
        The accepted model (flattened).
    f : float
        Objective value at ``x``, in the optimizer's internal (scaled) units.
    g : torch.Tensor
        Gradient at ``x`` (flattened, scaled units).
    n_iter : int
        Accepted-iteration index (``0`` is the starting point).
    alpha : float
        Step length that produced this iterate.
    n_ls : int
        Objective evaluations spent in the line search for this step.
    """

    x: torch.Tensor
    f: float
    g: torch.Tensor
    n_iter: int
    alpha: float = 0.0
    n_ls: int = 0


class LineSearchFailure(Exception):
    """Raised when a line search cannot find an acceptable step.

    Carries the last *accepted* iterate (:attr:`last`) so the driver reports it
    rather than a rejected trial point.
    """

    def __init__(self, last: IterState) -> None:
        super().__init__("line search failed to find an acceptable step")
        self.last = last


class Identity:
    """The identity preconditioner ``P = I`` (the default when none is given)."""

    is_identity = True

    def __call__(self, g: torch.Tensor) -> torch.Tensor:
        return g


class Optimizer(ABC):
    """Base class for gradient-based optimizers.

    Parameters
    ----------
    line_search : callable
        ``(objective, x, f, g, descent, alpha_init, project) -> LineSearchResult``.
    precond : callable, optional
        Preconditioner ``g -> P g`` applied to gradients/directions. Defaults to
        the identity; a non-identity value selects the preconditioned behaviour
        of the method (there are no separate preconditioned subclasses).
    project : callable, optional
        Projection applied to trial points for box-constrained problems, or None.
    max_iter : int
        Maximum number of accepted iterations.
    """

    #: Registry key, set by the :func:`register` decorator.
    name: str = ""

    def __init__(
        self,
        *,
        line_search: Callable,
        precond: Callable | None = None,
        project: Callable | None = None,
        max_iter: int = 20,
    ) -> None:
        self.line_search = line_search
        self.precond = precond if precond is not None else Identity()
        self.project = project
        self.max_iter = max_iter

    @property
    def identity_precond(self) -> bool:
        """True when the preconditioner is the identity."""
        return getattr(self.precond, "is_identity", False)

    def iterations(self, objective, x0: torch.Tensor) -> Iterator[IterState]:
        """Yield one :class:`IterState` per accepted iteration.

        The starting point is evaluated once and yielded as ``n_iter == 0``;
        each subsequent accepted step is yielded in turn.

        The next search direction is computed *after* the current iterate is
        yielded, so a consumer that stops early never pays for an unused update.
        Raises :class:`LineSearchFailure` if a step cannot be accepted.

        Parameters
        ----------
        objective : object
            Provides ``objective(x) -> (f, g)`` and, for Newton methods,
            ``objective.hvp(x, v)``.
        x0 : torch.Tensor
            Starting model (flattened).
        """
        x = x0.detach().reshape(-1).clone()
        f, g = objective(x)
        yield IterState(x.clone(), f, g.clone(), 0)
        descent = self._init_direction(objective, x, g)
        alpha = 1.0

        for k in range(1, self.max_iter + 1):
            res = self.line_search(objective, x, f, g, descent, alpha, self.project)
            if not res.success:
                raise LineSearchFailure(
                    IterState(x.clone(), f, g.clone(), k - 1, alpha, res.n_evals)
                )
            alpha = res.alpha
            x, f, g = res.x, res.f, res.g
            yield IterState(x.clone(), f, g.clone(), k, res.alpha, res.n_evals)
            descent = self._advance_direction(objective, x, g)

    @abstractmethod
    def _init_direction(self, objective, x: torch.Tensor, g: torch.Tensor) -> torch.Tensor:
        """Set up per-method state and return the first search direction."""

    @abstractmethod
    def _advance_direction(self, objective, x: torch.Tensor, g: torch.Tensor) -> torch.Tensor:
        """Fold the just-accepted iterate into state and return the next direction."""


# --------------------------------------------------------------------------- #
#  Method registry — a new method is a subclass plus @register("name")
# --------------------------------------------------------------------------- #
_REGISTRY: dict[str, type[Optimizer]] = {}


def register(name: str) -> Callable[[type[Optimizer]], type[Optimizer]]:
    """Class decorator registering an optimizer under ``name`` (case-insensitive)."""

    def deco(cls: type[Optimizer]) -> type[Optimizer]:
        cls.name = name
        _REGISTRY[name.lower()] = cls
        return cls

    return deco


def get_optimizer_cls(name: str) -> type[Optimizer]:
    """Return the optimizer class registered under ``name``."""
    try:
        return _REGISTRY[name.lower()]
    except KeyError:
        raise ValueError(
            f"unknown method {name!r}; available: {sorted(_REGISTRY)}"
        ) from None


