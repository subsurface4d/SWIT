"""The objective evaluator.

:class:`ScaledObjective` is the single callable the optimizers evaluate. It
hides the problem, the objective-scale factor, tensor reshaping, distributed
reduction, and evaluation counting behind ``objective(x) -> (f, g)`` and
``objective.hvp(x, v)`` over flat vectors, so the optimizers can be written as
plain generators.
"""
from __future__ import annotations

import math

import torch

__all__ = [
    "ScaledObjective",
    "NanCost",
    "NonFiniteGrad",
]


class NanCost(Exception):
    """Raised when the objective evaluates to NaN."""


class NonFiniteGrad(Exception):
    """Raised after repeated non-finite gradients at a finite cost."""


class ScaledObjective:
    """Wrap a problem as a flat, objective-scaled, counting evaluator.

    Returns ``(f, g)`` scaled by ``scale`` so the optimizer works in
    well-conditioned units; ``__call__`` and ``hvp`` take and return flat
    vectors. Gradients are detached at this boundary, so the optimizer never
    holds an autograd graph. A NaN cost, or ``nonfinite_grad_max`` consecutive
    non-finite gradients at a finite cost, raises so the driver can stop on the
    last accepted iterate.

    Parameters
    ----------
    problem : object
        Provides ``value_and_grad(m, preconditioned=False)`` and, for Newton
        methods, ``hvp(m, v)``.
    scale : float
        Objective-scale factor applied to values and gradients.
    shape : tuple
        Model shape used to reshape flat vectors before calling the problem.
    device, dtype :
        Device and dtype of the model.
    nonfinite_grad_max : int
        Consecutive non-finite gradients (at a finite cost) tolerated before
        stopping.
    """

    def __init__(self, problem, scale, shape, device, dtype, nonfinite_grad_max=3):
        self.problem = problem
        self.scale = scale
        self.shape = shape
        self.device = device
        self.dtype = dtype
        self.n_eval = 0
        self.n_hvp = 0
        self._nonfinite_grad_max = nonfinite_grad_max
        self._n_bad_grad = 0

    def __call__(self, x_flat: torch.Tensor):
        m = x_flat.reshape(self.shape).to(device=self.device, dtype=self.dtype)
        J, g = self.problem.value_and_grad(m, preconditioned=False)
        self.n_eval += 1
        # detach() is free when the gradient is already detached; it guarantees
        # the optimizer never holds an autograd graph regardless of the problem.
        f = float(J) * self.scale
        g = g.detach().reshape(-1) * self.scale
        if math.isnan(f):
            raise NanCost()
        if bool(torch.isfinite(g).all()):
            self._n_bad_grad = 0
        elif math.isfinite(f):
            self._n_bad_grad += 1
            if self._n_bad_grad >= self._nonfinite_grad_max:
                raise NonFiniteGrad()
        return f, g

    def hvp(self, x_flat: torch.Tensor, v_flat: torch.Tensor) -> torch.Tensor:
        hv = self.problem.hvp(x_flat.reshape(self.shape), v_flat.reshape(self.shape))
        self.n_hvp += 1
        return hv.detach().reshape(-1) * self.scale
