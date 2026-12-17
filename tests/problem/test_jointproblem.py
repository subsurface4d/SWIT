"""JointProblem interface parity (#3) and preconditioning order (#4)."""

from __future__ import annotations

import torch
from torch import nn

from swit.core.spaces import Axis, VectorSpace
from swit.problem.problem import JointProblem


class _MockProblem(nn.Module):
    """Minimal Problem stand-in recording how it was called."""

    def __init__(self, space, doubling_precond=False):
        super().__init__()
        self.parameter_space = space
        self._precond = object() if doubling_precond else None
        self.prior = None
        self.regularizer = None
        self.calls: list[bool] = []

    @property
    def preconditioner(self):
        return self._precond

    def precondition(self, g):
        return g * 2 if self._precond is not None else g

    def value_and_grad(self, m, *, preconditioned=True, **kw):
        self.calls.append(preconditioned)
        return 1.0, torch.ones_like(m)

    def residuals(self, m, **kw):
        return (torch.zeros(2), torch.zeros(2), torch.zeros(2))

    def misfit_map(self, m, **kw):
        return torch.zeros(2)

    def simulate(self, m, **kw):
        return torch.zeros(2)


def _space():
    return VectorSpace(axes=[Axis("p", 4)], label="p")


def test_jointproblem_has_qc_methods() -> None:
    sp = _space()
    jp = JointProblem([_MockProblem(sp), _MockProblem(sp)])
    m = torch.zeros(4)
    res = jp.residuals(m)
    assert isinstance(res, list) and len(res) == 2 and len(res[0]) == 3
    mm = jp.misfit_map(m)
    assert isinstance(mm, list) and len(mm) == 2
    assert hasattr(jp, "sample_prior")  # present (delegates to the prior)


def test_jointproblem_preconditions_the_total_once() -> None:
    sp = _space()
    p0 = _MockProblem(sp, doubling_precond=True)  # only the first has P
    p1 = _MockProblem(sp)
    jp = JointProblem([p0, p1])
    m = torch.zeros(4)

    # default: components evaluated unpreconditioned, P applied once to total
    _J, g = jp.value_and_grad(m)
    assert p0.calls == [False] and p1.calls == [False]  # never per-component
    torch.testing.assert_close(g, torch.full((4,), 4.0))  # (1+1) summed, then *2

    # opt out: raw summed gradient, no preconditioning
    p0.calls.clear()
    p1.calls.clear()
    _, g_raw = jp.value_and_grad(m, preconditioned=False)
    torch.testing.assert_close(g_raw, torch.full((4,), 2.0))
    assert p0.calls == [False]
