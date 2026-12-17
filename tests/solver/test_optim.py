"""Correctness tests for ``swit.solver.optim``.

Self-contained analytic problems (CPU float64): known-minimum quadratics and the
Rosenbrock function. The suite checks convergence to the true minimum, the
monotone-decrease invariant the line search must guarantee, box-constraint
satisfaction, preconditioner consistency, and the reporting/verbose behaviour.
"""

from __future__ import annotations

import itertools

import pytest
import torch

from swit.solver.optim import minimize

DTYPE = torch.float64
METHODS = ["sd", "nlcg", "lbfgs", "plbfgs", "trn", "ptrn"]
FAST = ["nlcg", "lbfgs", "plbfgs", "trn", "ptrn"]  # converge on a mild quadratic


# --------------------------------------------------------------------------- #
#  Analytic problems
# --------------------------------------------------------------------------- #
class Quadratic:
    """J(m) = 1/2 (m - m*)^T A (m - m*), A symmetric positive definite."""

    def __init__(self, A, mstar, shape, P=None):
        self.A, self.mstar, self.shape, self._P = A, mstar.flatten(), shape, P
        self.regularizer = None

    def value_and_grad(self, m, include_reg=True, preconditioned=False, metric=True):
        d = m.flatten() - self.mstar
        J = 0.5 * float(d @ (self.A @ d))
        g = (self.A @ d).view(self.shape)
        if preconditioned and self._P is not None:
            g = (self._P @ g.flatten()).view(self.shape)
        return J, g

    def precondition(self, g):
        return g if self._P is None else (self._P @ g.flatten()).view(self.shape)

    def hvp(self, m, v):
        return (self.A @ v.flatten()).view(self.shape)


class Rosenbrock:
    def __init__(self, shape, P=None):
        self.shape, self._P, self.regularizer = shape, P, None

    @staticmethod
    def _val(x):
        return (100.0 * (x[1:] - x[:-1] ** 2) ** 2 + (1.0 - x[:-1]) ** 2).sum()

    def value_and_grad(self, m, include_reg=True, preconditioned=False, metric=True):
        x = m.flatten().detach().clone().requires_grad_(True)
        (g,) = torch.autograd.grad(self._val(x), x)
        g = g.view(self.shape)
        if preconditioned and self._P is not None:
            g = (self._P @ g.flatten()).view(self.shape)
        return float(self._val(x.detach())), g

    def precondition(self, g):
        return g if self._P is None else (self._P @ g.flatten()).view(self.shape)

    def hvp(self, m, v):
        x = m.flatten().detach().clone().requires_grad_(True)
        (g,) = torch.autograd.grad(self._val(x), x, create_graph=True)
        (hv,) = torch.autograd.grad(g, x, grad_outputs=v.flatten())
        return hv.view(self.shape)


def _spd(n, seed, cond=20.0):
    gen = torch.Generator().manual_seed(seed)
    Q, _ = torch.linalg.qr(torch.randn(n, n, generator=gen, dtype=DTYPE))
    eig = torch.linspace(1.0, cond, n, dtype=DTYPE)
    return (Q * eig) @ Q.T


def quadratic(n=8, seed=0, precond=False, shape=None):
    A = _spd(n, seed)
    gen = torch.Generator().manual_seed(seed + 1)
    mstar = torch.randn(n, generator=gen, dtype=DTYPE)
    P = torch.diag(1.0 / torch.diag(A)) if precond else None
    return Quadratic(A, mstar, shape or (n,), P=P), mstar.view(shape or (n,))


def m0_of(n, shape=None):
    gen = torch.Generator().manual_seed(99)
    return torch.randn(n, generator=gen, dtype=DTYPE).view(shape or (n,))


# --------------------------------------------------------------------------- #
#  Tests
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("method", FAST)
def test_converges_to_known_minimum(method):
    pc = method in ("plbfgs", "ptrn")
    prob, mstar = quadratic(8, seed=0, precond=pc)
    res = minimize(
        prob, m0_of(8), method=method, niter_max=100, conv=1e-14, verbose=False
    )
    assert res.success
    assert torch.linalg.vector_norm(res.m - mstar) < 1e-5


@pytest.mark.parametrize("method", METHODS)
def test_cost_decreases_monotonically(method):
    # The Wolfe line search must guarantee a strict decrease at every accepted step.
    pc = method in ("plbfgs", "ptrn")
    prob, _ = quadratic(10, seed=3, precond=pc)
    res = minimize(
        prob, m0_of(10), method=method, niter_max=25, conv=1e-14, verbose=False
    )
    J = res.J_history
    assert all(b <= a + 1e-12 for a, b in itertools.pairwise(J))
    assert J[-1] < J[0]


@pytest.mark.parametrize("method", ["nlcg", "lbfgs", "trn"])
def test_rosenbrock_makes_progress(method):
    prob = Rosenbrock((6,))
    m0 = torch.full((6,), -0.5, dtype=DTYPE)
    res = minimize(prob, m0, method=method, niter_max=200, conv=1e-14, verbose=False)
    assert res.J_history[-1] < 1e-2 * res.J_history[0]


@pytest.mark.parametrize("method", ["sd", "lbfgs"])
def test_bounds_are_respected(method):
    prob, _ = quadratic(10, seed=5)
    lb = torch.full((10,), -0.25, dtype=DTYPE)
    ub = torch.full((10,), 0.25, dtype=DTYPE)
    res = minimize(
        prob,
        torch.zeros(10, dtype=DTYPE),
        method=method,
        bounds=(lb, ub),
        niter_max=20,
        verbose=False,
    )
    assert torch.all(res.m >= lb - 1e-9)
    assert torch.all(res.m <= ub + 1e-9)


def test_explicit_precond_matches_problem_precond():
    # method="lbfgs" + explicit precond should equal method="plbfgs" using the
    # same operator baked into the problem.
    prob_pc, _ = quadratic(8, seed=2, precond=True)
    P = prob_pc._P
    prob_plain, _ = quadratic(8, seed=2, precond=False)  # same A, m*, no built-in P
    a = minimize(
        prob_pc, m0_of(8), method="plbfgs", niter_max=15, conv=0.0, verbose=False
    )
    b = minimize(
        prob_plain,
        m0_of(8),
        method="lbfgs",
        precond=lambda g: (P @ g.flatten()).view(g.shape),
        niter_max=15,
        conv=0.0,
        verbose=False,
    )
    torch.testing.assert_close(a.m, b.m, rtol=1e-10, atol=1e-12)


def test_stop_reasons():
    prob, _ = quadratic(6, seed=0)
    hit_cap = minimize(
        prob, m0_of(6), method="lbfgs", niter_max=2, conv=1e-14, verbose=False
    )
    assert hit_cap.stop_reason == "max_iter" and not hit_cap.success
    converged = minimize(
        prob, m0_of(6), method="lbfgs", niter_max=200, conv=1e-12, verbose=False
    )
    assert converged.stop_reason == "converged" and converged.success


def test_history_records_and_verbose(capsys):
    prob, _ = quadratic(8, seed=0)
    res = minimize(prob, m0_of(8), method="lbfgs", niter_max=5, verbose=False)
    assert capsys.readouterr().out == ""
    assert len(res.history) == res.niter + 1
    assert {"cost", "rel_cost", "g_norm", "alpha", "n_ls"} <= set(res.history[-1])
    # verbose on -> prints a table
    minimize(prob, m0_of(8), method="lbfgs", niter_max=3, verbose=True)
    assert "optimization" in capsys.readouterr().out.lower()


class Unstable:
    """A quadratic whose cost is NaN outside ``|m|_inf <= radius`` (overshoot)."""

    def __init__(self, inner, radius):
        self.inner, self.radius, self.regularizer = inner, radius, None
        self.n_nan = 0

    def value_and_grad(self, m, **kw):
        J, g = self.inner.value_and_grad(m, **kw)
        if float(m.abs().max()) > self.radius:
            self.n_nan += 1
            return float("nan"), torch.full_like(g, float("nan"))
        return J, g

    def precondition(self, g):
        return self.inner.precondition(g)


def test_nan_trial_step_contracts_instead_of_aborting():
    # The calibrated unit step moves the model by grad_scale=10 in its
    # largest component — past the stable radius — so the first line-search
    # trial is NaN. It must be treated as an overshoot (bisected), not end
    # the run with "nan_cost".
    prob, _ = quadratic(8, seed=0)
    m0 = m0_of(8)
    unstable = Unstable(prob, radius=float(m0.abs().max()) + 2.0)
    res = minimize(unstable, m0, method="lbfgs", niter_max=5, verbose=False)
    assert unstable.n_nan > 0
    assert res.stop_reason != "nan_cost"
    assert res.J_history[-1] < res.J_history[0]


@pytest.mark.parametrize("method", ["lbfgs", "plbfgs"])
def test_scale_calibrated_on_the_gradient_actually_stepped(method):
    # Un-preconditioned methods calibrate on the raw gradient, preconditioned
    # ones on P g — so "iteration 1 moves at most grad_scale" holds for both.
    prob, _ = quadratic(8, seed=3, precond=True)
    m0 = m0_of(8)
    _, g_raw = prob.value_and_grad(m0, include_reg=False, preconditioned=False)
    _, g_pc = prob.value_and_grad(m0, include_reg=False, preconditioned=True)
    res = minimize(prob, m0, method=method, niter_max=1, verbose=False)
    g = g_pc if method == "plbfgs" else g_raw
    assert res.meta["scale_factor"] == pytest.approx(10.0 / float(g.abs().max()))


@pytest.mark.parametrize("built_in", [False, True])
def test_explicit_precond_controls_calibration_even_when_overriding(built_in):
    """The resolved transform, not the Problem's optional P, sets the step scale."""
    prob, _ = quadratic(8, seed=2, precond=built_in)
    m0 = m0_of(8)
    _, raw = prob.value_and_grad(m0, include_reg=False, preconditioned=False)

    def explicit(g):
        return 1e6 * g

    result = minimize(
        prob,
        m0,
        method="lbfgs",
        precond=explicit,
        niter_max=1,
        verbose=False,
    )
    expected = 10.0 / float(explicit(raw).abs().max())
    assert result.meta["scale_factor"] == pytest.approx(expected)
    assert result.niter == 1
    assert result.J_history[-1] < result.J_history[0]
