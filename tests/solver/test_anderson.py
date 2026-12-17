"""Correctness tests for ``swit.solver.optim.anderson``.

Self-contained analytic problems (CPU float64), mirroring ``test_optim.py``:
convergence to a known minimum for all four method names, the monotonicity
guarantees (line search for ``aa``, the guard for ``aap``), box constraints,
the GMRES-like finite termination of full-memory AAP on a quadratic, the
per-iteration evaluation accounting, and option validation.
"""

from __future__ import annotations

import itertools

import pytest
import torch

from swit.solver.optim import (
    AlternatingAndersonPicard,
    AndersonAcceleration,
    minimize,
)
from swit.solver.optim.base import get_optimizer_cls

DTYPE = torch.float64
METHODS = ["aa", "paa", "aap", "paap"]

#: A stable Picard map for the analytic problems: the driver calibrates the
#: objective so one unit Picard step moves the model by at most ``grad_scale``,
#: and these problems live on O(1) scales.
AAP_OPTS = dict(grad_scale=1.0)


# --------------------------------------------------------------------------- #
#  Analytic problems (as in test_optim.py)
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


class Rosenbrock:
    def __init__(self, shape):
        self.shape, self.regularizer = shape, None

    @staticmethod
    def _val(x):
        return (100.0 * (x[1:] - x[:-1] ** 2) ** 2 + (1.0 - x[:-1]) ** 2).sum()

    def value_and_grad(self, m, include_reg=True, preconditioned=False, metric=True):
        x = m.flatten().detach().clone().requires_grad_(True)
        (g,) = torch.autograd.grad(self._val(x), x)
        return float(self._val(x.detach())), g.view(self.shape)

    def precondition(self, g):
        return g


def _spd(n, seed, cond=20.0):
    gen = torch.Generator().manual_seed(seed)
    Q, _ = torch.linalg.qr(torch.randn(n, n, generator=gen, dtype=DTYPE))
    eig = torch.linspace(1.0, cond, n, dtype=DTYPE)
    return (Q * eig) @ Q.T


def quadratic(n=8, seed=0, precond=False):
    A = _spd(n, seed)
    gen = torch.Generator().manual_seed(seed + 1)
    mstar = torch.randn(n, generator=gen, dtype=DTYPE)
    P = torch.diag(1.0 / torch.diag(A)) if precond else None
    return Quadratic(A, mstar, (n,), P=P), mstar


def m0_of(n):
    gen = torch.Generator().manual_seed(99)
    return torch.randn(n, generator=gen, dtype=DTYPE)


# --------------------------------------------------------------------------- #
#  Tests
# --------------------------------------------------------------------------- #
def test_registry_and_aliases():
    assert get_optimizer_cls("aa") is AndersonAcceleration
    assert get_optimizer_cls("aap") is AlternatingAndersonPicard


@pytest.mark.parametrize("reg", [0.0, 1e-14])
def test_mixing_matches_constrained_least_squares(reg):
    # _mixed_step must reproduce the paper's constrained form (eqs. (2.1)-(2.3)):
    #   alpha = argmin ||F alpha||  s.t.  sum(alpha) = 1
    #   x_new = X alpha + beta * F alpha
    # solved here directly via the KKT system — and must be anchor-independent.
    from swit.solver.optim.anderson import _mixed_step

    gen = torch.Generator().manual_seed(7)
    n, m, beta = 12, 4, 0.7
    xs = [torch.randn(n, generator=gen, dtype=DTYPE) for _ in range(m + 1)]
    fs = [torch.randn(n, generator=gen, dtype=DTYPE) for _ in range(m + 1)]
    X, F = torch.stack(xs, dim=1), torch.stack(fs, dim=1)
    K = torch.zeros(m + 2, m + 2, dtype=DTYPE)
    K[: m + 1, : m + 1] = F.T @ F
    K[m + 1, : m + 1] = 1.0
    K[: m + 1, m + 1] = 1.0
    rhs = torch.zeros(m + 2, dtype=DTYPE)
    rhs[m + 1] = 1.0
    alpha = torch.linalg.solve(K, rhs)[: m + 1]
    x_direct = X @ alpha + beta * (F @ alpha)

    for anchor in (0, -1):  # AAP (cycle start) and classical AA (latest) anchors
        step, ok = _mixed_step(xs, fs, anchor=anchor, damping=beta, reg=reg)
        assert ok
        torch.testing.assert_close(xs[anchor] + step, x_direct, rtol=1e-7, atol=1e-9)


@pytest.mark.parametrize("method", METHODS)
def test_converges_to_known_minimum(method):
    pc = method.startswith("p")
    prob, mstar = quadratic(8, seed=0, precond=pc)
    extra = AAP_OPTS if method.endswith("aap") else {}
    res = minimize(
        prob, m0_of(8), method=method, niter_max=100, conv=1e-14, verbose=False, **extra
    )
    assert res.success
    assert torch.linalg.vector_norm(res.m - mstar) < 1e-5


def test_aa_cost_decreases_monotonically():
    # aa goes through the Wolfe line search: strict decrease per accepted step.
    prob, _ = quadratic(10, seed=3)
    res = minimize(prob, m0_of(10), method="aa", niter_max=25, conv=1e-14, verbose=False)
    J = res.J_history
    assert all(b <= a + 1e-12 for a, b in itertools.pairwise(J))
    assert J[-1] < J[0]


def test_aap_guard_is_monotone():
    # With the guard on (default), every accepted AAP iterate decreases J.
    prob, _ = quadratic(10, seed=3)
    res = minimize(
        prob, m0_of(10), method="aap", niter_max=25, conv=1e-14, verbose=False, **AAP_OPTS
    )
    J = res.J_history
    assert all(b <= a + 1e-12 for a, b in itertools.pairwise(J))
    assert J[-1] < J[0]


@pytest.mark.parametrize("method", ["aa", "aap"])
def test_rosenbrock_makes_progress(method):
    prob = Rosenbrock((6,))
    m0 = torch.full((6,), -0.5, dtype=DTYPE)
    opts = dict(grad_scale=0.5, aap_picard=10) if method == "aap" else {}
    res = minimize(prob, m0, method=method, niter_max=200, conv=1e-14, verbose=False, **opts)
    assert res.J_history[-1] < 1e-2 * res.J_history[0]


@pytest.mark.parametrize("method", ["aa", "aap"])
def test_bounds_are_respected(method):
    prob, _ = quadratic(10, seed=5)
    lb = torch.full((10,), -0.25, dtype=DTYPE)
    ub = torch.full((10,), 0.25, dtype=DTYPE)
    extra = AAP_OPTS if method == "aap" else {}
    res = minimize(
        prob,
        torch.zeros(10, dtype=DTYPE),
        method=method,
        bounds=(lb, ub),
        niter_max=20,
        verbose=False,
        **extra,
    )
    assert torch.all(res.m >= lb - 1e-9)
    assert torch.all(res.m <= ub + 1e-9)


def test_aap_full_memory_is_gmres_like():
    # On an n-dim quadratic with a stable Picard map, AAP(n) is equivalent to
    # restarted GMRES(n) + a Picard step, so it terminates in a few global
    # iterations rather than O(n) of them.
    n = 8
    prob, mstar = quadratic(n, seed=0)
    res = minimize(
        prob,
        m0_of(n),
        method="aap",
        niter_max=30,
        conv=1e-14,
        aap_picard=n,
        verbose=False,
        **AAP_OPTS,
    )
    assert res.success
    assert res.niter <= n
    assert torch.linalg.vector_norm(res.m - mstar) < 1e-4


def test_aap_evaluation_accounting():
    # Each global iteration costs picard + 1 evaluations (m Picard points and
    # the mixed point), reported through the n_ls column.
    prob, _ = quadratic(8, seed=0)
    res = minimize(
        prob, m0_of(8), method="aap", niter_max=3, aap_picard=4, verbose=False, **AAP_OPTS
    )
    assert all(rec["n_ls"] == 5 for rec in res.history[1:])


def test_aa_options_accepted():
    prob, mstar = quadratic(8, seed=1)
    res = minimize(
        prob,
        m0_of(8),
        method="aa",
        niter_max=100,
        conv=1e-14,
        aa_memory=3,
        aa_damping=0.9,
        aa_reg=1e-10,
        verbose=False,
    )
    assert res.success


def test_unknown_option_rejected():
    prob, _ = quadratic(6, seed=0)
    with pytest.raises(TypeError, match="unknown minimize"):
        minimize(prob, m0_of(6), method="aap", aap_bogus=1, verbose=False)


def test_aap_stops_cleanly_when_picard_diverges():
    # A wildly unstable Picard map (huge steps): the guard must stop the run on
    # the last accepted iterate instead of returning a blown-up model.
    prob, _ = quadratic(8, seed=0)
    m0 = m0_of(8)
    res = minimize(
        prob,
        m0.clone(),
        method="aap",
        niter_max=10,
        aap_step=1e6,
        verbose=False,
    )
    assert bool(torch.isfinite(res.m).all())
