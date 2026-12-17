"""Eikonal second derivatives: explicit capability guard and exact tape path."""

import numpy as np
import pytest
import torch

from swit.core import runtime
from swit.core.acquisition import Acquisition
from swit.core.spaces import ModelSpace, VectorSpace
from swit.operators.base import Operator
from swit.physics.eikonal.propagator import EikonalPropagator
from swit.problem.priors import gaussian
from swit.problem.problem import Problem
from swit.solver.bayes.laplace import LaplaceStrategy
from swit.solver.optim.minimize import minimize


@pytest.fixture()
def make_problem():
    with runtime.use(device="cpu", dtype="float64"):
        space = ModelSpace(n=(9, 9), d=(10.0, 10.0), fields=["vp"])
        acq = Acquisition(
            src_coord=np.array([[40.0, 10.0]]),
            rec_coord=np.array([[40.0, 70.0], [20.0, 70.0]]),
            nt=1,
            dt=0.001,
        )

        class Uniform(Operator):
            linearity = "linear"

            def __init__(self):
                super().__init__(VectorSpace((1,)), space)

            def forward(self, x, **kw):
                return x.reshape(1, 1, 1).expand(space.shape)

        def build(mode):
            M = Uniform()
            F = EikonalPropagator(space, acq, options={"grad_mode": mode, "tol": 1e-12})
            m = M.domain.full(2000.0)
            return Problem(
                F,
                F.simulate(M(m)),
                m,
                map=M,
                prior=gaussian(M.domain, 2000.0, 200.0),
                sigma=0.001,
            )

        yield build


@pytest.mark.parametrize("consumer", ["hvp", "trn", "laplace"])
def test_implicit_rejects_second_derivatives(make_problem, consumer):
    p = make_problem("implicit")
    m = p.m0 + 100
    # Ordinary first derivatives are still supported.
    assert torch.isfinite(p.gradient(m)).all()
    with pytest.raises(NotImplementedError, match="grad_mode='tape'"):
        if consumer == "hvp":
            p.hvp(m, torch.ones_like(m))
        elif consumer == "trn":
            minimize(p, m, method="trn", calibrate=False, niter_max=1, verbose=False)
        else:
            LaplaceStrategy(n_samples=4, progress=False).run(p, init=p.m0)


@pytest.mark.parametrize("offset", [0.0, 100.0])
def test_tape_hvp_matches_finite_differences(make_problem, offset):
    p = make_problem("tape")
    m = p.m0 + offset
    eps = 0.01
    fd = (p.gradient(m + eps) - p.gradient(m - eps)) / (2 * eps)
    hvp = p.hvp(m, torch.ones_like(m))
    torch.testing.assert_close(hvp, fd, rtol=1e-6, atol=1e-16)
    assert hvp.item() > 0


def test_tape_laplace_recovers_analytic_curvature(make_problem):
    p = make_problem("tape")
    post = LaplaceStrategy(n_samples=4, progress=False).run(p, init=p.m0)
    # T = distance / v; at an exact fit Hessian = sum(T'(v)^2)/sigma^2 + prior.
    distances_squared = 60.0**2 + (60.0**2 + 20.0**2)
    curvature = distances_squared / (2000.0**4 * p.sigma**2) + 1 / 200.0**2
    assert post.metadata["covariance"].item() == pytest.approx(1 / curvature, rel=1e-6)
