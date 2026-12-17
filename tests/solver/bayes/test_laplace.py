"""Laplace-approximation tests on the 2-D conjugate-Gaussian posterior.

Harness (same as ``test_bayes.py``): prior ``N(0, 1)`` per component,
Gaussian likelihood with one observation ``y`` and noise std ``s``. The
posterior is exactly Gaussian, ``N(y / (1 + s^2), s^2 / (1 + s^2))`` per
component, so at the true MAP the Laplace approximation is not
approximate: the Hessian of the negative log posterior is
``(1 + 1/s^2) I`` and the recovered covariance must match the analytic
one to numerical precision — a much tighter check than the moment
tolerances of the sampling strategies. Also covered: sample-moment
recovery, the stationarity diagnostic, tempering, non-positive-definite
rejection, the reduced-space dimension guard, and jitter.
"""

from __future__ import annotations

import logging

import pytest
import torch

import swit.solver.bayes as bayes
from swit.core.spaces import VectorSpace
from swit.problem import priors

# Conjugate setup: prior N(0,1), likelihood N(m, S**2) with one observation.
_Y = torch.tensor([1.0, -0.5])
_S = 0.5
_POST_MEAN = _Y / (1.0 + _S**2)
_POST_VAR = _S**2 / (1.0 + _S**2)  # 0.2 exactly
#: Hessian of -log p(m|d): prior I + likelihood I/s^2.
_H_DIAG = 1.0 + 1.0 / _S**2  # = 1 / _POST_VAR


class ConjugateGaussianProblem:
    """Duck-typed Problem with a known 2-D Gaussian posterior."""

    def __init__(self, prior=None, m0=None):
        self.model_space = VectorSpace(shape=(2,))
        self.prior = (
            prior if prior is not None else priors.gaussian(self.model_space, 0.0, 1.0)
        )
        self.m0 = torch.zeros(2) if m0 is None else m0

    def log_likelihood(self, m):
        return -((m - _Y) ** 2).sum() / (2.0 * _S**2)

    def log_prior(self, m):
        return self.prior.log_prob(m)

    def log_prob(self, m):
        return self.log_likelihood(m) + self.log_prior(m)

    def sample_prior(self, sample_shape=()):
        return self.prior.sample(torch.Size(sample_shape))


class ConcaveProblem(ConjugateGaussianProblem):
    """log_prob is convex -> negative-definite Laplace Hessian."""

    def log_prob(self, m):
        return (m**2).sum()


@pytest.fixture()
def problem():
    return ConjugateGaussianProblem()


def _analytic_cov():
    return _POST_VAR * torch.eye(2, dtype=torch.float64)


# ---------------------------------------------------------------------------
# Exactness at the MAP (the posterior is Gaussian)
# ---------------------------------------------------------------------------
def test_laplace_recovers_analytic_covariance(problem):
    post = bayes.laplace(problem, _POST_MEAN, n_samples=4000, seed=0, progress=False)
    assert post.kind == "laplace"
    assert tuple(post.samples.shape) == (1, 4000, 2)

    cov = torch.as_tensor(post.metadata["covariance"], dtype=torch.float64)
    assert torch.allclose(cov, _analytic_cov(), atol=1e-5)
    evals = torch.tensor(post.metadata["eigenvalues"], dtype=torch.float64)
    assert torch.allclose(
        evals, torch.full((2,), _H_DIAG, dtype=torch.float64), atol=1e-5
    )
    # expanded at the exact MAP: the gradient diagnostic is ~0
    assert post.metadata["map_grad_norm"] < 1e-5

    # sampled moments track the analytic posterior
    assert torch.allclose(post.mean(), _POST_MEAN, atol=0.05)
    std_target = _POST_VAR**0.5
    assert ((post.std() - std_target).abs() / std_target < 0.10).all()


def test_laplace_draws_are_seeded(problem):
    a = bayes.laplace(problem, _POST_MEAN, n_samples=16, seed=3, progress=False)
    b = bayes.laplace(problem, _POST_MEAN, n_samples=16, seed=3, progress=False)
    c = bayes.laplace(problem, _POST_MEAN, n_samples=16, seed=4, progress=False)
    assert torch.equal(a.samples, b.samples)
    assert not torch.equal(a.samples, c.samples)


def test_laplace_temperature_scales_covariance(problem):
    cold = bayes.laplace(problem, _POST_MEAN, n_samples=8, progress=False)
    hot = bayes.laplace(
        problem, _POST_MEAN, n_samples=8, temperature=4.0, progress=False
    )
    cov_cold = torch.as_tensor(cold.metadata["covariance"])
    cov_hot = torch.as_tensor(hot.metadata["covariance"])
    assert torch.allclose(cov_hot, 4.0 * cov_cold, rtol=1e-5)


# ---------------------------------------------------------------------------
# Diagnostics and guards
# ---------------------------------------------------------------------------
def test_laplace_default_expansion_point_warns(problem, caplog):
    """init=None expands at m0 with a warning; the diagnostic is nonzero
    there (m0=0 is not the MAP of this posterior)."""
    with caplog.at_level(logging.WARNING, logger="swit"):
        post = bayes.laplace(problem, n_samples=8, progress=False)
    assert any("m0" in rec.message for rec in caplog.records)
    assert post.metadata["map_grad_norm"] > 1.0


def test_laplace_rejects_nonpositive_hessian():
    with pytest.raises(ValueError, match="not positive definite"):
        bayes.laplace(ConcaveProblem(), _POST_MEAN, n_samples=8, progress=False)


class NaNProblem(ConjugateGaussianProblem):
    """log_prob whose curvature is non-finite (nonlinear, so the second
    backward has a graph to differentiate)."""

    def log_prob(self, m):
        return -(m**4).sum() * float("nan")


def test_laplace_rejects_nonfinite_hessian():
    with pytest.raises(ValueError, match="non-finite"):
        bayes.laplace(NaNProblem(), _POST_MEAN, n_samples=8, progress=False)


def test_laplace_jitter_restores_definiteness():
    """Diagonal loading is applied before the eigendecomposition and can
    rescue an indefinite Hessian: here H = -2I, so jitter=3 gives I."""
    post = bayes.laplace(
        ConcaveProblem(),
        _POST_MEAN,
        n_samples=8,
        jitter=3.0,
        progress=False,
    )
    evals = torch.tensor(post.metadata["eigenvalues"], dtype=torch.float64)
    assert torch.allclose(evals, torch.ones(2, dtype=torch.float64), atol=1e-5)


def test_laplace_dimension_guard(problem):
    with pytest.raises(ValueError, match="max_dim"):
        bayes.laplace(problem, _POST_MEAN, n_samples=8, max_dim=1, progress=False)


def test_laplace_unknown_option_warns(problem, caplog):
    with caplog.at_level(logging.WARNING, logger="swit"):
        bayes.laplace(problem, _POST_MEAN, n_samples=8, progress=False, bogus_option=1)
    assert any("bogus_option" in rec.message for rec in caplog.records)
