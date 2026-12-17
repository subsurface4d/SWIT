"""Bayesian-stack tests on a 2-D conjugate-Gaussian posterior.

Harness: prior ``N(0, 1)`` per component, Gaussian likelihood with one
observation ``y`` and noise std ``s``, so the exact posterior is
``N(y / (1 + s^2), s^2 / (1 + s^2))`` per component. Every strategy is
checked for moment recovery against these closed-form values, plus
regression coverage for the swit-prior/Pyro bridge (M2), the fallback-MH
safeguards (M10), thinning, and the unknown-option warning.

Moment tolerances (documented): NUTS / fallback MH mean within 0.15 and
std within 25% of target; SVI mean within 0.15, std within 30%; SVGD std
within 40% (short run, particles are underdispersed early).
"""

from __future__ import annotations

import logging

import pytest
import torch

import swit.solver.bayes as bayes
import swit.solver.bayes.mcmc as mcmc_mod
from swit.core.spaces import VectorSpace
from swit.problem import priors

# Conjugate setup: prior N(0,1), likelihood N(m, S**2) with one observation.
_Y = torch.tensor([1.0, -0.5])
_S = 0.5
_POST_MEAN = _Y / (1.0 + _S**2)
_POST_STD = (_S**2 / (1.0 + _S**2)) ** 0.5  # ~0.4472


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


@pytest.fixture()
def problem():
    return ConjugateGaussianProblem()


@pytest.fixture()
def force_fallback_mh(monkeypatch):
    """Make RWMHStrategy take the torch-only fallback path."""

    def broken():
        raise ImportError("pyro disabled for this test")

    monkeypatch.setattr(mcmc_mod, "_pyro_mcmc", broken)


def _check_moments(post, mean_atol, std_rtol):
    mean, std = post.mean(), post.std()
    assert torch.allclose(mean, _POST_MEAN, atol=mean_atol), mean
    assert ((std - _POST_STD).abs() / _POST_STD < std_rtol).all(), std


# ---------------------------------------------------------------------------
# Moment recovery
# ---------------------------------------------------------------------------
def test_nuts_moment_recovery(problem):
    post = bayes.sample(
        problem, "nuts", chains=2, warmup=150, draws=300, progress=False
    )
    assert tuple(post.samples.shape) == (2, 300, 2)
    _check_moments(post, mean_atol=0.15, std_rtol=0.25)


def test_fallback_mh_moment_recovery(problem, force_fallback_mh):
    post = bayes.sample(
        problem, "rwmh", chains=2, warmup=300, draws=600, progress=False
    )
    assert post.metadata["implementation"] == "swit-fallback-mh"
    _check_moments(post, mean_atol=0.15, std_rtol=0.25)
    for stats in post.metadata["chain_stats"]:
        assert stats["acceptance rate"] > 0.0


def test_svi_moment_recovery(problem):
    post = bayes.fit(problem, "normal", steps=800, lr=0.05, n_samples=800)
    _check_moments(post, mean_atol=0.15, std_rtol=0.30)


def test_pyro_svgd_moment_recovery(problem):
    # Short Pyro-SVGD runs stay underdispersed; std tolerance is 40%.
    post = bayes.svgd(problem, n_particles=24, steps=300, lr=0.08)
    assert tuple(post.samples.shape) == (24, 2)
    _check_moments(post, mean_atol=0.2, std_rtol=0.40)


# ---------------------------------------------------------------------------
# M2 — swit priors through Pyro (regression: used to crash)
# ---------------------------------------------------------------------------
def test_fit_with_swit_prior_runs(problem):
    post = bayes.fit(problem, steps=10, n_samples=5)
    assert post.kind == "vi"


def test_pyro_rwmh_with_swit_prior_runs(problem):
    post = bayes.sample(problem, "rwmh", chains=1, warmup=20, draws=20, progress=False)
    assert post.metadata["implementation"] == "pyro.RandomWalkKernel"
    assert tuple(post.samples.shape) == (1, 20, 2)


def test_all_prior_factories_bridge_to_pyro():
    from swit.solver.bayes.base import _as_pyro_distribution

    space = VectorSpace(shape=(2,))
    factory_calls = [
        priors.gaussian(space, 0.0, 1.0),
        priors.uniform(space, -1.0, 1.0),
        priors.laplace(space, 0.0, 1.0),
        priors.lognormal(space, 0.0, 0.5),
    ]
    for dist in factory_calls:
        wrapped = _as_pyro_distribution(dist)
        assert wrapped.event_dim == 1  # TorchDistributionMixin API
        assert callable(wrapped)
        assert tuple(wrapped().shape) == (2,)
        # the original instance stays a plain torch distribution
        assert not hasattr(dist, "event_dim")


def test_lognormal_prior_end_to_end():
    prob = ConjugateGaussianProblem(
        prior=priors.lognormal(VectorSpace(shape=(2,)), 0.0, 0.5),
        m0=torch.ones(2),
    )
    post = bayes.fit(prob, steps=10, n_samples=5)
    assert post.kind == "vi"


# ---------------------------------------------------------------------------
# M10 — fallback MH safeguards
# ---------------------------------------------------------------------------
def test_fallback_mh_nan_at_m0_raises(force_fallback_mh):
    class NaNProblem(ConjugateGaussianProblem):
        def log_likelihood(self, m):
            return m.sum() * float("nan")

    with pytest.raises(ValueError, match="non-finite log-posterior"):
        bayes.sample(NaNProblem(), "rwmh", chains=1, warmup=5, draws=5, progress=False)


def test_init_jitter_spreads_chain_starts(problem, force_fallback_mh):
    # A near-zero step size freezes each chain at its start, exposing it.
    post = bayes.sample(
        problem,
        "rwmh",
        chains=3,
        warmup=0,
        draws=1,
        progress=False,
        init_jitter=0.5,
        init_step_size=1e-9,
    )
    starts = post.samples[:, 0, :]
    assert torch.allclose(starts[0], problem.m0, atol=1e-6)  # chain 0 at m0
    assert not torch.allclose(starts[1], starts[0])
    assert not torch.allclose(starts[2], starts[1])


def test_init_jitter_zero_logs_rhat_note(problem, force_fallback_mh, caplog):
    with caplog.at_level(logging.INFO, logger="swit"):
        bayes.sample(problem, "rwmh", chains=2, warmup=2, draws=2, progress=False)
    assert any("init_jitter" in r.message for r in caplog.records)


# ---------------------------------------------------------------------------
# Thinning
# ---------------------------------------------------------------------------
def test_thin_reduces_stored_draws_fallback(problem, force_fallback_mh):
    post = bayes.sample(
        problem, "rwmh", chains=2, warmup=10, draws=100, thin=5, progress=False
    )
    assert tuple(post.samples.shape) == (2, 20, 2)
    assert post.metadata["thin"] == 5
    assert post.metadata["draws_stored"] == 20
    assert post.metadata["draws"] == 100


def test_thin_reduces_stored_draws_nuts(problem):
    post = bayes.sample(
        problem, "nuts", chains=1, warmup=20, draws=30, thin=3, progress=False
    )
    assert tuple(post.samples.shape) == (1, 10, 2)
    assert post.metadata["thin"] == 3


def test_thin_validates(problem):
    with pytest.raises(ValueError, match="thin"):
        bayes.sample(
            problem, "rwmh", chains=1, warmup=2, draws=4, thin=0, progress=False
        )


# ---------------------------------------------------------------------------
# Unknown-option swallowing / stats
# ---------------------------------------------------------------------------
def test_unknown_option_warns_on_fallback(problem, force_fallback_mh, caplog):
    with caplog.at_level(logging.WARNING, logger="swit"):
        bayes.sample(
            problem,
            "rwmh",
            chains=1,
            warmup=5,
            draws=5,
            progress=False,
            target_accept=0.9,  # typo for target_accept_prob
        )
    warned = [r for r in caplog.records if "target_accept" in r.message]
    assert warned and "ignoring unsupported option" in warned[0].message


def test_mean_accept_prob_is_real(problem):
    post = bayes.sample(problem, "nuts", chains=1, warmup=50, draws=50, progress=False)
    accept = post.metadata["chain_stats"][0]["mean_accept_prob"]
    assert 0.0 < accept <= 1.0
