"""Real Problem posterior normalization, sharding, and zero-start inversion."""

import pytest
import torch

from swit.core import distributed, runtime
from swit.core.spaces import DataSpace, VectorSpace
from swit.io.store import InMemoryShotStore
from swit.operators.base import Operator
from swit.problem.priors import gaussian
from swit.problem.problem import JointProblem, Problem
from swit.solver.optim.minimize import minimize


class Repeat(Operator):
    """One parameter predicts every sample, with real shot batching."""

    linearity = "linear"

    def __init__(self):
        super().__init__(VectorSpace((1,)), DataSpace(3, 2, 5, 0.01))

    def forward(self, m, shot_idxs=None, **kw):
        nsrc = self.range.nsrc if shot_idxs is None else len(shot_idxs)
        return m.reshape(1, 1, 1, 1).expand(1, nsrc, 2, 5)


@pytest.fixture()
def problem():
    with runtime.use(device="cpu", dtype="float64"):
        F = Repeat()
        yield Problem(
            F,
            F.range.ones(),
            F.domain.full(0.2),
            prior=gaussian(F.domain, 0.0, 1.0),
            sigma=0.5,
            nsrc_per_batch=2,
        )


def test_posterior_value_gradient_and_single_component_joint(problem):
    m = problem.m0.clone().requires_grad_()
    n = problem.F.range.size
    expected = -n * ((m - 1) ** 2).sum() / (2 * problem.sigma**2)
    expected = expected + problem.log_prior(m)
    for value in (
        problem.log_prob(m),
        problem.log_likelihood(m) + problem.log_prior(m),
        JointProblem([problem]).log_prob(m),
    ):
        torch.testing.assert_close(value, expected)
        (g,) = torch.autograd.grad(value, m, retain_graph=True)
        torch.testing.assert_close(g, n * (1 - m) / problem.sigma**2 - m)


@pytest.mark.parametrize("ranks", [2, 5])
def test_local_potentials_reconstruct_global_value_and_gradient(
    problem, monkeypatch, ranks
):
    """Uneven shards, including empty ranks, must count the prior once."""
    m = problem.m0.clone().requires_grad_()
    full = problem.log_prob(m)
    (full_grad,) = torch.autograd.grad(full, m)
    # No process group: AllReduceSum leaves each local contribution alone.
    monkeypatch.setattr(distributed, "world_size", lambda: ranks)
    values, grads = [], []
    for rank in range(ranks):
        monkeypatch.setattr(
            distributed, "shard_shots", lambda n, rank=rank: list(range(rank, n, ranks))
        )
        value = problem.log_prob(m)
        values.append(value.detach())
        grads.append(torch.autograd.grad(value, m)[0])
    torch.testing.assert_close(torch.stack(values).sum(), full)
    torch.testing.assert_close(torch.stack(grads).sum(0), full_grad)


def test_zero_start_inversion_recovers_nonzero_signal(problem):
    result = minimize(
        problem,
        torch.zeros_like(problem.m0),
        method="lbfgs",
        calibrate=False,
        niter_max=5,
        verbose=False,
    )
    assert result.success and result.niter > 0
    torch.testing.assert_close(result.m, torch.ones_like(result.m))


def test_store_mask_excludes_padded_observations(problem):
    F = problem.F
    observed = F.range.ones()
    observed[:, 0, 0] = 0  # padding, explicitly marked as missing
    mask = torch.ones(3, 2, dtype=torch.bool)
    mask[0, 0] = False
    store = InMemoryShotStore(F.range, observed, rec_mask=mask)
    p = Problem(F, store, nsrc_per_batch=2)
    assert p.value(F.domain.ones()) == 0
    # Without a missing-data mask, a recorded zero is a real observation.
    assert Problem(F, observed).value(F.domain.ones()) > 0


def test_pyro_model_and_hmc_potential_use_the_same_posterior(problem):
    pyro = pytest.importorskip("pyro")
    from swit.solver.bayes.base import _distributed_potential, _pyro_model

    m = problem.m0.clone().requires_grad_()
    model = pyro.poutine.condition(_pyro_model(problem), data={"m": m})
    trace = pyro.poutine.trace(model).get_trace()
    pyro_logp = trace.log_prob_sum()
    hmc_logp = -_distributed_potential(problem)({"m": m})
    torch.testing.assert_close(pyro_logp, hmc_logp)
    torch.testing.assert_close(
        torch.autograd.grad(pyro_logp, m)[0],
        torch.autograd.grad(hmc_logp, m)[0],
    )


def test_laplace_matches_conjugate_gaussian_posterior(problem):
    from swit.solver.bayes.laplace import LaplaceStrategy

    precision = 1 + problem.F.range.size / problem.sigma**2
    mean = problem.m0.new_tensor([1 - 1 / precision])
    post = LaplaceStrategy(n_samples=4, progress=False).run(problem, init=mean)
    assert post.metadata["covariance"].item() == pytest.approx(1 / precision)
    assert post.metadata["map_grad_norm"] < 1e-10
