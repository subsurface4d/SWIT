"""Tests for the preconditioner factories (``swit/problem/preconditioners.py``).

Covers the mask and illumination factories, the large-model-safe
percentile clip, composition semantics, and the ``prior_distribution``
contract shared by ``Problem``/``JointProblem``.
"""

from __future__ import annotations

import pytest
import torch

from swit.core import runtime
from swit.core.spaces import ModelSpace
from swit.operators.basic import Diagonal
from swit.problem import preconditioners as pc


@pytest.fixture(autouse=True)
def _cpu_runtime():
    with runtime.use(device="cpu", dtype="float32"):
        yield


@pytest.fixture
def space() -> ModelSpace:
    return ModelSpace(n=(6, 8), d=(10.0, 10.0), fields=("vp",))


# ---------------------------------------------------------------------------
# mask
# ---------------------------------------------------------------------------
def test_mask_freezes_region(space):
    keep = torch.ones(space.shape, dtype=torch.bool)
    keep[:, :2, :] = False  # freeze the top two rows (water column)
    P = pc.mask(space, keep)
    g = space.randn()
    out = P(g)
    assert torch.all(out[:, :2, :] == 0.0)
    assert torch.equal(out[:, 2:, :], g[:, 2:, :])


def test_mask_accepts_float_weights(space):
    keep = torch.full(space.shape, 0.5)
    out = pc.mask(space, keep)(space.ones())
    assert torch.allclose(out, torch.full(space.shape, 0.5))


def test_mask_is_operator(space):
    assert isinstance(pc.mask(space, torch.ones(space.shape)), Diagonal)


# ---------------------------------------------------------------------------
# illumination
# ---------------------------------------------------------------------------
def test_illumination_weights_formula(space):
    e = torch.rand(space.shape) + 0.1
    P = pc.illumination(space, e, power=1.0, eps=1e-6)
    g = space.ones()
    expected = 1.0 / (e + 1e-6 * e.max())
    assert torch.allclose(P(g), expected, rtol=1e-6)


def test_illumination_boosts_poorly_lit_regions(space):
    e = torch.ones(space.shape)
    e[:, -1, :] = 1e-3  # deep row: weak illumination
    out = pc.illumination(space, e)(space.ones())
    assert float(out[:, -1, :].mean()) > 100 * float(out[:, 0, :].mean())


def test_illumination_validation(space):
    with pytest.raises(ValueError, match="power"):
        pc.illumination(space, torch.ones(space.shape), power=0.0)
    with pytest.raises(ValueError, match="eps"):
        pc.illumination(space, torch.ones(space.shape), eps=0.0)
    with pytest.raises(ValueError, match="nonnegative"):
        pc.illumination(space, -torch.ones(space.shape))


# ---------------------------------------------------------------------------
# GradientClip percentile (kthvalue path)
# ---------------------------------------------------------------------------
def test_gradient_clip_percentile_matches_order_statistic():
    g = torch.randn(1000)
    clip = pc.GradientClip(percentile=99.0)
    out = clip(g)
    flat = g.abs()
    k = round(0.99 * (flat.numel() - 1)) + 1
    val = flat.kthvalue(k).values
    assert float(out.abs().max()) <= float(val) + 1e-7
    # percentile=100 clips at the exact max: a no-op
    assert torch.equal(pc.GradientClip(percentile=100.0)(g), g)


def test_gradient_clip_close_to_quantile_small():
    g = torch.randn(5000, dtype=torch.float64)
    clipped = pc.GradientClip(percentile=95.0)(g)
    q = torch.quantile(g.abs(), 0.95)
    assert float(clipped.abs().max()) == pytest.approx(float(q), rel=5e-3)


# ---------------------------------------------------------------------------
# compose / Problem._compose consistency
# ---------------------------------------------------------------------------
def test_problem_compose_uses_shared_compose(space):
    from swit.problem.problem import _compose

    a = pc.mask(space, torch.ones(space.shape) * 2.0)
    b = pc.mask(space, torch.ones(space.shape) * 3.0)
    g = space.ones()
    assert torch.allclose(_compose([a, b])(g), b(a(g)))
    assert _compose(None) is None
    assert _compose(a) is a


# ---------------------------------------------------------------------------
# prior_distribution contract (Problem vs JointProblem)
# ---------------------------------------------------------------------------
def test_prior_distribution_contract():
    from swit.operators.basic import Identity
    from swit.problem import priors
    from swit.problem.problem import JointProblem, Problem

    space = ModelSpace(n=(3, 4), d=(10.0, 10.0))
    F = Identity(space)
    d_obs = space.zeros()
    p = Problem(F, d_obs, space.zeros())
    with pytest.raises(ValueError, match="prior"):
        _ = p.prior_distribution
    jp = JointProblem([p])
    assert jp.prior is None  # scan yields None without raising
    with pytest.raises(ValueError, match="prior"):
        _ = jp.prior_distribution

    prior = priors.gaussian(space, 0.0, 1.0)
    p2 = Problem(F, d_obs, space.zeros(), prior=prior)
    assert p2.prior_distribution is prior
    assert JointProblem([p2]).prior_distribution is prior
