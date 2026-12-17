"""Uniform `get()`/`available()` across strategy modules, and Problem's
resolution policy: the misfit accepts str/type/instance, while every other
strategy slot must be a pre-built instance (review items #1, #2)."""

from __future__ import annotations

import pytest
import torch

from swit.core.spaces import Axis, ModelSpace, VectorSpace
from swit.problem import (
    misfits,
    preconditioners,
    preprocessors,
    priors,
    regularizers,
)
from swit.problem.misfits import CC, L2
from swit.problem.preprocessors import TraceNormalizer
from swit.problem.problem import Problem
from swit.problem.regularizers import Tikhonov

STRATEGY_MODULES = [misfits, regularizers, preprocessors, priors, preconditioners]


# ---------------------------------------------------------------------------
# #1 — uniform registry surface
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "mod", STRATEGY_MODULES, ids=lambda m: m.__name__.split(".")[-1]
)
def test_get_available_uniform(mod) -> None:
    """Every strategy module exposes get()/available() with the same shape."""
    names = mod.available()
    assert isinstance(names, tuple) and names == tuple(sorted(names)) and names
    for name in names:
        assert mod.get(name) is mod.get(name.upper())  # case-insensitive
    with pytest.raises(ValueError, match="available:"):
        mod.get("definitely_not_a_strategy")


def test_config_names_are_resolvable() -> None:
    """Drift guard: every name the YAML schema accepts resolves in its module."""
    from swit.workflow import schema

    assert set(schema.MISFITS) == set(misfits.available())
    assert set(schema.PRIORS) == set(priors.available())
    assert set(schema.REGULARIZERS) <= set(regularizers.available())


def test_preconditioner_registry_is_the_config_tier_only() -> None:
    """mask/illumination/GradientClip are API-only — public but unregistered."""
    assert set(preconditioners.available()) == {
        "smoothing",
        "depth_scaling",
        "wavenumber",
    }
    for api_only in ("mask", "illumination"):
        assert hasattr(preconditioners, api_only)
        with pytest.raises(ValueError):
            preconditioners.get(api_only)


# ---------------------------------------------------------------------------
# #2 — Problem resolves misfit from str | type | instance; every OTHER slot
#      must be a pre-built instance (names and classes are rejected).
# ---------------------------------------------------------------------------
class _FakeF:
    """Minimal physics stand-in: construction only reads domain/range."""

    def __init__(self, domain: VectorSpace, range_: VectorSpace):
        self.domain = domain
        self.range = range_
        self.label = "fakeF"


@pytest.fixture()
def fake_problem_parts():
    model = ModelSpace(n=(12, 16), d=(10.0, 10.0), fields=["vp"])
    data = VectorSpace(axes=[Axis("rec", 5), Axis("time", 8, d=0.002)], label="data")
    F = _FakeF(model, data)
    d_obs = torch.zeros(data.shape)
    return F, d_obs, model, data


def test_misfit_resolves_str_type_instance(fake_problem_parts) -> None:
    """The misfit is the one flexibly-resolved slot: name, class, instance."""
    F, d_obs, _model, _data = fake_problem_parts
    assert isinstance(Problem(F, d_obs, misfit_fn="cc").misfit_fn, CC)  # name
    assert isinstance(Problem(F, d_obs, misfit_fn=CC).misfit_fn, CC)  # class
    inst = CC()
    assert Problem(F, d_obs, misfit_fn=inst).misfit_fn is inst  # instance
    assert isinstance(Problem(F, d_obs).misfit_fn, L2)  # default


def test_prebuilt_instances_pass_through(fake_problem_parts) -> None:
    """regularizer / preprocessor instances are stored as-is."""
    F, d_obs, model, data = fake_problem_parts
    reg = Tikhonov(model, order=2)
    pre = TraceNormalizer(data)
    prob = Problem(F, d_obs, regularizer=reg, preprocessor=pre)
    assert prob.regularizer is reg
    assert prob.preprocessor is pre  # lone operator, uncomposed


def test_preprocessor_chain_is_composed(fake_problem_parts) -> None:
    """A sequence of pre-built operators is composed into one."""
    F, d_obs, _model, data = fake_problem_parts
    a, b = TraceNormalizer(data), TraceNormalizer(data)
    prob = Problem(F, d_obs, preprocessor=[a, b])
    assert prob.preprocessor is not None
    assert prob.preprocessor is not a and prob.preprocessor is not b


@pytest.mark.parametrize(
    "slot", ["regularizer", "preconditioner", "prior", "preprocessor"]
)
def test_nonmisfit_slots_reject_names_and_classes(fake_problem_parts, slot) -> None:
    """Only the misfit resolves a name/class; the others need an instance."""
    F, d_obs, *_ = fake_problem_parts
    with pytest.raises(TypeError, match="pre-built"):
        Problem(F, d_obs, **{slot: "tikhonov"})  # a registry name
    with pytest.raises(TypeError, match="pre-built"):
        Problem(F, d_obs, **{slot: Tikhonov})  # a bare class


def test_unknown_misfit_name_raises_valueerror(fake_problem_parts) -> None:
    F, d_obs, *_ = fake_problem_parts
    with pytest.raises(ValueError, match="unknown misfit"):
        Problem(F, d_obs, misfit_fn="nope")


def test_log_likelihood_is_a_sum_over_samples(fake_problem_parts) -> None:
    """``sigma`` is the per-sample noise std: log_lik == -sum(r**2)/(2 sigma**2)."""
    from swit.operators.basic import Identity

    _F, _d_obs, _model, data = fake_problem_parts
    F = Identity(data)
    d_obs = torch.zeros(data.shape)
    m = torch.arange(float(d_obs.numel())).reshape(data.shape) * 1e-2
    prob = Problem(F, d_obs, m, misfit_fn="l2", sigma=0.5)
    expected = -(m**2).sum() / (2.0 * 0.5**2)
    torch.testing.assert_close(prob.log_likelihood(m), expected)


def test_uniform_prior_is_neg_inf_outside_its_box_not_an_error() -> None:
    """A proposal outside the box must be rejected (-inf), not raise."""
    prior = priors.uniform(VectorSpace(shape=(3,)), 0.0, 1.0)
    inside = prior.log_prob(torch.tensor([0.2, 0.5, 0.9]))
    outside = prior.log_prob(torch.tensor([0.2, 1.5, 0.9]))
    assert torch.isfinite(inside)
    assert torch.isinf(outside) and outside < 0


class _FakeWaveF(_FakeF):
    """Waveform stand-in recording the ``simulate`` keywords it receives."""

    def __init__(self, domain: VectorSpace, range_: VectorSpace):
        super().__init__(domain, range_)
        self.calls: list[dict] = []

    def simulate(self, m, shot_idxs=None, **kw):
        self.calls.append(dict(kw))
        idxs = range(self.range.nsrc) if shot_idxs is None else shot_idxs
        return torch.zeros((self.range.ncomp, len(idxs), *self.range.shape[2:]))


def _wave_parts():
    from swit.core.spaces import DataSpace

    model = ModelSpace(n=(12, 16), d=(10.0, 10.0), fields=["vp"])
    data = DataSpace(nsrc=3, nrec=5, nt=8, dt=0.002)
    F = _FakeWaveF(model, data)
    return F, torch.zeros(data.shape), model


def test_nsrc_per_batch_defaults_to_the_propagators() -> None:
    """The propagator's batch size is the Problem's unless given explicitly."""
    F, d_obs, model = _wave_parts()
    assert Problem(F, d_obs).nsrc_per_batch is None
    F.nsrc_per_batch = 2
    prob = Problem(F, d_obs)
    assert prob.nsrc_per_batch == 2
    prob.simulate(model.full(1500.0))
    assert F.calls[-1]["nsrc_per_batch"] == 2
    assert Problem(F, d_obs, nsrc_per_batch=1).nsrc_per_batch == 1


def test_fractional_trace_weights_are_not_dropped() -> None:
    """Only an all-True bool mask short-circuits; float weights are applied."""
    F, d_obs, _model = _wave_parts()
    weights = torch.full((3, 5), 0.5)
    prob = Problem(F, d_obs, rec_mask=weights)
    torch.testing.assert_close(prob._mask_batch([0, 1]), weights[[0, 1]])
    live = Problem(F, d_obs, rec_mask=torch.ones(3, 5, dtype=torch.bool))
    assert live._mask_batch([0, 1]) is None


def test_regularizer_evaluates_on_the_physical_model(fake_problem_parts) -> None:
    """With ``map=exp``, R sees exp(m) — smooth velocity, not smooth log-v."""
    from swit.operators.transform import Log

    F, d_obs, model, _data = fake_problem_parts
    reg = Tikhonov(model, order=0)
    prob = Problem(F, d_obs, map=Log(model).inverse(), regularizer=reg, reg_weight=2.0)
    m = torch.linspace(0.1, 0.5, model.size).reshape(model.shape)
    torch.testing.assert_close(prob._reg_term(m), 2.0 * reg(torch.exp(m)))

    class OnParameter(torch.nn.Module):
        on = "parameter"

        def forward(self, x):
            return (x**2).sum()

    prob = Problem(F, d_obs, map=Log(model).inverse(), regularizer=OnParameter())
    torch.testing.assert_close(prob._reg_term(m), (m**2).sum())


def test_joint_reg_weight_scales_the_full_weighted_sum(fake_problem_parts) -> None:
    """``reg_target_ratio`` on a JointProblem: component weights and every
    regularizer enter the calibration, and relative strengths are kept."""
    from swit.problem.problem import JointProblem
    from swit.solver.optim.driver import _reg_owner, calibrate_reg_weight

    F, d_obs, model, _data = fake_problem_parts
    reg = Tikhonov(model, order=0)
    p0 = Problem(F, d_obs, regularizer=reg, reg_weight=1.0)
    p1 = Problem(F, d_obs, regularizer=reg, reg_weight=3.0)
    joint = JointProblem([p0, p1], weights=[1.0, 2.0])
    m = torch.ones(model.shape)
    torch.testing.assert_close(joint._reg_term(m), 7.0 * reg(m))  # 1*1 + 2*3

    assert _reg_owner(joint) is joint
    joint.reg_weight = 2.0
    assert (p0.reg_weight, p1.reg_weight) == (2.0, 6.0)
    torch.testing.assert_close(joint._reg_term(m), 14.0 * reg(m))

    calibrate_reg_weight(joint, m, target_ratio=0.5, grad_scale=10.0, scale_factor=1.0)
    assert p1.reg_weight == pytest.approx(3.0 * p0.reg_weight)
    leaf = m.clone().requires_grad_(True)
    joint._reg_term(leaf).backward()
    assert float(leaf.grad.abs().max()) == pytest.approx(5.0)
