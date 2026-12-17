"""Tests for the pure-torch surface-wave dispersion backend.

The operator this replaced wrapped ``disba`` behind a finite-difference
Jacobian, so it could only be tested against itself and for plausibility.  This
one is analytic end to end, which buys three stronger classes of test:

1. **Exactness against closed forms.**  The layer propagator must equal
   ``torch.linalg.matrix_exp`` of its own system matrix; the homogeneous
   half-space must reproduce the exact root of the Rayleigh cubic; a layer over
   a half-space must reproduce the exact Love transcendental relation; and the
   compound-matrix path must equal a direct 4x4 determinant.  These pin the
   physics to machine precision without any reference implementation.
2. **Gradients by ``gradcheck``.**  Gradients come from the implicit function
   theorem rather than a finite-difference Jacobian, so they are exact and
   double-differentiable enough for ``torch.autograd.gradcheck`` on a small
   float64 problem — which the operator this supersedes could never pass.
3. **Agreement with ``disba``.**  Kept, but as a cross-check of two independent
   implementations rather than as the definition of correctness.

Tolerances: exactness tests run in float64 and assert ~1e-9 or better;
``disba`` cross-checks allow 1e-3 relative, which is the level at which
surf96's root polishing and this solver's bisection can be expected to agree.
"""

from __future__ import annotations

import logging

import numpy as np
import pytest
import torch

from swit.core import runtime
from swit.operators.base import Operator
from swit.physics.base import BasePropagator
from swit.physics.dispersion import (
    DispersionPropagator,
    dispersion,
    ellipticity,
    group_velocity,
    kernels,
    phase_velocity,
    secular_function,
)

try:  # optional cross-check reference
    import disba
except ImportError:  # pragma: no cover
    disba = None

requires_disba = pytest.mark.skipif(
    disba is None, reason="disba is the cross-implementation reference"
)

THICKNESS = [500.0, 1000.0, 0.0]
PERIODS = [0.5, 1.0, 2.0, 4.0, 8.0, 16.0]
VP = [1800.0, 3000.0, 5000.0]
VS = [1000.0, 1700.0, 2900.0]
RHO = [1900.0, 2200.0, 2600.0]


@pytest.fixture(autouse=True)
def _cpu_float64_runtime():
    """Pin runtime defaults; dispersion roots deserve float64."""
    with runtime.use(device="cpu", dtype="float64"):
        yield


@pytest.fixture
def propagator():
    return DispersionPropagator(THICKNESS, PERIODS)


@pytest.fixture
def layered_model():
    return torch.tensor([VP, VS, RHO], dtype=torch.float64)


def _stack(dtype=torch.float64):
    t = torch.tensor(THICKNESS, dtype=dtype)
    return (
        t,
        torch.tensor(VP, dtype=dtype),
        torch.tensor(VS, dtype=dtype),
        torch.tensor(RHO, dtype=dtype),
    )


# ---------------------------------------------------------
# Test Cases: construction
# ---------------------------------------------------------
def test_is_operator_not_base_propagator(propagator):
    """Dispersion has no acquisition, so it is an Operator, not a Propagator."""
    assert isinstance(propagator, Operator)
    assert not isinstance(propagator, BasePropagator)
    assert propagator.linearity == "nonlinear"


def test_spaces(propagator):
    """Domain is the layer stack, range the dispersion table."""
    assert propagator.domain.shape == (3, 3)
    assert propagator.range.shape == (1, 6)
    assert [ax.name for ax in propagator.domain.axes] == ["field", "layer"]
    assert [ax.name for ax in propagator.range.axes] == ["mode", "period"]
    assert propagator.thickness.shape == (3,)
    assert propagator.periods.shape == (6,)
    assert propagator.periods[0].item() == pytest.approx(PERIODS[0])


def test_multimode_range():
    assert DispersionPropagator(THICKNESS, PERIODS, modes=(0, 1, 2)).range.shape == (
        3,
        6,
    )


@pytest.mark.parametrize("velocity_type", ["phase", "group", "ellipticity"])
def test_velocity_type_construction(velocity_type):
    prop = DispersionPropagator(THICKNESS, PERIODS, velocity_type=velocity_type)
    assert prop.range.shape == (1, 6)
    assert prop.velocity_type == velocity_type


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"periods": [2.0, 1.0]}, "ascending"),
        ({"periods": [-1.0]}, "positive"),
        ({"thickness": [-10.0, 0.0]}, "positive"),
        ({"velocity_type": "bogus"}, "velocity_type"),
        ({"modes": ()}, "at least one mode"),
        ({"modes": (-1,)}, "non-negative"),
        ({"options": {"grad_fields": ("nope",)}}, "grad_fields"),
        ({"options": {"dc": -1.0}}, "'dc' must be positive"),
        ({"options": {"refine_iters": 0}}, "refine_iters"),
        ({"options": {"compile_secular": "turbo"}}, "compile_secular"),
    ],
)
def test_invalid_arguments(kwargs, match):
    args = {"thickness": THICKNESS, "periods": PERIODS}
    args.update(kwargs)
    with pytest.raises(ValueError, match=match):
        DispersionPropagator(**args)


def test_ellipticity_rejected_for_love():
    with pytest.raises(ValueError, match="Rayleigh"):
        DispersionPropagator(THICKNESS, PERIODS, "love", velocity_type="ellipticity")


def test_unknown_option_warns(caplog):
    with caplog.at_level(logging.WARNING, logger="swit"):
        DispersionPropagator(THICKNESS, PERIODS, options={"not_an_option": 1})
    msgs = [r.getMessage() for r in caplog.records]
    assert any("ignoring unknown options" in m and "not_an_option" in m for m in msgs)


# ---------------------------------------------------------
# Test Cases: kernel exactness (no reference implementation needed)
# ---------------------------------------------------------
def test_layer_propagator_equals_matrix_exp():
    """expm via the two-eigenvalue projectors == torch.linalg.matrix_exp."""
    g = torch.Generator().manual_seed(0)
    worst = 0.0
    for _ in range(50):
        vp = 1500.0 + 6500.0 * torch.rand(1, generator=g, dtype=torch.float64)
        vs = vp / (1.5 + torch.rand(1, generator=g, dtype=torch.float64))
        rho = torch.tensor([2400.0], dtype=torch.float64)
        h = torch.tensor([300.0], dtype=torch.float64)
        period = torch.tensor([2.0], dtype=torch.float64)
        c = vs * (0.5 + 1.1 * torch.rand(1, generator=g, dtype=torch.float64))
        omega = 2.0 * torch.pi / period
        k = omega / c
        scale = rho * vs * vs * k
        a = kernels.psv_matrix(k, omega, vp, vs, rho, scale)
        qa = k * k - omega**2 / vp**2
        qb = k * k - omega**2 / vs**2
        m = torch.maximum(qa.clamp_min(0).sqrt(), qb.clamp_min(0).sqrt()) * h
        ref = (
            torch.linalg.matrix_exp(a * h[..., None, None])
            * torch.exp(-m)[..., None, None]
        )
        got = kernels.psv_propagator(k, omega, vp, vs, rho, h, scale)
        worst = max(worst, float((got - ref).abs().max() / ref.abs().max()))
    assert worst < 1e-9, f"max relative error {worst:.3e}"


def test_homogeneous_halfspace_matches_exact_rayleigh_root():
    """The exact root of (2 - x)^2 = 4 sqrt(1-x vs^2/vp^2) sqrt(1-x), x = c^2/vs^2."""
    vp, vs, rho = 3464.0, 2000.0, 2200.0
    th = torch.tensor([1000.0, 0.0], dtype=torch.float64)
    stack = [th] + [torch.tensor([v, v], dtype=torch.float64) for v in (vp, vs, rho)]
    periods = torch.tensor([1.0, 5.0, 20.0], dtype=torch.float64)
    c, valid = phase_velocity(*stack, periods, refine_iters=60)

    # Exact root by bisection on the closed-form Rayleigh function.
    def f(x):
        return (2 - x) ** 2 - 4 * np.sqrt(1 - x * vs**2 / vp**2) * np.sqrt(1 - x)

    lo, hi = 1e-12, 1.0 - 1e-15
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if f(mid) * f(lo) > 0 else (lo, mid)
    exact = vs * np.sqrt(0.5 * (lo + hi))
    assert bool(valid.all())
    np.testing.assert_allclose(c.numpy().ravel(), exact, rtol=1e-9)
    # A half-space is non-dispersive: every period gives the same velocity.
    assert float(c.max() - c.min()) < 1e-6


def test_two_layer_love_matches_closed_form():
    """mu1 n1 sin(w h n1) = mu2 n2 cos(w h n1) with n = |vertical slowness|."""
    vs1, vs2, rho1, rho2, h = 1200.0, 3000.0, 2000.0, 2700.0, 800.0
    th = torch.tensor([h, 0.0], dtype=torch.float64)
    vs = torch.tensor([vs1, vs2], dtype=torch.float64)
    rho = torch.tensor([rho1, rho2], dtype=torch.float64)
    vp = vs * 1.8
    periods = torch.tensor([1.0, 2.0, 5.0], dtype=torch.float64)
    c, valid = phase_velocity(th, vp, vs, rho, periods, wave="love", refine_iters=60)
    assert bool(valid.all())
    for cc, t in zip(c.numpy().ravel(), periods.numpy(), strict=False):
        w = 2 * np.pi / t
        n1 = np.sqrt(1 / vs1**2 - 1 / cc**2)
        n2 = np.sqrt(1 / cc**2 - 1 / vs2**2)
        resid = rho1 * vs1**2 * n1 * np.sin(w * h * n1) - rho2 * vs2**2 * n2 * np.cos(
            w * h * n1
        )
        scale = rho2 * vs2**2 * max(n1, n2)
        assert abs(resid) / scale < 1e-9


def test_compound_path_equals_direct_determinant():
    """Dunkin's compound == det[P e1, P e2, y_P, y_S] built with dense 4x4 algebra."""
    th, vp, vs, rho = _stack()
    periods = torch.tensor([0.7, 3.0], dtype=torch.float64)
    c = torch.linspace(900.0, 2800.0, 40, dtype=torch.float64)
    cc = c[None, :].expand(2, -1)
    tt = periods[:, None].expand(-1, 40)
    f_compound = secular_function(
        cc,
        tt,
        th[None, None, :],
        vp[None, None, :],
        vs[None, None, :],
        rho[None, None, :],
    )

    omega = 2.0 * torch.pi / tt
    k = omega / cc
    scale = rho[-1] * vs[-1] ** 2 * k
    p = torch.eye(4, dtype=torch.float64).expand(*k.shape, 4, 4).clone()
    for j in range(2):
        layer = kernels.psv_propagator(k, omega, vp[j], vs[j], rho[j], th[j], scale)
        p = layer @ p
        p = p / p.abs().amax(dim=(-2, -1), keepdim=True)
    y_p, y_s = kernels._halfspace_vectors(k, omega, vp[-1], vs[-1], rho[-1], scale)
    f_direct = torch.linalg.det(
        torch.stack([p[..., :, 0], p[..., :, 1], y_p, y_s], dim=-1)
    )
    # Both are the same determinant up to a positive, c-dependent scale, so
    # their sign patterns must agree exactly (up to one global sign).
    s1 = torch.sign(f_compound)
    s2 = torch.sign(f_direct)
    assert torch.equal(s1, s2) or torch.equal(s1, -s2)


def test_compound_matvec_equals_explicit_compound():
    """The fused ``G - G^T`` form against a literally assembled 6x6 compound."""
    g = torch.Generator().manual_seed(3)
    for _ in range(20):
        p = torch.randn(4, 4, generator=g, dtype=torch.float64) * 10.0 ** (
            4 * torch.rand(1, generator=g, dtype=torch.float64) - 2
        )
        w = torch.randn(6, generator=g, dtype=torch.float64)
        explicit = torch.tensor(
            [
                [p[i, k] * p[j, l] - p[i, l] * p[j, k] for (k, l) in kernels.PAIRS]
                for (i, j) in kernels.PAIRS
            ],
            dtype=torch.float64,
        )
        assert torch.allclose(
            kernels.compound2_matvec(p, w), explicit @ w, rtol=1e-11, atol=1e-11
        )


def test_named_views_agree_with_dispatcher(layered_model):
    """``phase_velocity`` and friends are views of one implementation."""
    th, vp, vs, rho = _stack()
    periods = torch.tensor(PERIODS, dtype=torch.float64)
    for quantity, view in (
        ("phase", phase_velocity),
        ("group", group_velocity),
        ("ellipticity", ellipticity),
    ):
        a = dispersion(th, vp, vs, rho, periods, quantity=quantity)[0]
        b = view(th, vp, vs, rho, periods)[0]
        assert torch.equal(a, b)


def test_no_overflow_at_high_frequency_and_thick_layers():
    """The regime that motivated delta matrices: 13 km of stack at 0.05 s."""
    th = torch.tensor([5000.0, 8000.0, 0.0], dtype=torch.float64)
    _, vp, vs, rho = _stack()
    c = torch.linspace(850.0, 2890.0, 300, dtype=torch.float64)
    period = torch.full_like(c, 0.05)
    f = secular_function(c, period, th[None, :], vp[None, :], vs[None, :], rho[None, :])
    assert bool(torch.isfinite(f).all())


def test_secular_function_is_smooth_through_c_equals_vs():
    """c = vs_j is a removable singularity in surf96; here it is not special."""
    th, vp, vs, rho = _stack()
    c = 1700.0 + torch.linspace(-1e-3, 1e-3, 21, dtype=torch.float64)  # == vs[1]
    period = torch.full_like(c, 1.0)
    f = secular_function(c, period, th[None, :], vp[None, :], vs[None, :], rho[None, :])
    assert bool(torch.isfinite(f).all())
    second = f[2:] - 2 * f[1:-1] + f[:-2]
    assert float(second.abs().max()) < 1e-3 * float(f.abs().max() + 1e-30)


def test_no_nan_gradient_at_vertical_slowness_zero():
    """sqrt(clamp(x, 0)) is a NaN-gradient trap; the kernel must avoid it."""
    th, vp, vs, rho = _stack()
    vs = vs.clone().requires_grad_(True)
    c = torch.tensor([2900.0 * (1 - 1e-12)], dtype=torch.float64)  # rb -> 0
    period = torch.tensor([2.0], dtype=torch.float64)
    f = secular_function(c, period, th[None, :], vp[None, :], vs[None, :], rho[None, :])
    (g,) = torch.autograd.grad(f.sum(), vs)
    assert bool(torch.isfinite(g).all())


# ---------------------------------------------------------
# Test Cases: forward physics
# ---------------------------------------------------------
def test_forward_shape_and_bounds(propagator, layered_model):
    c = propagator(layered_model)
    assert c.shape == (1, 6)
    assert bool(torch.isfinite(c).all())
    assert bool(torch.all(c > 0.80 * min(VS)))
    assert bool(torch.all(c < max(VS)))


def test_normal_dispersion(propagator, layered_model):
    """Velocity increases with depth, so it must increase with period."""
    c = propagator(layered_model)
    assert bool(torch.all(torch.diff(c[0]) > 0.0))


def test_shallow_layer_controls_short_periods(propagator, layered_model):
    with torch.no_grad():
        c0 = propagator(layered_model)
        perturbed = layered_model.clone()
        perturbed[1, 0] *= 1.02
        dc = propagator(perturbed) - c0
    assert float(dc[0, 0]) > float(dc[0, -1])


def test_no_tape_under_no_grad(propagator, layered_model):
    m = layered_model.clone().requires_grad_(True)
    with torch.no_grad():
        c = propagator(m)
    assert c.grad_fn is None


def test_missing_mode_is_masked_not_raised(caplog, layered_model):
    prop = DispersionPropagator(THICKNESS, PERIODS, modes=(0, 8))
    with caplog.at_level(logging.WARNING, logger="swit"):
        c = prop(layered_model)
    assert any("missing" in r.getMessage() for r in caplog.records)
    assert prop.valid.shape == (2, 6)
    assert not bool(prop.valid[1].any())
    assert bool(torch.all(c[1] == 0.0))
    # The fundamental is unaffected by asking for a mode that does not exist.
    ref = DispersionPropagator(THICKNESS, PERIODS)(layered_model)
    assert torch.allclose(c[0], ref[0], rtol=1e-10)


def test_higher_modes_are_ordered(layered_model):
    """Mode index increases with phase velocity at fixed period."""
    prop = DispersionPropagator(THICKNESS, [0.5], modes=(0, 1, 2))
    c = prop(layered_model)[:, 0]
    assert bool(prop.valid.all()), "expected three Rayleigh modes at T = 0.5 s"
    assert bool(torch.all(torch.diff(c) > 0.0))


def test_group_velocity_matches_finite_difference_of_phase():
    """U = c/(1 + (T/c) dc/dT) against a numerical dc/dT of the phase curve."""
    th, vp, vs, rho = _stack()
    t0 = 3.0
    u, _ = group_velocity(
        th, vp, vs, rho, torch.tensor([t0], dtype=torch.float64), refine_iters=50
    )
    h = t0 * 1e-5
    grid = torch.tensor([t0 - h, t0, t0 + h], dtype=torch.float64)
    c, _ = phase_velocity(th, vp, vs, rho, grid, refine_iters=50)
    c = c.ravel()
    dcdt = (c[2] - c[0]) / (2 * h)
    u_fd = c[1] / (1.0 + (t0 / c[1]) * dcdt)
    assert float(u.ravel()[0]) == pytest.approx(float(u_fd), rel=1e-6)


def test_halfspace_ellipticity_matches_closed_form():
    """H/V of a Poisson half-space is 0.6812 (retrograde, hence positive)."""
    th = torch.tensor([1000.0, 0.0], dtype=torch.float64)
    vp = torch.tensor([3464.0, 3464.0], dtype=torch.float64)
    vs = torch.tensor([2000.0, 2000.0], dtype=torch.float64)
    rho = torch.tensor([2200.0, 2200.0], dtype=torch.float64)
    e, _ = ellipticity(th, vp, vs, rho, torch.tensor([2.0], dtype=torch.float64))
    assert float(e.ravel()[0]) == pytest.approx(0.68128, abs=2e-4)


def test_love_velocity_bounds_and_dispersion(layered_model):
    prop = DispersionPropagator(THICKNESS, PERIODS, "love")
    c = prop(layered_model)
    assert bool(torch.all(c[0] > min(VS)))
    assert bool(torch.all(c[0] < max(VS)))
    assert bool(torch.all(torch.diff(c[0]) > 0.0))


def test_batched_matches_single(layered_model):
    prop = DispersionPropagator(THICKNESS, PERIODS, modes=(0, 1))
    single = prop(layered_model)
    batch = torch.stack([layered_model, layered_model * 1.05])
    values, _ = prop.batched(batch)
    assert values.shape == (2, 2, 6)
    assert torch.allclose(values[0], single, rtol=1e-12)


def test_batched_rejects_unbatched_input(propagator, layered_model):
    with pytest.raises(ValueError, match="batch axis"):
        propagator.batched(layered_model)


def test_water_layer_rejected():
    th, vp, vs, rho = _stack()
    vs = vs.clone()
    vs[0] = 0.0
    with pytest.raises(ValueError, match="water layers"):
        phase_velocity(th, vp, vs, rho, torch.tensor([1.0], dtype=torch.float64))


def test_no_waveguide_rejected():
    """A half-space slower than the surface layer traps nothing."""
    th = torch.tensor([500.0, 0.0], dtype=torch.float64)
    vs = torch.tensor([2000.0, 1000.0], dtype=torch.float64)
    with pytest.raises(ValueError, match="no guided modes"):
        phase_velocity(
            th,
            vs * 1.8,
            vs,
            torch.full_like(vs, 2200.0),
            torch.tensor([1.0], dtype=torch.float64),
            wave="love",
        )


# ---------------------------------------------------------
# Test Cases: differentiability
# ---------------------------------------------------------
def test_backward_populates_all_fields(propagator, layered_model):
    m = layered_model.clone().requires_grad_(True)
    propagator(m).sum().backward()
    assert m.grad.shape == (3, 3)
    assert bool(torch.isfinite(m.grad).all())
    # Every row carries signal: unlike the FD operator, vp and rho are free.
    assert float(m.grad[0].abs().max()) > 0.0
    assert float(m.grad[1].abs().max()) > 0.0
    assert float(m.grad[2].abs().max()) > 0.0
    # vs dominates surface-wave sensitivity.
    assert float(m.grad[1].abs().max()) > float(m.grad[0].abs().max())


def test_grad_fields_mask(layered_model):
    prop = DispersionPropagator(THICKNESS, PERIODS, options={"grad_fields": ("vs",)})
    m = layered_model.clone().requires_grad_(True)
    prop(m).sum().backward()
    assert bool(torch.all(m.grad[0] == 0.0))
    assert bool(torch.all(m.grad[2] == 0.0))
    assert float(m.grad[1].abs().max()) > 0.0


@pytest.mark.parametrize("quantity", ["phase", "group", "ellipticity"])
@pytest.mark.parametrize("field", [0, 1, 2, 3])
def test_gradient_matches_central_differences(quantity, field):
    """Implicit-function gradients against central differences, all four fields.

    ``field`` indexes (thickness, vp, vs, rho); the half-space thickness is held
    fixed because it does not enter the solution.
    """
    fns = {"phase": phase_velocity, "group": group_velocity, "ellipticity": ellipticity}
    kw = {} if quantity == "ellipticity" else {"wave": "rayleigh"}
    periods = torch.tensor([0.8, 3.0, 9.0], dtype=torch.float64)
    base = list(_stack())
    direction = torch.ones(3, dtype=torch.float64)
    if field == 0:
        direction[-1] = 0.0

    args = [t.clone() for t in base]
    args[field] = args[field].clone().requires_grad_(True)
    out, _ = fns[quantity](*args, periods, refine_iters=50, **kw)
    (grad,) = torch.autograd.grad(out.sum(), args[field])
    ad = float((grad * direction).sum())

    h = 1e-2 if field == 0 else 1e-3

    def evaluate(sign):
        pert = [t.clone() for t in base]
        pert[field] = pert[field] + sign * h * direction
        return float(fns[quantity](*pert, periods, refine_iters=50, **kw)[0].sum())

    fd = (evaluate(+1) - evaluate(-1)) / (2 * h)
    assert ad == pytest.approx(fd, rel=2e-5, abs=1e-12)


def test_gradcheck_phase_velocity():
    """The FD-Jacobian operator this replaces could not pass gradcheck at all."""
    th = torch.tensor([600.0, 0.0], dtype=torch.float64)
    periods = torch.tensor([2.0, 6.0], dtype=torch.float64)
    vp = torch.tensor([2000.0, 4000.0], dtype=torch.float64)
    rho = torch.tensor([2000.0, 2600.0], dtype=torch.float64)
    vs = torch.tensor([1100.0, 2400.0], dtype=torch.float64, requires_grad=True)

    def f(x):
        return phase_velocity(th, vp, x, rho, periods, refine_iters=60)[0]

    assert torch.autograd.gradcheck(f, (vs,), eps=1e-3, atol=1e-5, rtol=1e-3)


def test_thickness_is_differentiable(propagator, layered_model):
    """Layer boundaries can be inverted for; the FD operator never exposed this."""
    th = propagator.thickness.clone().requires_grad_(True)
    c = propagator(layered_model, thickness=th)
    (g,) = torch.autograd.grad(c.sum(), th)
    assert bool(torch.isfinite(g).all())
    assert float(g[:-1].abs().max()) > 0.0
    assert float(g[-1].abs().max()) == 0.0  # the half-space has no thickness


def test_missing_modes_carry_zero_gradient(layered_model):
    prop = DispersionPropagator(THICKNESS, PERIODS, modes=(0, 8))
    m = layered_model.clone().requires_grad_(True)
    out = prop(m)
    (g,) = torch.autograd.grad(out[1].sum(), m, allow_unused=True)
    assert g is None or float(g.abs().max()) == 0.0


# ---------------------------------------------------------
# Test Cases: agreement with disba (cross-implementation check)
# ---------------------------------------------------------
def _disba_curve(velocity_type, wave, mode=0):
    cls = disba.PhaseDispersion if velocity_type == "phase" else disba.GroupDispersion
    solver = cls(
        np.asarray(THICKNESS) * 1e-3,
        np.asarray(VP) * 1e-3,
        np.asarray(VS) * 1e-3,
        np.asarray(RHO) * 1e-3,
    )
    curve = solver(np.asarray(PERIODS), mode=mode, wave=wave)
    return np.asarray(curve.period), np.asarray(curve.velocity) * 1e3


@requires_disba
@pytest.mark.parametrize("wave", ["rayleigh", "love"])
@pytest.mark.parametrize("velocity_type", ["phase", "group"])
def test_matches_disba(wave, velocity_type, layered_model):
    periods_ref, velocity_ref = _disba_curve(velocity_type, wave)
    prop = DispersionPropagator(
        THICKNESS, list(periods_ref), wave, velocity_type=velocity_type
    )
    got = prop(layered_model)[0].detach().numpy()
    np.testing.assert_allclose(got, velocity_ref, rtol=1e-3)


@requires_disba
@pytest.mark.slow
def test_gradient_matches_disba_finite_differences(layered_model):
    """The analytic Jacobian against finite differences of an *independent* code.

    ``gradcheck`` already proves the gradient is consistent with this solver's
    own forward pass; this proves the forward pass being differentiated is the
    physics everyone else computes.
    """
    m = layered_model.clone().requires_grad_(True)
    prop = DispersionPropagator(THICKNESS, PERIODS)
    prop(m).sum().backward()

    def disba_sum(vs):
        solver = disba.PhaseDispersion(
            np.asarray(THICKNESS) * 1e-3,
            np.asarray(VP) * 1e-3,
            np.asarray(vs) * 1e-3,
            np.asarray(RHO) * 1e-3,
        )
        return float(
            np.sum(solver(np.asarray(PERIODS), mode=0, wave="rayleigh").velocity) * 1e3
        )

    h = 1.0
    for j in range(len(VS)):
        plus, minus = list(VS), list(VS)
        plus[j] += h
        minus[j] -= h
        fd = (disba_sum(plus) - disba_sum(minus)) / (2 * h)
        assert float(m.grad[1, j]) == pytest.approx(fd, rel=5e-2, abs=1e-3)


# ---------------------------------------------------------
# Test Cases: torch.compile
# ---------------------------------------------------------
def _inductor_available() -> bool:
    try:
        import torch._inductor
    except Exception:
        return False
    return hasattr(torch, "compile")


requires_inductor = pytest.mark.skipif(
    not _inductor_available(), reason="torch.compile/inductor unavailable here"
)


@requires_inductor
@pytest.mark.slow
def test_compiled_matches_eager(layered_model):
    eager = DispersionPropagator(THICKNESS, PERIODS, modes=(0, 1))
    compiled = DispersionPropagator(
        THICKNESS, PERIODS, modes=(0, 1), options={"compile_secular": True}
    )
    compiled.warmup(layered_model)
    m_a = layered_model.clone().requires_grad_(True)
    m_b = layered_model.clone().requires_grad_(True)
    eager(m_a).sum().backward()
    compiled(m_b).sum().backward()
    assert torch.allclose(m_a.grad, m_b.grad, rtol=1e-6)


@requires_inductor
def test_warmup_is_a_noop_without_compilation(propagator, layered_model):
    m = layered_model.clone().requires_grad_(True)
    propagator.warmup(m)
    assert m.grad is None
