"""Law, inverse round-trip, and linearity tests for
``swit.operators.transform``.

Nonlinear transforms are verified with the Jacobian dot-product test at a
safe linearization point; every ``.inverse()`` is checked by round-trip.
All tests pin the runtime to CPU/float32 so they are host-independent.
"""

from __future__ import annotations

import pytest
import torch

from swit.core import runtime
from swit.core.spaces import VectorSpace
from swit.operators.transform import Affine, Log, Sigmoid, SymLog


@pytest.fixture(autouse=True)
def _cpu_float32_runtime():
    """Pin runtime defaults so tests never touch a GPU."""
    with runtime.use(device="cpu", dtype="float32"):
        yield


def _space(shape=(3, 4, 5)):
    return VectorSpace(shape)


# ---------------------------------------------------------------------------
# Log
# ---------------------------------------------------------------------------
def test_log_forward_and_jacobian():
    space = _space()
    op = Log(space)
    torch.manual_seed(0)
    x = torch.rand(space.shape) + 0.5  # strictly positive m0
    assert torch.allclose(op(x), torch.log(x))
    assert op.linearity == "nonlinear"
    assert op.dot_product_test(m0=x, seed=0)


def test_log_inverse_round_trip():
    space = _space()
    op = Log(space)
    inv = op.inverse()
    torch.manual_seed(0)
    x = torch.rand(space.shape) + 0.5
    assert torch.allclose(inv(op(x)), x, rtol=1e-5, atol=1e-6)
    z = space.randn()
    assert torch.allclose(op(inv(z)), z, rtol=1e-5, atol=1e-6)
    assert isinstance(inv.inverse(), Log)


def test_log_exp_jacobian_and_adjoint_guard():
    space = _space()
    op = Log(space)
    torch.manual_seed(0)
    assert op.inverse().dot_product_test(m0=space.randn(), seed=0)
    with pytest.raises(TypeError):
        op.adjoint()  # nonlinear: adjoint must refuse


def test_log_forward_ignores_extra_kwargs():
    space = _space()
    torch.manual_seed(0)
    x = torch.rand(space.shape) + 0.5
    assert torch.equal(Log(space)(x, shot_idxs=None), torch.log(x))


# ---------------------------------------------------------------------------
# SymLog
# ---------------------------------------------------------------------------
def test_symlog_forward_formula():
    space = _space()
    op = SymLog(space, linthresh=0.7)
    torch.manual_seed(0)
    x = space.randn()
    expected = torch.sign(x) * torch.log1p(x.abs() / 0.7)
    assert torch.allclose(op(x), expected)


def test_symlog_jacobian():
    assert SymLog(_space(), linthresh=0.7).dot_product_test(seed=0)


def test_symlog_inverse_round_trip_and_formula():
    space = _space()
    op = SymLog(space, linthresh=0.5)
    inv = op.inverse()
    torch.manual_seed(0)
    x = space.randn() * 3.0
    assert torch.allclose(inv(op(x)), x, rtol=1e-4, atol=1e-5)
    y = space.randn()
    assert torch.allclose(inv(y), torch.sign(y) * 0.5 * torch.expm1(y.abs()))
    assert isinstance(inv.inverse(), SymLog)


def test_symlog_bad_linthresh():
    with pytest.raises(ValueError):
        SymLog(_space(), linthresh=0.0)


# ---------------------------------------------------------------------------
# Sigmoid
# ---------------------------------------------------------------------------
def test_sigmoid_default_matches_torch():
    space = _space()
    torch.manual_seed(0)
    x = space.randn()
    assert torch.allclose(Sigmoid(space)(x), torch.sigmoid(x))


def test_sigmoid_bounds_and_inverse_round_trip():
    space = _space()
    op = Sigmoid(space, lo=1.0, hi=3.0)
    torch.manual_seed(0)
    x = torch.rand(space.shape) * 4.0 - 2.0
    y = op(x)
    assert bool((y > 1.0).all())
    assert bool((y < 3.0).all())
    inv = op.inverse()
    assert torch.allclose(inv(y), x, rtol=1e-4, atol=1e-5)
    assert isinstance(inv.inverse(), Sigmoid)


def test_sigmoid_jacobians_forward_and_inverse():
    space = _space()
    op = Sigmoid(space, lo=-1.0, hi=2.0)
    assert op.dot_product_test(seed=0)
    torch.manual_seed(1)
    m0 = -1.0 + 3.0 * (0.2 + 0.6 * torch.rand(space.shape))  # inside (lo, hi)
    assert op.inverse().dot_product_test(m0=m0, seed=0)


def test_sigmoid_bad_bounds():
    with pytest.raises(ValueError):
        Sigmoid(_space(), lo=1.0, hi=1.0)


# ---------------------------------------------------------------------------
# Affine
# ---------------------------------------------------------------------------
def test_affine_linear_class_dot_product_and_adjoint():
    space = _space()
    op = Affine(space, scale=2.5)
    assert op.linearity == "linear"
    assert op.dot_product_test(seed=0)
    torch.manual_seed(0)
    y = space.randn()
    assert torch.allclose(op.T(y), 2.5 * y)


def test_affine_shifted_class_and_jacobian():
    space = _space()
    op = Affine(space, scale=2.5, shift=1.5)
    assert op.linearity == "affine"
    assert op.dot_product_test(seed=0)
    with pytest.raises(TypeError):
        op.adjoint()  # affine: adjoint must refuse


def test_affine_zero_tensor_shift_is_linear():
    space = _space()
    assert Affine(space, 3.0, torch.zeros(space.shape)).linearity == "linear"


def test_affine_broadcast_tensor_coefficients():
    space = _space()
    torch.manual_seed(0)
    scale = torch.rand(4, 5) + 0.5
    shift = torch.randn(5)
    op = Affine(space, scale, shift)
    x = space.randn()
    assert torch.allclose(op(x), scale * x + shift)
    assert op.dot_product_test(seed=0)
    assert torch.allclose(op.inverse()(op(x)), x, rtol=1e-4, atol=1e-5)


def test_affine_scalar_inverse_round_trip():
    space = _space()
    op = Affine(space, scale=-1.5, shift=0.25)
    inv = op.inverse()
    assert isinstance(inv, Affine)
    assert inv.linearity == "affine"
    torch.manual_seed(0)
    x = space.randn()
    assert torch.allclose(inv(op(x)), x, rtol=1e-4, atol=1e-5)


def test_affine_validation_errors():
    with pytest.raises(ValueError):
        Affine(_space(), scale=0.0).inverse()  # not invertible
    with pytest.raises(ValueError):
        Affine(_space(), scale=1j)  # complex on real-kind space
    with pytest.raises(ValueError):
        Affine(_space((3, 4)), scale=torch.ones(2, 3, 4))  # exceeds shape


# ---------------------------------------------------------------------------
# Regression: SymLog/_SymExp differentiability at exactly 0
# ---------------------------------------------------------------------------
def test_symlog_gradient_at_zero_is_one_over_t():
    """sign(x)*f(|x|) spellings have autograd grad 0 at x=0; the branch-wise
    forward must recover the true slope 1/t (and t for the inverse)."""
    space = _space()
    t = 0.5
    op = SymLog(space, linthresh=t)
    x0 = space.zeros().requires_grad_(True)
    (g,) = torch.autograd.grad(op(x0).sum(), x0)
    assert torch.allclose(g, torch.full_like(g, 1.0 / t))

    inv = op.inverse()
    u0 = space.zeros().requires_grad_(True)
    (gi,) = torch.autograd.grad(inv(u0).sum(), u0)
    assert torch.allclose(gi, torch.full_like(gi, t))


def test_symlog_gradient_finite_everywhere():
    """No masked-NaN gradients from the where() implementation, including
    at the linthresh seam and deep in both tails."""
    space = VectorSpace((7,))
    op = SymLog(space, linthresh=0.5)
    x = torch.tensor(
        [-1e6, -0.5, -1e-30, 0.0, 1e-30, 0.5, 1e6],
        dtype=torch.float64,
        requires_grad=True,
    )
    (g,) = torch.autograd.grad(op(x).sum(), x)
    assert torch.isfinite(g).all()
    j = op.linearize(space.zeros())
    assert j.dot_product_test(rtol=1e-8, seed=3)
