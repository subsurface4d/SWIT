"""Law and semantics tests for ``swit.operators.basic``.

Every linear operator passes the (conjugated) dot-product test; algebra
combinations derive their linearity class and pass as well. All tests pin
the runtime to CPU/float32 so they are host-independent.
"""

from __future__ import annotations

import pytest
import torch

from swit.core import runtime
from swit.core.spaces import VectorSpace
from swit.operators.base import AdjointOperator
from swit.operators.basic import Bias, Diagonal, Identity, Matrix, Zero


@pytest.fixture(autouse=True)
def _cpu_float32_runtime():
    """Pin runtime defaults so tests never touch a GPU."""
    with runtime.use(device="cpu", dtype="float32"):
        yield


def _space(shape=(3, 4, 5), **kwargs):
    return VectorSpace(shape, **kwargs)


# ---------------------------------------------------------------------------
# Identity
# ---------------------------------------------------------------------------
def test_identity_forward_and_dot_product():
    space = _space()
    op = Identity(space)
    torch.manual_seed(0)
    x = space.randn()
    assert torch.equal(op(x), x)
    assert op.linearity == "linear"
    assert op.dot_product_test(seed=0)


def test_identity_adjoint_is_identity():
    space = _space()
    adj = Identity(space).T
    assert isinstance(adj, AdjointOperator)
    torch.manual_seed(1)
    y = space.randn()
    assert torch.equal(adj(y), y)


def test_identity_forward_ignores_extra_kwargs():
    space = _space((3, 4))
    torch.manual_seed(0)
    x = space.randn()
    assert torch.equal(Identity(space)(x, shot_idxs=None), x)


# ---------------------------------------------------------------------------
# Zero
# ---------------------------------------------------------------------------
def test_zero_square_forward_and_dot_product():
    space = _space()
    op = Zero(space)
    torch.manual_seed(0)
    x = space.randn()
    y = op(x)
    assert y.shape == space.shape
    assert torch.count_nonzero(y) == 0
    assert op.dot_product_test(seed=0)


def test_zero_rectangular_forward_adjoint_and_dot_product():
    dom, rng = _space((3, 4)), _space((5,))
    op = Zero(dom, rng)
    torch.manual_seed(0)
    x = dom.randn()
    assert op(x).shape == rng.shape
    assert op.dot_product_test(seed=0)
    d = rng.randn()
    back = op.T(d)
    assert back.shape == dom.shape
    assert torch.count_nonzero(back) == 0


def test_zero_output_is_graph_connected():
    dom = _space((3, 4))
    op = Zero(dom)
    torch.manual_seed(0)
    x = dom.randn().requires_grad_(True)
    (g,) = torch.autograd.grad(op(x).sum(), x)
    assert g.shape == x.shape
    assert torch.count_nonzero(g) == 0


def test_zero_complex_range_dtype():
    dom = _space((3, 4))
    rng = _space((3, 4), kind="complex")
    torch.manual_seed(0)
    y = Zero(dom, rng)(dom.randn())
    assert y.dtype.is_complex
    assert torch.count_nonzero(y) == 0


# ---------------------------------------------------------------------------
# Diagonal
# ---------------------------------------------------------------------------
def test_diagonal_real_forward_dot_product_and_adjoint():
    space = _space()
    torch.manual_seed(0)
    w = torch.randn(space.shape)
    op = Diagonal(w, space)
    x = space.randn()
    assert torch.allclose(op(x), w * x)
    assert op.dot_product_test(seed=0)
    y = space.randn()
    assert torch.allclose(op.T(y), w * y)


def test_diagonal_infers_space_from_weights():
    op = Diagonal(torch.randn(3, 4))
    assert op.domain.shape == (3, 4)
    assert op.domain.kind == "real"
    assert op.domain is op.range


def test_diagonal_complex_space():
    torch.manual_seed(0)
    w = torch.randn(3, 4, dtype=torch.complex64)
    op = Diagonal(w)
    assert op.domain.kind == "complex"
    assert op.dot_product_test(seed=0)
    y = torch.randn(3, 4, dtype=torch.complex64)
    assert torch.allclose(op.T(y), w.conj() * y)


def test_diagonal_validation_errors():
    with pytest.raises(ValueError):
        Diagonal(torch.randn(3, 4), _space((3, 5)))
    with pytest.raises(ValueError):
        Diagonal(torch.randn(3, 4, dtype=torch.complex64), _space((3, 4)))


# ---------------------------------------------------------------------------
# Matrix
# ---------------------------------------------------------------------------
def test_matrix_dense_matches_matmul_and_dot_product():
    dom, rng = _space((3, 4)), _space((5,))
    torch.manual_seed(0)
    A = torch.randn(5, 12)
    op = Matrix(A, dom, rng)
    x = dom.randn()
    assert torch.allclose(op(x), A @ x.reshape(-1))
    assert op.dot_product_test(seed=0)
    y = rng.randn()
    assert torch.allclose(op.T(y), (A.t() @ y).reshape(dom.shape))
    assert "A" in dict(op.named_buffers())


def test_matrix_sparse_matches_dense():
    dom, rng = _space((4,)), _space((6,))
    torch.manual_seed(0)
    A = torch.randn(6, 4)
    A[A.abs() < 0.4] = 0.0
    dense = Matrix(A, dom, rng)
    sparse = Matrix(A.to_sparse(), dom, rng)
    x = dom.randn()
    assert torch.allclose(sparse(x), dense(x))
    assert sparse.dot_product_test(seed=0)
    y = rng.randn()
    assert torch.allclose(sparse.T(y), dense.T(y))
    assert "A" not in dict(sparse.named_buffers())  # plain attribute (doc'd)


def test_matrix_validation_errors():
    dom, rng = _space((3, 4)), _space((5,))
    with pytest.raises(ValueError):
        Matrix(torch.randn(5, 11), dom, rng)  # wrong width
    with pytest.raises(ValueError):
        Matrix(torch.randn(60), dom, rng)  # not 2-D
    with pytest.raises(ValueError):
        Matrix(torch.randn(5, 12, dtype=torch.complex64), dom, rng)  # kind


# ---------------------------------------------------------------------------
# Bias
# ---------------------------------------------------------------------------
def test_bias_is_affine_and_matches_shift():
    space = _space()
    torch.manual_seed(0)
    b = torch.randn(4, 5)  # broadcastable over the leading axis
    op = Bias(space, b)
    assert op.linearity == "affine"
    x = space.randn()
    assert torch.allclose(op(x), x + b)
    assert op.dot_product_test(seed=0)


def test_bias_inverse_round_trip():
    space = _space()
    op = Bias(space, 0.75)
    inv = op.inverse()
    assert isinstance(inv, Bias)
    torch.manual_seed(0)
    x = space.randn()
    assert torch.allclose(inv(op(x)), x, rtol=1e-5, atol=1e-6)


def test_bias_adjoint_raises_type_error():
    with pytest.raises(TypeError):
        Bias(_space(), 1.0).adjoint()


def test_bias_validation_errors():
    with pytest.raises(ValueError):
        Bias(_space((3, 4)), torch.randn(2, 3, 4))
    with pytest.raises(ValueError):
        Bias(_space((3, 4)), torch.randn(3, 4, dtype=torch.complex64))


# ---------------------------------------------------------------------------
# Algebra
# ---------------------------------------------------------------------------
def test_scaled_sum_algebra_dot_product():
    space = _space((3, 4))
    torch.manual_seed(0)
    w = torch.randn(space.shape)
    combo = 2.0 * Diagonal(w, space) + Identity(space)
    assert combo.linearity == "linear"
    x = space.randn()
    assert torch.allclose(combo(x), 2.0 * w * x + x)
    assert combo.dot_product_test(seed=0)


def test_composition_dot_product():
    space = _space((3, 4))
    torch.manual_seed(0)
    w = torch.randn(space.shape)
    chain = Diagonal(w, space) @ Identity(space)
    assert chain.linearity == "linear"
    assert chain.dot_product_test(seed=0)


def test_elementwise_operator_product_raises_type_error():
    space = _space((3, 4))
    with pytest.raises(TypeError):
        Identity(space) * Diagonal(torch.ones(space.shape), space)


# ---------------------------------------------------------------------------
# Regression: Zero with non-finite input and shot-batched calls
# ---------------------------------------------------------------------------
def test_zero_returns_zeros_for_nonfinite_input():
    """The graph tie (ref.sum() * 0) must not turn inf/NaN inputs into NaN."""
    space = _space()
    op = Zero(space)
    x = space.ones()
    x[0, 0, 0] = float("inf")
    x[1, 2, 3] = float("nan")
    y = op(x)
    assert torch.equal(y, torch.zeros_like(y))
    back = op.T(x)
    assert torch.equal(back, torch.zeros_like(back))


def test_zero_shot_batched_call_returns_subset_shape():
    """A shot_idxs call must return zeros of the batch subset, not the
    full range."""
    from swit.core.spaces import DataSpace

    ds = DataSpace(nsrc=4, nrec=3, nt=8, dt=0.004)
    op = Zero(ds, ds)
    xsub = ds.subset([0, 2], dim=1).randn()
    y = op(xsub, shot_idxs=[0, 2])
    assert y.shape == xsub.shape
    assert torch.equal(y, torch.zeros_like(y))
