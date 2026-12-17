"""Law and value tests for ``swit.operators.structure``.

Combinators are exercised over mixed catalog operators (Identity, Diagonal,
Zero, Bias from ``basic``; Restriction from ``sampling``): values against
manual per-part compositions, adjoint-algebra identities
(``VStack(A_i).T y == Σ A_iᵀ y_i`` and friends), linearity derivation, and a
dot-product sweep. All ProductSpace flat/structured conversions go through
``space.split`` / ``space.concat`` (the flat canonical form).
"""

from __future__ import annotations

import pytest
import torch

from swit.core import runtime
from swit.core.spaces import ModelSpace, ProductSpace, VectorSpace
from swit.operators.base import Operator
from swit.operators.basic import Bias, Diagonal, Identity, Zero
from swit.operators.sampling import Restriction
from swit.operators.structure import (
    Block,
    BlockDiagonal,
    Difference,
    HStack,
    VStack,
)


@pytest.fixture(autouse=True)
def _float64_cpu():
    """Exact-adjoint precision for every test in this module."""
    with runtime.use(device="cpu", dtype="float64"):
        yield


@pytest.fixture()
def M() -> ModelSpace:
    return ModelSpace(n=(5, 6), d=(10.0, 10.0))


def _diag(space: VectorSpace) -> Diagonal:
    torch.manual_seed(7)
    return Diagonal(space.randn().abs() + 0.5, space)


class _KwargProbe(Operator):
    """Identity that records the kwargs of its last call."""

    linearity = "linear"

    def __init__(self, space: VectorSpace):
        super().__init__(space, space, label="probe")
        self.seen: dict | None = None

    def forward(self, x: torch.Tensor, **kwargs) -> torch.Tensor:
        self.seen = dict(kwargs)
        return x


class _Square(Operator):
    """Pointwise square — a nonlinear child for linearity derivation."""

    linearity = "nonlinear"

    def __init__(self, space: VectorSpace):
        super().__init__(space, space, label="square")

    def forward(self, x: torch.Tensor, **kwargs) -> torch.Tensor:
        return x * x


# ---------------------------------------------------------------------------
# BlockDiagonal
# ---------------------------------------------------------------------------
def test_blockdiagonal_spaces_and_values(M: ModelSpace) -> None:
    V5 = VectorSpace((5,))
    A, B, C = _diag(M), Identity(V5), Restriction(M, [0, 2, 3], axis="x")
    BD = BlockDiagonal([A, B, C])
    assert BD.linearity == "linear"
    assert isinstance(BD.domain, ProductSpace) and BD.domain.nparts == 3
    assert BD.range.parts[2].shape == (1, 5, 3)
    torch.manual_seed(0)
    x = BD.domain.randn()
    xs = BD.domain.split(x)
    expected = BD.range.concat([A(xs[0]), B(xs[1]), C(xs[2])])
    assert torch.allclose(BD(x), expected)


def test_blockdiagonal_custom_spaces(M: ModelSpace) -> None:
    vintages = ProductSpace([M, M], label="vintages")
    BD = BlockDiagonal([Identity(M), _diag(M)], domain=vintages)
    assert BD.domain is vintages  # reused, not rebuilt
    with pytest.raises(ValueError):  # part count mismatch
        BlockDiagonal([Identity(M)], domain=vintages)
    with pytest.raises(TypeError):  # not a ProductSpace
        BlockDiagonal([Identity(M), Identity(M)], domain=M)
    with pytest.raises(ValueError):  # part shape mismatch
        BlockDiagonal([Identity(M), Identity(VectorSpace((3,)))], domain=vintages)


def test_blockdiagonal_adjoint(M: ModelSpace) -> None:
    A, B = _diag(M), Restriction(M, [1, 1, 4], axis="x")
    BD = BlockDiagonal([A, B])
    BDt = BD.adjoint()
    assert isinstance(BDt, BlockDiagonal)
    torch.manual_seed(1)
    y = BD.range.randn()
    ys = BD.range.split(y)
    expected = BD.domain.concat([A.T(ys[0]), B.T(ys[1])])
    assert torch.allclose(BDt(y), expected)
    BD.dot_product_test(seed=0)


# ---------------------------------------------------------------------------
# VStack
# ---------------------------------------------------------------------------
def test_vstack_spaces_values_adjoint(M: ModelSpace) -> None:
    A, B, C = Identity(M), _diag(M), Restriction(M, [0, 3], axis="z")
    V = VStack([A, B, C])
    assert V.domain is A.domain  # one shared model space
    assert isinstance(V.range, ProductSpace) and V.range.nparts == 3
    torch.manual_seed(2)
    x = M.randn()
    parts = V.range.split(V(x))
    assert torch.allclose(parts[0], A(x))
    assert torch.allclose(parts[1], B(x))
    assert torch.allclose(parts[2], C(x))
    # adjoint algebra: (VStack A_i).T y == sum_i A_i^T y_i
    y = V.range.randn()
    ys = V.range.split(y)
    expected = A.T(ys[0]) + B.T(ys[1]) + C.T(ys[2])
    Vt = V.T
    assert isinstance(Vt, HStack)
    assert torch.allclose(Vt(y), expected)
    V.dot_product_test(seed=0)


def test_vstack_domain_mismatch_raises() -> None:
    with pytest.raises(ValueError):
        VStack([Identity(VectorSpace((3,))), Identity(VectorSpace((4,)))])


# ---------------------------------------------------------------------------
# HStack
# ---------------------------------------------------------------------------
def test_hstack_values_and_adjoint(M: ModelSpace) -> None:
    A, B = Identity(M), _diag(M)
    H = HStack([A, B])
    assert isinstance(H.domain, ProductSpace) and H.range is A.range
    torch.manual_seed(3)
    x = H.domain.randn()
    x0, x1 = H.domain.split(x)
    assert torch.allclose(H(x), A(x0) + B(x1))
    # adjoint algebra: HStack(A_i).T y == [A_0^T y; A_1^T y]
    y = M.randn()
    Ht = H.T
    assert isinstance(Ht, VStack)
    z0, z1 = Ht.range.split(Ht(y))
    assert torch.allclose(z0, A.T(y))
    assert torch.allclose(z1, B.T(y))
    H.dot_product_test(seed=0)


def test_hstack_range_mismatch_raises(M: ModelSpace) -> None:
    with pytest.raises(ValueError):
        HStack([Identity(M), Restriction(M, [0], axis="z")])


# ---------------------------------------------------------------------------
# Block
# ---------------------------------------------------------------------------
def test_block_timelapse_parameterization(M: ModelSpace) -> None:
    """Time-lapse: parameterize (m0, δm) with Block([[I, 0], [I, I]])."""
    ident = Identity(M)
    B = Block([[ident, None], [ident, ident]])
    assert B.domain.nparts == 2 and B.range.nparts == 2
    torch.manual_seed(4)
    m0, dm = M.randn(), M.randn()
    y0, y1 = B.range.split(B(B.domain.concat([m0, dm])))
    assert torch.allclose(y0, m0)
    assert torch.allclose(y1, m0 + dm)
    B.dot_product_test(seed=0)


def test_block_values_vs_manual(M: ModelSpace) -> None:
    A = _diag(M)
    C = Restriction(M, [1, 2], axis="z")
    D = Identity(C.range)
    B = Block([[A, None], [C, D]])  # columns: M, C.range
    assert B.domain.parts[1].shape == (1, 2, 6)
    torch.manual_seed(5)
    x = B.domain.randn()
    xs = B.domain.split(x)
    y0, y1 = B.range.split(B(x))
    assert torch.allclose(y0, A(xs[0]))  # None contributes nothing
    assert torch.allclose(y1, C(xs[0]) + D(xs[1]))
    B.dot_product_test(seed=0)


def test_block_adjoint_transposed(M: ModelSpace) -> None:
    A, ident, D = _diag(M), Identity(M), _diag(M)
    B = Block([[A, ident], [None, D]])
    Bt = B.adjoint()
    assert isinstance(Bt, Block)
    assert Bt.blocks[0][1] is None  # zero blocks transpose to zero blocks
    torch.manual_seed(6)
    y = B.range.randn()
    ys = B.range.split(y)
    got0, got1 = Bt.range.split(Bt(y))
    assert torch.allclose(got0, A.T(ys[0]))
    assert torch.allclose(got1, ident.T(ys[0]) + D.T(ys[1]))
    # inner-product identity on the flat canonical vectors
    x = B.domain.randn()
    assert torch.allclose(torch.dot(B(x), y), torch.dot(x, Bt(y)))


def test_block_with_zero_operator(M: ModelSpace) -> None:
    B = Block([[Identity(M), Zero(M)]])
    torch.manual_seed(7)
    x = B.domain.randn()
    x0, _ = B.domain.split(x)
    (y0,) = B.range.split(B(x))
    assert torch.allclose(y0, x0)
    B.dot_product_test(seed=0)


def test_block_validation_errors(M: ModelSpace) -> None:
    ident = Identity(M)
    with pytest.raises(ValueError):
        Block([])
    with pytest.raises(ValueError):  # ragged rows
        Block([[ident], [ident, ident]])
    with pytest.raises(ValueError):  # all-None column: domain undefined
        Block([[None, ident]])
    with pytest.raises(ValueError):  # all-None row: range undefined
        Block([[ident, ident], [None, None]])
    with pytest.raises(TypeError):  # junk entry
        Block([[ident, 3]])
    with pytest.raises(ValueError):  # inconsistent column domains
        Block([[ident], [Identity(VectorSpace((3,)))]])


# ---------------------------------------------------------------------------
# Difference
# ---------------------------------------------------------------------------
def test_difference_values_and_adjoint(M: ModelSpace) -> None:
    D = Difference(M)
    assert D.domain.nparts == 2 and D.range is M
    torch.manual_seed(8)
    m0, m1 = M.randn(), M.randn()
    x = D.domain.concat([m0, m1])  # vintage order [m0, m1]
    assert torch.allclose(D(x), m1 - m0)  # SECOND minus FIRST
    y = M.randn()
    assert torch.allclose(D.T(y), D.domain.concat([-y, y]))
    D.dot_product_test(seed=0)


def test_difference_of_product_parts(M: ModelSpace) -> None:
    """Vintages that are themselves products stay in flat canonical form."""
    P = ProductSpace([M, M], label="fields")
    D = Difference(P)
    torch.manual_seed(9)
    a, b = P.randn(), P.randn()  # flat canonical elements of P
    assert torch.allclose(D(D.domain.concat([a, b])), b - a)
    D.dot_product_test(seed=0)


# ---------------------------------------------------------------------------
# Cross-cutting: kwargs, linearity, nesting, dot-product sweep
# ---------------------------------------------------------------------------
def test_kwargs_forwarded_to_children(M: ModelSpace) -> None:
    p1, p2 = _KwargProbe(M), _KwargProbe(M)
    VStack([p1, p2])(M.randn(), tag=7)
    assert p1.seen == {"tag": 7} and p2.seen == {"tag": 7}
    bd = BlockDiagonal([p1, p2])
    bd(bd.domain.randn(), tag="x")
    assert p1.seen == {"tag": "x"} and p2.seen == {"tag": "x"}


def test_linearity_derivation_and_adjoint_guard(M: ModelSpace) -> None:
    nonlin = VStack([_Square(M), Identity(M)])
    assert nonlin.linearity == "nonlinear"
    with pytest.raises(TypeError):
        nonlin.adjoint()
    nonlin.dot_product_test(seed=0)  # Jacobian dispatch on the combinator
    affine = HStack([Bias(M, 1.0), Identity(M)])
    assert affine.linearity == "affine"
    with pytest.raises(TypeError):
        _ = affine.T


def test_nested_combinators(M: ModelSpace) -> None:
    ident = Identity(M)
    S = VStack([HStack([ident, ident]), Difference(M)])
    torch.manual_seed(10)
    m0, m1 = M.randn(), M.randn()
    y0, y1 = S.range.split(S(S.domain.concat([m0, m1])))
    assert torch.allclose(y0, m0 + m1)
    assert torch.allclose(y1, m1 - m0)
    S.dot_product_test(seed=0)


@pytest.mark.parametrize(
    "case", ["blockdiag", "vstack", "hstack", "block", "difference"]
)
def test_dot_product_sweep_mixed_catalog(M: ModelSpace, case: str) -> None:
    """Every combinator over a mix of catalog operators passes the law
    test (combinators are exercised on ProductSpaces)."""
    R = Restriction(M, [0, 2, 2, 4], axis="z")
    builders = {
        "blockdiag": lambda: BlockDiagonal([_diag(M), Identity(M), R]),
        "vstack": lambda: VStack([Identity(M), _diag(M), R]),
        "hstack": lambda: HStack([Identity(M), _diag(M)]),
        "block": lambda: Block([[Identity(M), None], [_diag(M), Identity(M)]]),
        "difference": lambda: Difference(M),
    }
    builders[case]().dot_product_test(seed=0)


# ---------------------------------------------------------------------------
# Regression: BlockDiagonal adjoint keeps custom product spaces
# ---------------------------------------------------------------------------
def test_blockdiagonal_adjoint_keeps_custom_spaces(M: ModelSpace) -> None:
    """BD.T must swap BD's own spaces — custom metadata (e.g. a different
    grid spacing with the same shape) survives the adjoint round trip."""
    M2 = ModelSpace(n=M.n, d=tuple(2 * di for di in M.d))
    custom = ProductSpace([M2, M2])
    BD = BlockDiagonal([Identity(M), Identity(M)], domain=custom, range=custom)
    BDt = BD.adjoint()
    assert BDt.domain == BD.range
    assert BDt.range == BD.domain
    assert BDt.T.domain == BD.domain and BDt.T.range == BD.range
