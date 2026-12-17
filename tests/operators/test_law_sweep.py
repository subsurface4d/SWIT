"""Parametrized law sweep over the full operator catalog.

Every linear operator must pass the (conjugated) dot-product test; every
affine/nonlinear operator the Jacobian test. New catalog operators are added
to ``CATALOG`` below — the sweep covers them automatically, including the
no-tape guarantee of ``simulate``.
"""

from __future__ import annotations

import pytest
import torch

from swit.core import runtime
from swit.core.spaces import DataSpace, ModelSpace, VectorSpace
from swit.operators.basic import Bias, Diagonal, Identity, Matrix, Zero
from swit.operators.calculus import (
    Divergence,
    FirstDerivative,
    Gradient,
    Integration,
    Laplacian,
    SecondDerivative,
)
from swit.operators.filtering import (
    Convolution,
    Fourier,
    GaussianSmoother,
    WavenumberFilter,
)
from swit.operators.sampling import (
    Crop,
    GridResample,
    Injection,
    Pad,
    Restriction,
)
from swit.operators.structure import (
    Block,
    BlockDiagonal,
    Difference,
    HStack,
    VStack,
)
from swit.operators.transform import Affine, Log, Sigmoid, SymLog


@pytest.fixture(autouse=True)
def _cpu_f64():
    """Float64 on CPU: dot-product tests deserve tight tolerances."""
    with runtime.use(device="cpu", dtype="float64"):
        torch.manual_seed(1234)
        yield


def _mspace() -> ModelSpace:
    return ModelSpace(n=(6, 7), d=(10.0, 10.0), fields=["vp"])


def _dspace() -> DataSpace:
    return DataSpace(nsrc=2, nrec=3, nt=16, dt=0.004)


def _vspace() -> VectorSpace:
    return VectorSpace((3, 4, 5))


def _cspace() -> VectorSpace:
    return VectorSpace((4, 6), kind="complex")


# name -> zero-arg builder; keys are stable identifiers for -k selection
CATALOG: dict[str, object] = {
    # basic
    "identity": lambda: Identity(_vspace()),
    "zero": lambda: Zero(_vspace(), _mspace()),
    "diagonal": lambda: Diagonal(torch.rand(3, 4, 5) + 0.5),
    "diagonal_complex": lambda: Diagonal(
        torch.randn(4, 6, dtype=torch.complex128), _cspace()
    ),
    "matrix": lambda: Matrix(
        torch.randn(_dspace().size, _vspace().size, dtype=torch.float64),
        _vspace(),
        _dspace(),
    ),
    "bias": lambda: Bias(_vspace(), torch.randn(3, 4, 5, dtype=torch.float64)),
    # calculus
    "first_derivative": lambda: FirstDerivative(_mspace(), axis="x"),
    "first_derivative_fwd": lambda: FirstDerivative(
        _mspace(), axis="z", scheme="forward"
    ),
    "second_derivative": lambda: SecondDerivative(_mspace(), axis="z"),
    "gradient": lambda: Gradient(_mspace()),
    "divergence": lambda: Divergence(_mspace()),
    "laplacian": lambda: Laplacian(_mspace()),
    "integration": lambda: Integration(_dspace(), axis="time"),
    # filtering
    "gaussian_smoother": lambda: GaussianSmoother(_mspace(), sigma=10.0),
    "convolution": lambda: Convolution(
        _dspace(), torch.randn(7, dtype=torch.float64), axis="time"
    ),
    "fourier_real": lambda: Fourier(_vspace()),
    "fourier_complex": lambda: Fourier(_cspace()),
    "wavenumber_filter": lambda: WavenumberFilter(_mspace(), kmax=0.02),
    # sampling
    "pad": lambda: Pad(_mspace(), {"z": (2, 3), "x": (1, 1)}),
    "crop": lambda: Crop(_mspace(), {"z": (1, 2), "x": (0, 1)}),
    "restriction": lambda: Restriction(_dspace(), [0, 2], axis="rec"),
    "injection": lambda: Injection(_dspace(), [1, 2], axis="rec"),
    "grid_resample": lambda: GridResample(
        ModelSpace(n=(6, 7), d=(20.0, 20.0)), ModelSpace(n=(11, 13), d=(10.0, 10.0))
    ),
    # structure
    "block_diagonal": lambda: BlockDiagonal(
        [Identity(_vspace()), 3.0 * Identity(_mspace())]
    ),
    "vstack": lambda: VStack([Identity(_mspace()), 2.0 * Identity(_mspace())]),
    "hstack": lambda: HStack([Identity(_mspace()), -1.5 * Identity(_mspace())]),
    "block": lambda: Block(
        [
            [Identity(_mspace()), None],
            [2.0 * Identity(_mspace()), Identity(_mspace())],
        ]
    ),
    "difference": lambda: Difference(_mspace()),
    # transform
    "affine_linear": lambda: Affine(_vspace(), scale=2.5),
    "affine": lambda: Affine(_vspace(), scale=2.5, shift=1.0),
    "log": lambda: Log(_vspace()),
    "symlog": lambda: SymLog(_vspace(), linthresh=0.5),
    "sigmoid": lambda: Sigmoid(_vspace(), lo=1500.0, hi=5500.0),
    # algebra combinations
    "composite": lambda: Gradient(_mspace()) @ GaussianSmoother(_mspace(), 12.0),
    "additive_scaled": lambda: 2.0 * Laplacian(_mspace()) - 0.5 * Identity(_mspace()),
}


def _safe_m0(op) -> torch.Tensor:
    """A linearization point inside every transform's valid domain."""
    return op.domain.ones() * 2.0 + 0.1 * op.domain.randn().abs()


@pytest.mark.parametrize("name", sorted(CATALOG))
def test_law(name: str) -> None:
    op = CATALOG[name]()
    if op.linearity == "linear":
        assert op.dot_product_test(rtol=1e-10, seed=7)
    else:
        assert op.dot_product_test(m0=_safe_m0(op), rtol=1e-8, seed=7)


@pytest.mark.parametrize("name", sorted(CATALOG))
def test_simulate_builds_no_tape(name: str) -> None:
    """simulate() never builds a tape, for every catalog operator."""
    op = CATALOG[name]()
    x = _safe_m0(op)
    y = op.simulate(x)
    assert y.grad_fn is None and not y.requires_grad


def test_catalog_covers_public_surface() -> None:
    """The sweep automatically covers every exported catalog operator."""
    import swit.operators as ops
    from swit.operators.base import Operator

    algebra = {
        "Operator",
        "AdjointOperator",
        "AdditiveOperator",
        "BiasOperator",
        "CompositeOperator",
        "LinearizedOperator",
        "ScaledOperator",
    }
    built_types = {type(builder()) for builder in CATALOG.values()}
    missing = []
    for name in ops.__all__:
        cls = getattr(ops, name)
        if (
            isinstance(cls, type)
            and issubclass(cls, Operator)
            and name not in algebra
            and cls not in built_types
        ):
            missing.append(name)
    assert not missing, f"operators missing from the law sweep: {missing}"


@pytest.mark.parametrize("name", sorted(CATALOG))
def test_adjoint_roundtrip_and_spaces(name: str) -> None:
    """A.T maps range->domain and (A.T).T is A for linear operators."""
    op = CATALOG[name]()
    if op.linearity != "linear":
        with pytest.raises(TypeError):
            _ = op.T
        return
    at = op.T
    assert at.domain == op.range and at.range == op.domain
    y = op.range.randn()
    x = at(y)
    op.domain.check_vector(x)
    att = at.T
    assert att is op or (att.domain == op.domain and att.range == op.range)


# ---------------------------------------------------------------------------
# Regression: the dot test must validate the production adjoint path
# ---------------------------------------------------------------------------
def test_dot_test_catches_wrong_hand_written_adjoint() -> None:
    """A deliberately wrong _adjoint must FAIL dot_product_test — the test
    exercises what A.T actually applies, not only the autograd transpose."""
    from swit.operators.base import Operator

    class WrongAdjoint(Operator):
        linearity = "linear"

        def __init__(self, space):
            super().__init__(space, space, label="wrong")

        def forward(self, x, **kwargs):
            return 2.0 * x

        def _adjoint(self, y):
            return 5.0 * y  # wrong: should be 2.0 * y

    op = WrongAdjoint(VectorSpace((4,)))
    with pytest.raises(ValueError, match="dot-product test FAILED"):
        op.dot_product_test(rtol=1e-10, seed=1)


def test_complex_scale_on_real_operator_rejected() -> None:
    """2j * A on a real-kind range must fail at construction, not at call."""
    with pytest.raises(ValueError, match="complex scale"):
        2j * Identity(_vspace())
    # complex scale on a complex-kind range stays legal
    op = 2j * Identity(_cspace())
    assert op.dot_product_test(rtol=1e-10, seed=2)
