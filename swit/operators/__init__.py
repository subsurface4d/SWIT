"""Operator library: base + algebra and the full catalog.

Every operator takes spaces at construction, passes the dot-product /
Jacobian law test, and is the only place its math is implemented —
compose from existing operators rather than reimplementing.
"""

from swit.operators.base import (
    AdditiveOperator,
    AdjointOperator,
    BiasOperator,
    CompositeOperator,
    LinearizedOperator,
    Operator,
    ScaledOperator,
)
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

__all__ = [
    # base + algebra
    "AdditiveOperator",
    "AdjointOperator",
    "BiasOperator",
    "CompositeOperator",
    "LinearizedOperator",
    "Operator",
    "ScaledOperator",
    # basic
    "Bias",
    "Diagonal",
    "Identity",
    "Matrix",
    "Zero",
    # calculus
    "Divergence",
    "FirstDerivative",
    "Gradient",
    "Integration",
    "Laplacian",
    "SecondDerivative",
    # filtering
    "Convolution",
    "Fourier",
    "GaussianSmoother",
    "WavenumberFilter",
    # sampling
    "Crop",
    "GridResample",
    "Injection",
    "Pad",
    "Restriction",
    # structure
    "Block",
    "BlockDiagonal",
    "Difference",
    "HStack",
    "VStack",
    # transform
    "Affine",
    "Log",
    "Sigmoid",
    "SymLog",
]
