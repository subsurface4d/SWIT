"""Law and value tests for ``swit.models.basis``.

RBF, tensor B-spline, and DCT maps are linear: each passes the
dot-product test. Value checks pin the reference math: gaussian peak at
a node, B-spline partition of unity, and the orthonormal-DCT Parseval
identity.
"""

from __future__ import annotations

import pytest
import torch

from swit.core import runtime
from swit.core.spaces import ModelSpace, VectorSpace
from swit.models.base import Map
from swit.models.basis import BSplineMap, DCTMap, RBFMap


@pytest.fixture(autouse=True)
def _cpu_f64():
    """Float64 on CPU: dot-product tests deserve tight tolerances."""
    with runtime.use(device="cpu", dtype="float64"):
        torch.manual_seed(1234)
        yield


def _mspace(fields=("vp",)) -> ModelSpace:
    return ModelSpace(n=(6, 7), d=(10.0, 10.0), fields=fields)


NODES_2D = [[10.0, 10.0], [40.0, 15.0], [20.0, 35.0], [50.0, 40.0]]


# ---------------------------------------------------------------------------
# RBFMap
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("rbf_type", ["gaussian", "multiquadric", "linear"])
def test_rbf_dot_product(rbf_type: str) -> None:
    M = RBFMap(VectorSpace((1, 4)), _mspace(), nodes=NODES_2D, rbf_type=rbf_type)
    assert isinstance(M, Map) and M.linearity == "linear"
    assert M.dot_product_test(rtol=1e-10, seed=7)


def test_rbf_forward_shape_multifield() -> None:
    space = _mspace(fields=("vp", "vs"))
    M = RBFMap(VectorSpace((2, 4)), space, nodes=NODES_2D)
    out = M(torch.randn(2, 4, dtype=torch.float64))
    assert out.shape == space.shape


def test_rbf_gaussian_peaks_at_node() -> None:
    """A unit weight on one node peaks at that node's grid point."""
    M = RBFMap(VectorSpace((1, 4)), _mspace(), nodes=NODES_2D)
    w = torch.zeros(1, 4, dtype=torch.float64)
    w[0, 0] = 1.0
    out = M(w)[0]  # (nz, nx)
    flat_argmax = int(out.argmax())
    iz, ix = divmod(flat_argmax, out.shape[1])
    # node 0 at (x=10, z=10) on a 10 m grid -> grid point (iz=1, ix=1)
    assert (iz, ix) == (1, 1)
    assert out[iz, ix] == pytest.approx(1.0)  # exp(0) at the center


def test_rbf_3d_dot_product() -> None:
    space = ModelSpace(n=(4, 5, 6), d=(10.0, 10.0, 10.0))
    nodes = [
        [10.0, 10.0, 10.0],
        [40.0, 20.0, 20.0],
        [20.0, 30.0, 10.0],
    ]
    M = RBFMap(VectorSpace((1, 3)), space, nodes=nodes)
    assert M(torch.randn(1, 3, dtype=torch.float64)).shape == space.shape
    assert M.dot_product_test(rtol=1e-10, seed=3)


def test_rbf_validation_errors() -> None:
    with pytest.raises(ValueError, match="Dimension mismatch"):
        RBFMap(
            VectorSpace((1, 3)),
            _mspace(),
            nodes=[[1.0, 2.0, 3.0]] * 3,  # 3-D nodes on a 2-D grid
        )
    with pytest.raises(ValueError, match="N_nodes"):
        RBFMap(VectorSpace((1, 3)), _mspace(), nodes=NODES_2D)
    with pytest.raises(ValueError, match="fields mismatch"):
        RBFMap(VectorSpace((2, 4)), _mspace(("vp",)), nodes=NODES_2D)
    with pytest.raises(NotImplementedError):
        RBFMap(VectorSpace((1, 4)), _mspace(), nodes=NODES_2D, rbf_type="cubic")


# ---------------------------------------------------------------------------
# BSplineMap
# ---------------------------------------------------------------------------
def test_bspline_dot_product_2d() -> None:
    M = BSplineMap(VectorSpace((1, 4, 5)), _mspace())
    assert isinstance(M, Map) and M.linearity == "linear"
    assert M.dot_product_test(rtol=1e-10, seed=7)


def test_bspline_dot_product_3d() -> None:
    space = ModelSpace(n=(5, 6, 7), d=(10.0, 10.0, 10.0))
    M = BSplineMap(VectorSpace((1, 4, 4, 5)), space)
    out = M(torch.randn(1, 4, 4, 5, dtype=torch.float64))
    assert out.shape == space.shape
    assert M.dot_product_test(rtol=1e-10, seed=3)


def test_bspline_partition_of_unity() -> None:
    """Clamped B-spline bases sum to one: ones -> ones on the grid."""
    space = _mspace(fields=("vp", "vs"))
    M = BSplineMap(VectorSpace((2, 4, 5)), space)
    out = M(torch.ones(2, 4, 5, dtype=torch.float64))
    assert torch.allclose(
        out, torch.ones_like(out), atol=1e-4
    )  # float32 basis staging (reference)


def test_bspline_degree_validation() -> None:
    with pytest.raises(ValueError, match="must be > degree"):
        BSplineMap(VectorSpace((1, 3, 5)), _mspace(), degree=3)
    with pytest.raises(ValueError, match="ndim"):
        BSplineMap(VectorSpace((1, 4, 4, 5)), _mspace())


# ---------------------------------------------------------------------------
# DCTMap
# ---------------------------------------------------------------------------
def test_dct_dot_product_2d() -> None:
    M = DCTMap(VectorSpace((1, 4, 5)), _mspace())
    assert isinstance(M, Map) and M.linearity == "linear"
    assert M.dot_product_test(rtol=1e-10, seed=7)


def test_dct_dot_product_3d() -> None:
    space = ModelSpace(n=(4, 5, 6), d=(10.0, 10.0, 10.0))
    M = DCTMap(VectorSpace((1, 3, 4, 5)), space)
    out = M(torch.randn(1, 3, 4, 5, dtype=torch.float64))
    assert out.shape == space.shape
    assert M.dot_product_test(rtol=1e-10, seed=3)


@pytest.mark.parametrize("kshape", [(1, 6, 7), (1, 4, 5)])
def test_dct_parseval(kshape: tuple[int, ...]) -> None:
    """Orthonormal (truncated) DCT columns preserve the coefficient norm."""
    M = DCTMap(VectorSpace(kshape), _mspace())
    m = torch.randn(*kshape, dtype=torch.float64)
    out = M(m)
    assert torch.linalg.vector_norm(out) == pytest.approx(
        float(torch.linalg.vector_norm(m)), rel=1e-10
    )


def test_dct_dc_coefficient_gives_constant() -> None:
    """The k=0 basis column is flat: a pure DC coefficient -> constant."""
    M = DCTMap(VectorSpace((1, 4, 5)), _mspace())
    m = torch.zeros(1, 4, 5, dtype=torch.float64)
    m[0, 0, 0] = 1.0
    out = M(m)
    assert float(out.std()) == pytest.approx(0.0, abs=1e-12)


def test_dct_too_many_coeffs_raises() -> None:
    with pytest.raises(ValueError, match="cannot exceed grid size"):
        DCTMap(VectorSpace((1, 7, 5)), _mspace())
