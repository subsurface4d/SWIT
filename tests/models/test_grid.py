"""Law and behavior tests for ``swit.models.grid``.

GridMap wraps ``swit.operators.sampling.GridResample`` and
is an identity pass-through when the optimization and physics grids
match; the linear map passes the dot-product test.
"""

from __future__ import annotations

import pytest
import torch

from swit.core import runtime
from swit.core.spaces import ModelSpace, VectorSpace
from swit.models.base import Map
from swit.models.grid import GridMap
from swit.operators.sampling import GridResample


@pytest.fixture(autouse=True)
def _cpu_f64():
    """Float64 on CPU: dot-product tests deserve tight tolerances."""
    with runtime.use(device="cpu", dtype="float64"):
        torch.manual_seed(1234)
        yield


def _coarse(fields=("vp",)) -> ModelSpace:
    return ModelSpace(n=(6, 7), d=(20.0, 20.0), fields=fields)


def _fine(fields=("vp",)) -> ModelSpace:
    # Same extent as _coarse: (5*20, 6*20) == (10*10, 12*10).
    return ModelSpace(n=(11, 13), d=(10.0, 10.0), fields=fields)


def test_gridmap_is_a_linear_map() -> None:
    G = GridMap(_coarse(), _fine())
    assert isinstance(G, Map)
    assert G.linearity == "linear"
    assert G.domain == _coarse() and G.range == _fine()


def test_gridmap_wraps_gridresample() -> None:
    """The interpolation numerics live in operators.sampling."""
    G = GridMap(_coarse(), _fine())
    assert isinstance(G.resample, GridResample)
    assert G.needs_resampling


def test_identity_when_grids_match() -> None:
    space = _coarse(fields=("vp", "vs", "ro"))
    G = GridMap(space, space)
    assert not G.needs_resampling
    m = space.randn()
    out = G(m)
    assert torch.equal(out, m)  # identity numerics: values pass through
    assert out is not m  # distinct tensor — mutating it can't corrupt m


def test_resampling_shapes_and_field_channel() -> None:
    fields = ("vp", "vs", "ro")
    G = GridMap(_coarse(fields), _fine(fields))
    m = G.domain.randn()
    out = G(m)
    assert out.shape == G.range.shape
    assert out.shape[0] == len(fields)


def test_constants_stay_constant() -> None:
    """Bilinear interpolation reproduces constant fields exactly."""
    G = GridMap(_coarse(), _fine())
    m = G.domain.full(3000.0)
    out = G(m)
    assert torch.allclose(out, torch.full_like(out, 3000.0))


def test_matches_wrapped_operator() -> None:
    """GridMap adds bookkeeping only — values come from GridResample."""
    G = GridMap(_coarse(), _fine())
    R = GridResample(_coarse(), _fine())
    m = G.domain.randn()
    assert torch.equal(G(m), R(m))


@pytest.mark.parametrize("same_grid", [False, True])
def test_dot_product(same_grid: bool) -> None:
    dst = _coarse() if same_grid else _fine()
    G = GridMap(_coarse(), dst)
    assert G.dot_product_test(rtol=1e-10, seed=7)


def test_gridmap_3d() -> None:
    coarse = ModelSpace(n=(4, 5, 6), d=(30.0, 30.0, 30.0))
    fine = ModelSpace(n=(10, 13, 16), d=(10.0, 10.0, 10.0))
    G = GridMap(coarse, fine)
    out = G(coarse.randn())
    assert out.shape == fine.shape
    assert G.dot_product_test(rtol=1e-10, seed=3)


def test_field_mismatch_raises() -> None:
    with pytest.raises(ValueError, match="fields must match"):
        GridMap(_coarse(("vp",)), _fine(("vs",)))
    with pytest.raises(ValueError, match="fields must match"):
        GridMap(_coarse(("vp",)), _fine(("vp", "vs")))


def test_non_modelspace_raises() -> None:
    with pytest.raises(TypeError):
        GridMap(VectorSpace((1, 6, 7)), _fine())
    with pytest.raises(TypeError):
        GridMap(_coarse(), VectorSpace((1, 11, 13)))
