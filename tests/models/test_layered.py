"""Law and value tests for ``swit.models.layered``.

``LayeredMap`` paints a ``(nfields, nlayer)`` stack onto a lateral-invariant
grid.  It is linear, so it passes the dot-product test with its hand-written
adjoint; the value tests pin the layer assignment, the half-space fill, the
partition-of-unity taper, and the guard rails.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from swit.core import runtime
from swit.core.spaces import ModelSpace, VectorSpace
from swit.models.base import Map
from swit.models.layered import LayeredMap


@pytest.fixture(autouse=True)
def _cpu_f64():
    """Float64 on CPU: dot-product tests deserve tight tolerances."""
    with runtime.use(device="cpu", dtype="float64"):
        torch.manual_seed(1234)
        yield


def _space(fields=("vp", "vs", "ro"), n=(40, 30)) -> ModelSpace:
    return ModelSpace(n=n, d=(1.0, 1.0), fields=fields)


STACK = torch.tensor(
    [
        [400.0, 800.0, 1500.0],
        [200.0, 400.0, 700.0],
        [1700.0, 1900.0, 2100.0],
    ],
    dtype=torch.float64,
)


def test_is_a_linear_map_with_the_dispersion_layout() -> None:
    M = LayeredMap(_space(), [5.0, 10.0, 0.0])
    assert isinstance(M, Map) and M.linearity == "linear"
    assert M.domain.shape == (3, 3)
    assert [ax.name for ax in M.domain.axes] == ["field", "layer"]
    assert M.range == _space()
    assert M.nlayer == 3


@pytest.mark.parametrize("taper", [0.0, 2.0])
def test_dot_product(taper: float) -> None:
    M = LayeredMap(_space(), [5.0, 10.0, 0.0], taper=taper)
    assert M.dot_product_test(rtol=1e-12, seed=7)


def test_layers_fill_their_depth_bands_and_the_half_space_fills_the_rest() -> None:
    M = LayeredMap(_space(), [5.0, 10.0, 0.0])
    out = M(STACK)
    assert out.shape == (3, 40, 30)
    vs = out[1]
    # interfaces at 5 m and 15 m on a 1 m grid starting at z = 0
    assert torch.all(vs[:5] == 200.0)
    assert torch.all(vs[5:15] == 400.0)
    assert torch.all(vs[15:] == 700.0)
    # lateral invariance, every field
    assert torch.allclose(out, out[..., :1].expand_as(out))
    torch.testing.assert_close(M.profile(STACK), out[..., 0])


def test_weights_are_a_partition_of_unity() -> None:
    for taper in (0.0, 3.0):
        M = LayeredMap(_space(), [5.0, 10.0, 0.0], taper=taper)
        rows = M.weights.sum(dim=1)
        torch.testing.assert_close(rows, torch.ones_like(rows))
        assert torch.all(M.weights >= 0)


def test_taper_ramps_linearly_across_each_interface() -> None:
    M = LayeredMap(_space(), [5.0, 10.0, 0.0], taper=2.0)
    vs = M(STACK)[1, :, 0]
    # ramp of width 2 m centred on z = 5: z = 4 -> 200, 4.5 -> mid, 5 -> 300, 6 -> 400
    assert vs[4] == 200.0 and vs[6] == 400.0
    assert vs[5] == pytest.approx(300.0)
    # sharp away from the interfaces
    assert torch.all(vs[:4] == 200.0) and torch.all(vs[7:14] == 400.0)


def test_grid_origin_is_honoured() -> None:
    """Interfaces are measured from the top of the grid, not from z = 0."""
    space = ModelSpace(n=(20, 4), d=(1.0, 1.0), o=(10.0, 0.0), fields=["vs"])
    M = LayeredMap(space, [5.0, 0.0])
    out = M(torch.tensor([[100.0, 300.0]], dtype=torch.float64))[0, :, 0]
    assert torch.all(out[:5] == 100.0) and torch.all(out[5:] == 300.0)


def test_three_dimensional_range_broadcasts_over_both_lateral_axes() -> None:
    space = ModelSpace(n=(12, 5, 7), d=(1.0, 1.0, 1.0), fields=["vp"])
    M = LayeredMap(space, [4.0, 0.0])
    out = M(torch.tensor([[1000.0, 2000.0]], dtype=torch.float64))
    assert out.shape == (1, 12, 5, 7)
    assert torch.all(out[0, :4] == 1000.0) and torch.all(out[0, 4:] == 2000.0)
    assert M.dot_product_test(rtol=1e-12, seed=3)


def test_interfaces_below_the_grid_warn_and_carry_no_gradient(caplog) -> None:
    with caplog.at_level("WARNING", logger=runtime.logger.name):
        M = LayeredMap(_space(n=(10, 3)), [5.0, 20.0, 0.0])
    assert "below the grid bottom" in caplog.text
    m = STACK.clone().requires_grad_(True)
    M(m).sum().backward()
    assert torch.all(m.grad[:, 2] == 0.0)  # the half-space never appears
    assert torch.all(m.grad[:, :2] != 0.0)


def test_adjoint_matches_autograd() -> None:
    M = LayeredMap(_space(), [5.0, 10.0, 0.0], taper=1.0)
    y = M.range.randn()
    m = M.domain.randn().requires_grad_(True)
    (M(m) * y).sum().backward()
    torch.testing.assert_close(M._adjoint(y), m.grad)
    assert M.T.domain == M.range and M.T.range == M.domain


@pytest.mark.parametrize(
    ("thickness", "kw", "match"),
    [
        ([[1.0, 2.0]], {}, "1-D"),
        ([0.0, 5.0, 0.0], {}, "positive"),
        ([5.0, -1.0], {}, "non-negative"),
        ([5.0, 10.0, 0.0], {"taper": -1.0}, "non-negative"),
        ([5.0, 10.0, 0.0], {"taper": 6.0}, "thinnest"),
    ],
)
def test_invalid_arguments(thickness, kw, match) -> None:
    with pytest.raises(ValueError, match=match):
        LayeredMap(_space(), thickness, **kw)


def test_range_must_be_a_model_space() -> None:
    with pytest.raises(TypeError, match="ModelSpace"):
        LayeredMap(VectorSpace((3, 40, 30)), [5.0, 0.0])


def test_single_layer_is_a_homogeneous_broadcast() -> None:
    M = LayeredMap(_space(fields=("vp",)), [0.0])
    out = M(torch.tensor([[1234.0]], dtype=torch.float64))
    assert torch.all(out == 1234.0)


def test_interfaces_attribute() -> None:
    M = LayeredMap(_space(), [4.0, 6.0, 8.0, 0.0])
    np.testing.assert_allclose(M.interfaces, [4.0, 10.0, 18.0])
