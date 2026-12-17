"""Law and value tests for ``swit.operators.calculus``.

Every operator is linear and must pass the (autograd-adjoint) dot-product
test; value tests pin the stencils: derivatives of ramps are constant,
the Laplacian of a quadratic is constant, and Integration composed with
a first difference recovers the input up to boundary rows.
"""

from __future__ import annotations

import pytest
import torch

from swit.core.spaces import Axis, ModelSpace, VectorSpace
from swit.operators.calculus import (
    Divergence,
    FirstDerivative,
    Gradient,
    Integration,
    Laplacian,
    SecondDerivative,
)

SCHEMES = ("central", "forward", "backward")


@pytest.fixture()
def space2d() -> VectorSpace:
    """Small 2-D space with distinct physical spacings."""
    return VectorSpace(
        axes=[Axis("z", 7, d=2.0, unit="m"), Axis("x", 9, d=1.5, unit="m")],
        label="toy2d",
    )


@pytest.fixture()
def mspace() -> ModelSpace:
    """Tiny two-field model space (field axis must never be differentiated)."""
    return ModelSpace(n=(6, 5), d=(10.0, 10.0), fields=["vp", "rho"])


def _coord_grid(space: VectorSpace, name: str) -> torch.Tensor:
    """Physical coordinates of axis ``name`` broadcast to the space shape."""
    dim = space.axis_index(name)
    coords = torch.as_tensor(space.axes[dim].coords, dtype=torch.float64)
    shape = [1] * space.ndim
    shape[dim] = -1
    return coords.view(shape).expand(space.shape).clone()


# ---------------------------------------------------------------------------
# Dot-product (adjoint) law — every operator, fixed seed
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("scheme", SCHEMES)
@pytest.mark.parametrize("axis", ["z", "x"])
def test_first_derivative_dot_product(space2d, axis, scheme) -> None:
    assert FirstDerivative(space2d, axis, scheme=scheme).dot_product_test(seed=0)


@pytest.mark.parametrize(
    "make",
    [
        lambda s: SecondDerivative(s, "z"),
        lambda s: SecondDerivative(s, "x"),
        lambda s: Gradient(s),
        lambda s: Divergence(s),
        lambda s: Laplacian(s),
        lambda s: Integration(s, "x"),
        lambda s: Integration(s, "z"),
    ],
    ids=["d2z", "d2x", "grad", "div", "laplacian", "int_x", "int_z"],
)
def test_dot_product_all(space2d, make) -> None:
    op = make(space2d)
    assert op.linearity == "linear"
    assert op.dot_product_test(seed=1)


def test_dot_product_on_model_space(mspace) -> None:
    assert Gradient(mspace).dot_product_test(seed=2)
    assert Divergence(mspace).dot_product_test(seed=3)
    assert Laplacian(mspace).dot_product_test(seed=4)


# ---------------------------------------------------------------------------
# FirstDerivative values
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("scheme", SCHEMES)
def test_first_derivative_of_ramp_is_slope(space2d, scheme) -> None:
    """d/dz of a linear ramp is the slope — exact even at one-sided rows."""
    x = 3.0 * _coord_grid(space2d, "z") - 1.0
    out = FirstDerivative(space2d, "z", scheme=scheme)(x)
    torch.testing.assert_close(out, torch.full_like(x, 3.0))


def test_first_derivative_axis_by_name_index_and_negative(space2d) -> None:
    x = 2.0 * _coord_grid(space2d, "x")
    by_name = FirstDerivative(space2d, "x")(x)
    by_index = FirstDerivative(space2d, 1)(x)
    by_negative = FirstDerivative(space2d, -1)(x)
    torch.testing.assert_close(by_name, by_index)
    torch.testing.assert_close(by_name, by_negative)
    torch.testing.assert_close(by_name, torch.full_like(x, 2.0))


def test_first_derivative_unit_spacing_when_d_none() -> None:
    """Axis.d=None falls back to unit spacing (sample-index differences)."""
    space = VectorSpace(axes=[Axis("a", 6)])  # d=None
    x = torch.arange(6, dtype=torch.float64)
    out = FirstDerivative(space, "a")(x)
    torch.testing.assert_close(out, torch.ones_like(x))


def test_first_derivative_errors(space2d) -> None:
    with pytest.raises(ValueError, match="scheme"):
        FirstDerivative(space2d, "z", scheme="upwind")
    with pytest.raises(KeyError):
        FirstDerivative(space2d, "y")
    with pytest.raises(IndexError):
        FirstDerivative(space2d, 5)
    tiny = VectorSpace(axes=[Axis("t", 1)])
    with pytest.raises(ValueError, match="n >= 2"):
        FirstDerivative(tiny, "t")


# ---------------------------------------------------------------------------
# SecondDerivative values
# ---------------------------------------------------------------------------
def test_second_derivative_of_quadratic(space2d) -> None:
    """d²/dx² of c·x² is 2c in the interior; boundary rows are zero."""
    x_coord = _coord_grid(space2d, "x")
    out = SecondDerivative(space2d, "x")(1.5 * x_coord**2)
    nx = space2d.axis("x").n
    torch.testing.assert_close(
        out.narrow(1, 1, nx - 2),
        torch.full((space2d.axis("z").n, nx - 2), 3.0, dtype=torch.float64),
    )
    assert torch.all(out.narrow(1, 0, 1) == 0.0)
    assert torch.all(out.narrow(1, nx - 1, 1) == 0.0)


def test_second_derivative_needs_three_samples() -> None:
    space = VectorSpace(axes=[Axis("t", 2)])
    with pytest.raises(ValueError, match="n >= 3"):
        SecondDerivative(space, "t")


# ---------------------------------------------------------------------------
# Gradient / Divergence / Laplacian
# ---------------------------------------------------------------------------
def test_gradient_range_metadata(space2d) -> None:
    grad = Gradient(space2d)
    assert grad.range.shape == (2, *space2d.shape)
    assert grad.range.axes[0] == Axis("grad", 2)
    assert grad.range.axes[1:] == space2d.axes
    assert grad.range.kind == space2d.kind
    assert grad.range.label == f"grad({space2d.label})"


def test_gradient_stacks_first_derivatives(space2d) -> None:
    torch.manual_seed(5)
    x = torch.randn(space2d.shape, dtype=torch.float64)
    out = Gradient(space2d)(x)
    torch.testing.assert_close(out[0], FirstDerivative(space2d, "z")(x))
    torch.testing.assert_close(out[1], FirstDerivative(space2d, "x")(x))


def test_gradient_default_axes_are_spatial_for_model_space(mspace) -> None:
    """ModelSpace default differentiates (z, x) only — never the field axis."""
    grad = Gradient(mspace)
    assert grad.range.shape == (2, *mspace.shape)
    x = _coord_grid(mspace, "z")
    out = grad(x)
    torch.testing.assert_close(out[0], torch.ones_like(x))  # d/dz ramp
    torch.testing.assert_close(out[1], torch.zeros_like(x))  # d/dx const


def test_gradient_of_ramp_and_divergence_of_constant_field(space2d) -> None:
    """grad(linear) is constant per slot; div of a constant field is zero."""
    x = 3.0 * _coord_grid(space2d, "z") + 2.0 * _coord_grid(space2d, "x")
    grad = Gradient(space2d)
    out = grad(x)
    torch.testing.assert_close(out[0], torch.full_like(x, 3.0))
    torch.testing.assert_close(out[1], torch.full_like(x, 2.0))
    div = Divergence(space2d)
    torch.testing.assert_close(div(out), torch.zeros_like(x))


def test_divergence_spaces_and_forward(space2d) -> None:
    """Domain matches Gradient.range; forward sums per-slot derivatives."""
    grad, div = Gradient(space2d), Divergence(space2d)
    assert div.domain == grad.range
    assert div.range == space2d
    torch.manual_seed(6)
    y = torch.randn((2, *space2d.shape), dtype=torch.float64)
    expected = FirstDerivative(space2d, "z")(y[0]) + FirstDerivative(space2d, "x")(y[1])
    torch.testing.assert_close(div(y), expected)


def test_laplacian_of_quadratic_is_constant(space2d) -> None:
    """∇²(z² + x²) = 4 on the fully interior region (boundary rows differ)."""
    q = _coord_grid(space2d, "z") ** 2 + _coord_grid(space2d, "x") ** 2
    out = Laplacian(space2d)(q)
    interior = out[1:-1, 1:-1]
    torch.testing.assert_close(interior, torch.full_like(interior, 4.0))


def test_calculus_axes_selection(space2d) -> None:
    """Explicit axes restrict the stencil; duplicates are rejected."""
    lap_x = Laplacian(space2d, axes=["x"])
    q = _coord_grid(space2d, "z") ** 2
    torch.testing.assert_close(lap_x(q), torch.zeros_like(q))
    assert Gradient(space2d, axes=["x"]).range.shape == (1, *space2d.shape)
    with pytest.raises(ValueError, match="duplicate"):
        Gradient(space2d, axes=["x", 1])


# ---------------------------------------------------------------------------
# Integration
# ---------------------------------------------------------------------------
def test_integration_is_scaled_cumsum(space2d) -> None:
    """Integration of ones along x is the ramp d·(1, 2, …, n)."""
    x = torch.ones(space2d.shape, dtype=torch.float64)
    out = Integration(space2d, "x")(x)
    nx = space2d.axis("x").n
    ramp = 1.5 * torch.arange(1, nx + 1, dtype=torch.float64)
    torch.testing.assert_close(out, ramp.expand(space2d.shape))


def test_integration_then_forward_derivative_is_identity() -> None:
    """D_forward ∘ Integration ≈ identity on the interior.

    With the inclusive cumulative sum the forward difference recovers the
    input advanced by one sample — exactly ``x[i+1]`` — hence identity to
    first order in ``d`` for smooth signals (boundary rows excluded). The
    backward difference is the *exact* discrete left-inverse on rows ≥ 1.
    """
    n, d = 64, 1.0 / 64
    space = VectorSpace(axes=[Axis("time", n, d=d, unit="s")])
    t = torch.as_tensor(space.axes[0].coords, dtype=torch.float64)
    x = torch.sin(2.0 * torch.pi * t)
    integ = Integration(space, "time")

    fwd = FirstDerivative(space, "time", scheme="forward")(integ(x))
    # smooth-signal identity: |x[i+1] - x[i]| <= 2*pi*d
    torch.testing.assert_close(
        fwd[1:-1], x[1:-1], atol=2.0 * torch.pi * d * 1.01, rtol=0.0
    )
    # sharp statement of the same algebra: exact one-sample advance
    torch.testing.assert_close(fwd[:-1], x[1:])

    bwd = FirstDerivative(space, "time", scheme="backward")(integ(x))
    torch.testing.assert_close(bwd[1:], x[1:])  # exact left-inverse, rows >= 1
