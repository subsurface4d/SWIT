"""Law and value tests for ``swit.operators.filtering``.

Covers adjoint laws (dot-product tests; conjugated inner products on the
complex-range Fourier operators), kernel/mask value checks against numpy
references, unitarity, and inverse round-trips.

Note on real-domain ``Fourier``: for a mixed real/complex operator
``Operator._dot_test_linear`` compares ``Re⟨Fx, y⟩`` against ``⟨x, Fᴴy⟩``,
so real-domain ``Fourier`` passes the base dot test via that ``Re()``
pairing. The mirrored complex-domain→real-range direction (e.g.
``Fourier(real).inverse()``, i.e. ``Fᴴ``) is additionally verified
manually here with the same real pairing, alongside the hand adjoint.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from swit.core.spaces import Axis, DataSpace, ModelSpace, VectorSpace
from swit.operators.filtering import (
    Convolution,
    Fourier,
    GaussianSmoother,
    WavenumberFilter,
)


@pytest.fixture()
def space2d() -> VectorSpace:
    """Small 2-D space with physical spacings on both axes."""
    return VectorSpace(
        axes=[Axis("z", 12, d=2.0, unit="m"), Axis("x", 15, d=1.5, unit="m")],
        label="toy2d",
    )


@pytest.fixture()
def mspace() -> ModelSpace:
    """Tiny two-field model space (field axis must never be filtered)."""
    return ModelSpace(n=(10, 8), d=(5.0, 5.0), fields=["vp", "rho"])


# ---------------------------------------------------------------------------
# GaussianSmoother
# ---------------------------------------------------------------------------
def test_gaussian_smoother_dot_product(space2d) -> None:
    assert GaussianSmoother(space2d, 2.0).dot_product_test(seed=0)


def test_gaussian_smoother_preserves_constants(space2d) -> None:
    """Sum-1 kernels + replicate padding keep constants exactly."""
    x = torch.full(space2d.shape, 3.7, dtype=torch.float64)
    out = GaussianSmoother(space2d, 3.0)(x)
    torch.testing.assert_close(out, x)


def test_gaussian_smoother_kernel_matches_reference() -> None:
    """Physical sigma: sigma/d samples, 4-sigma radius, normalized taps."""
    space = VectorSpace(axes=[Axis("z", 21, d=2.0, unit="m")])
    sigma_phys, sigma_samples = 4.0, 2.0
    radius = 8  # ceil(4 * sigma_samples)
    x = torch.zeros(21, dtype=torch.float64)
    x[10] = 1.0
    out = GaussianSmoother(space, sigma_phys)(x)
    taps = np.exp(-0.5 * (np.arange(-radius, radius + 1) / sigma_samples) ** 2)
    taps /= taps.sum()
    expected = np.zeros(21)
    expected[10 - radius : 10 + radius + 1] = taps
    torch.testing.assert_close(out, torch.from_numpy(expected))


def test_gaussian_smoother_dict_and_sequence_select_axes(space2d) -> None:
    """Dict / sequence forms smooth only the requested axes (0 skips)."""
    ramp_z = (
        torch.as_tensor(space2d.axes[0].coords, dtype=torch.float64)
        .view(-1, 1)
        .expand(space2d.shape)
        .clone()
    )
    # constant along x: smoothing along x only must be an exact no-op
    torch.testing.assert_close(GaussianSmoother(space2d, {"x": 3.0})(ramp_z), ramp_z)
    torch.testing.assert_close(GaussianSmoother(space2d, (0.0, 1.0))(ramp_z), ramp_z)


def test_gaussian_smoother_scalar_skips_field_axis(mspace) -> None:
    """Scalar sigma on a ModelSpace smooths spatial axes only."""
    x = torch.empty(mspace.shape, dtype=torch.float64)
    x[0], x[1] = 1.0, -2.0  # constant per field
    out = GaussianSmoother(mspace, 5.0)(x)
    torch.testing.assert_close(out, x)  # any field mixing would break this


def test_gaussian_smoother_errors(space2d) -> None:
    with pytest.raises(ValueError, match="sigma too large"):
        GaussianSmoother(VectorSpace(axes=[Axis("z", 5, d=1.0)]), 2.0)
    with pytest.raises(ValueError, match=">= 0"):
        GaussianSmoother(space2d, -1.0)
    with pytest.raises(ValueError, match="length"):
        GaussianSmoother(space2d, (1.0, 2.0, 3.0))
    with pytest.raises(ValueError, match="real"):
        GaussianSmoother(VectorSpace(axes=[Axis("z", 8)], kind="complex"), 1.0)


# ---------------------------------------------------------------------------
# Convolution
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("n_taps", [7, 6], ids=["odd", "even"])
def test_convolution_matches_numpy_same(n_taps) -> None:
    """True convolution (flipped kernel), numpy.convolve 'same' alignment."""
    torch.manual_seed(1)
    space = VectorSpace(axes=[Axis("rec", 4), Axis("time", 30, d=0.01)])
    kernel = torch.randn(n_taps, dtype=torch.float64)  # asymmetric taps
    x = torch.randn(space.shape, dtype=torch.float64)
    out = Convolution(space, kernel, "time")(x)
    expected = np.stack(
        [np.convolve(x[r].numpy(), kernel.numpy(), mode="same") for r in range(4)]
    )
    torch.testing.assert_close(out, torch.from_numpy(expected))


def test_convolution_dot_product() -> None:
    torch.manual_seed(2)
    space = VectorSpace(axes=[Axis("rec", 3), Axis("time", 16, d=0.01)])
    op = Convolution(space, torch.randn(5, dtype=torch.float64), "time")
    assert op.dot_product_test(seed=3)


def test_convolution_errors() -> None:
    space = VectorSpace(axes=[Axis("time", 8, d=0.5)])
    kernel = torch.ones(3)
    with pytest.raises(ValueError, match="mode"):
        Convolution(space, kernel, "time", mode="full")
    with pytest.raises(ValueError, match="1-D"):
        Convolution(space, torch.ones(2, 2), "time")
    with pytest.raises(ValueError, match="exceeds"):
        Convolution(space, torch.ones(9), "time")
    with pytest.raises(ValueError, match="real"):
        Convolution(space, torch.ones(3, dtype=torch.complex64), "time")


# ---------------------------------------------------------------------------
# Fourier
# ---------------------------------------------------------------------------
@pytest.fixture()
def rspace() -> VectorSpace:
    """Real space: one sampled axis (z), one categorical axis (x, d=None)."""
    return VectorSpace(
        axes=[Axis("z", 8, d=2.0, unit="m"), Axis("x", 5)], label="real_toy"
    )


@pytest.fixture()
def cspace() -> VectorSpace:
    return VectorSpace(
        axes=[Axis("z", 8, d=2.0, unit="m"), Axis("x", 5)],
        kind="complex",
        label="complex_toy",
    )


def test_fourier_range_metadata(rspace) -> None:
    """Transformed axes become irregular frequency axes; others untouched.

    ``d`` is ``None`` deliberately: fftn bins are in ``fftfreq``
    (wrap-around) order, which no linear ``Axis`` can label — a linear
    ``d`` would misstate the physical frequency of the upper half of
    every transformed axis.
    """
    op = Fourier(rspace)
    assert op.range.kind == "complex"
    assert op.range.shape == rspace.shape
    assert op.range.axes[0] == Axis("k_z", 8, d=None, o=0.0, unit="1/m")
    assert op.range.axes[1] == Axis("k_x", 5, d=None, o=0.0, unit="")
    partial = Fourier(rspace, axes=["z"])
    assert partial.range.axes[1] == rspace.axes[1]
    # The physical bin frequencies are fftfreq of the *domain* axis:
    freqs = torch.fft.fftfreq(8, d=2.0)
    assert freqs[5] < 0  # upper half is the negative-frequency band


def test_fourier_dot_product_complex_domain(cspace) -> None:
    assert Fourier(cspace).dot_product_test(seed=4)
    assert Fourier(cspace).inverse().dot_product_test(seed=5)


def test_fourier_real_domain_adjoint_law(rspace) -> None:
    """Adjoint law on the real domain: Re⟨Fx, y⟩ = ⟨x, Fᴴy⟩.

    The base dot_product_test handles real→complex maps (it takes
    Re⟨Fx, y⟩ for a real-domain/complex-range operator), so real-domain
    Fourier passes it as-is. What it does not cover is the mirrored
    complex-domain→real-range direction, Fᴴ (= Fourier(real).inverse()
    up to unitarity), so that adjoint pairing is verified manually here;
    the hand-written adjoint is also checked against autograd.
    """
    torch.manual_seed(6)
    op = Fourier(rspace)
    x = torch.randn(rspace.shape)
    y = torch.randn(op.range.shape, dtype=torch.complex64)
    aty = op.T(y)
    assert not aty.dtype.is_complex  # adjoint lands in the real subspace
    lhs = torch.vdot(op(x).flatten(), y.flatten()).real
    rhs = torch.vdot(x.flatten(), aty.flatten())
    torch.testing.assert_close(lhs, rhs, rtol=1e-5, atol=1e-6)
    # autograd adjoint (real part of the Wirtinger gradient) == hand adjoint
    xg = torch.zeros(rspace.shape, requires_grad=True)
    (grad,) = torch.autograd.grad(op.forward(xg), xg, grad_outputs=y)
    torch.testing.assert_close(grad, aty)


def test_fourier_unitarity(rspace, cspace) -> None:
    """norm='ortho' makes F unitary: ⟨Fx, Fy⟩ = ⟨x, y⟩."""
    torch.manual_seed(7)
    op = Fourier(rspace)
    x, y = torch.randn(rspace.shape), torch.randn(rspace.shape)
    lhs = torch.vdot(op(x).flatten(), op(y).flatten())
    rhs = torch.vdot(x.flatten(), y.flatten())
    torch.testing.assert_close(lhs.real, rhs, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(
        lhs.imag, torch.zeros_like(lhs.imag), atol=1e-5, rtol=0.0
    )
    opc = Fourier(cspace)
    xc = torch.randn(cspace.shape, dtype=torch.complex64)
    yc = torch.randn(cspace.shape, dtype=torch.complex64)
    torch.testing.assert_close(
        torch.vdot(opc(xc).flatten(), opc(yc).flatten()),
        torch.vdot(xc.flatten(), yc.flatten()),
        rtol=1e-5,
        atol=1e-6,
    )


def test_fourier_inverse_round_trip(rspace, cspace) -> None:
    """inverse(F(x)) ≈ x on real and complex domains; kinds match."""
    torch.manual_seed(8)
    op = Fourier(rspace)
    x = torch.randn(rspace.shape)
    back = op.inverse()(op(x))
    assert not back.dtype.is_complex  # complex→real, matching original kind
    torch.testing.assert_close(back, x, rtol=1e-5, atol=1e-6)
    assert op.inverse().inverse() is op

    opc = Fourier(cspace)
    xc = torch.randn(cspace.shape, dtype=torch.complex64)
    backc = opc.inverse()(opc(xc))
    assert backc.dtype.is_complex
    torch.testing.assert_close(backc, xc, rtol=1e-5, atol=1e-6)
    # complex domain only: unitary, so adjoint == inverse
    yc = torch.randn(cspace.shape, dtype=torch.complex64)
    torch.testing.assert_close(opc.T(yc), opc.inverse()(yc))


def test_fourier_errors(rspace) -> None:
    with pytest.raises(ValueError, match="duplicate"):
        Fourier(rspace, axes=["z", 0])
    with pytest.raises(ValueError, match="non-empty"):
        Fourier(rspace, axes=[])
    with pytest.raises(KeyError):
        Fourier(rspace, axes=["nope"])


# ---------------------------------------------------------------------------
# WavenumberFilter
# ---------------------------------------------------------------------------
def _sinusoid(space: VectorSpace, cycles_per_unit: float) -> torch.Tensor:
    z = torch.as_tensor(space.axes[0].coords, dtype=torch.float64)
    return torch.sin(2.0 * torch.pi * cycles_per_unit * z)


def test_wavenumber_filter_pass_and_stop() -> None:
    """Keeps a low-k sinusoid, removes a high-k one, tapers in between."""
    space = VectorSpace(axes=[Axis("z", 64, d=1.0, unit="m")])
    op = WavenumberFilter(space, kmax=0.25)
    x_low = _sinusoid(space, 8.0 / 64.0)  # k = 0.125 < 0.85*kmax
    torch.testing.assert_close(op(x_low), x_low, rtol=1e-9, atol=1e-9)
    x_high = _sinusoid(space, 24.0 / 64.0)  # k = 0.375 > kmax
    torch.testing.assert_close(
        op(x_high), torch.zeros_like(x_high), atol=1e-9, rtol=0.0
    )
    # raised-cosine taper value at k = 14/64, between 0.85*kmax and kmax
    k, k_lo, k_hi = 14.0 / 64.0, 0.85 * 0.25, 0.25
    gain = float(0.5 * (1.0 + np.cos(np.pi * (k - k_lo) / (k_hi - k_lo))))
    x_mid = _sinusoid(space, k)
    torch.testing.assert_close(op(x_mid), gain * x_mid, rtol=1e-9, atol=1e-9)


def test_wavenumber_filter_is_self_adjoint() -> None:
    torch.manual_seed(9)
    space = VectorSpace(
        axes=[Axis("z", 16, d=2.0, unit="m"), Axis("x", 12, d=2.0, unit="m")]
    )
    op = WavenumberFilter(space, kmax=0.1)
    assert op.dot_product_test(seed=10)
    x, y = torch.randn(space.shape), torch.randn(space.shape)
    torch.testing.assert_close(op.T(y), op(y))  # hand adjoint == forward
    lhs = torch.vdot(op(x).flatten(), y.flatten())
    rhs = torch.vdot(x.flatten(), op(y).flatten())
    torch.testing.assert_close(lhs, rhs, rtol=1e-4, atol=1e-6)


def test_wavenumber_filter_default_axes_and_constants(mspace) -> None:
    """Default axes = sampled axes (spatial for ModelSpace); DC preserved."""
    op = WavenumberFilter(mspace, kmax=0.05)
    assert op.dot_product_test(seed=11)
    x = torch.empty(mspace.shape, dtype=torch.float64)
    x[0], x[1] = 1.5, -0.5
    torch.testing.assert_close(op(x), x)  # constants live at k=0 (mask 1)


def test_wavenumber_filter_time_axis_of_data_space() -> None:
    """On a DataSpace only the time axis has d: low-pass in frequency."""
    dspace = DataSpace(nsrc=2, nrec=3, nt=16, dt=0.01)
    op = WavenumberFilter(dspace, kmax=20.0)  # Hz (cycles per second)
    t = torch.as_tensor(dspace.axis("time").coords, dtype=torch.float64)
    low = torch.sin(2.0 * torch.pi * 6.25 * t).expand(dspace.shape).clone()
    high = torch.sin(2.0 * torch.pi * 43.75 * t).expand(dspace.shape).clone()
    torch.testing.assert_close(op(low), low, rtol=1e-9, atol=1e-9)
    torch.testing.assert_close(op(high), torch.zeros_like(high), atol=1e-9, rtol=0.0)


def test_wavenumber_filter_kmax_forms_and_errors(space2d) -> None:
    ref = WavenumberFilter(space2d, kmax=0.1)
    per_dict = WavenumberFilter(space2d, kmax={"z": 0.1, "x": 0.1})
    per_seq = WavenumberFilter(space2d, kmax=(0.1, 0.1))
    torch.manual_seed(12)
    x = torch.randn(space2d.shape)
    torch.testing.assert_close(per_dict(x), ref(x))
    torch.testing.assert_close(per_seq(x), ref(x))
    with pytest.raises(ValueError, match="kmax must be > 0"):
        WavenumberFilter(space2d, kmax=0.0)
    with pytest.raises(ValueError, match="kmax missing"):
        WavenumberFilter(space2d, kmax={"z": 0.1})
    with pytest.raises(ValueError, match="length"):
        WavenumberFilter(space2d, kmax=(0.1,))
    with pytest.raises(ValueError, match="no spacing"):
        WavenumberFilter(
            VectorSpace(axes=[Axis("rec", 8), Axis("time", 8, d=0.1)]),
            kmax=1.0,
            axes=["rec"],
        )
    with pytest.raises(ValueError, match="no axis has a spacing"):
        WavenumberFilter(VectorSpace(axes=[Axis("rec", 8)]), kmax=1.0)
    with pytest.raises(ValueError, match="real"):
        WavenumberFilter(
            VectorSpace(axes=[Axis("z", 8, d=1.0)], kind="complex"), kmax=0.1
        )


# ---------------------------------------------------------------------------
# Regression: numpy scalar parameters
# ---------------------------------------------------------------------------
def test_numpy_scalar_sigma_and_kmax_accepted() -> None:
    """np.float32 values (typical config-file scalars) must route through
    the scalar branch, not die in the sequence branch."""
    import numpy as np

    M = ModelSpace(n=(8, 8), d=(10.0, 10.0))
    op = GaussianSmoother(M, np.float32(2.0))
    assert op.dot_product_test(seed=0)
    wf = WavenumberFilter(M, kmax=np.float64(0.02))
    assert wf.dot_product_test(seed=1)
