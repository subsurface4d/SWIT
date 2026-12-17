"""Law and value tests for ``swit.operators.sampling``.

Covers coordinate honesty of padded/cropped spaces, Pad→Crop round trips,
the Restriction/Injection adjoint pair (including repeated indices), and
GridResample's three regimes (identity pass-through, aligned interpolate,
grid_sample), each verified by the dot-product test.
"""

from __future__ import annotations

import math

import pytest
import torch

from swit.core import runtime
from swit.core.spaces import DataSpace, ModelSpace, ProductSpace, VectorSpace
from swit.operators.sampling import (
    Crop,
    GridResample,
    Injection,
    Pad,
    Restriction,
)


@pytest.fixture(autouse=True)
def _float64_cpu():
    """Exact-adjoint precision for every test in this module."""
    with runtime.use(device="cpu", dtype="float64"):
        yield


@pytest.fixture()
def mspace() -> ModelSpace:
    return ModelSpace(n=(6, 8), d=(10.0, 5.0), o=(0.0, 100.0))


# ---------------------------------------------------------------------------
# Pad
# ---------------------------------------------------------------------------
def test_pad_constant_geometry(mspace: ModelSpace) -> None:
    P = Pad(mspace, {"z": (2, 1), "x": 3})
    assert P.linearity == "linear"
    assert isinstance(P.range, ModelSpace)  # subclass preserved
    az, ax = P.range.axis("z"), P.range.axis("x")
    assert (az.n, ax.n) == (6 + 3, 8 + 6)
    assert math.isclose(az.o, 0.0 - 2 * 10.0)  # origin shifts by -before*d
    assert math.isclose(ax.o, 100.0 - 3 * 5.0)
    assert P.range.axis("field").n == 1  # untouched axis


def test_pad_constant_values(mspace: ModelSpace) -> None:
    P = Pad(mspace, {"z": (2, 1), "x": (3, 2)})
    torch.manual_seed(0)
    x = mspace.randn()
    y = P(x)
    assert y.shape == P.range.shape
    assert torch.equal(y[:, 2:8, 3:11], x)  # interior intact
    assert torch.equal(y[:, :2, :], torch.zeros_like(y[:, :2, :]))
    assert torch.equal(y[:, 8:, :], torch.zeros_like(y[:, 8:, :]))
    assert torch.equal(y[:, :, :3], torch.zeros_like(y[:, :, :3]))
    assert torch.equal(y[:, :, 11:], torch.zeros_like(y[:, :, 11:]))


def test_pad_width_formats_equivalent(mspace: ModelSpace) -> None:
    torch.manual_seed(0)
    x = mspace.randn()
    outs = [
        Pad(mspace, w)(x)
        for w in (
            {"z": (2, 2), "x": (3, 3)},  # dict by axis name
            [(0, 0), (2, 2), (3, 3)],  # sequence of pairs
            [0, 2, 3],  # ints meaning symmetric
        )
    ]
    assert torch.equal(outs[0], outs[1])
    assert torch.equal(outs[0], outs[2])


def test_pad_replicate_values(mspace: ModelSpace) -> None:
    P = Pad(mspace, {"z": (2, 1)}, mode="replicate")
    torch.manual_seed(0)
    x = mspace.randn()
    y = P(x)
    assert torch.equal(y[:, 2:8, :], x)
    assert torch.equal(y[:, 0, :], x[:, 0, :])  # top edge replicated
    assert torch.equal(y[:, 1, :], x[:, 0, :])
    assert torch.equal(y[:, -1, :], x[:, -1, :])  # bottom edge replicated


@pytest.mark.parametrize("mode", ["constant", "replicate"])
def test_pad_dot_product(mspace: ModelSpace, mode: str) -> None:
    Pad(mspace, {"z": (2, 1), "x": (0, 3)}, mode=mode).dot_product_test(seed=0)


@pytest.mark.parametrize("mode", ["constant", "replicate"])
def test_pad_crop_roundtrip(mspace: ModelSpace, mode: str) -> None:
    w = {"z": (2, 1), "x": (3, 2)}
    P = Pad(mspace, w, mode=mode)
    C = Crop(P.range, w)
    torch.manual_seed(0)
    x = mspace.randn()
    assert torch.equal((C @ P)(x), x)
    for a, b in zip(C.range.axes, mspace.axes, strict=True):  # restored
        assert a.name == b.name and a.n == b.n
        assert (a.d is None) == (b.d is None)
        if a.d is not None:
            assert math.isclose(a.d, b.d) and math.isclose(a.o, b.o)


def test_pad_adjoint_equals_crop(mspace: ModelSpace) -> None:
    """Crop is the adjoint of the zero Pad with the same widths."""
    w = {"z": (2, 1), "x": (3, 2)}
    P = Pad(mspace, w)  # constant
    C = Crop(P.range, w)
    torch.manual_seed(0)
    y = P.range.randn()
    assert torch.equal(P.T(y), C(y))
    x = mspace.randn()
    assert torch.equal(C.T(x), P(x))


def test_pad_rejects_bad_input(mspace: ModelSpace) -> None:
    with pytest.raises(ValueError):
        Pad(mspace, {"z": (-1, 0)})  # negative width
    with pytest.raises(ValueError):
        Pad(mspace, [(1, 1)])  # wrong sequence length
    with pytest.raises(KeyError):
        Pad(mspace, {"nope": 1})  # unknown axis name
    with pytest.raises(ValueError):
        Pad(mspace, {"z": 1}, mode="reflect")  # unsupported mode
    with pytest.raises(TypeError):
        Pad(ProductSpace([mspace, mspace]), {"part_concat": 1})


def test_pad_dataspace_time_axis() -> None:
    D = DataSpace(nsrc=2, nrec=3, nt=10, dt=0.004)
    P = Pad(D, {"time": (5, 0)})
    t = P.range.axis("time")
    assert t.n == 15
    assert math.isclose(t.o, -5 * 0.004)
    assert P.range.axis("src").n == 2


# ---------------------------------------------------------------------------
# Crop
# ---------------------------------------------------------------------------
def test_crop_geometry_and_values(mspace: ModelSpace) -> None:
    C = Crop(mspace, {"z": (1, 2), "x": (2, 2)})
    az, ax = C.range.axis("z"), C.range.axis("x")
    assert (az.n, ax.n) == (3, 4)
    assert math.isclose(az.o, 0.0 + 1 * 10.0)  # origin shifts by +before*d
    assert math.isclose(ax.o, 100.0 + 2 * 5.0)
    torch.manual_seed(0)
    x = mspace.randn()
    assert torch.equal(C(x), x[:, 1:4, 2:6])
    C.dot_product_test(seed=0)


def test_crop_rejects_oversized_width(mspace: ModelSpace) -> None:
    with pytest.raises(ValueError):
        Crop(mspace, {"z": (4, 3)})  # 7 > n=6


# ---------------------------------------------------------------------------
# Restriction / Injection
# ---------------------------------------------------------------------------
def test_restriction_values_and_axis_forms(mspace: ModelSpace) -> None:
    idx = [1, 3, 3, 6]
    R_name = Restriction(mspace, idx, axis="x")
    R_pos = Restriction(mspace, torch.tensor(idx), axis=2)
    torch.manual_seed(0)
    x = mspace.randn()
    expected = x[:, :, idx]
    assert torch.equal(R_name(x), expected)
    assert torch.equal(R_pos(x), expected)
    assert R_name.range.shape == (1, 6, 4)
    assert R_name.range.axis("x").d is None  # irregular selection


def test_restriction_injection_dot_with_repeats(mspace: ModelSpace) -> None:
    """Repeated indices: gather repeats / scatter accumulates — still an
    adjoint pair."""
    Restriction(mspace, [0, 2, 2, 5], axis="z").dot_product_test(seed=0)
    Injection(mspace, [0, 2, 2, 5], axis="z").dot_product_test(seed=1)


def test_restriction_adjoint_equals_injection(mspace: ModelSpace) -> None:
    idx = [1, 4, 4, 7]
    R = Restriction(mspace, idx, axis="x")
    J = Injection(mspace, idx, axis="x")
    assert R.range == J.domain
    torch.manual_seed(0)
    y = R.range.randn()
    assert torch.equal(R.T(y), J(y))
    x = mspace.randn()
    assert torch.equal(J.T(x), R(x))


def test_injection_scatter_accumulates() -> None:
    space = VectorSpace((4, 6))
    J = Injection(space, [1, 3, 3], axis=1)
    torch.manual_seed(0)
    z = J.domain.randn()
    expected = torch.zeros(space.shape, dtype=z.dtype)
    expected[:, 1] += z[:, 0]
    expected[:, 3] += z[:, 1] + z[:, 2]
    assert torch.allclose(J(z), expected)


def test_restriction_rejects_bad_indices(mspace: ModelSpace) -> None:
    with pytest.raises(ValueError):
        Restriction(mspace, [0, 99], axis="x")  # out of bounds
    with pytest.raises(ValueError):
        Restriction(mspace, [[0, 1]], axis="x")  # not 1-D
    with pytest.raises(TypeError):
        Restriction(mspace, torch.tensor([0.5]), axis="x")  # float indices
    with pytest.raises(KeyError):
        Restriction(mspace, [0], axis="rec")  # unknown axis
    with pytest.raises(TypeError):
        Restriction(ProductSpace([mspace, mspace]), [0], axis=0)


# ---------------------------------------------------------------------------
# GridResample
# ---------------------------------------------------------------------------
def _ramp(space: ModelSpace) -> torch.Tensor:
    """Linear-in-coordinates field: reproduced exactly by (bi/tri)linear
    interpolation, so it pins down the align_corners conventions."""
    grids = torch.meshgrid(
        *[torch.tensor(ax.coords) for ax in space.spatial_axes], indexing="ij"
    )
    f = sum((i + 1.0) * g for i, g in enumerate(grids))
    return f.unsqueeze(0).to(torch.float64)


def test_gridresample_identity_when_same_grid() -> None:
    src = ModelSpace(n=(6, 8), d=(10.0, 10.0))
    dst = ModelSpace(n=(6, 8), d=(10.0, 10.0))
    G = GridResample(src, dst)
    x = src.randn()
    y = G(x)
    assert torch.equal(y, x)
    assert y is not x  # fresh tensor: in-place edits cannot corrupt x
    y.zero_()
    assert not torch.all(x == 0)
    G.dot_product_test(seed=0)


def test_gridresample_aligned_interpolate() -> None:
    src = ModelSpace(n=(11, 21), d=(10.0, 10.0))
    dst = ModelSpace(n=(21, 41), d=(5.0, 5.0))  # same origin and extent
    G = GridResample(src, dst)
    y = G(_ramp(src))
    assert y.shape == dst.shape
    assert torch.allclose(y, _ramp(dst), rtol=1e-10, atol=1e-8)
    assert torch.allclose(G(src.full(3.7)), dst.full(3.7), atol=1e-10)
    G.dot_product_test(seed=0)


def test_gridresample_gridsample_path() -> None:
    src = ModelSpace(n=(11, 21), d=(10.0, 10.0))
    dst = ModelSpace(n=(10, 19), d=(10.0, 10.0), o=(5.0, 5.0))  # staggered
    G = GridResample(src, dst)
    assert torch.allclose(G(_ramp(src)), _ramp(dst), rtol=1e-10, atol=1e-8)
    assert torch.allclose(G(src.full(2.5)), dst.full(2.5), atol=1e-10)
    G.dot_product_test(seed=0)


def test_gridresample_3d() -> None:
    src = ModelSpace(n=(5, 4, 6), d=(10.0, 10.0, 10.0))
    dst = ModelSpace(n=(9, 7, 11), d=(5.0, 5.0, 5.0))  # aligned: trilinear
    G = GridResample(src, dst)
    y = G(_ramp(src))
    assert y.shape == dst.shape
    assert torch.allclose(y, _ramp(dst), rtol=1e-10, atol=1e-8)
    G.dot_product_test(seed=0)

    dst2 = ModelSpace(n=(4, 3, 5), d=(10.0, 10.0, 10.0), o=(5.0, 5.0, 5.0))
    G2 = GridResample(src, dst2)  # staggered: 3-D grid_sample
    assert torch.allclose(G2(_ramp(src)), _ramp(dst2), rtol=1e-10, atol=1e-8)
    G2.dot_product_test(seed=0)


def test_gridresample_rejects_mismatch() -> None:
    src = ModelSpace(n=(6, 8), d=(10.0, 10.0))
    with pytest.raises(ValueError):  # field axis length differs
        GridResample(src, ModelSpace(n=(6, 8), d=(10.0, 10.0), fields=["vp", "vs"]))
    with pytest.raises(ValueError):  # 2-D vs 3-D
        GridResample(src, ModelSpace(n=(6, 4, 8), d=(10.0, 10.0, 10.0)))
    D = DataSpace(nsrc=2, nrec=3, nt=8, dt=0.001)
    with pytest.raises(ValueError):  # src/rec axes irregular (d is None)
        GridResample(D, D)
    with pytest.raises(ValueError):  # complex spaces unsupported
        GridResample(
            VectorSpace((1, 4, 4), kind="complex"),
            VectorSpace((1, 4, 4), kind="complex"),
        )


# ---------------------------------------------------------------------------
# Regression: boolean masks and output aliasing
# ---------------------------------------------------------------------------
def test_restriction_rejects_boolean_masks() -> None:
    """Bool masks must error loudly — long() would silently turn them into
    gather indices 0/1 (wrong data with the right shape)."""
    import numpy as np

    ds = DataSpace(nsrc=2, nrec=3, nt=8, dt=0.004)
    with pytest.raises(TypeError, match="boolean masks"):
        Restriction(ds, torch.tensor([True, False, True]), axis="rec")
    with pytest.raises(TypeError, match="boolean masks"):
        Restriction(ds, [True, False, True], axis="rec")
    with pytest.raises(TypeError, match="boolean masks"):
        Injection(ds, np.array([True, False, True]), axis="rec")


def test_crop_output_does_not_alias_input(mspace: ModelSpace) -> None:
    C = Crop(mspace, {"z": (1, 1), "x": (1, 1)})
    x = mspace.randn()
    y = C(x)
    y.zero_()
    assert not torch.all(x == 0)  # in-place edits must not corrupt x


def test_pad_adjoint_does_not_alias_input(mspace: ModelSpace) -> None:
    P = Pad(mspace, {"z": (2, 2), "x": (1, 1)})
    y = P.range.randn()
    z = P.T(y)
    z.zero_()
    assert not torch.all(y == 0)
