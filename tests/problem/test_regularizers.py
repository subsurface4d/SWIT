"""Tests for ``swit/problem/regularizers.py``.

Covers Tikhonov/TotalVariation/CrossGradient contracts, FD-vs-autograd
gradients, and the StructureSmoothing directional penalty (dip and
normal parameterizations, anisotropy limits).
"""

from __future__ import annotations

import math

import pytest
import torch

from swit.core import runtime
from swit.core.spaces import ModelSpace, VectorSpace
from swit.problem.regularizers import (
    CrossGradient,
    StructureSmoothing,
    Tikhonov,
    TotalVariation,
)


@pytest.fixture(autouse=True)
def _cpu_runtime():
    with runtime.use(device="cpu", dtype="float64"):
        yield


@pytest.fixture
def space() -> ModelSpace:
    return ModelSpace(n=(12, 16), d=(10.0, 10.0), fields=("vp",))


def _fd_check(reg, m, rtol=1e-5) -> None:
    """Directional finite-difference vs autograd gradient."""
    leaf = m.detach().clone().requires_grad_(True)
    reg(leaf).backward()
    v = torch.randn_like(m)
    eps = 1e-6
    fd = (float(reg(m + eps * v)) - float(reg(m - eps * v))) / (2 * eps)
    ad = float((leaf.grad * v).sum())
    assert ad == pytest.approx(fd, rel=rtol)


# ---------------------------------------------------------------------------
# Tikhonov / TotalVariation
# ---------------------------------------------------------------------------
def test_tikhonov_order0_analytic(space):
    m = space.randn()
    assert float(Tikhonov(space, order=0)(m)) == pytest.approx(float((m**2).sum()))


@pytest.mark.parametrize("order", [0, 1, 2])
def test_tikhonov_fd_gradient(space, order):
    _fd_check(Tikhonov(space, order=order), space.randn())


def test_total_variation_constant_model_is_floor(space):
    """A constant model has only the Charbonnier floor eps * N."""
    eps = 1e-6
    reg = TotalVariation(space, eps=eps)
    n_cells = int(torch.tensor(space.shape).prod())
    assert float(reg(space.ones() * 2500.0)) == pytest.approx(eps * n_cells, rel=1e-6)


def test_total_variation_step_model_positive_and_fd(space):
    m = space.zeros()
    m[:, 6:, :] = 1000.0
    reg = TotalVariation(space, eps=1e-3)
    assert float(reg(m)) > 1.0
    _fd_check(reg, space.randn(), rtol=1e-4)


def test_total_variation_repr_uses_full_name(space):
    assert "TotalVariation" in repr(TotalVariation(space))


def test_tv_name_is_gone():
    import swit.problem as problem
    from swit.problem import regularizers

    assert not hasattr(regularizers, "TV")
    assert "TV" not in problem.__all__
    assert "TotalVariation" in problem.__all__


# ---------------------------------------------------------------------------
# CrossGradient
# ---------------------------------------------------------------------------
def test_cross_gradient_zero_for_parallel_fields():
    space = ModelSpace(n=(10, 12), d=(5.0, 5.0), fields=("vp", "vs"))
    z = torch.arange(10, dtype=torch.float64).view(1, 10, 1)
    m = torch.cat([z.expand(1, 10, 12), 2.0 * z.expand(1, 10, 12)])
    assert float(CrossGradient(space)(m)) == pytest.approx(0.0, abs=1e-18)


# ---------------------------------------------------------------------------
# StructureSmoothing
# ---------------------------------------------------------------------------
def test_structure_smoothing_zero_along_matching_dip(space):
    """A model varying only across dipping layers costs (nearly) nothing."""
    theta = math.radians(20.0)
    z = space.axis("z").coords
    x = space.axis("x").coords
    zz, xx = torch.meshgrid(torch.as_tensor(z), torch.as_tensor(x), indexing="ij")
    # varies only along the structure NORMAL n = (cos t, -sin t)
    m = (math.cos(theta) * zz - math.sin(theta) * xx).unsqueeze(0)
    reg = StructureSmoothing(space, dip=theta, anisotropy=0.0)
    iso = float(Tikhonov(space, order=1)(m))
    assert float(reg(m)) == pytest.approx(0.0, abs=1e-9 * iso)
    # the same model under the WRONG dip pays a real penalty
    wrong = StructureSmoothing(space, dip=theta + math.pi / 2)
    assert float(wrong(m)) > 0.5 * iso


def test_structure_smoothing_dip_zero_axis_semantics(space):
    """dip=0: horizontal layering — z-variation free, x-variation penal."""
    reg = StructureSmoothing(space, dip=0.0)
    m_z = torch.arange(12, dtype=torch.float64).view(1, 12, 1).expand(1, 12, 16)
    m_x = torch.arange(16, dtype=torch.float64).view(1, 1, 16).expand(1, 12, 16)
    assert float(reg(m_z)) == pytest.approx(0.0, abs=1e-12)
    assert float(reg(m_x)) > 0.0


def test_structure_smoothing_anisotropy_one_is_tikhonov(space):
    m = space.randn()
    reg = StructureSmoothing(space, dip=0.7, anisotropy=1.0)
    assert float(reg(m)) == pytest.approx(float(Tikhonov(space, order=1)(m)), rel=1e-12)


def test_structure_smoothing_fd_gradient(space):
    _fd_check(StructureSmoothing(space, dip=0.3, anisotropy=0.2), space.randn())


def test_structure_smoothing_dip_field(space):
    dip = torch.full((12, 16), 0.2, dtype=torch.float64)
    reg = StructureSmoothing(space, dip=dip)
    assert float(reg(space.randn())) >= 0.0


def test_structure_smoothing_explicit_normal_3d():
    space3 = ModelSpace(n=(6, 7, 8), d=(10.0, 10.0, 10.0))
    n = torch.zeros(3, 6, 7, 8)
    n[0] = 1.0  # normal along z: horizontal structure
    reg = StructureSmoothing(space3, normal=n)
    m_z = torch.arange(6, dtype=torch.float64).view(1, 6, 1, 1).expand(1, 6, 7, 8)
    assert float(reg(m_z)) == pytest.approx(0.0, abs=1e-12)
    _fd_check(reg, space3.randn())


def test_structure_smoothing_normal_is_normalized(space):
    m = space.randn()
    n1 = torch.zeros(2, 12, 16)
    n1[0] = 1.0
    n5 = 5.0 * n1  # non-unit input must be normalized internally
    a = float(StructureSmoothing(space, normal=n1)(m))
    b = float(StructureSmoothing(space, normal=n5)(m))
    assert a == pytest.approx(b, rel=1e-12)


def test_structure_smoothing_nonnegative(space):
    for alpha in (0.0, 0.3, 1.0):
        reg = StructureSmoothing(space, dip=1.1, anisotropy=alpha)
        assert float(reg(space.randn())) >= 0.0


def test_structure_smoothing_validation(space):
    with pytest.raises(ValueError, match="exactly one"):
        StructureSmoothing(space)
    with pytest.raises(ValueError, match="exactly one"):
        StructureSmoothing(space, dip=0.1, normal=torch.ones(2, 12, 16))
    with pytest.raises(ValueError, match="anisotropy"):
        StructureSmoothing(space, dip=0.1, anisotropy=1.5)
    with pytest.raises(ValueError, match="shape"):
        StructureSmoothing(space, normal=torch.ones(3, 12, 16))
    with pytest.raises(ValueError, match="zero vector"):
        StructureSmoothing(space, normal=torch.zeros(2, 12, 16))
    space3 = ModelSpace(n=(4, 5, 6), d=(10.0, 10.0, 10.0))
    with pytest.raises(ValueError, match="2-D"):
        StructureSmoothing(space3, dip=0.1)


def test_structure_smoothing_plain_vector_space():
    vspace = VectorSpace(shape=(9, 11), label="plain")
    reg = StructureSmoothing(vspace, dip=0.0)
    m = torch.arange(9, dtype=torch.float64).view(9, 1).expand(9, 11)
    assert float(reg(m)) == pytest.approx(0.0, abs=1e-12)


# ---------------------------------------------------------------------------
# Name lookup
# ---------------------------------------------------------------------------
def test_registry_names():
    from swit.problem import regularizers

    for name in ("tikhonov", "tv", "structure_smoothing", "cross_gradient"):
        assert name in regularizers.available()
    assert regularizers.get("tv") is TotalVariation
    assert regularizers.get("structure_smoothing") is StructureSmoothing
