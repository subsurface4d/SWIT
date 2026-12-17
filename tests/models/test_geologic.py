"""Law and value tests for ``swit.models.geologic``.

Every geological map passes the Jacobian dot-product test at its
documented physical reference point (``reference_parameters``, the
reference test values), produces fields bounded by its unit velocities (smooth
Heaviside blends are convex up to sigmoid-tail leakage), and responds to
its parameters. Value checks pin the reference geometry math on a
small grid: z in [0, 150] m, x in [0, 230] m.
"""

from __future__ import annotations

from typing import ClassVar

import numpy as np
import pytest
import torch

from swit.core import runtime
from swit.core.spaces import ModelSpace, VectorSpace
from swit.models.base import Map
from swit.models.geologic import (
    FaultMap,
    GeoMap,
    LevelSetSaltMap,
    MagmaMap,
    SedimentaryBasinMap,
    SubductionMap,
    VoronoiMap,
)

N, D = (16, 24), (10.0, 10.0)
Z_MAX, X_MAX = 150.0, 230.0


@pytest.fixture(autouse=True)
def _cpu_f64():
    """Float64 on CPU: Jacobian tests deserve tight tolerances."""
    with runtime.use(device="cpu", dtype="float64"):
        torch.manual_seed(1234)
        yield


def _mspace(fields=("vp",)) -> ModelSpace:
    return ModelSpace(n=N, d=D, fields=fields)


def _make(cls, n_params, kwargs, nfields=1):
    fields = ("vp",) if nfields == 1 else ("vp", "vs", "ro")
    return cls(VectorSpace((n_params,)), _mspace(fields), **kwargs)


# (class, n_params, constructor kwargs, index of a velocity parameter)
CASES = [
    pytest.param(SubductionMap, 14, {}, 8, id="subduction"),
    pytest.param(FaultMap, 8, {}, 7, id="fault"),
    pytest.param(MagmaMap, 8, {}, 7, id="magma"),
    pytest.param(VoronoiMap, 12, {"n_seeds": 4}, 11, id="voronoi"),
    pytest.param(LevelSetSaltMap, 7, {}, 6, id="salt"),
    pytest.param(SedimentaryBasinMap, 11, {"n_layers": 3}, 0, id="basin"),
]


# ---------------------------------------------------------------------------
# Shared GeoMap contract
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("cls,n_params,kwargs,vel_idx", CASES)
def test_construction_and_reference_point(cls, n_params, kwargs, vel_idx) -> None:
    M = _make(cls, n_params, kwargs)
    assert isinstance(M, Map) and isinstance(M, GeoMap)
    assert M.linearity == "nonlinear"
    m0 = M.reference_parameters()
    assert m0.shape == (n_params,)
    assert m0.dtype == torch.float64
    assert torch.isfinite(m0).all()


@pytest.mark.parametrize("cls,n_params,kwargs,vel_idx", CASES)
def test_forward_shape_and_finiteness(cls, n_params, kwargs, vel_idx) -> None:
    M = _make(cls, n_params, kwargs)
    out = M(M.reference_parameters())
    assert out.shape == M.range.shape == (1, *N)
    assert torch.isfinite(out).all()


@pytest.mark.parametrize("cls,n_params,kwargs,vel_idx", CASES)
def test_elastic_expansion_default_relations(cls, n_params, kwargs, vel_idx) -> None:
    """3-field ranges expand vp with mudrock Vs and Gardner density."""
    M = _make(cls, n_params, kwargs, nfields=3)
    out = M(M.reference_parameters())
    assert out.shape == (3, *N)
    assert torch.allclose(out[1], out[0] / 1.732)
    assert torch.allclose(out[2], 310.0 * out[0] ** 0.25)


def test_elastic_expansion_custom_relations() -> None:
    M = FaultMap(
        VectorSpace((8,)),
        _mspace(("vp", "vs", "ro")),
        vp_to_vs=lambda vp: 0.5 * vp,
        vp_vs_to_rho=lambda vp, vs: vp * 0.0 + 1000.0,
    )
    out = M(M.reference_parameters())
    assert torch.allclose(out[1], 0.5 * out[0])
    assert torch.allclose(out[2], torch.full_like(out[2], 1000.0))


@pytest.mark.parametrize("cls,n_params,kwargs,vel_idx", CASES)
def test_jacobian_at_reference_point(cls, n_params, kwargs, vel_idx) -> None:
    """dot_product_test defaults to the physical reference m0."""
    M = _make(cls, n_params, kwargs)
    assert M.dot_product_test(seed=0, rtol=1e-6)


def test_jacobian_at_explicit_m0() -> None:
    M = _make(FaultMap, 8, {})
    assert M.dot_product_test(m0=M.reference_parameters(), seed=0, rtol=1e-6)


@pytest.mark.parametrize("cls,n_params,kwargs,vel_idx", CASES)
def test_parameters_influence_output(cls, n_params, kwargs, vel_idx) -> None:
    M = _make(cls, n_params, kwargs)
    m0 = M.reference_parameters()
    m1 = m0.clone()
    m1[vel_idx] = m1[vel_idx] + 100.0
    assert (M(m1) - M(m0)).abs().max() > 1.0


@pytest.mark.parametrize("cls,n_params,kwargs,vel_idx", CASES)
def test_wrong_parameter_count_raises(cls, n_params, kwargs, vel_idx) -> None:
    with pytest.raises(ValueError, match="requires"):
        cls(VectorSpace((n_params + 1,)), _mspace(), **kwargs)


def test_3d_range_not_implemented() -> None:
    space3d = ModelSpace(n=(6, 7, 8), d=(10.0, 10.0, 10.0))
    with pytest.raises(NotImplementedError, match="2-D"):
        SubductionMap(VectorSpace((14,)), space3d)


def test_two_field_range_rejected() -> None:
    with pytest.raises(ValueError, match="acoustic"):
        FaultMap(VectorSpace((8,)), _mspace(("vp", "vs")))


def test_batched_forward_matches_single_calls() -> None:
    """The batch path: rows of a stacked input map independently."""
    M = _make(FaultMap, 8, {})
    m0 = M.reference_parameters()
    m1 = m0.clone()
    m1[7] = 3000.0
    out = M.forward(torch.stack([m0, m1]))
    assert out.shape == (1, 2, *N)
    assert torch.allclose(out[0, 0], M(m0)[0])
    assert torch.allclose(out[0, 1], M(m1)[0])


# ---------------------------------------------------------------------------
# SubductionMap values (reference: water 1500 ... asthenosphere 8100)
# ---------------------------------------------------------------------------
class TestSubductionMap:
    def _field(self) -> torch.Tensor:
        M = _make(SubductionMap, 14, {})
        return M(M.reference_parameters())[0]

    def test_field_bounded_by_unit_velocities(self):
        vp = self._field()
        assert vp.min() >= 1500.0 - 0.5
        assert vp.max() <= 8100.0 + 0.5
        assert vp.max() - vp.min() > 1000.0  # structure, not a constant

    def test_water_column_on_the_ocean_side(self):
        vp = self._field()
        # (z=0, x=0) is above the interface on the ocean side.
        assert vp[0, 0].item() == pytest.approx(1500.0, abs=0.5)

    def test_continental_crust_at_the_far_surface(self):
        vp = self._field()
        # (z=0, x=x_max) sits inside the continental crust (h_cc=300).
        assert vp[0, -1].item() == pytest.approx(5500.0, abs=0.5)


# ---------------------------------------------------------------------------
# FaultMap values (reference: v_bg 2500, dV_max -500, healing z_max/2)
# ---------------------------------------------------------------------------
class TestFaultMap:
    def _field(self) -> torch.Tensor:
        M = _make(FaultMap, 8, {})
        return M(M.reference_parameters())[0]

    def test_softening_bounded_by_dv_max(self):
        vp = self._field()
        assert vp.min() >= 2500.0 - 500.0 - 0.5
        assert vp.max() <= 2500.0 + 0.5
        assert vp.min() < 2500.0 - 200.0  # damage zone present

    def test_background_far_from_the_fault(self):
        vp = self._field()
        assert vp[0, 0].item() == pytest.approx(2500.0, abs=0.5)

    def test_healing_reduces_softening_with_depth(self):
        # Rows z=40 and z=80 both lie inside the fault extent (L along
        # dip covers z <= L sin60 ~ 104 m), isolating exp(-z / z_decay).
        vp = self._field()
        softening = (2500.0 - vp).amax(dim=1)  # per depth row
        assert softening[8] < softening[4]


# ---------------------------------------------------------------------------
# MagmaMap values (reference: v_bg 3000, dV_melt -800)
# ---------------------------------------------------------------------------
class TestMagmaMap:
    def _field(self) -> torch.Tensor:
        M = _make(MagmaMap, 8, {})
        return M(M.reference_parameters())[0]

    def test_melt_anomaly_bounded(self):
        vp = self._field()
        assert vp.min() >= 3000.0 - 800.0 - 0.5
        assert vp.max() <= 3000.0 + 0.5
        assert vp.min() < 3000.0 - 600.0  # chamber core is slow

    def test_background_recovered_away_from_the_system(self):
        vp = self._field()
        assert vp.max().item() == pytest.approx(3000.0, abs=5.0)

    def test_feeder_dyke_extends_below_the_chamber(self):
        vp = self._field()
        ix = round((X_MAX * 0.5 + 10.5) / D[1])  # column nearest xc
        assert vp[-1, ix] < 3000.0 - 600.0  # slow at the bottom


# ---------------------------------------------------------------------------
# VoronoiMap: soft tessellation, hard limit, convex bounds
# ---------------------------------------------------------------------------
class TestVoronoiMap:
    SEEDS = np.array(
        [
            [40.0, 30.0, 2000.0],
            [190.0, 30.0, 2600.0],
            [60.0, 120.0, 3200.0],
            [170.0, 120.0, 3800.0],
        ]
    )  # (x, z, v) per seed

    def _m(self) -> torch.Tensor:
        return torch.tensor(self.SEEDS.ravel(), dtype=torch.float64)

    def _map(self, sharpness=100.0) -> VoronoiMap:
        return VoronoiMap(VectorSpace((12,)), _mspace(), n_seeds=4, sharpness=sharpness)

    def test_convex_bounds_and_shape(self):
        out = self._map()(self._m())
        assert out.shape == (1, *N)
        assert out.min() >= 2000.0 - 1e-6  # softmax weights sum to one
        assert out.max() <= 3800.0 + 1e-6

    def test_high_sharpness_approaches_hard_tessellation(self):
        # The soft-max is differentiable, so cells are never exactly
        # piecewise constant; at high sharpness nearly every grid node
        # takes its nearest seed's velocity (boundary blends excepted).
        vp = self._map(sharpness=1e4)(self._m())[0].numpy()
        z = np.arange(N[0]) * D[0]
        x = np.arange(N[1]) * D[1]
        zz, xx = np.meshgrid(z, x, indexing="ij")
        d2 = (xx[None] - self.SEEDS[:, 0, None, None]) ** 2 + (
            zz[None] - self.SEEDS[:, 1, None, None]
        ) ** 2
        expected = self.SEEDS[np.argmin(d2, axis=0), 2]
        assert np.mean(np.abs(vp - expected) < 1.0) > 0.9

    def test_value_at_a_seed_node(self):
        vp = self._map(sharpness=1e4)(self._m())[0]
        iz, ix = 3, 4  # grid node (z=30, x=40)
        assert vp[iz, ix].item() == pytest.approx(2000.0, abs=1.0)

    def test_seed_count_validation(self):
        with pytest.raises(ValueError, match="3 per seed"):
            VoronoiMap(VectorSpace((13,)), _mspace(), n_seeds=4)

    def test_reference_parameters_inside_grid_and_range(self):
        M = self._map()
        ref = M.reference_parameters().view(4, 3)
        assert (ref[:, 0] >= 0).all() and (ref[:, 0] <= X_MAX).all()
        assert (ref[:, 1] >= 0).all() and (ref[:, 1] <= Z_MAX).all()
        assert (ref[:, 2] >= 2000.0).all() and (ref[:, 2] <= 4500.0).all()


# ---------------------------------------------------------------------------
# LevelSetSaltMap values (reference: salt 4500 in a 2500 background)
# ---------------------------------------------------------------------------
class TestLevelSetSaltMap:
    def _map(self, **kw) -> LevelSetSaltMap:
        return LevelSetSaltMap(VectorSpace((7,)), _mspace(), **kw)

    def test_bounds_and_center_value(self):
        M = self._map()
        vp = M(M.reference_parameters())[0]
        assert vp.min() >= 2500.0 - 0.5
        assert vp.max() <= 4500.0 + 0.5
        # Node nearest the salt center (xc = x_max/3, zc = z_max/3)
        iz = round(Z_MAX / 3.0 / D[0])
        ix = round(X_MAX / 3.0 / D[1])
        assert vp[iz, ix].item() == pytest.approx(4500.0, abs=0.5)
        assert vp[-1, -1].item() == pytest.approx(2500.0, abs=0.5)

    def test_sharpness_controls_the_boundary_blur(self):
        m0 = self._map().reference_parameters()
        blurry = self._map(sharpness=0.05)(m0)[0]
        crisp = self._map(sharpness=5.0)(m0)[0]

        def n_mixed(vp: torch.Tensor) -> int:
            return int(((vp > 2600.0) & (vp < 4400.0)).sum())

        assert n_mixed(blurry) > n_mixed(crisp)


# ---------------------------------------------------------------------------
# SedimentaryBasinMap values (3 layers, oscillatory horizons)
# ---------------------------------------------------------------------------
class TestSedimentaryBasinMap:
    #        v1      v2      v3      z1    a  f    p    z2     a  f    p
    M0: ClassVar[list[float]] = [
        2000.0,
        2500.0,
        3000.0,
        50.0,
        5.0,
        1.0,
        0.0,
        100.0,
        5.0,
        1.0,
        0.0,
    ]

    def _map(self) -> SedimentaryBasinMap:
        return SedimentaryBasinMap(VectorSpace((11,)), _mspace(), n_layers=3)

    def _m(self, values=None) -> torch.Tensor:
        return torch.tensor(values or self.M0, dtype=torch.float64)

    def test_bounds_and_layer_values(self):
        vp = self._map()(self._m())[0]
        assert vp.min() >= 2000.0 - 0.5  # convex layer blend
        assert vp.max() <= 3000.0 + 0.5
        assert torch.allclose(
            vp[0], torch.full_like(vp[0], 2000.0), atol=50.0
        )  # top layer
        assert torch.allclose(
            vp[-1], torch.full_like(vp[-1], 3000.0), atol=50.0
        )  # basement

    def test_velocity_non_decreasing_with_depth(self):
        vp = self._map()(self._m())[0]
        assert (vp.diff(dim=0) >= -1e-9).all()

    def test_interfaces_sorted_by_mean_depth(self):
        # Passing the deep interface first must give the same model.
        swapped = self.M0[:3] + self.M0[7:] + self.M0[3:7]
        out_sorted = self._map()(self._m())
        out_swapped = self._map()(self._m(swapped))
        assert torch.allclose(out_sorted, out_swapped, atol=1e-12)

    def test_forward_rejects_wrong_parameter_count(self):
        with pytest.raises(ValueError, match="Expected 11"):
            self._map().forward(torch.zeros(10, dtype=torch.float64))

    def test_reference_spreads_interfaces_over_depth(self):
        # v2 fix: horizons at k * z_max / (n_layers + 1), not collapsed
        # to the surface as the earlier z-origin bug did.
        ref = self._map().reference_parameters()
        assert ref[3].item() == pytest.approx(Z_MAX / 4.0)
        assert ref[7].item() == pytest.approx(Z_MAX / 2.0)
