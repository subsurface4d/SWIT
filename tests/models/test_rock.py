"""Value and law tests for ``swit.models.rock``.

The Gassmann chain is checked against an independent numpy reference
written in this file (standard Gassmann fluid substitution, e.g. Smith,
Sondergeld & Rai, 2003, Geophysics 68, with Brie fluid mixing); Batzle &
Wang (1991) brine values are pinned to the class docstring example; the
CO2 equation-of-state table (Span & Wagner, 1996 samples) must load as
``swit.models`` package data through ``importlib.resources``. Sign and
monotonicity assertions for CO2 substitution (vp and density drop, vs
rises as the pore fluid lightens) were verified numerically for the
constants used here.
"""

from __future__ import annotations

import importlib.resources

import numpy as np
import pytest
import torch

from swit.core import runtime
from swit.core.spaces import ModelSpace, VectorSpace
from swit.models import rock as rock_mod
from swit.models.base import Map
from swit.models.rock import (
    BatzleWangBrine,
    BrieMixing,
    CO2RockPhysicsMap,
    GassmannFluidSubstitution,
    HertzMindlin,
)

N, D = (6, 7), (10.0, 10.0)

# Gassmann-chain constants (moduli GPa, densities kg/m^3): a soft, porous
# reservoir sand with quartz mineral, brine ~ BW(60 C, 20 MPa, 5% NaCl),
# CO2 ~ Span & Wagner at ~32 MPa / 60 C.
K_DRY, G_DRY = 2.5, 1.8
K_MIN, RHO_MIN = 37.0, 2650.0
K_BRINE, RHO_BRINE = 2.7, 1025.0
K_CO2, RHO_CO2 = 0.27, 844.0
PHI = 0.30


@pytest.fixture(autouse=True)
def _cpu_f64():
    """Float64 on CPU: law tests deserve tight tolerances."""
    with runtime.use(device="cpu", dtype="float64"):
        torch.manual_seed(1234)
        yield


def _space() -> ModelSpace:
    return ModelSpace(n=N, d=D, fields=("sco2",))


def _plume() -> torch.Tensor:
    """Saturation field: zeros with a small CO2 patch (max s = 0.6)."""
    m = torch.zeros((1, *N), dtype=torch.float64)
    m[0, 2:4, 3:5] = torch.tensor([[0.2, 0.4], [0.3, 0.6]])
    return m


def _gassmann(space=None, **overrides) -> GassmannFluidSubstitution:
    kwargs = {
        "vp_res": 0.0,
        "vs_res": 0.0,
        "rho_res": 0.0,
        "K_dry": K_DRY,
        "G_dry": G_DRY,
        "K_min": K_MIN,
        "Rho_min": RHO_MIN,
        "K_brine": K_BRINE,
        "Rho_brine": RHO_BRINE,
        "K_co2": K_CO2,
        "Rho_co2": RHO_CO2,
        "phi": PHI,
    }
    kwargs.update(overrides)
    return GassmannFluidSubstitution(space or _space(), **kwargs)


def _gassmann_reference(sco2, e=2.0):
    """Independent numpy reference for the saturated properties.

    Standard Gassmann relation (Gassmann, 1951; Smith et al., 2003,
    eq. 2) on the dry frame, Brie fluid mix ``Kf = (Kw - Kg) Sw^e + Kg``
    and arithmetic density mixing — written out here (not copied from
    the module) with the same constants and unit conventions (GPa in,
    m/s / kg/m^3 out).
    """
    sw = 1.0 - np.asarray(sco2, dtype=np.float64)
    kf = (K_BRINE - K_CO2) * sw**e + K_CO2
    rho_fluid = sw * RHO_BRINE + (1.0 - sw) * RHO_CO2
    ksat = K_DRY + (1.0 - K_DRY / K_MIN) ** 2 / (
        PHI / kf + (1.0 - PHI) / K_MIN - K_DRY / K_MIN**2
    )
    rho = (1.0 - PHI) * RHO_MIN + PHI * rho_fluid
    vp = np.sqrt((ksat + 4.0 / 3.0 * G_DRY) * 1e9 / rho)
    vs = np.sqrt(G_DRY * 1e9 / rho)
    return vp, vs, rho


# ---------------------------------------------------------------------------
# CO2 EOS table: package data via importlib.resources
# ---------------------------------------------------------------------------
class TestEosTable:
    def test_package_data_loads_via_importlib_resources(self):
        resource = importlib.resources.files("swit.models").joinpath(
            "rock_eostable.npy"
        )
        with importlib.resources.as_file(resource) as path:
            table = np.load(path)
        assert table.ndim == 2 and table.shape[1] == 4
        assert table.shape[0] > 0
        # columns: T [K], P [Pa], rho [g/cc], sound speed [m/s]
        assert table[:, 0].min() >= 273.0
        assert table[:, 0].max() <= 573.0
        assert table[:, 1].min() == pytest.approx(5.0e6)
        assert table[:, 1].max() == pytest.approx(100.0e6)
        assert 0.0 < table[:, 2].min() and table[:, 2].max() < 2.0
        assert 100.0 < table[:, 3].min() and table[:, 3].max() < 2000.0

    def test_loader_is_cached(self):
        assert rock_mod._load_eos_table() is rock_mod._load_eos_table()

    def test_exact_node_lookup_matches_table(self):
        # 30 MPa is a 5-MPa table node; 60 C -> 333 K (+273 convention).
        rho, k, vel = CO2RockPhysicsMap.co2_properties(30.0, 60.0)
        table = rock_mod._load_eos_table()
        row = table[(table[:, 0] == 333.0) & (table[:, 1] == 30.0e6)][0]
        assert rho == pytest.approx(row[2])
        assert vel == pytest.approx(row[3])
        assert k == pytest.approx(row[2] * row[3] ** 2 / 1.0e6)

    def test_pressure_interpolation_between_nodes(self):
        lo = CO2RockPhysicsMap.co2_properties(30.0, 60.0)
        mid = CO2RockPhysicsMap.co2_properties(32.0, 60.0)
        hi = CO2RockPhysicsMap.co2_properties(35.0, 60.0)
        for j in (0, 2):  # density and sound speed columns
            assert min(lo[j], hi[j]) <= mid[j] <= max(lo[j], hi[j])

    def test_outside_table_raises(self):
        with pytest.raises(ValueError, match="table"):
            CO2RockPhysicsMap.co2_properties(32.0, 400.0)  # 673 K
        with pytest.raises(ValueError, match="table"):
            CO2RockPhysicsMap.co2_properties(3.0, 60.0)  # < 5 MPa node


# ---------------------------------------------------------------------------
# Brie mixing law
# ---------------------------------------------------------------------------
class TestBrieMixing:
    def test_default_exponent_is_two(self):
        assert BrieMixing().exponent == 2.0

    def test_exponent_one_is_linear_mixing(self):
        mix = BrieMixing(exponent=1.0)
        sw = torch.linspace(0.0, 1.0, 5, dtype=torch.float64)
        kf = mix(2.5, 0.08, sw)
        assert torch.allclose(kf, (2.5 - 0.08) * sw + 0.08)
        assert kf[0].item() == pytest.approx(0.08)  # all gas -> Kg
        assert kf[-1].item() == pytest.approx(2.5)  # all brine -> Kw

    def test_large_exponent_approaches_the_gas_bound(self):
        # e ~ 40 (fine-scale uniform mixing): even at sw = 0.9 the
        # effective modulus stays near the gas end member.
        kf = BrieMixing(exponent=40.0)(2.5, 0.08, 0.9)
        assert kf - 0.08 < 0.02 * (2.5 - 0.08)

    def test_monotone_in_water_saturation(self):
        sw = torch.linspace(0.0, 1.0, 21, dtype=torch.float64)
        kf = BrieMixing(exponent=2.0)(2.5, 0.08, sw)
        assert (kf.diff() > 0).all()


# ---------------------------------------------------------------------------
# Batzle-Wang brine
# ---------------------------------------------------------------------------
class TestBatzleWangBrine:
    def test_docstring_reference_point(self):
        brine = BatzleWangBrine(temperature=60.0, pressure=20.0, salinity=0.05)
        assert brine.density == pytest.approx(1.02632, abs=1e-4)
        assert brine.bulk_modulus == pytest.approx(2.72845, abs=1e-4)

    @pytest.mark.parametrize(
        "temperature,pressure,salinity",
        [(20.0, 10.0, 0.0), (60.0, 20.0, 0.05), (90.0, 50.0, 0.15), (40.0, 30.0, 0.10)],
    )
    def test_physical_ranges(self, temperature, pressure, salinity):
        brine = BatzleWangBrine(temperature, pressure, salinity)
        assert 0.95 < brine.density < 1.15  # g/cc
        assert 2.0 < brine.bulk_modulus < 3.5  # GPa
        v = np.sqrt(brine.bulk_modulus * 1e9 / (brine.density * 1000.0))
        assert 1400.0 < v < 1800.0  # m/s

    def test_salinity_increases_density(self):
        fresh = BatzleWangBrine(60.0, 20.0, 0.0)
        salty = BatzleWangBrine(60.0, 20.0, 0.15)
        assert salty.density > fresh.density


# ---------------------------------------------------------------------------
# Gassmann fluid substitution
# ---------------------------------------------------------------------------
class TestGassmannFluidSubstitution:
    def test_construction_fields_and_spaces(self):
        M = _gassmann()
        assert isinstance(M, Map) and M.linearity == "nonlinear"
        assert M.domain.fields == ("sco2",)
        assert M.range.fields == ("vp", "vs", "ro")
        assert M.domain.shape == (1, *N)
        assert M.range.shape == (3, *N)
        with pytest.raises(TypeError, match="ModelSpace"):
            _gassmann(space=VectorSpace((3,)))

    def test_saturated_properties_match_numpy_reference(self):
        M = _gassmann()
        s = torch.linspace(0.0, 1.0, 11, dtype=torch.float64)
        vp, vs, rho = M.saturated_properties(s)
        ref_vp, ref_vs, ref_rho = _gassmann_reference(s.numpy())
        np.testing.assert_allclose(vp.numpy(), ref_vp, rtol=1e-12)
        np.testing.assert_allclose(vs.numpy(), ref_vs, rtol=1e-12)
        np.testing.assert_allclose(rho.numpy(), ref_rho, rtol=1e-12)

    def test_shear_modulus_unaffected_by_fluid(self):
        # Gassmann's core assumption: G_sat == G_dry at any saturation.
        M = _gassmann()
        s = torch.linspace(0.0, 1.0, 11, dtype=torch.float64)
        _, vs, rho = M.saturated_properties(s)
        g_recovered = vs**2 * rho / 1e9
        assert torch.allclose(
            g_recovered, torch.full_like(g_recovered, G_DRY), rtol=1e-12
        )

    def test_vp_decreases_monotonically_with_saturation(self):
        # For this soft high-porosity frame the fluid-modulus drop
        # dominates the density drop over the whole saturation range.
        M = _gassmann()
        s = torch.linspace(0.0, 1.0, 21, dtype=torch.float64)
        vp, _, rho = M.saturated_properties(s)
        assert (vp.diff() < 0).all()
        assert (rho.diff() < 0).all()

    def test_forward_perturbations_relative_to_reference(self):
        vp0, vs0, rho0 = _gassmann_reference(0.0)
        M = _gassmann(vp_res=float(vp0), vs_res=float(vs0), rho_res=float(rho0))
        m = _plume()
        out = M(m)
        assert out.shape == (3, *N)
        assert torch.isfinite(out).all()

        zero = m[0] == 0.0
        assert out[:, zero].abs().max() < 1e-6  # vanishes at sco2 = 0
        assert (out[0, ~zero] < 0).all()  # vp drops with CO2
        assert (out[1, ~zero] > 0).all()  # vs rises (lighter rock)
        assert (out[2, ~zero] < 0).all()  # density drops

    def test_jacobian_at_physical_m0(self):
        M = _gassmann()
        m0 = 0.05 + 0.6 * torch.rand(M.domain.shape, dtype=torch.float64)
        assert M.dot_product_test(m0=m0, seed=0, rtol=1e-6)


# ---------------------------------------------------------------------------
# Hertz-Mindlin granular rock physics (soft-sand frame + Gassmann)
# ---------------------------------------------------------------------------
class TestHertzMindlin:
    def test_defaults_and_validation(self):
        rp = HertzMindlin()
        assert rp.critical_phi == 0.40
        assert rp.k_mineral == 36.0e9 and rp.mu_mineral == 44.0e9
        with pytest.raises(ValueError, match="critical_phi"):
            HertzMindlin(critical_phi=1.5)
        with pytest.raises(ValueError, match="coordination_number"):
            HertzMindlin(coordination_number=0.0)
        with pytest.raises(ValueError, match="k_mineral"):
            HertzMindlin(k_mineral=-1.0)

    def test_hertz_mindlin_frame_increases_with_pressure(self):
        rp = HertzMindlin()
        p = torch.logspace(4.5, 6.5, 12, dtype=torch.float64)
        k_hm, mu_hm = rp.hertz_mindlin_frame(p)
        assert (k_hm > 0).all() and (mu_hm > 0).all()
        assert (k_hm.diff() > 0).all()  # stiffer under more pressure
        assert (mu_hm.diff() > 0).all()
        # HM frame is far softer than the mineral (unconsolidated pack)
        assert k_hm.max() < rp.k_mineral

    def test_hertz_mindlin_pressure_cube_root_scaling(self):
        # K_HM, mu_HM ~ pressure**(1/3): a x8 pressure ratio -> x2 moduli.
        rp = HertzMindlin()
        k_lo, mu_lo = rp.hertz_mindlin_frame(1.0e5)
        k_hi, mu_hi = rp.hertz_mindlin_frame(8.0e5)
        assert torch.isclose(
            k_hi / k_lo, torch.tensor(2.0, dtype=torch.float64), rtol=1e-6
        )
        assert torch.isclose(
            mu_hi / mu_lo, torch.tensor(2.0, dtype=torch.float64), rtol=1e-6
        )

    def test_soft_sand_frame_between_endmembers(self):
        rp = HertzMindlin()
        # At the critical porosity the soft-sand frame equals Hertz-Mindlin.
        k_hm, mu_hm = rp.hertz_mindlin_frame(1.0e6)
        k_dry, mu_dry = rp.soft_sand_frame(rp.critical_phi, 1.0e6)
        assert torch.isclose(k_dry, k_hm, rtol=1e-9)
        assert torch.isclose(mu_dry, mu_hm, rtol=1e-9)
        # Lower porosity -> stiffer dry frame, still below the mineral.
        k_low, _ = rp.soft_sand_frame(0.10, 1.0e6)
        assert k_low > k_dry
        assert 0.0 < k_low < rp.k_mineral

    def test_soft_sand_rejects_supercritical_porosity(self):
        # critical_phi below the MAX_PHI clamp so a supercritical phi
        # survives the clamp and trips the check.
        rp = HertzMindlin(critical_phi=0.30)
        with pytest.raises(ValueError, match="critical_phi"):
            rp.soft_sand_frame(0.38, 1.0e6)

    def test_fluid_bulk_modulus_woods_bound(self):
        rp = HertzMindlin()
        # Fully wet -> K_WATER, fully dry -> K_AIR, monotone in between.
        assert torch.isclose(
            rp.fluid_bulk_modulus(1.0), torch.tensor(rp.K_WATER, dtype=torch.float64)
        )
        assert torch.isclose(
            rp.fluid_bulk_modulus(0.0), torch.tensor(rp.K_AIR, dtype=torch.float64)
        )
        s = torch.linspace(0.0, 1.0, 11, dtype=torch.float64)
        assert (rp.fluid_bulk_modulus(s).diff() > 0).all()

    def test_gassmann_stiffens_and_leaves_shear(self):
        rp = HertzMindlin()
        k_dry, mu_dry = rp.soft_sand_frame(0.3, 1.0e6)
        k_fl = rp.fluid_bulk_modulus(0.9)
        k_sat = rp.gassmann_bulk_modulus(k_dry, 0.3, k_fl)
        assert k_sat > k_dry  # saturation stiffens bulk
        assert k_sat < rp.k_mineral
        # Gassmann keeps shear unchanged; the caller reuses mu_dry.
        vp, vs = rp.velocities_from_moduli(k_sat, mu_dry, 2100.0)
        assert vp > vs > 0

    def test_gassmann_validation(self):
        rp = HertzMindlin()
        with pytest.raises(ValueError, match="dry_bulk"):
            rp.gassmann_bulk_modulus(-1.0, 0.3, 1.0e9)
        with pytest.raises(ValueError, match="fluid_bulk"):
            rp.gassmann_bulk_modulus(1.0e9, 0.3, -1.0)

    def test_end_to_end_field_and_differentiability(self):
        rp = HertzMindlin()
        phi = torch.full(N, 0.30, dtype=torch.float64)
        pressure = torch.full(N, 1.0e6, dtype=torch.float64, requires_grad=True)
        sat = torch.full(N, 0.7, dtype=torch.float64, requires_grad=True)
        k_dry, mu_dry = rp.soft_sand_frame(phi, pressure)
        k_fl = rp.fluid_bulk_modulus(sat)
        k_sat = rp.gassmann_bulk_modulus(k_dry, phi, k_fl)
        rho = torch.full(N, 2100.0, dtype=torch.float64)
        vp, vs = rp.velocities_from_moduli(k_sat, mu_dry, rho)
        assert vp.shape == N and torch.isfinite(vp).all()
        (vp.sum() + vs.sum()).backward()
        assert torch.isfinite(pressure.grad).all()
        assert torch.isfinite(sat.grad).all()
        assert sat.grad.abs().max() > 0.0


# ---------------------------------------------------------------------------
# End-to-end CO2 rock physics from reservoir conditions
# ---------------------------------------------------------------------------
class TestCO2RockPhysicsMap:
    def _map(self, temperature=60.0, pressure=32.0) -> CO2RockPhysicsMap:
        return CO2RockPhysicsMap(
            _space(),
            temperature=temperature,
            pressure=pressure,
            salinity=0.05,
            K_dry=K_DRY,
            G_dry=G_DRY,
            K_min=K_MIN,
            Rho_min=RHO_MIN,
            phi=PHI,
        )

    def test_fluid_properties_wired_from_the_tables(self):
        M = self._map()
        brine = BatzleWangBrine(60.0, 32.0, 0.05)
        assert M.K_brine.item() == pytest.approx(brine.bulk_modulus)
        assert M.Rho_brine.item() == pytest.approx(brine.density * 1e3)
        rho_co2, k_co2, _ = CO2RockPhysicsMap.co2_properties(32.0, 60.0)
        assert M.K_co2.item() == pytest.approx(k_co2)
        assert M.Rho_co2.item() == pytest.approx(rho_co2 * 1e3)  # g/cc

    def test_zero_saturation_gives_exactly_zero_perturbation(self):
        M = self._map()
        out = M(torch.zeros((1, *N), dtype=torch.float64))
        assert out.abs().max() < 1e-8

    def test_perturbation_shapes_and_directions(self):
        M = self._map()
        m = _plume()
        out = M(m)
        assert out.shape == (3, *N)
        assert torch.isfinite(out).all()
        live = m[0] > 0.0
        assert (out[0, live] < 0).all()  # vp drops with CO2
        assert (out[1, live] > 0).all()  # vs rises
        assert (out[2, live] < 0).all()  # density drops

    def test_vp_decreases_monotonically_with_saturation(self):
        M = self._map()
        s = torch.linspace(0.0, 1.0, 21, dtype=torch.float64)
        vp, _, _ = M.saturated_properties(s)
        assert (vp.diff() < 0).all()

    def test_differentiability_smoke(self):
        M = self._map()
        m = _plume().requires_grad_(True)
        out = M(m)
        out.pow(2).sum().backward()
        assert m.grad is not None
        assert torch.isfinite(m.grad).all()
        assert m.grad.abs().max() > 0.0

    def test_outside_table_conditions_raise_at_construction(self):
        with pytest.raises(ValueError, match="table"):
            self._map(temperature=400.0)

    def test_per_cell_porosity_field(self):
        # Reference properties take the porosity field's shape, so a grid of
        # porosities works and still vanishes exactly at zero saturation.
        phi = torch.full(N, PHI, dtype=torch.float64)
        phi[:, :3] = 0.15
        M = CO2RockPhysicsMap(
            _space(),
            temperature=60.0,
            pressure=32.0,
            salinity=0.05,
            K_dry=K_DRY,
            G_dry=G_DRY,
            K_min=K_MIN,
            Rho_min=RHO_MIN,
            phi=phi,
        )
        assert tuple(M.vp_res.shape) == N
        assert M(torch.zeros((1, *N), dtype=torch.float64)).abs().max() < 1e-8
        out = M(_plume())
        assert out.shape == (3, *N) and torch.isfinite(out).all()
