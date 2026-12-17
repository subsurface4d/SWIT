"""Law and value tests for ``swit.models.constitutive``.

Identity parameterizations pass the linear dot-product test; the
impedance/ratio, VTI and attenuation conversions pass the Jacobian test
at their physical default linearization points (positive
velocities/densities, physical values) and reproduce the reference field
math. There are no inverse classes, so round-trips are checked at the
value level (``ip = vp * ro``, ``vnmo = vp sqrt(1 + 2 delta)``).

Three behaviours beyond the plain field math are pinned here:

- the guarded division stays finite (and leaves physical values exactly
  untouched) when a line search drives a denominator to zero or
  negative;
- block maps transform their block and pass every other field through
  bit-for-bit;
- the empirical expansions grow the field count on a fixed grid.
"""

from __future__ import annotations

import pytest
import torch

from swit.core import runtime
from swit.core.spaces import ModelSpace
from swit.models.base import Map
from swit.models.constitutive import (
    InvQMap,
    IpIsRhoMap,
    VpEmpiricalMap,
    VpIpMap,
    VpMap,
    VpRatioIpMap,
    VpRhoMap,
    VpVnmoEtaMap,
    VpVsIpMap,
    VpVsRhoMap,
    VsEmpiricalMap,
)
from swit.models.empirical import (
    make_brocher_vp_to_ro,
    make_brocher_vp_to_vs,
    make_brocher_vs_to_vp,
    make_castagna_eq,
    make_gardner_eq,
)

N, D = (6, 7), (10.0, 10.0)


@pytest.fixture(autouse=True)
def _cpu_f64():
    """Float64 on CPU: law tests deserve tight tolerances."""
    with runtime.use(device="cpu", dtype="float64"):
        torch.manual_seed(1234)
        yield


def _space(fields) -> ModelSpace:
    return ModelSpace(n=N, d=D, fields=fields)


def _physical(fields_values: dict[str, float]) -> torch.Tensor:
    """Positive background per field plus a small perturbation."""
    m = torch.stack(
        [torch.full(N, v, dtype=torch.float64) for v in fields_values.values()]
    )
    return m * (1.0 + 0.01 * torch.rand_like(m))


# ---------------------------------------------------------------------------
# Identity parameterizations (linear)
# ---------------------------------------------------------------------------
IDENTITY_CASES = [
    (VpMap, ("vp",)),
    (VpRhoMap, ("vp", "ro")),
    (VpVsRhoMap, ("vp", "vs", "ro")),
]


@pytest.mark.parametrize("cls,fields", IDENTITY_CASES)
def test_identity_maps(cls, fields) -> None:
    M = cls(_space(fields), _space(fields))
    assert isinstance(M, Map) and M.linearity == "linear"
    m = M.domain.randn()
    assert M(m) is m  # identity transform, not a copy
    assert M.dot_product_test(rtol=1e-10, seed=7)


# ---------------------------------------------------------------------------
# Nonlinear conversions: Jacobian law at the physical default m0
# ---------------------------------------------------------------------------
NONLINEAR_CASES = [
    (VpIpMap, ("vp", "ip"), ("vp", "ro")),
    (VpVsIpMap, ("vp", "vs", "ip"), ("vp", "vs", "ro")),
    (IpIsRhoMap, ("ip", "is", "ro"), ("vp", "vs", "ro")),
    (VpRatioIpMap, ("vp", "ratio", "ip"), ("vp", "vs", "ro")),
    (VpVnmoEtaMap, ("vp", "vnmo", "eta"), ("vp", "epsilon", "delta")),
    (InvQMap, ("invqp", "invqs"), ("qp", "qs")),
    (VsEmpiricalMap, ("vs",), ("vp", "vs", "ro")),
    (VpEmpiricalMap, ("vp",), ("vp", "vs", "ro")),
]


@pytest.mark.parametrize("cls,dom,rng", NONLINEAR_CASES)
def test_jacobian_at_physical_default_m0(cls, dom, rng) -> None:
    """The default m0 (physical backgrounds) drives the Jacobian test."""
    M = cls(_space(dom), _space(rng))
    assert M.linearity == "nonlinear"
    assert M.dot_product_test(rtol=1e-8, seed=7)


@pytest.mark.parametrize(
    "cls,dom,rng", [c for c in NONLINEAR_CASES if c[0] is not InvQMap]
)
def test_jacobian_at_explicit_m0(cls, dom, rng) -> None:
    M = cls(_space(dom), _space(rng))
    m0 = _physical(dict.fromkeys(dom, 2000.0))
    for name, value in [("ratio", 1.8), ("eta", 0.1), ("vnmo", 2100.0)]:
        if name in dom:
            m0[list(dom).index(name)] = value
    assert M.dot_product_test(m0=m0, rtol=1e-8, seed=7)


def test_invq_jacobian_at_explicit_m0() -> None:
    """1/Q needs its own m0: the shared 2000.0 background is nonphysical."""
    M = InvQMap(_space(("invqp", "invqs")), _space(("qp", "qs")))
    m0 = _physical({"invqp": 0.01, "invqs": 0.02})
    assert M.dot_product_test(m0=m0, rtol=1e-8, seed=7)


# ---------------------------------------------------------------------------
# Value checks: math verbatim from the reference formulas
# ---------------------------------------------------------------------------
def test_vp_ip_values_and_roundtrip() -> None:
    M = VpIpMap(_space(("vp", "ip")), _space(("vp", "ro")))
    m = _physical({"vp": 2000.0, "ip": 4.4e6})
    out = M(m)
    assert torch.equal(out[0], m[0])  # vp passes through
    assert torch.allclose(out[1], m[1] / m[0])  # ro = ip / vp
    assert torch.allclose(out[0] * out[1], m[1])  # ip = vp * ro round-trip


def test_vp_vs_ip_values() -> None:
    M = VpVsIpMap(_space(("vp", "vs", "ip")), _space(("vp", "vs", "ro")))
    m = _physical({"vp": 3000.0, "vs": 1500.0, "ip": 6.6e6})
    out = M(m)
    assert torch.equal(out[0], m[0]) and torch.equal(out[1], m[1])
    assert torch.allclose(out[2], m[2] / m[0])


def test_ip_is_rho_values_and_roundtrip() -> None:
    M = IpIsRhoMap(_space(("ip", "is", "ro")), _space(("vp", "vs", "ro")))
    m = _physical({"ip": 6e6, "is": 3e6, "ro": 2200.0})
    out = M(m)
    assert torch.allclose(out[0], m[0] / m[2])  # vp = ip / ro
    assert torch.allclose(out[1], m[1] / m[2])  # vs = is / ro
    assert torch.equal(out[2], m[2])
    assert torch.allclose(out[0] * out[2], m[0])  # ip recovered
    assert torch.allclose(out[1] * out[2], m[1])  # is recovered


def test_vp_ratio_ip_values() -> None:
    M = VpRatioIpMap(_space(("vp", "ratio", "ip")), _space(("vp", "vs", "ro")))
    m = _physical({"vp": 2500.0, "ratio": 1.7, "ip": 5.5e6})
    out = M(m)
    assert torch.equal(out[0], m[0])
    assert torch.allclose(out[1], m[0] / m[1])  # vs = vp / ratio
    assert torch.allclose(out[2], m[2] / m[0])  # ro = ip / vp


# ---------------------------------------------------------------------------
# Guarded division: finite at nonphysical points, exact at physical ones
# ---------------------------------------------------------------------------
GUARD_CASES = [
    (VpIpMap, ("vp", "ip"), ("vp", "ro"), 0, {"vp": 2500.0, "ip": 5.5e6}),
    (
        IpIsRhoMap,
        ("ip", "is", "ro"),
        ("vp", "vs", "ro"),
        2,
        {"ip": 6e6, "is": 3e6, "ro": 2200.0},
    ),
    (
        VpRatioIpMap,
        ("vp", "ratio", "ip"),
        ("vp", "vs", "ro"),
        1,
        {"vp": 2500.0, "ratio": 1.8, "ip": 5.5e6},
    ),
]


@pytest.mark.parametrize("cls,dom,rng,den_idx,values", GUARD_CASES)
@pytest.mark.parametrize("bad", [0.0, -1.0e-30, -500.0])
def test_guard_keeps_output_finite(cls, dom, rng, den_idx, values, bad) -> None:
    """A zero/negative denominator must not produce inf or NaN."""
    M = cls(_space(dom), _space(rng))
    m = _physical(values)
    m[den_idx, 0, 0] = bad
    out = M(m)
    assert torch.isfinite(out).all(), f"non-finite output for den={bad}"


@pytest.mark.parametrize("cls,dom,rng,den_idx,values", GUARD_CASES)
def test_guard_is_inert_in_the_physical_regime(cls, dom, rng, den_idx, values) -> None:
    """With eps ~ 1e-9 the floor never bites on physical models."""
    M = cls(_space(dom), _space(rng))
    m = _physical(values)
    guarded = M(m)
    unguarded = cls(_space(dom), _space(rng), eps=0.0 + 1e-300)(m)
    assert torch.allclose(guarded, unguarded, rtol=0.0, atol=0.0)


def test_guard_gradient_flows_and_is_finite() -> None:
    """Backprop through a clamped point yields finite (zero) gradients."""
    M = VpIpMap(_space(("vp", "ip")), _space(("vp", "ro")))
    m = _physical({"vp": 2500.0, "ip": 5.5e6})
    m[0, 0, 0] = -1000.0  # nonphysical trial point
    m.requires_grad_(True)
    # Only the ro channel: vp also passes straight through to the range,
    # which would contribute a d(vp)/d(vp) = 1 term to every cell.
    M(m)[1].sum().backward()
    assert torch.isfinite(m.grad).all()
    # Clamped cell: no gradient signal pushing further into vp < 0.
    assert m.grad[0, 0, 0] == 0.0
    # Physical cells still carry the exact derivative d(ro)/d(vp).
    assert m.grad[0, 1, 1] != 0.0


def test_eps_must_be_positive() -> None:
    with pytest.raises(ValueError, match="eps must be positive"):
        VpIpMap(_space(("vp", "ip")), _space(("vp", "ro")), eps=0.0)
    with pytest.raises(ValueError, match="eps must be positive"):
        VpIpMap(_space(("vp", "ip")), _space(("vp", "ro")), eps=-1.0)


# ---------------------------------------------------------------------------
# VTI: Vp-Vnmo-Eta
# ---------------------------------------------------------------------------
def test_vnmo_eta_roundtrip_against_thomsen_definitions() -> None:
    """delta/epsilon recovered exactly from vnmo/eta built forward."""
    M = VpVnmoEtaMap(_space(("vp", "vnmo", "eta")), _space(("vp", "epsilon", "delta")))
    torch.manual_seed(0)
    vp = 1800.0 + 2000.0 * torch.rand(N, dtype=torch.float64)
    eps_t = -0.05 + 0.4 * torch.rand(N, dtype=torch.float64)
    dta_t = -0.15 + 0.4 * torch.rand(N, dtype=torch.float64)
    vnmo = vp * torch.sqrt(1.0 + 2.0 * dta_t)
    eta = (eps_t - dta_t) / (1.0 + 2.0 * dta_t)

    out = M(torch.stack([vp, vnmo, eta], dim=0))
    assert torch.equal(out[0], vp)
    assert torch.allclose(out[1], eps_t, atol=1e-12)
    assert torch.allclose(out[2], dta_t, atol=1e-12)


def test_vnmo_eta_elliptical_limit() -> None:
    """eta = 0 is the elliptical case epsilon == delta."""
    M = VpVnmoEtaMap(_space(("vp", "vnmo", "eta")), _space(("vp", "epsilon", "delta")))
    m = _physical({"vp": 2500.0, "vnmo": 2600.0, "eta": 1.0})
    m[2] = 0.0
    out = M(m)
    assert torch.allclose(out[1], out[2])


def test_vnmo_eta_isotropic_limit() -> None:
    """vnmo == vp and eta == 0 give epsilon == delta == 0."""
    M = VpVnmoEtaMap(_space(("vp", "vnmo", "eta")), _space(("vp", "epsilon", "delta")))
    vp = torch.full(N, 2500.0, dtype=torch.float64)
    m = torch.stack([vp, vp.clone(), torch.zeros_like(vp)], dim=0)
    out = M(m)
    assert torch.allclose(out[1], torch.zeros_like(vp), atol=1e-15)
    assert torch.allclose(out[2], torch.zeros_like(vp), atol=1e-15)


# ---------------------------------------------------------------------------
# Attenuation: 1/Q
# ---------------------------------------------------------------------------
def test_invq_reciprocal_values() -> None:
    M = InvQMap(_space(("invqp", "invqs")), _space(("qp", "qs")))
    m = _physical({"invqp": 0.01, "invqs": 0.02})
    out = M(m)
    assert torch.allclose(out, 1.0 / m)


def test_invq_elastic_limit_hits_the_solver_sentinel() -> None:
    """1/Q = 0 maps to Q = 1e9, the viscoelastic "no attenuation" value."""
    M = InvQMap(_space(("invqp", "invqs")), _space(("qp", "qs")))
    m = torch.zeros((2, *N), dtype=torch.float64)
    out = M(m)
    assert torch.isfinite(out).all()
    assert torch.allclose(out, torch.full_like(out, 1.0e9), rtol=1e-9)


# ---------------------------------------------------------------------------
# Block maps: everything outside the block passes through untouched
# ---------------------------------------------------------------------------
def test_invq_passes_other_fields_through() -> None:
    dom = _space(("vp", "vs", "ro", "invqp", "invqs"))
    M = InvQMap(dom, dom.with_fields(("vp", "vs", "ro", "qp", "qs")))
    m = _physical(
        {
            "vp": 2500.0,
            "vs": 1400.0,
            "ro": 2200.0,
            "invqp": 0.01,
            "invqs": 0.02,
        }
    )
    out = M(m)
    assert torch.equal(out[:3], m[:3])  # bit-for-bit pass-through
    assert torch.allclose(out[3:], 1.0 / m[3:])


def test_vnmo_eta_passes_trailing_fields_through() -> None:
    dom = _space(("vp", "vnmo", "eta", "vs", "ro"))
    M = VpVnmoEtaMap(dom, dom.with_fields(("vp", "epsilon", "delta", "vs", "ro")))
    m = _physical(
        {
            "vp": 2500.0,
            "vnmo": 2600.0,
            "eta": 0.1,
            "vs": 1400.0,
            "ro": 2200.0,
        }
    )
    out = M(m)
    assert torch.equal(out[3:], m[3:])
    assert M.dot_product_test(rtol=1e-8, seed=3)


def test_block_map_field_errors() -> None:
    with pytest.raises(ValueError, match="contiguously and in order"):
        InvQMap(
            _space(("invqp", "vp", "invqs")),
            _space(("qp", "vp", "qs")),
        )
    with pytest.raises(ValueError, match="Range fields must be"):
        InvQMap(_space(("invqp", "invqs")), _space(("qp", "vs")))
    with pytest.raises(ValueError, match="outside the transformed block"):
        dom = _space(("vp", "invqp", "invqs"))
        InvQMap(dom, dom.with_fields(("vs", "qp", "qs")))


# ---------------------------------------------------------------------------
# Empirical expansions: one velocity in, the elastic triple out
# ---------------------------------------------------------------------------
def test_vs_empirical_shapes_and_values() -> None:
    M = VsEmpiricalMap(_space(("vs",)), _space(("vp", "vs", "ro")))
    m = _physical({"vs": 1200.0})
    out = M(m)
    assert out.shape == (3, *N)
    assert torch.equal(out[1], m[0])  # vs passes through untouched
    assert torch.allclose(out[0], make_brocher_vs_to_vp()(m[0]))
    assert torch.allclose(out[2], make_brocher_vp_to_ro()(out[0]))
    assert (out[0] > out[1]).all()  # vp > vs everywhere


def test_vp_empirical_shapes_and_values() -> None:
    M = VpEmpiricalMap(_space(("vp",)), _space(("vp", "vs", "ro")))
    m = _physical({"vp": 3000.0})
    out = M(m)
    assert out.shape == (3, *N)
    assert torch.equal(out[0], m[0])
    assert torch.allclose(out[1], make_brocher_vp_to_vs()(m[0]))
    assert torch.allclose(out[2], make_brocher_vp_to_ro()(m[0]))
    assert (out[0] > out[1]).all()


def test_empirical_relations_are_injectable() -> None:
    """A constant Vp/Vs ratio and Gardner instead of the Brocher default."""
    M = VsEmpiricalMap(
        _space(("vs",)),
        _space(("vp", "vs", "ro")),
        vs_to_vp=make_castagna_eq(),
        vp_to_ro=lambda vp: make_gardner_eq()(vp, None),
    )
    m = _physical({"vs": 1500.0})
    out = M(m)
    assert torch.allclose(out[0], 1.16 * m[0] + 1360.0)
    assert torch.allclose(out[2], 310.0 * out[0] ** 0.25)

    M_ratio = VsEmpiricalMap(
        _space(("vs",)),
        _space(("vp", "vs", "ro")),
        vs_to_vp=lambda vs: 1.8 * vs,
    )
    assert torch.allclose(M_ratio(m)[0], 1.8 * m[0])


def test_empirical_gradient_chains_to_the_single_unknown() -> None:
    """All three output fields backprop into the one domain field."""
    M = VsEmpiricalMap(_space(("vs",)), _space(("vp", "vs", "ro")))
    m = _physical({"vs": 1500.0})
    m.requires_grad_(True)
    M(m).sum().backward()
    assert m.grad is not None and m.grad.shape == (1, *N)
    assert torch.isfinite(m.grad).all() and (m.grad != 0.0).all()


def test_empirical_grid_mismatch_raises() -> None:
    small = ModelSpace(n=(5, 7), d=D, fields=("vs",))
    with pytest.raises(ValueError, match="spatial shapes must match"):
        VsEmpiricalMap(small, _space(("vp", "vs", "ro")))


# ---------------------------------------------------------------------------
# Field bookkeeping via ModelSpace.fields
# ---------------------------------------------------------------------------
def test_field_validation_case_insensitive_and_alias() -> None:
    VpRhoMap(_space(("VP", "RO")), _space(("vp", "ro")))  # case ok
    VpRhoMap(_space(("vp", "rho")), _space(("vp", "ro")))  # rho == ro
    VpIpMap(_space(("vp", "ip")), _space(("vp", "rho")))
    VsEmpiricalMap(_space(("VS",)), _space(("vp", "vs", "rho")))
    InvQMap(_space(("INVQP", "INVQS")), _space(("qp", "qs")))


def test_wrong_fields_raise() -> None:
    with pytest.raises(ValueError, match="Domain fields must be"):
        VpIpMap(_space(("vp", "ro")), _space(("vp", "ro")))
    with pytest.raises(ValueError, match="Range fields must be"):
        VpIpMap(_space(("vp", "ip")), _space(("vp", "ip")))
    with pytest.raises(ValueError, match="Domain fields must be"):
        VpMap(_space(("vs",)), _space(("vp",)))
    with pytest.raises(ValueError, match="Range fields must be"):
        VsEmpiricalMap(_space(("vs",)), _space(("vp", "vs")))


def test_shape_mismatch_raises() -> None:
    small = ModelSpace(n=(5, 7), d=D, fields=("vp", "ip"))
    with pytest.raises(ValueError, match="shapes must match"):
        VpIpMap(small, _space(("vp", "ro")))
