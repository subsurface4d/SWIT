"""Value tests for ``swit.models.empirical``.

Pins the factory defaults to the literature constants recorded in the
reference docstrings — Castagna et al. (1985) mudrock line
``vp = 1.16 vs + 1360``, Gardner et al. (1974) ``ro = 310 vp**0.25``,
and the Brocher (2005) crustal regressions (eqs. 8, 9 and the
Nafe-Drake fit eq. 1) — and checks differentiability of the returned
callables.

The Brocher polynomials are published in km/s and g/cm^3; the factories
are SI in and SI out, so the conversion is pinned too.
"""

from __future__ import annotations

import pytest
import torch

from swit.models.empirical import (
    make_brocher_vp_to_ro,
    make_brocher_vp_to_vs,
    make_brocher_vs_to_vp,
    make_castagna_eq,
    make_gardner_eq,
)


def test_castagna_default_literature_values() -> None:
    castagna = make_castagna_eq()  # a=1.16, b=1360 (Castagna 1985)
    vs = torch.tensor([1500.0, 0.0])
    vp = castagna(vs)
    assert vp[0].item() == pytest.approx(1.16 * 1500.0 + 1360.0)  # 3100
    assert vp[1].item() == pytest.approx(1360.0)  # intercept at vs = 0


def test_castagna_custom_coefficients() -> None:
    castagna = make_castagna_eq(a=2.0, b=100.0)
    assert castagna(torch.tensor(50.0)).item() == pytest.approx(200.0)


def test_gardner_default_literature_values() -> None:
    gardner = make_gardner_eq()  # alpha=310, beta=0.25 (Gardner 1974)
    vp = torch.tensor([1600.0, 2000.0])
    vs = torch.zeros_like(vp)
    ro = gardner(vp, vs)
    assert ro[0].item() == pytest.approx(310.0 * 1600.0**0.25)
    assert ro[1].item() == pytest.approx(310.0 * 2000.0**0.25)
    # sanity: water-ish to rock-ish velocities give sediment densities
    assert 1900.0 < ro[0].item() < ro[1].item() < 2200.0


def test_gardner_ignores_vs() -> None:
    gardner = make_gardner_eq()
    vp = torch.tensor([2500.0])
    a = gardner(vp, torch.tensor([1000.0]))
    b = gardner(vp, torch.tensor([9999.0]))
    assert torch.equal(a, b)


def test_gardner_custom_coefficients() -> None:
    gardner = make_gardner_eq(alpha=1000.0, beta=0.5)
    assert gardner(torch.tensor(4.0), None).item() == pytest.approx(2000.0)


def test_factories_are_differentiable() -> None:
    vs = torch.tensor([1500.0], requires_grad=True)
    vp = make_castagna_eq()(vs)
    vp.sum().backward()
    assert vs.grad is not None
    assert vs.grad.item() == pytest.approx(1.16)

    vp = torch.tensor([2000.0], requires_grad=True)
    ro = make_gardner_eq()(vp, None)
    ro.sum().backward()
    # d/dvp [alpha vp^beta] = alpha beta vp^(beta-1)
    assert vp.grad.item() == pytest.approx(310.0 * 0.25 * 2000.0 ** (-0.75))


# ---------------------------------------------------------------------------
# Brocher (2005)
# ---------------------------------------------------------------------------
def _horner(x: float, coeffs: tuple[float, ...]) -> float:
    """Reference evaluation, independent of the module's implementation."""
    return sum(c * x**i for i, c in enumerate(coeffs))


def test_brocher_vs_to_vp_literature_values() -> None:
    """Eq. 9 coefficients, evaluated in km/s and converted to SI."""
    coeffs = (0.9409, 2.0947, -0.8206, 0.2683, -0.0251)
    vs_to_vp = make_brocher_vs_to_vp()
    for vs_ms in [500.0, 1500.0, 2500.0, 3500.0]:
        expected = _horner(vs_ms / 1000.0, coeffs) * 1000.0
        got = vs_to_vp(torch.tensor([vs_ms], dtype=torch.float64)).item()
        assert got == pytest.approx(expected, rel=1e-12)


def test_brocher_vp_to_vs_literature_values() -> None:
    """Eq. 8 coefficients."""
    coeffs = (0.7858, -1.2344, 0.7949, -0.1238, 0.0064)
    vp_to_vs = make_brocher_vp_to_vs()
    for vp_ms in [2000.0, 3000.0, 4500.0, 6000.0]:
        expected = _horner(vp_ms / 1000.0, coeffs) * 1000.0
        got = vp_to_vs(torch.tensor([vp_ms], dtype=torch.float64)).item()
        assert got == pytest.approx(expected, rel=1e-12)


def test_brocher_vp_to_ro_nafe_drake_values() -> None:
    """Eq. 1, the Nafe-Drake curve: g/cm^3 out, converted to kg/m^3."""
    coeffs = (0.0, 1.6612, -0.4721, 0.0671, -0.0043, 0.000106)
    vp_to_ro = make_brocher_vp_to_ro()
    for vp_ms in [2000.0, 3000.0, 5000.0, 7000.0]:
        expected = _horner(vp_ms / 1000.0, coeffs) * 1000.0
        got = vp_to_ro(torch.tensor([vp_ms], dtype=torch.float64)).item()
        assert got == pytest.approx(expected, rel=1e-12)


def test_brocher_units_are_si() -> None:
    """A crustal velocity gives a crustal density, not a g/cm^3 number."""
    ro = make_brocher_vp_to_ro()(torch.tensor([3000.0])).item()
    assert 2000.0 < ro < 2500.0, "density must come back in kg/m^3"
    vp = make_brocher_vs_to_vp()(torch.tensor([1500.0])).item()
    assert 2500.0 < vp < 3500.0, "velocity must come back in m/s"


def test_brocher_is_physical_over_the_crustal_range() -> None:
    """vp > vs and sane Vp/Vs and density over the calibrated range."""
    vs = torch.linspace(200.0, 4500.0, 64, dtype=torch.float64)
    vp = make_brocher_vs_to_vp()(vs)
    ro = make_brocher_vp_to_ro()(vp)
    assert (vp > vs).all()
    assert (ro > 1400.0).all() and (ro < 3400.0).all()
    # monotone increasing over the calibrated range
    assert (vp.diff() > 0).all()
    assert (ro.diff() > 0).all()


def test_brocher_eq8_eq9_are_mutually_consistent() -> None:
    """Independent regressions, so agreement is approximate by design."""
    vp = torch.linspace(2000.0, 7500.0, 32, dtype=torch.float64)
    vs = make_brocher_vp_to_vs()(vp)
    vp_back = make_brocher_vs_to_vp()(vs)
    assert ((vp_back - vp).abs() / vp < 0.03).all()


def test_brocher_vp_to_ro_ignores_vs() -> None:
    """The (vp, vs) signature matches the vp_vs_to_rho hooks."""
    vp_to_ro = make_brocher_vp_to_ro()
    vp = torch.tensor([3000.0])
    assert torch.equal(vp_to_ro(vp), vp_to_ro(vp, torch.tensor([1500.0])))


def test_brocher_factories_are_differentiable() -> None:
    for factory, x0 in [
        (make_brocher_vs_to_vp, 1500.0),
        (make_brocher_vp_to_vs, 3000.0),
        (make_brocher_vp_to_ro, 3000.0),
    ]:
        x = torch.tensor([x0], dtype=torch.float64, requires_grad=True)
        factory()(x).sum().backward()
        assert x.grad is not None and torch.isfinite(x.grad).all()
        assert x.grad.item() != 0.0


def test_brocher_gradient_matches_finite_differences() -> None:
    h = 1.0
    vs_to_vp = make_brocher_vs_to_vp()
    x = torch.tensor([1500.0], dtype=torch.float64, requires_grad=True)
    vs_to_vp(x).sum().backward()
    fd = (
        vs_to_vp(torch.tensor([1500.0 + h], dtype=torch.float64))
        - vs_to_vp(torch.tensor([1500.0 - h], dtype=torch.float64))
    ) / (2 * h)
    assert x.grad.item() == pytest.approx(fd.item(), rel=1e-8)
