"""Frequency-domain closed-form family in ``swit.physics.analytical.greens``.

Exercises the coherent design: viscoelastic reduces exactly to elastic as
``Q -> inf``, the Christoffel solver reproduces isotropic and VTI speeds,
visco-anisotropic reduces to anisotropic, and constant-Q recovers the input Q.
Pure NumPy/SciPy.
"""

from __future__ import annotations

import numpy as np

from swit.physics.analytical.greens import (
    anisotropic_response,
    christoffel,
    complex_velocity,
    elastic_response,
    scalar_response,
    spectrum,
    visco_anisotropic_response,
    viscoelastic_response,
)


def _ricker(f0, nt, dt, t0):
    t = np.arange(nt) * dt
    a = (np.pi * f0) ** 2
    tau = t - t0
    return (1.0 - 2.0 * a * tau**2) * np.exp(-a * tau**2)


NT, DT = 800, 1.0e-3
W = _ricker(12.0, NT, DT, 0.08)
T = np.arange(NT) * DT


def _iso_stiffness(vp, vs, rho):
    lam, mu = rho * (vp**2 - 2 * vs**2), rho * vs**2
    C = np.zeros((6, 6))
    C[:3, :3] = lam
    for i in range(3):
        C[i, i] = lam + 2 * mu
    for i in range(3, 6):
        C[i, i] = mu
    return C


# ---------------------------------------------------------------------------
def test_complex_velocity_elastic_limit_and_constant_q():
    om = 2 * np.pi * np.linspace(1.0, 60.0, 50)
    c_inf = complex_velocity(2000.0, om, 1e9)
    assert np.allclose(c_inf.imag, 0.0, atol=1e-3)
    assert np.allclose(c_inf.real, 2000.0, rtol=1e-4)
    # rigorous quality factor of a complex modulus is Re(M)/Im(M); constant-Q
    for q in (20.0, 50.0, 100.0):
        c = complex_velocity(2500.0, om, q, omega_ref=2 * np.pi * 20)
        m = c**2
        assert np.allclose(m.real / m.imag, q, rtol=1e-9)


def test_viscoelastic_reduces_to_elastic():
    offs = np.array([300.0, 600.0])
    n_ = np.array([1.0, 0.0, 0.0])
    comps = ("vz", "vx")
    el = elastic_response(offs, n_, comps, 3000.0, 1800.0, 2200.0, W, DT, 3)
    lim = viscoelastic_response(
        offs, n_, comps, 3000.0, 1800.0, 2200.0, W, DT, 3, Qp=1e9, Qs=1e9
    )
    assert np.allclose(el, lim, atol=1e-8 * np.abs(el).max() + 1e-12)
    att = viscoelastic_response(
        offs,
        n_,
        comps,
        3000.0,
        1800.0,
        2200.0,
        W,
        DT,
        3,
        Qp=25.0,
        Qs=15.0,
        omega_ref=2 * np.pi * 12,
    )
    assert np.abs(att).max() < np.abs(el).max()  # attenuated


def test_scalar_response_viscoacoustic_attenuates():
    offs = np.array([300.0, 600.0])
    el = scalar_response(offs, 2500.0, W, DT, 3)
    visco = scalar_response(
        offs,
        lambda om: complex_velocity(2500.0, om, 30.0, omega_ref=2 * np.pi * 12),
        W,
        DT,
        3,
    )
    assert np.abs(visco).max() < np.abs(el).max()


def test_christoffel_isotropic_any_direction():
    vp, vs, rho = 3000.0, 1700.0, 2200.0
    C = _iso_stiffness(vp, vs, rho)
    for n in ([0, 0, 1], [1, 0, 0], [0.3, 0.6, 0.7]):
        sp, _ = christoffel(C, rho, n)
        assert np.allclose(np.sort(sp.real)[::-1], [vp, vs, vs], rtol=1e-9)
    # 2-D Voigt [xx, zz, xz]
    c33, c55 = rho * vp**2, rho * vs**2
    C2 = np.array(
        [[c33, c33 - 2 * c55, 0.0], [c33 - 2 * c55, c33, 0.0], [0.0, 0.0, c55]]
    )
    sp2, _ = christoffel(C2, rho, [np.sin(0.7), np.cos(0.7)])
    assert np.allclose(np.sort(sp2.real)[::-1], [vp, vs], rtol=1e-9)


def test_christoffel_vti_thomsen():
    vp, vs, rho, eps = 3000.0, 1700.0, 2200.0, 0.2
    C = _iso_stiffness(vp, vs, rho)
    C[0, 0] = C[1, 1] = (1.0 + 2.0 * eps) * rho * vp**2  # VTI horizontal stiffening
    sp_h, _ = christoffel(C, rho, [1, 0, 0])
    assert np.isclose(sp_h.real.max(), vp * np.sqrt(1.0 + 2.0 * eps), rtol=1e-9)
    sp_v, _ = christoffel(C, rho, [0, 0, 1])
    assert np.isclose(sp_v.real.max(), vp, rtol=1e-9)


def test_anisotropic_arrival_and_visco_limit():
    vp, vs, rho = 3000.0, 1700.0, 2200.0
    C = _iso_stiffness(vp, vs, rho)
    _sp, _pol, tr = anisotropic_response(900.0, [0, 0, 1], C, rho, W, DT)
    qp_time = T[np.argmax(np.abs(tr[0]))]
    assert abs(qp_time - (0.08 + 900.0 / vp)) < 0.01
    _, _, tr_lim = visco_anisotropic_response(
        900.0, [0, 0, 1], C, rho, W, DT, Q=1e9, omega_ref=2 * np.pi * 12
    )
    assert np.allclose(tr, tr_lim, atol=1e-6 * np.abs(tr).max())
    _, _, tr_att = visco_anisotropic_response(
        900.0, [0, 0, 1], C, rho, W, DT, Q=20.0, omega_ref=2 * np.pi * 12
    )
    assert np.abs(tr_att[0]).max() < np.abs(tr[0]).max()


def test_constant_q_spectral_ratio_recovery():
    q_in, r1, r2 = 40.0, 400.0, 800.0

    def cb(om):
        return complex_velocity(2500.0, om, q_in, omega_ref=2 * np.pi * 12)

    p = scalar_response(np.array([r1, r2]), cb, W, DT, 3)
    _, om, _, nfft = spectrum(W, DT)
    P1 = np.fft.rfft(p[0], n=nfft)
    P2 = np.fft.rfft(p[1], n=nfft)
    band = (om > 2 * np.pi * 6) & (om < 2 * np.pi * 20)
    lr = np.log(np.abs(P2 / P1)) + np.log(r2 / r1)  # remove geometric spreading
    slope = np.polyfit(om[band], lr[band], 1)[0]
    q_rec = -1.0 / (2 * 2500.0 * (slope / (r2 - r1)))
    assert 0.7 * q_in < q_rec < 1.4 * q_in
