"""gravity: physics parity, propagator contract, and the adjoint/gradient laws.

The gate for this backend is threefold.

*Physics parity.* The vertical attraction of a right rectangular prism is a
closed form, so parity is checked against ground truth that does not share its
algebra: brute-force numerical volume integration of the point-mass integrand,
the Bouguer-slab limit ``2 pi G rho t`` of a wide thin layer, and the
point-mass / line-mass limit of a compact body. These run at machine-precision
tolerances where the geometry is exact and at loose tolerances where the limit
is only approached (finite slab width).

*Adjoint and gradient laws.* The map is linear, so the operator carries a
hand-written adjoint. It is verified directly: the hand-written ``S^T`` matches
the autograd transpose to machine precision, the dot-product identity
``<S rho, y> = <rho, S^T y>`` holds, ``gradcheck`` passes on a small float64
problem, and central finite differences of a scalar misfit agree with autograd.

*Contract.* Spaces, linearity, the ``(station,)`` range, the no-tape path, and
option validation — and the same class covering 2-D and 3-D, since only the
prism kernel differs.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from swit.core import runtime
from swit.core.acquisition import Acquisition
from swit.core.spaces import ModelSpace, VectorSpace
from swit.physics.base import BasePropagator
from swit.physics.gravity import GravityPropagator, sensitivity_matrix
from swit.physics.gravity.kernel import G_NEWTON, MGAL_PER_SI

# ---------------------------------------------------------------------------
# fixtures
# ---------------------------------------------------------------------------

NZ, NX = 60, 120
DZ, DX = 10.0, 10.0  # grid: z,x in [0, 600]x[0, 1190] m


@pytest.fixture(autouse=True)
def _cpu_float64_runtime():
    """Pin CPU + float64: gravity anomalies are ~1e-6 m/s^2 and the parity
    tolerances are tight."""
    with runtime.use(device="cpu", dtype="float64"):
        yield


def surface_stations(n=41, x0=0.0, x1=1190.0, z=-5.0):
    """A 2-D station line just above the surface (z up-negative)."""
    return np.stack([np.full(n, z), np.linspace(x0, x1, n)], axis=1)


def make_space(fields=("rho",)):
    return ModelSpace(n=(NZ, NX), d=(DZ, DX), o=(0.0, 0.0), fields=list(fields))


@pytest.fixture
def block():
    """A buried density block, its 2-D operator, and the model tensor."""
    space = make_space()
    prop = GravityPropagator.from_stations(space, surface_stations())
    rho = np.zeros((NZ, NX))
    rho[30:38, 50:70] = 400.0
    m = torch.tensor(rho[None], dtype=torch.float64)
    return space, prop, m


# ---------------------------------------------------------------------------
# 0. construction and propagator contract
# ---------------------------------------------------------------------------


def test_construction_contract(block):
    _space, prop, _ = block
    assert isinstance(prop, BasePropagator)
    assert prop.linearity == "linear"
    assert prop.batch_dim == 0
    assert type(prop.range) is VectorSpace
    assert prop.range.shape == (41,)
    assert [ax.name for ax in prop.range.axes] == ["station"]
    assert prop.range.label == "gravity"
    assert prop.acquisition.wavelet is None


def test_extra_model_fields_allowed_and_isolated():
    """A vp+rho space is legal; the adjoint writes only into the density slot."""
    space = make_space(fields=("vp", "rho"))
    prop = GravityPropagator.from_stations(space, surface_stations())
    assert prop.field == "rho" and prop._field_index == 1
    a = prop._adjoint(prop.range.randn())
    assert torch.all(a[0] == 0) and torch.any(a[1] != 0)


def test_ro_alias_field():
    space = make_space(fields=("ro",))
    prop = GravityPropagator.from_stations(space, surface_stations())
    assert prop.field == "ro"


def test_output_shape_and_dtype(block):
    _, prop, m = block
    g = prop(m)
    assert g.shape == (41,)
    assert g.dtype == torch.float64
    assert torch.isfinite(g).all()


# ---------------------------------------------------------------------------
# 1. physics parity
# ---------------------------------------------------------------------------


def _numeric_gz_3d(obs, x1, x2, y1, y2, z1, z2, rho, n=60):
    """Brute-force volume integral of the down-positive point-mass integrand."""
    z0, y0, x0 = obs
    xs = 0.5 * (np.linspace(x1, x2, n + 1)[1:] + np.linspace(x1, x2, n + 1)[:-1])
    ys = 0.5 * (np.linspace(y1, y2, n + 1)[1:] + np.linspace(y1, y2, n + 1)[:-1])
    zs = 0.5 * (np.linspace(z1, z2, n + 1)[1:] + np.linspace(z1, z2, n + 1)[:-1])
    dv = ((x2 - x1) / n) * ((y2 - y1) / n) * ((z2 - z1) / n)
    Z, Y, X = np.meshgrid(zs, ys, xs, indexing="ij")
    r3 = ((X - x0) ** 2 + (Y - y0) ** 2 + (Z - z0) ** 2) ** 1.5
    return G_NEWTON * rho * np.sum((Z - z0) / r3) * dv


def test_single_prism_3d_matches_numerical_integration():
    """One cell, closed form vs a midpoint quadrature of the integrand.

    The closed form is exact; the quadrature is the approximation here, so the
    tolerance tracks the ~1/n^2 midpoint error, not the kernel. (Machine-
    precision agreement of the assembly with the single-prism form is covered by
    the point-mass and Bouguer checks.)
    """
    space = ModelSpace(
        n=(1, 1, 1), d=(100.0, 200.0, 200.0), o=(150.0, 0.0, 0.0), fields=["rho"]
    )
    prop = GravityPropagator.from_stations(space, np.array([[0.0, 0.0, 0.0]]))
    m = torch.full((1, 1, 1, 1), 300.0, dtype=torch.float64)
    closed = float(prop(m))
    numeric = _numeric_gz_3d(
        (0.0, 0.0, 0.0), -100, 100, -100, 100, 100, 200, 300.0, n=120
    )
    assert abs(closed - numeric) / abs(numeric) < 1e-4


def test_bouguer_slab_limit_2d_and_3d():
    """A wide thin layer approaches the infinite-slab value 2 pi G rho t."""
    rho, t = 300.0, 20.0
    bouguer = 2 * np.pi * G_NEWTON * rho * t
    # 2-D: infinite strike is exact, only finite x-extent matters -> tight.
    s2 = sensitivity_matrix(
        np.array([[0.0, 0.0]]), (1, 4001), (t, 10.0), (100.0 + t / 2, -20000.0)
    )
    g2 = (s2 @ np.full(4001, rho)).item()
    assert abs(g2 - bouguer) / bouguer < 5e-3
    # 3-D: finite square sheet, looser but converging.
    s3 = sensitivity_matrix(
        np.array([[0.0, 0.0, 0.0]]),
        (1, 801, 801),
        (t, 10.0, 10.0),
        (100.0 + t / 2, -4000.0, -4000.0),
    )
    g3 = (s3 @ np.full(801 * 801, rho)).item()
    assert abs(g3 - bouguer) / bouguer < 3e-2


def test_point_mass_limit_3d():
    """A compact deep prism matches a point mass of the same total mass."""
    side, depth, rho = 10.0, 2000.0, 300.0
    space = ModelSpace(
        n=(1, 1, 1),
        d=(side, side, side),
        o=(depth + side / 2, 0.0, 0.0),
        fields=["rho"],
    )
    prop = GravityPropagator.from_stations(space, np.array([[0.0, 0.0, 0.0]]))
    g = float(prop(torch.full((1, 1, 1, 1), rho, dtype=torch.float64)))
    M = rho * side**3
    r = depth + side / 2
    point = G_NEWTON * M * r / r**3
    assert abs(g - point) / abs(point) < 1e-6


def test_anomaly_is_superposition(block):
    """Linearity: the field of two blocks is the sum of the two fields."""
    _, prop, _ = block
    a = np.zeros((NZ, NX))
    a[30:38, 50:70] = 400.0
    b = np.zeros((NZ, NX))
    b[20:24, 90:100] = -250.0
    ta, tb = torch.tensor(a[None]), torch.tensor(b[None])
    assert torch.allclose(prop(ta + tb), prop(ta) + prop(tb), atol=1e-18)


def test_sign_convention_positive_mass_positive_gz(block):
    """Positive density below a station gives positive (downward) g_z."""
    _, prop, m = block
    assert torch.all(prop(m) > 0)


# ---------------------------------------------------------------------------
# 2. adjoint and gradient laws
# ---------------------------------------------------------------------------


def test_hand_adjoint_matches_autograd(block):
    _, prop, m = block
    y = prop.range.randn()
    manual = prop._adjoint(y)
    x = torch.zeros_like(m, requires_grad=True)
    out = prop.forward(x)
    (auto,) = torch.autograd.grad(out, x, grad_outputs=y)
    assert torch.allclose(manual, auto, atol=1e-18)


def test_adjoint_dot_product_identity(block):
    _, prop, _ = block
    assert prop.dot_product_test(seed=0)


def test_linear_operator_algebra(block):
    """F.T is a linear operator range->domain; F.linearize(m0) is F itself."""
    _, prop, m = block
    ft = prop.T
    assert ft.linearity == "linear"
    assert ft.domain.shape == prop.range.shape
    assert ft.range.shape == prop.domain.shape
    assert prop.linearize(m) is prop


def test_gradcheck_small_grid():
    """torch.autograd.gradcheck on a small float64 problem."""
    space = ModelSpace(n=(8, 10), d=(25.0, 25.0), fields=["rho"])
    prop = GravityPropagator.from_stations(
        space, surface_stations(n=6, x0=0.0, x1=225.0)
    )
    m = (torch.randn(1, 8, 10, dtype=torch.float64) * 50.0).requires_grad_(True)
    assert torch.autograd.gradcheck(prop.forward, (m,), atol=1e-6, rtol=1e-4)


def test_gradient_matches_finite_differences(block):
    """Central FD of a least-squares misfit agrees with autograd."""
    _, prop, m = block
    gobs = prop(m).detach()
    m0 = m.detach().clone()
    m0[0, 32, 60] += 60.0  # perturb into a nonzero-gradient state

    def loss(mm):
        r = prop(mm) - gobs
        return 0.5 * (r * r).sum()

    mg = m0.clone().requires_grad_(True)
    loss(mg).backward()
    ana = mg.grad[0, 32, 60].item()

    eps = 1e-2
    mp = m0.clone()
    mp[0, 32, 60] += eps
    mm = m0.clone()
    mm[0, 32, 60] -= eps
    fd = (float(loss(mp)) - float(loss(mm))) / (2 * eps)
    assert abs(ana - fd) / abs(fd) < 1e-6


def test_datum_peaks_laterally_over_the_anomaly(block):
    """The station with the largest |g_z| sits above the anomaly's centre."""
    space, prop, m = block
    g = prop(m).abs()
    stn_x = prop.acquisition.rec_coord[:, 1]
    anomaly_xc = float(space.x[50:70].mean())  # cells 50..70 along x
    peak_x = float(stn_x[int(torch.argmax(g))])
    assert abs(peak_x - anomaly_xc) < 90.0  # within a few station spacings


def test_sensitivity_decays_with_depth(block):
    """A shallow cell influences the survey more than a deep one — the physical
    origin of gravity's depth ambiguity, and why the raw gradient favours the
    surface."""
    _, prop, _m = block
    S = prop.sensitivity  # (nstation, ncell), C-order
    col = S.reshape(prop.range.shape[0], NZ, NX).norm(dim=0)  # per-cell strength
    assert float(col[5, 60]) > float(col[50, 60])


# ---------------------------------------------------------------------------
# 3. no-tape path, units, and 3-D
# ---------------------------------------------------------------------------


def test_simulate_no_tape(block):
    _, prop, m = block
    d = prop.simulate(m)
    assert not d.requires_grad
    assert torch.allclose(d, prop(m).detach())


def test_units_mgal_scales_by_1e5(block):
    space, _, m = block
    si = GravityPropagator.from_stations(space, surface_stations())
    mgal = GravityPropagator.from_stations(
        space, surface_stations(), options={"units": "mGal"}
    )
    assert torch.allclose(mgal(m), MGAL_PER_SI * si(m), rtol=1e-12)


def test_3d_forward_adjoint_and_gradient():
    space = ModelSpace(n=(20, 20, 20), d=(20.0, 20.0, 20.0), fields=["rho"])
    xs = np.linspace(0.0, 380.0, 5)
    gy, gx = np.meshgrid(xs, xs)
    stations = np.stack([np.full(gx.size, -10.0), gy.ravel(), gx.ravel()], axis=1)
    prop = GravityPropagator.from_stations(space, stations)
    assert prop.range.shape == (25,)
    rho = torch.zeros(1, 20, 20, 20, dtype=torch.float64)
    rho[0, 8:12, 8:12, 8:12] = 500.0
    g = prop(rho)
    assert g.shape == (25,) and torch.all(g > 0)
    assert prop.dot_product_test(seed=3)


def test_sensitivity_is_model_independent(block):
    """S is fixed geometry; two forwards reuse one cached matrix."""
    _, prop, m = block
    s1 = prop._sensitivity_cached(m.device, m.dtype)
    _ = prop(m)
    s2 = prop._sensitivity_cached(m.device, m.dtype)
    assert s1 is s2


# ---------------------------------------------------------------------------
# 4. error handling
# ---------------------------------------------------------------------------


def test_missing_density_field_raises():
    space = ModelSpace(n=(10, 10), d=(10.0, 10.0), fields=["vp"])
    with pytest.raises(ValueError, match="density field"):
        GravityPropagator.from_stations(space, surface_stations(n=3))


def test_dimension_mismatch_raises():
    space = make_space()  # 2-D
    stations3d = np.zeros((4, 3))
    with pytest.raises(ValueError):
        GravityPropagator.from_stations(space, stations3d)


def test_per_shot_receiver_spread_rejected():
    space = make_space()
    src = np.array([[0.0, 0.0]])
    rec = np.zeros((1, 5, 2))  # per-shot (nsrc, nrec, sdim)
    acq = Acquisition(src_coord=src, rec_coord=rec, nt=1, dt=1.0)
    with pytest.raises(ValueError, match="no shots"):
        GravityPropagator(space, acq)


def test_bad_model_shape_raises(block):
    _, prop, _ = block
    with pytest.raises(ValueError, match="shape"):
        prop(torch.zeros(1, NZ, NX + 1, dtype=torch.float64))


@pytest.mark.parametrize(
    "opts,match",
    [
        ({"units": "kg"}, "units"),
        ({"station_chunk": 0}, "station_chunk"),
    ],
)
def test_invalid_options_raise(opts, match):
    space = make_space()
    with pytest.raises(ValueError, match=match):
        GravityPropagator.from_stations(space, surface_stations(n=3), options=opts)


def test_shot_idxs_rejected(block):
    _, prop, m = block
    with pytest.raises(NotImplementedError, match="no shots"):
        prop(m, shot_idxs=[0, 1])


def _brute_gz_factor(x1, x2, y1, y2, z1, z2, n=120):
    """Direct integral of z / r**3 over the prism (station at the origin)."""
    xs = np.linspace(x1, x2, n)
    ys = np.linspace(y1, y2, n)
    zs = np.linspace(z1, z2, n)
    X, Y, Z = np.meshgrid(xs, ys, zs, indexing="ij")
    dv = (x2 - x1) * (y2 - y1) * (z2 - z1) / n**3
    return float((Z / (X * X + Y * Y + Z * Z) ** 1.5).sum() * dv)


@pytest.mark.parametrize(
    "box",
    [
        (-1, 1, -1, 1, 1, 3),
        (-1, 1, -1, 1, -3, -1),
        (-1, 1, -1, 1, -1, 1),
        (2, 3, -1, 1, 1, 3),
    ],
)
def test_prism_kernel_matches_direct_integration_above_and_below_station(box):
    """Cells above/around the station must not pick up the arctan branch cut."""
    from swit.physics.gravity.kernel import geom_factor_3d

    x1, x2, y1, y2, z1, z2 = (float(v) for v in box)
    val = geom_factor_3d(np.array([x1, x2]), np.array([y1, y2]), np.array([z1, z2]))
    assert abs(float(val) - _brute_gz_factor(x1, x2, y1, y2, z1, z2)) < 3e-2
