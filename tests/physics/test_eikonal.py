"""eikonal: physics parity, propagator contract, and gradient laws.

The gate for this backend is threefold.

*Physics parity.* A homogeneous medium is where the multiplicative
factorization is exact, so those checks run at ``rtol`` near machine precision
rather than the few-percent slack a plain first-order upwind scheme needs; the
constant-velocity-gradient model is checked against the analytic
circular-ray solution, and grid refinement is checked for first-order
convergence.

*Gradient law.* Because the backward is an implicitly differentiated adjoint
whose Jacobians come from autograd, it can be verified directly: against
central finite differences of the whole solve, against the dot-product
(adjoint) identity, and by cross-checking the two ``grad_mode`` paths, which
compute the same Neumann series by different means. The homogeneous case adds
a physical check — by Fermat's principle the slowness kernel integrates to the
total source-receiver ray length.

*Contract.* Spaces, shot batching, option validation, and the no-tape path,
exactly as for every other propagator — and the same class covering 2-D and
3-D, since the solver kernels never branch on dimensionality.
"""

from __future__ import annotations

import logging

import numpy as np
import pytest
import torch

from swit.core import runtime
from swit.core.acquisition import Acquisition
from swit.core.spaces import ModelSpace, VectorSpace
from swit.physics.base import BasePropagator
from swit.physics.eikonal import (
    EikonalPropagator,
    backtrace_rays,
    ray_cell_lengths,
)
from swit.physics.eikonal.solver import resolve_tolerance, upper_bound

# ---------------------------------------------------------------------------
# fixtures
# ---------------------------------------------------------------------------

VP = 2000.0
NZ, NX = 61, 61
DZ, DX = 10.0, 10.0  # grid extent: z, x in [0, 600] m

#: On-node source: the factorization is then exact for a homogeneous medium.
SRC_ON_NODE = np.array([[300.0, 100.0]])
REC_COORD = np.array([[100.0, 500.0], [200.0, 500.0], [300.0, 500.0], [400.0, 500.0]])


@pytest.fixture(autouse=True)
def _cpu_float64_runtime():
    """Pin runtime defaults: CPU, and float64 because the relaxation is a long
    chain of ``min`` updates and the parity tolerances are tight."""
    with runtime.use(device="cpu", dtype="float64"):
        yield


def make_acquisition(src_coord=SRC_ON_NODE, rec_coord=REC_COORD):
    """Geometry-only acquisition — traveltimes need no wavelet."""
    return Acquisition(src_coord=src_coord, rec_coord=rec_coord, nt=10, dt=0.001)


def make_space(n=(NZ, NX), d=(DZ, DX), fields=("vp",)):
    return ModelSpace(n=n, d=d, o=tuple(0.0 for _ in n), fields=list(fields))


@pytest.fixture
def homogeneous():
    """Homogeneous vp model, 1 source, 4 receivers, and the operator."""
    space = make_space()
    acq = make_acquisition()
    prop = EikonalPropagator(space, acq)
    m = torch.full((1, NZ, NX), VP, dtype=torch.float64)
    return space, acq, prop, m


def straight_times(src=SRC_ON_NODE, rec=REC_COORD, vp=VP):
    """Exact first arrivals for a homogeneous medium."""
    return np.linalg.norm(rec - src[0], axis=1) / vp


def smooth_model(nz, nx, seed=0, amp=0.12):
    """A smoothly varying model: differentiable enough for gradient laws, and
    heterogeneous enough that the tests are not trivially symmetric."""
    rng = np.random.default_rng(seed)
    z = np.arange(nz)[:, None] * 1.0
    x = np.arange(nx)[None, :] * 1.0
    base = 1800.0 + 6.0 * z + 60.0 * np.sin(z / 7.0) * np.cos(x / 5.0)
    return base * (1.0 + amp * rng.standard_normal((nz, nx)) * 0.1)


# ---------------------------------------------------------------------------
# 0. construction and propagator contract
# ---------------------------------------------------------------------------


def test_construction_contract(homogeneous):
    """Propagator interface, traveltime range, batch_dim, no wavelet needed."""
    _, acq, prop, _ = homogeneous
    assert isinstance(prop, BasePropagator)
    assert prop.batch_dim == 0
    assert prop.linearity == "nonlinear"

    assert type(prop.range) is VectorSpace
    assert prop.range.shape == (acq.nsrc, acq.nrec)
    assert [ax.name for ax in prop.range.axes] == ["src", "rec"]
    assert prop.range.label == "traveltime"
    assert acq.wavelet is None


def test_extra_model_fields_allowed():
    """A shared multi-field space is fine: 'vp' is selected by name, so the
    same ModelSpace can back an elastic propagator in a JointProblem."""
    space = make_space(fields=("vs", "vp"))
    prop = EikonalPropagator(space, make_acquisition())
    m = torch.stack(
        [
            torch.full((NZ, NX), 900.0, dtype=torch.float64),
            torch.full((NZ, NX), VP, dtype=torch.float64),
        ]
    )
    t = prop(m)
    assert np.allclose(t.numpy()[0], straight_times(), rtol=1e-6)


# ---------------------------------------------------------------------------
# 1. physics parity
# ---------------------------------------------------------------------------


def test_homogeneous_is_exact(homogeneous):
    """Factorization is exact for a homogeneous medium with an on-node source:
    the tolerance here is round-off, not a few percent."""
    _, _, prop, m = homogeneous
    t = prop(m)
    assert np.allclose(t.numpy()[0], straight_times(), rtol=1e-9)
    assert torch.allclose(prop.forward(m), t)


def test_homogeneous_field_is_exact(homogeneous):
    """The whole field, not just the receiver table, matches |x - xs| / v."""
    space, _, prop, m = homogeneous
    T = prop.traveltime_field(m)[0].numpy()
    zz, xx = np.meshgrid(space.z, space.x, indexing="ij")
    dist = np.hypot(zz - SRC_ON_NODE[0, 0], xx - SRC_ON_NODE[0, 1])
    far = dist > 5 * DZ  # skip the seeded ball
    err = np.abs(T[far] - dist[far] / VP) / (dist[far] / VP)
    assert err.max() < 1e-9, err.max()


def test_unfactored_is_the_first_order_reference(homogeneous):
    """factored=False is the plain upwind scheme: it still converges and stays
    within a few percent, which is exactly the accuracy the factorization buys
    us out of."""
    space, acq, _, m = homogeneous
    prop = EikonalPropagator(space, acq, options={"factored": False})
    t = prop(m).numpy()[0]
    exact = straight_times()
    err = np.abs(t - exact) / exact
    assert err.max() < 0.10
    assert err.max() > 1e-3, "expected a visibly larger error than factored"


def test_offnode_source():
    """A fractional source position is honoured (no O(h) quantization). What
    remains is a small near-source ridge error, well under a percent."""
    space = make_space()
    src = np.array([[303.7, 97.3]])
    prop = EikonalPropagator(space, make_acquisition(src_coord=src))
    m = torch.full((1, NZ, NX), VP, dtype=torch.float64)
    t = prop(m).numpy()[0]
    exact = straight_times(src=src)
    assert np.allclose(t, exact, rtol=6e-3)


def test_constant_velocity_gradient_vs_analytic():
    r"""v(z) = v0 + a z has circular rays and a closed-form traveltime

    T = arccosh(1 + a^2 |AB|^2 / (2 v(zA) v(zB))) / a
    """
    n, h = 81, 10.0
    a, v0 = 1.0, 2000.0
    space = make_space(n=(n, n), d=(h, h))
    z = space.z
    vp = np.tile((v0 + a * z)[:, None], (1, n))
    src = np.array([[200.0, 200.0]])
    rec = np.array([[0.0, 600.0], [300.0, 700.0], [500.0, 400.0]])
    prop = EikonalPropagator(space, make_acquisition(src, rec))
    t = prop(torch.as_tensor(vp[None], dtype=torch.float64)).numpy()[0]

    d2 = np.sum((rec - src[0]) ** 2, axis=1)
    v_a = v0 + a * src[0, 0]
    v_b = v0 + a * rec[:, 0]
    exact = np.arccosh(1.0 + a * a * d2 / (2.0 * v_a * v_b)) / a
    assert np.allclose(t, exact, rtol=5e-3), (t, exact)


def test_first_order_convergence():
    """Halving h roughly halves the error on a smoothly varying model."""
    a, v0 = 1.0, 2000.0
    src = np.array([[200.0, 200.0]])
    rec = np.array([[0.0, 600.0], [500.0, 400.0]])
    errs = []
    for n, h in ((81, 10.0), (161, 5.0)):
        space = make_space(n=(n, n), d=(h, h))
        vp = np.tile((v0 + a * space.z)[:, None], (1, n))
        prop = EikonalPropagator(space, make_acquisition(src, rec))
        t = prop(torch.as_tensor(vp[None], dtype=torch.float64)).numpy()[0]
        d2 = np.sum((rec - src[0]) ** 2, axis=1)
        exact = (
            np.arccosh(
                1.0 + a * a * d2 / (2.0 * (v0 + a * src[0, 0]) * (v0 + a * rec[:, 0]))
            )
            / a
        )
        errs.append(float(np.max(np.abs(t - exact) / exact)))
    assert errs[1] < 0.75 * errs[0], errs


def test_heterogeneous_two_layer():
    """Two layers: arrivals bracketed by the fast and slow straight rays,
    monotone in offset, with sensitivity in the layer the rays cross."""
    space = make_space()
    src = np.array([[100.0, 50.0]])
    rec = np.array([[100.0, 250.0], [100.0, 420.0], [100.0, 580.0]])
    prop = EikonalPropagator(space, make_acquisition(src, rec))

    v_slow, v_fast = 1500.0, 3000.0
    m = torch.full((1, NZ, NX), v_slow, dtype=torch.float64)
    m[0, 30:, :] = v_fast
    m.requires_grad_(True)

    t = prop(m)
    assert torch.isfinite(t).all() and torch.all(t > 0)
    assert torch.all(torch.diff(t[0]) > 0)

    dist = torch.as_tensor(np.linalg.norm(rec - src[0], axis=1))
    assert torch.all(t[0] >= dist / v_fast * 0.99)
    assert torch.all(t[0] <= dist / v_slow * 1.01)

    t.sum().backward()
    g = m.grad
    assert g is not None and torch.isfinite(g).all()
    assert g.sum().item() < 0.0  # faster -> earlier
    assert g[0, :30, :].abs().sum().item() > 0.0  # the slow layer is sensed


def test_3d_homogeneous_is_exact():
    """The cascade is dimension-generic: 3-D is exact for a homogeneous medium
    on the same terms as 2-D."""
    n, h = 31, 10.0
    space = make_space(n=(n, n, n), d=(h, h, h))
    src = np.array([[150.0, 150.0, 150.0]])
    rec = np.array([[0.0, 150.0, 150.0], [290.0, 290.0, 290.0], [50.0, 100.0, 250.0]])
    acq = Acquisition(src_coord=src, rec_coord=rec, nt=10, dt=0.001)
    prop = EikonalPropagator(space, acq)
    m = torch.full((1, n, n, n), 2500.0, dtype=torch.float64)
    t = prop(m).numpy()[0]
    exact = np.linalg.norm(rec - src[0], axis=1) / 2500.0
    assert np.allclose(t, exact, rtol=1e-9), (t, exact)


def test_3d_gradient_flows():
    """3-D backward produces a finite, correctly signed gradient."""
    n = 21
    space = make_space(n=(n, n, n), d=(10.0, 10.0, 10.0))
    src = np.array([[0.0, 100.0, 100.0]])
    rec = np.array([[190.0, 100.0, 100.0], [100.0, 190.0, 30.0]])
    acq = Acquisition(src_coord=src, rec_coord=rec, nt=10, dt=0.001)
    prop = EikonalPropagator(space, acq)
    m = torch.full((1, n, n, n), 2000.0, dtype=torch.float64, requires_grad=True)
    prop(m).sum().backward()
    assert m.grad is not None and torch.isfinite(m.grad).all()
    assert m.grad.sum().item() < 0.0


# ---------------------------------------------------------------------------
# 2. contract: shapes, batching, no-tape path
# ---------------------------------------------------------------------------


def test_output_shape_and_shot_subset(homogeneous):
    _, acq, prop, m = homogeneous
    t = prop(m)
    assert t.shape == (acq.nsrc, acq.nrec)
    t_sub = prop(m, shot_idxs=[0])
    assert t_sub.shape == (1, acq.nrec)
    assert torch.allclose(t_sub, t[[0]])


def test_shot_subset_multi_source():
    """batch_dim=0 subset validation, row equality, and slice-typed subsets."""
    space = make_space()
    src = np.array([[300.0, 100.0], [150.0, 120.0], [450.0, 80.0]])
    prop = EikonalPropagator(space, make_acquisition(src_coord=src))
    m = torch.full((1, NZ, NX), VP, dtype=torch.float64)

    t = prop(m)
    assert t.shape == (3, REC_COORD.shape[0])
    assert torch.allclose(prop(m, shot_idxs=[1]), t[[1]])
    assert torch.allclose(prop(m, shot_idxs=slice(1, 3)), t[1:3])
    # every shot relaxes in the same batch, so batched == per-shot
    for i in range(3):
        assert torch.allclose(prop(m, shot_idxs=[i]), t[[i]], atol=1e-12)


def test_simulate_no_tape_and_batching():
    space = make_space()
    src = np.array([[300.0, 100.0], [150.0, 120.0]])
    prop = EikonalPropagator(space, make_acquisition(src_coord=src))
    m = torch.full((1, NZ, NX), VP, dtype=torch.float64)

    d = prop.simulate(m)
    assert d.grad_fn is None
    assert torch.allclose(d, prop(m))
    assert torch.allclose(prop.simulate(m, shot_idxs=slice(1, 2)), d[[1]])
    assert torch.allclose(prop.simulate(m, nsrc_per_batch=1), d, atol=1e-12)


def test_wavelet_and_extra_kwargs_ignored(homogeneous):
    """First arrivals carry no source signature."""
    _, acq, prop, m = homogeneous
    t0 = prop(m)
    assert torch.equal(prop(m, wavelet=torch.zeros(acq.nsrc, acq.nt)), t0)
    assert torch.equal(prop(m, some_backend_option=123), t0)


def test_per_shot_receiver_spread_matches_shared():
    """A per-shot receiver table that repeats the shared spread must give the
    same answer through the per-shot code path."""
    space = make_space()
    src = np.array([[300.0, 100.0], [150.0, 120.0]])
    shared = EikonalPropagator(space, make_acquisition(src_coord=src))
    per_shot = EikonalPropagator(
        space,
        make_acquisition(
            src_coord=src,
            rec_coord=np.broadcast_to(REC_COORD, (2, *REC_COORD.shape)).copy(),
        ),
    )
    assert per_shot.per_shot_receivers and not shared.per_shot_receivers
    m = torch.full((1, NZ, NX), VP, dtype=torch.float64)
    assert torch.allclose(shared(m), per_shot(m), atol=1e-12)
    assert torch.allclose(shared(m, shot_idxs=[1]), per_shot(m, shot_idxs=[1]))


def test_traveltime_field_and_diagnostics(homogeneous):
    _, acq, prop, m = homogeneous
    T = prop.traveltime_field(m)
    assert T.shape == (acq.nsrc, NZ, NX)
    assert torch.all(T >= 0.0)

    info = prop.solve_diagnostics(m)
    assert info["converged"] is True
    assert 1 <= info["iterations"] <= prop.max_iter
    assert info["change"] <= info["tolerance"]


def test_float32_agrees_with_float64(homogeneous):
    """float32 is supported; the tolerance is raised to what it can resolve.

    Without that floor the float64 default of 1e-8 is unreachable in float32
    (round-off on the traveltime scale is already ~eps * big), so every solve
    would run to ``max_iter`` and warn.
    """
    _, _, prop, m64 = homogeneous
    t64 = prop(m64)
    m32 = m64.to(torch.float32)
    t32 = prop(m32)
    assert t32.dtype == torch.float32
    assert np.allclose(t32.numpy(), t64.numpy().astype(np.float32), rtol=1e-3)
    assert prop.solve_diagnostics(m32)["converged"] is True


def test_tolerance_floor_is_dtype_aware():
    """The float64 default passes through; float32 is raised to its floor."""
    assert resolve_tolerance(1e-8, torch.float64) == 1e-8
    assert resolve_tolerance(1e-8, torch.float32) > 1e-7
    assert resolve_tolerance(1e-3, torch.float32) == 1e-3  # already coarse


def test_traveltime_bound_is_stable_under_model_updates():
    """``big`` is a constant inside the relaxation pass, so torch.compile
    guards on it. Quantizing to a power of two keeps it fixed across the model
    updates of an inversion instead of forcing a re-trace every call."""
    h, n = (10.0, 10.0), (61, 61)
    bounds = {
        upper_bound(1.0 / (2000.0 * (1.0 + 0.01 * k)), h, n) for k in range(-20, 21)
    }
    assert len(bounds) == 1
    # ... and it remains a valid upper bound
    s_max = 1.0 / 1500.0
    assert bounds.pop() >= s_max * sum(
        hk * (nk - 1) for hk, nk in zip(h, n, strict=False)
    )


# ---------------------------------------------------------------------------
# 3. gradient laws
# ---------------------------------------------------------------------------


def _loss_and_grad(prop, m, weights):
    m = m.detach().clone().requires_grad_(True)
    loss = (prop(m) * weights).sum()
    loss.backward()
    return float(loss), m.grad.detach().clone()


@pytest.fixture
def grad_setup():
    """Small heterogeneous 2-D setup used by the gradient laws."""
    nz, nx = 25, 23
    space = make_space(n=(nz, nx), d=(DZ, DX))
    src = np.array([[0.0, 40.0], [60.0, 0.0]])
    rec = np.array([[210.0, 200.0], [100.0, 210.0], [0.0, 180.0]])
    prop = EikonalPropagator(space, make_acquisition(src, rec))
    vp = smooth_model(nz, nx, seed=3)
    m = torch.as_tensor(vp[None], dtype=torch.float64)
    rng = np.random.default_rng(5)
    weights = torch.as_tensor(
        rng.standard_normal((src.shape[0], rec.shape[0])), dtype=torch.float64
    )
    return prop, m, weights, rng


def test_gradient_matches_finite_differences(grad_setup):
    """Directional derivative from the adjoint vs central differences of the
    whole solve — the primary correctness gate on the backward."""
    prop, m, weights, rng = grad_setup
    _, g = _loss_and_grad(prop, m, weights)

    dm = torch.as_tensor(rng.standard_normal(tuple(m.shape)), dtype=torch.float64)
    dm = dm / dm.abs().max()
    eps = 1.0e-2  # m/s: small vs vp, big vs round-off
    with torch.no_grad():
        lp = float((prop(m + eps * dm) * weights).sum())
        lm = float((prop(m - eps * dm) * weights).sum())
    fd = (lp - lm) / (2.0 * eps)
    ad = float((g * dm).sum())
    assert abs(ad - fd) <= 2.0e-3 * max(abs(fd), 1e-30), (ad, fd)


def test_adjoint_dot_product_identity(grad_setup):
    r"""<J dm, r> == <dm, J^T r>, with J dm from central differences and
    J^T r from the backward pass."""
    prop, m, weights, rng = grad_setup
    dm = torch.as_tensor(rng.standard_normal(tuple(m.shape)), dtype=torch.float64)
    dm = dm / dm.abs().max()
    eps = 1.0e-2
    with torch.no_grad():
        jdm = (prop(m + eps * dm) - prop(m - eps * dm)) / (2.0 * eps)
    lhs = float((jdm * weights).sum())

    _, jt_r = _loss_and_grad(prop, m, weights)
    rhs = float((dm * jt_r).sum())
    assert abs(lhs - rhs) <= 2.0e-3 * max(abs(rhs), 1e-30), (lhs, rhs)


def test_implicit_and_tape_grad_modes_agree(grad_setup):
    """The two modes accumulate the same Neumann series; they must agree far
    more tightly than either agrees with finite differences."""
    prop, m, weights, _ = grad_setup
    _, g_imp = _loss_and_grad(prop, m, weights)

    tape = EikonalPropagator(
        prop.domain, prop.acquisition, options={"grad_mode": "tape"}
    )
    _, g_tape = _loss_and_grad(tape, m, weights)
    denom = float(g_imp.abs().max())
    assert float((g_imp - g_tape).abs().max()) <= 1e-8 * denom


def test_gradcheck_small_grid():
    """``torch.autograd.gradcheck`` on a small float64 problem.

    First arrivals are only *piecewise* smooth in the model (T is a min over
    branches, and the Godunov cascade is a min over axis subsets), so the
    tolerances are deliberately loose: this checks that the adjoint is the
    derivative of the forward, not that the map is C-infinity.
    """
    nz, nx = 11, 9
    space = make_space(n=(nz, nx), d=(DZ, DX))
    src = np.array([[0.0, 20.0]])
    rec = np.array([[90.0, 70.0]])
    prop = EikonalPropagator(space, make_acquisition(src, rec))
    vp = smooth_model(nz, nx, seed=11)
    m = torch.as_tensor(vp[None], dtype=torch.float64).requires_grad_(True)
    assert torch.autograd.gradcheck(
        lambda x: prop(x),
        (m,),
        eps=1e-3,
        atol=1e-4,
        rtol=1e-2,
        nondet_tol=1e-8,
        raise_exception=True,
    )


def test_gradient_recovers_total_ray_length(homogeneous):
    r"""Fermat: :math:`dT/ds` is the ray arc length, so for
    :math:`L = \sum T` the slowness gradient integrates to the total
    source-receiver distance. Chain rule through ``s = 1/vp`` gives
    :math:`dT/dv_p = -L/v_p^2`, so :math:`-\sum(g\,v_p^2)` recovers it.
    """
    _, _, prop, m = homogeneous
    m = m.detach().clone().requires_grad_(True)
    prop(m).sum().backward()

    assert m.grad.sum().item() < 0.0
    total = -float((m.grad * VP**2).sum())
    expected = float(np.linalg.norm(REC_COORD - SRC_ON_NODE[0], axis=1).sum())
    assert abs(total - expected) / expected < 0.02, (total, expected)


def test_gradient_is_localized_between_source_and_receiver(homogeneous):
    """The kernel lives in the illuminated corridor, not behind the source."""
    space, _, prop, m = homogeneous
    src = np.array([[300.0, 100.0]])
    rec = np.array([[300.0, 500.0]])
    prop = EikonalPropagator(space, make_acquisition(src, rec))
    m = m.detach().clone().requires_grad_(True)
    prop(m).sum().backward()
    g = m.grad[0].abs().numpy()

    ix_src = int(src[0, 1] / DX)
    ix_rec = int(rec[0, 1] / DX)
    inside = g[:, ix_src : ix_rec + 1].sum()
    behind = g[:, : max(ix_src - 2, 0)].sum()
    assert inside > 0.0
    assert behind <= 1e-6 * inside


def test_no_grad_forward_leaves_no_tape(homogeneous):
    _, _, prop, m = homogeneous
    with torch.no_grad():
        assert prop(m).grad_fn is None


# ---------------------------------------------------------------------------
# 4. ray tracing (QC)
# ---------------------------------------------------------------------------


def test_rays_are_straight_in_a_homogeneous_medium(homogeneous):
    _space, _acq, prop, m = homogeneous
    T = prop.traveltime_field(m)
    src_pos = torch.as_tensor(SRC_ON_NODE, dtype=torch.float64)
    rec_pos = torch.as_tensor(REC_COORD, dtype=torch.float64)
    rays = backtrace_rays(T, (DZ, DX), src_pos, rec_pos)

    assert len(rays) == 1 and len(rays[0]) == REC_COORD.shape[0]
    for j, ray in enumerate(rays[0]):
        assert ray.shape[0] > 2
        # arrived at the source
        assert np.linalg.norm(ray[-1] - SRC_ON_NODE[0]) < 1e-9
        # path length matches the straight distance
        length = float(np.linalg.norm(np.diff(ray, axis=0), axis=1).sum())
        expect = float(np.linalg.norm(REC_COORD[j] - SRC_ON_NODE[0]))
        assert abs(length - expect) / expect < 0.02, (length, expect)


def test_ray_cell_lengths_sum_to_path_length(homogeneous):
    _, _, prop, m = homogeneous
    T = prop.traveltime_field(m)
    rays = backtrace_rays(
        T,
        (DZ, DX),
        torch.as_tensor(SRC_ON_NODE, dtype=torch.float64),
        torch.as_tensor(REC_COORD, dtype=torch.float64),
    )
    ray = rays[0][0]
    idx, length = ray_cell_lengths(ray, (DZ, DX), (NZ, NX))
    assert idx.shape == length.shape
    assert np.all((idx >= 0) & (idx < NZ * NX))
    total = float(np.linalg.norm(np.diff(ray, axis=0), axis=1).sum())
    assert abs(length.sum() - total) < 1e-9


# ---------------------------------------------------------------------------
# 5. validation and error handling
# ---------------------------------------------------------------------------


def test_model_and_acquisition_dimensions_must_agree():
    """One class serves both dimensionalities; what it will not accept is a
    model and a survey that disagree."""
    space3d = make_space(n=(11, 11, 11), d=(10.0, 10.0, 10.0))
    acq3d = Acquisition(
        src_coord=np.array([[50.0, 50.0, 50.0]]),
        rec_coord=np.array([[10.0, 50.0, 90.0]]),
        nt=10,
        dt=0.001,
    )
    with pytest.raises(ValueError, match="3 columns"):
        EikonalPropagator(space3d, make_acquisition())
    with pytest.raises(ValueError, match="2 columns"):
        EikonalPropagator(make_space(), acq3d)
    # and the matched pairs both build, from the same class
    assert EikonalPropagator(space3d, acq3d).dim == 3
    assert EikonalPropagator(make_space(), make_acquisition()).dim == 2


def test_missing_vp_field_raises():
    with pytest.raises(ValueError, match="vp"):
        EikonalPropagator(make_space(fields=("vs",)), make_acquisition())


def test_out_of_bounds_geometry_raises():
    with pytest.raises(ValueError, match="outside the model grid"):
        EikonalPropagator(
            make_space(), make_acquisition(rec_coord=np.array([[100.0, 9999.0]]))
        )
    with pytest.raises(ValueError, match="outside the model grid"):
        EikonalPropagator(
            make_space(), make_acquisition(src_coord=np.array([[-500.0, 100.0]]))
        )


def test_non_positive_velocity_raises(homogeneous):
    _, _, prop, m = homogeneous
    bad = m.clone()
    bad[0, 0, 0] = 0.0
    with pytest.raises(ValueError, match="strictly positive"):
        prop(bad)


@pytest.mark.parametrize(
    "opts,match",
    [
        ({"seed_cells": 0.0}, "seed_cells"),
        ({"tol": 0.0}, "tol"),
        ({"max_iter": 0}, "max_iter"),
        ({"check_every": 0}, "check_every"),
        ({"grad_mode": "magic"}, "grad_mode"),
        ({"unroll": 0}, "unroll"),
        ({"max_adjoint_iter": 0}, "max_adjoint_iter"),
        ({"compile_update": "turbo"}, "compile_update"),
    ],
)
def test_invalid_options_raise(opts, match):
    with pytest.raises(ValueError, match=match):
        EikonalPropagator(make_space(), make_acquisition(), options=opts)


def test_unknown_option_warns(caplog):
    with caplog.at_level(logging.WARNING, logger="swit"):
        EikonalPropagator(
            make_space(), make_acquisition(), options={"not_an_option": 1}
        )
    assert any(
        "ignoring unknown options" in r.getMessage()
        and "not_an_option" in r.getMessage()
        for r in caplog.records
    )


def test_non_convergence_warns(homogeneous, caplog):
    """A starved iteration budget reports itself instead of failing silently."""
    space, acq, _, m = homogeneous
    prop = EikonalPropagator(space, acq, options={"max_iter": 3})
    with caplog.at_level(logging.WARNING, logger="swit"):
        prop.simulate(m)
    assert any(
        "relaxation stopped at max_iter" in r.getMessage() for r in caplog.records
    )


# ---------------------------------------------------------------------------
# 6. torch.compile (opt-in)
# ---------------------------------------------------------------------------


@pytest.mark.slow
def test_compile_update_matches_eager(homogeneous):
    """A compiled relaxation pass must reproduce the eager field."""
    space, acq, eager, m = homogeneous
    compiled = EikonalPropagator(space, acq, options={"compile_update": True})
    compiled.warmup(m)
    assert torch.allclose(compiled(m), eager(m), atol=1e-10)
