"""The SEM parameterization metric: ``grid_volume`` / ``gradient_metric``.

The regular-grid model reaches the physics through a bilinear interpolation
``P`` onto the GLL nodes, so the autograd model gradient is an *integrated*
quantity, ``g_i ~ K(x_i) * vol_i`` with ``vol = P^T (w_GLL |J|)``. On a GLL
mesh ``vol`` carries the element pattern; dividing by it recovers the
sensitivity-kernel density (what SPECFEM reports directly).

What is checked here:

1. **Definition.** ``grid_volume`` is exactly the adjoint of
   ``_nodal_fields`` applied to the nodal quadrature weights, and it sums to
   the mesh volume.
2. **The claim that motivates the design.** With the model grid at the
   *element* scale, ``vol`` is uniform in the interior — GLL quadrature
   integrates each bilinear hat exactly — so the metric is identically 1 and
   the whole problem disappears. That is the recommended parameterization.
3. **Topography behaviour.** Where the mesh does not cover the model box,
   ``vol == 0``, the gradient is *already* exactly zero there, and the metric
   mutes rather than dividing by zero.
4. **Plumbing.** ``Problem.value_and_grad(metric=...)`` applies it before the
   preconditioner and ``metric=False`` reproduces the raw autograd gradient.

Run in the ``swit`` environment::

    pytest tests/physics/deepsem/test_sem_gradient_metric.py -v
"""

import numpy as np
import pytest
import torch

import swit
from swit.core import runtime
from swit.core.acquisition import Acquisition
from swit.core.spaces import ModelSpace
from swit.operators.basic import Identity
from swit.physics.deepsem import SEMAcousticPropagator2D, SpectralMesh2D
from swit.problem.problem import Problem
from swit.signals.wavelets import ricker

runtime.set_device("cpu")
runtime.set_dtype(torch.float64)

NZ, NX, D = 17, 13, 10.0
NT, DT, F0 = 60, 1.0e-3, 15.0


def _space(nz=NZ, nx=NX, d=D):
    return ModelSpace(n=(nz, nx), d=(d, d), o=(0.0, 0.0), fields=["vp"])


def _acq(space, nsrc=2, nrec=6, inset=3.0):
    """Sources/receivers safely inside the mesh footprint."""
    z0, z1 = space.z[0] + inset * D, space.z[-1] - inset * D
    src_z = np.linspace(z0, z1, nsrc)
    rec_z = np.linspace(z0, z1, nrec)
    x_src = space.x[0] + inset * D
    x_rec = space.x[-1] - inset * D
    return Acquisition(
        src_coord=np.stack([src_z, np.full_like(src_z, x_src)], axis=1),
        rec_coord=np.stack([rec_z, np.full_like(rec_z, x_rec)], axis=1),
        nt=NT,
        dt=DT,
        wavelet=ricker(F0, NT, DT, amp0=1.0e3),
        src_comp="pr",
        rec_comp=("pr",),
    )


def _prop(space=None, **kw):
    space = _space() if space is None else space
    return SEMAcousticPropagator2D(space, _acq(space), **kw)


# ==========================================================================
# 1. definition
# ==========================================================================
def test_grid_volume_matches_the_adjoint_of_the_interpolation():
    """``vol == P^T (w_GLL |J|)``, computed independently through autograd."""
    F = _prop(degree=3)
    m = F.domain.full(2000.0).detach().requires_grad_(True)
    mg = F.mass_geometry.to(dtype=m.dtype)
    ref = torch.autograd.grad((F._nodal_fields(m) * mg).sum(), m)[0]

    vol = F.grid_volume()
    assert vol.shape == tuple(F.domain.spatial_shape)
    # ref carries the (single) field axis; vol is per spatial cell
    torch.testing.assert_close(vol, ref[0], rtol=1e-12, atol=0.0)


def test_grid_volume_sums_to_the_mesh_volume():
    """``P`` is a partition of unity, so scattering conserves the integral."""
    F = _prop(degree=4)
    vol = F.grid_volume()
    total = float(F.mass_geometry.sum())
    assert float(vol.sum()) == pytest.approx(total, rel=1e-12)
    # a box mesh over the model extent: total volume is the model area
    area = (NX - 1) * D * (NZ - 1) * D
    assert total == pytest.approx(area, rel=1e-10)


def test_grid_volume_is_cached_and_invalidated_by_to():
    F = _prop(degree=3)
    first = F.grid_volume()
    assert F.grid_volume() is first  # cached, not recomputed
    F.to(torch.float32)
    assert F.grid_volume().dtype == torch.float32
    assert F.grid_volume() is not first


# ==========================================================================
# 2. the element-scale parameterization has a uniform metric
# ==========================================================================
@pytest.mark.parametrize("degree", [3, 4])
def test_metric_is_uniform_when_the_grid_is_at_the_element_scale(degree):
    """One element per grid cell -> ``vol`` is exactly ``dx*dz`` inside.

    GLL quadrature is exact to degree ``2p-1``, and a bilinear hat is degree
    one per direction, so each element contributes exactly ``V_e/4`` to each
    of its corners. This is why an element-scale model grid needs no metric
    at all, and it is the configuration the docs recommend.
    """
    space = _space()
    F = SEMAcousticPropagator2D(
        space,
        _acq(space),
        degree=degree,
        nx_elements=NX - 1,
        nz_elements=NZ - 1,
    )
    vol = F.grid_volume()
    interior = vol[1:-1, 1:-1]
    torch.testing.assert_close(
        interior, torch.full_like(interior, D * D), rtol=1e-11, atol=0.0
    )
    metric = F.gradient_metric
    torch.testing.assert_close(
        metric[1:-1, 1:-1], torch.ones_like(interior), rtol=1e-11, atol=0.0
    )


def test_metric_is_non_uniform_when_the_grid_is_finer_than_the_elements():
    """The default auto-mesh (elements ~ degree * dx) does carry the imprint —
    the regression guard for the artifact this machinery exists to remove."""
    F = _prop(degree=4)  # elements ~ 4 grid cells wide
    vol = F.grid_volume()[2:-2, 2:-2]  # away from the box edges
    spread = float(vol.max() / vol.min())
    assert spread > 1.2, "expected the element imprint in the raw volume"


# ==========================================================================
# 3. unit mean, positivity, and the topography (partial-mesh) case
# ==========================================================================
def test_gradient_metric_has_unit_mean_over_live_cells():
    """Applying the metric reshapes the gradient without rescaling it, so the
    line search's initial ``alpha = 1`` stays calibrated."""
    F = _prop(degree=4)
    w = F.gradient_metric
    live = F.active_mask
    assert float(w[live].mean()) == pytest.approx(1.0, rel=1e-12)
    assert bool((w >= 0).all())


def _partial_mesh_propagator():
    """A mesh covering only the upper part of the model box.

    Stands in for topography: the cells the mesh does not reach behave
    exactly like the air above a free surface.
    """
    space = _space()
    depth = 0.6 * (NZ - 1) * D
    mesh = SpectralMesh2D.structured(
        degree=3,
        nx_elements=NX - 1,
        nz_elements=6,
        width=(NX - 1) * D,
        depth=depth,
        ox=space.ox,
        oz=space.oz,
    )
    # survey kept inside the meshed region (built directly, not via replace)
    acq = Acquisition(
        src_coord=np.stack([np.full(2, 0.2 * depth), np.full(2, 3 * D)], axis=1),
        rec_coord=np.stack(
            [np.linspace(0.2 * depth, 0.8 * depth, 6), np.full(6, (NX - 4) * D)],
            axis=1,
        ),
        nt=NT,
        dt=DT,
        wavelet=ricker(F0, NT, DT, amp0=1.0e3),
        src_comp="pr",
        rec_comp=("pr",),
    )
    return SEMAcousticPropagator2D(space, acq, mesh=mesh)


def test_uncovered_cells_have_zero_volume_and_zero_metric():
    F = _partial_mesh_propagator()
    vol = F.grid_volume()
    dead = vol == 0
    assert bool(dead.any()), "expected cells outside the mesh"
    assert bool((F.gradient_metric[dead] == 0).all())
    torch.testing.assert_close(F.active_mask, ~dead)


def test_the_mute_discards_nothing_the_gradient_had():
    """``vol_i == 0`` means column ``i`` of ``P`` is zero, hence ``g_i == 0``
    already: the metric replaces ``0/0``, it does not remove information."""
    F = _partial_mesh_propagator()
    m = F.domain.full(2000.0).detach().requires_grad_(True)
    d = F(m)
    (d * d).sum().backward()
    g = m.grad[0]
    dead = F.grid_volume() == 0
    assert bool((g[dead] == 0).all())
    assert float(g[~dead].abs().max()) > 0.0


def test_small_boundary_cells_are_clamped_not_amplified():
    """Cells straddling the mesh boundary own a sliver of volume; without the
    floor they would receive the largest updates in the model."""
    F = _partial_mesh_propagator()
    vol = F.grid_volume()
    live = vol > 0
    floor = F._metric_floor_fraction * float(vol[live].median())
    assert float(vol[live].min()) < floor, "no sliver cell to exercise"

    unfloored = torch.where(live, vol.reciprocal(), torch.zeros_like(vol))
    unfloored = unfloored / unfloored[live].mean()
    assert float(F.gradient_metric.max()) < float(unfloored.max())


# ==========================================================================
# 4. plumbing through Problem
# ==========================================================================
def _problem():
    F = _prop(degree=4)
    m_true = F.domain.full(2000.0)
    m_true[:, NZ // 2 :, :] *= 1.05
    d_obs = F.simulate(m_true)
    return F, swit.Problem(F, d_obs, F.domain.full(2000.0), misfit_fn=swit.misfits.L2)


def test_metric_flag_selects_raw_or_density_gradient():
    F, prob = _problem()
    m0 = F.domain.full(2000.0)
    _, g_raw = prob.value_and_grad(
        m0, include_reg=False, metric=False, preconditioned=False
    )
    _, g_met = prob.value_and_grad(
        m0, include_reg=False, metric=True, preconditioned=False
    )
    torch.testing.assert_close(g_met, g_raw * F.gradient_metric, rtol=1e-12, atol=0.0)
    assert not torch.allclose(g_met, g_raw)  # it actually did something


def test_metric_is_applied_before_the_preconditioner():
    """A user preconditioner cannot displace the metric — that is the reason
    it does not live in the preconditioner slot."""
    F, prob = _problem()
    m0 = F.domain.full(2000.0)
    prob.preconditioner = lambda g: 2.0 * g
    _, g_pre = prob.value_and_grad(m0, include_reg=False)
    _, g_met = prob.value_and_grad(m0, include_reg=False, preconditioned=False)
    torch.testing.assert_close(g_pre, 2.0 * g_met, rtol=1e-12, atol=0.0)


def test_metric_survives_an_outer_data_domain_operator():
    """``Problem(FiberCable @ F, ...)`` (example 06) must not lose the metric:
    an outer data-domain operator does not change the model parameterization."""
    F, _ = _problem()
    G = Identity(F.range) @ F
    torch.testing.assert_close(
        Problem._find_gradient_metric(G),
        F.gradient_metric,
        rtol=0.0,
        atol=0.0,
    )


def test_backends_without_a_metric_are_untouched():
    """The hook is opt-in: ``None`` means 'already a density'."""
    F, prob = _problem()

    # a Module, because Problem is one and ``F`` is a registered submodule
    class _NoMetric(torch.nn.Module):
        gradient_metric = None

    prob.F = _NoMetric()
    g = torch.ones(F.domain.shape, dtype=torch.float64)
    assert prob._apply_gradient_metric(g) is g
