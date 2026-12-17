"""Analytical backend: physics parity and contract tests.

Covers construction, forward, M0-scaling, and differentiability; the
(z, y, x) -> (x, y, z) receiver-frame mapping; homogeneous-medium waveform
parity (causality before the P arrival; faster media arrive earlier); the
Jacobian dot-product test (the kernel is pure torch autograd); and
quantitative kernel regressions built on the closed-form explosion source
(M = I: purely radial P motion, far-field 1/r amplitude scaling, and the
P arrival at ``t0 + r/vp``). No optional dependencies.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from swit.core import runtime
from swit.core.acquisition import Acquisition
from swit.physics.analytical import AnalyticalPropagator
from swit.physics.base import BasePropagator


@pytest.fixture(autouse=True)
def _cpu_float32_runtime():
    """Pin runtime defaults so tests never touch a GPU."""
    with runtime.use(device="cpu", dtype="float32"):
        yield


# ---------------------------------------------------------
# Fixtures
# ---------------------------------------------------------

NT = 200
DT = 0.002

#: Receiver locations in the kernel frame (x, y, z): one on each axis at
#: 300 m from the origin plus one oblique receiver at the same distance.
REC_XYZ = [
    [300.0, 0.0, 0.0],
    [0.0, 300.0, 0.0],
    [0.0, 0.0, 300.0],
    [200.0, 200.0, 100.0],
]


def make_acquisition(rec_comp=("vx", "vy", "vz"), nsrc=1):
    """3-D acquisition carrying the receivers above as (z, y, x) columns.

    The source table is a placeholder: the event location, mechanism, and
    Ricker parameters live in the 14-element model vector.
    """
    rec_zyx = np.asarray(REC_XYZ, dtype=np.float64)[:, ::-1].copy()
    src = np.zeros((nsrc, 3))
    return Acquisition(
        src_coord=src, rec_coord=rec_zyx, nt=NT, dt=DT, rec_comp=rec_comp
    )


@pytest.fixture
def acquisition():
    return make_acquisition()


@pytest.fixture
def propagator(acquisition):
    """3-D analytical propagator recording all three components."""
    return AnalyticalPropagator(AnalyticalPropagator.parameter_space(), acquisition)


@pytest.fixture
def physical_model():
    """Physically sensible 14-parameter model vector:
    [vp, vs, rho, src_x, src_y, src_z, f0, t0, Mxx, Myy, Mzz, Mxy, Mxz,
    Myz]. With vp=3000 and r=300 m, P arrives at ~0.1 s + t0 and S at
    ~0.2 s + t0, both inside the 0.4 s recording window."""
    return torch.tensor(
        [
            3000.0,
            1500.0,
            2500.0,  # medium: vp > vs required
            0.0,
            0.0,
            0.0,  # source at the origin
            10.0,
            0.12,  # Ricker f0 (Hz), time shift t0 (s)
            1.0,
            1.0,
            1.0,  # Mxx, Myy, Mzz (explosion-like)
            0.5,
            0.0,
            0.0,  # Mxy, Mxz, Myz
        ]
    )


# ---------------------------------------------------------
# Test Cases: construction
# ---------------------------------------------------------


def test_is_base_propagator(propagator):
    """The analytical solution plugs into the propagator interface."""
    assert isinstance(propagator, BasePropagator)


def test_spaces(propagator):
    """Domain is the flat 14-parameter vector; range (ncomp, nrec, nt)."""
    assert propagator.domain.shape == (14,)
    assert propagator.range.shape == (3, len(REC_XYZ), NT)
    assert [ax.name for ax in propagator.range.axes] == ["comp", "rec", "time"]
    assert propagator.t.shape == (NT,)
    assert propagator.t[1].item() == pytest.approx(DT)


def test_receiver_frame_mapping(propagator):
    """Acquisition (z, y, x) columns map onto the kernel (x, y, z) frame."""
    assert torch.allclose(propagator.rec_locs, torch.tensor(REC_XYZ))


def test_component_selection():
    """rec_comp selects and orders the recorded displacement components."""
    prop_z = AnalyticalPropagator(
        AnalyticalPropagator.parameter_space(),
        make_acquisition(rec_comp=("vz",)),
    )
    assert prop_z.range.shape == (1, len(REC_XYZ), NT)
    assert prop_z.rec_comp_indices == [2]

    prop_xz = AnalyticalPropagator(
        AnalyticalPropagator.parameter_space(),
        make_acquisition(rec_comp=("vx", "vz")),
    )
    assert prop_xz.range.shape == (2, len(REC_XYZ), NT)
    assert prop_xz.rec_comp_indices == [0, 2]


def test_invalid_arguments(acquisition):
    """Bad components, dimensions, or model spaces raise at init."""
    with pytest.raises(ValueError, match="Invalid component"):
        AnalyticalPropagator(
            AnalyticalPropagator.parameter_space(),
            make_acquisition(rec_comp=("pr",)),
        )

    with pytest.raises(ValueError, match="Invalid dimension"):
        AnalyticalPropagator(
            AnalyticalPropagator.parameter_space(), acquisition, dim="4D"
        )

    from swit.core.spaces import VectorSpace

    with pytest.raises(ValueError, match="14-parameter"):
        AnalyticalPropagator(VectorSpace(shape=(3,)), acquisition)


def test_dim_derivation_and_case(acquisition):
    """dim derives from the acquisition and '2d' is upper-cased."""
    space = AnalyticalPropagator.parameter_space()
    assert AnalyticalPropagator(space, acquisition).dim == "3D"
    assert AnalyticalPropagator(space, acquisition, dim="2d").dim == "2D"


# ---------------------------------------------------------
# Test Cases: forward modeling
# ---------------------------------------------------------


def test_forward_shape_and_finiteness(propagator, physical_model):
    """The 3D solution has the range shape and finite, nonzero energy."""
    d = propagator(physical_model)

    assert d.shape == (3, 4, NT)
    assert torch.isfinite(d).all()
    assert d.abs().max() > 0.0


def test_forward_vp_must_exceed_vs(propagator, physical_model):
    """Unphysical vs >= vp raises (a real error, not a strippable assert)."""
    m = physical_model.clone()
    m[0], m[1] = 1500.0, 3000.0  # swap: vs > vp
    with pytest.raises(ValueError, match="Vp must be greater than Vs"):
        propagator(m)


def test_wavelet_override_is_ignored(propagator, physical_model):
    """The Ricker source lives in m[6:8]; a wavelet= override is inert."""
    d_ref = propagator(physical_model)
    d_ovr = propagator(physical_model, wavelet=torch.randn(NT))
    assert torch.equal(d_ref, d_ovr)


def test_buffers_share_device(propagator):
    """Time axis and receiver buffers are built on the same device."""
    assert propagator.t.device == propagator.rec_locs.device


def test_m0_scaling(acquisition, physical_model):
    """The output scales linearly with the scalar moment M0."""
    space = AnalyticalPropagator.parameter_space()
    prop_a = AnalyticalPropagator(space, acquisition, M0=1.0)
    prop_b = AnalyticalPropagator(space, acquisition, M0=10.0)

    d_a = prop_a(physical_model)
    d_b = prop_b(physical_model)
    assert torch.allclose(d_b, 10.0 * d_a, rtol=1e-5)


def test_shot_subsets_rejected(propagator, physical_model):
    """No source axis: full-set shot_idxs works, proper subsets raise."""
    d_full = propagator(physical_model)
    # nsrc == 1, so [0] is the full set (what simulate() passes).
    assert torch.allclose(propagator(physical_model, shot_idxs=[0]), d_full)

    prop2 = AnalyticalPropagator(
        AnalyticalPropagator.parameter_space(), make_acquisition(nsrc=2)
    )
    with pytest.raises(ValueError, match="shot batching"):
        prop2(physical_model, shot_idxs=[0])


def test_slice_shot_idxs(propagator, physical_model):
    """Slices are normalized like sequences, for __call__ and simulate."""
    d_full = propagator(physical_model)
    assert torch.equal(propagator(physical_model, shot_idxs=slice(None)), d_full)
    assert torch.equal(
        propagator.simulate(physical_model, shot_idxs=slice(None)), d_full
    )

    prop2 = AnalyticalPropagator(
        AnalyticalPropagator.parameter_space(), make_acquisition(nsrc=2)
    )
    with pytest.raises(ValueError, match="shot batching"):
        prop2(physical_model, shot_idxs=slice(0, 1))


def test_simulate_no_tape(propagator, physical_model):
    """F.simulate never builds an autograd tape."""
    d = propagator.simulate(physical_model)
    assert d.grad_fn is None
    assert torch.allclose(d, propagator(physical_model))


@pytest.mark.slow
def test_forward_2d_smoke(physical_model):
    """The y-integrated 2-D response is finite and nonzero."""
    rec_zx = np.array([[0.0, 300.0], [100.0, 200.0]])  # (z, x)
    acq2d = Acquisition(
        src_coord=np.zeros((1, 2)),
        rec_coord=rec_zx,
        nt=100,
        dt=DT,
        rec_comp=("vx", "vz"),
    )
    prop = AnalyticalPropagator(AnalyticalPropagator.parameter_space(), acq2d)
    assert prop.dim == "2D"

    d = prop(physical_model)
    assert d.shape == (2, 2, 100)
    assert torch.isfinite(d).all()
    assert d.abs().max() > 0.0


# ---------------------------------------------------------
# Test Cases: physics parity (homogeneous medium)
# ---------------------------------------------------------


def test_causality_before_first_arrival(propagator, physical_model):
    """No energy before the earliest possible P arrival.

    All receivers sit at r = 300 m, so the P wave arrives at
    t0 + r/vp = 0.22 s; with the Ricker support (~1.5/f0 around the
    arrival) nothing measurable can precede t = 0.05 s.
    """
    d = propagator(physical_model)
    n_early = int(0.05 / DT)  # 25 samples
    assert d[..., :n_early].abs().max() <= 1e-6 * d.abs().max()


def test_faster_medium_arrives_earlier(propagator, physical_model):
    """Doubling vp and vs halves the traveltimes: energy peaks earlier."""
    m_fast = physical_model.clone()
    m_fast[0], m_fast[1] = 6000.0, 3000.0

    energy_slow = propagator(physical_model).pow(2).sum(dim=(0, 1))
    energy_fast = propagator(m_fast).pow(2).sum(dim=(0, 1))
    assert energy_fast.argmax().item() < energy_slow.argmax().item()


# ---------------------------------------------------------
# Test Cases: quantitative kernel regressions (explosion source)
#
# For M = I the Aki & Richards radiation patterns collapse:
# A = n.M.n = 1, b = M.n = n, tr(M) = 3, so AN = AIS = AFS = 0 and
# AIP = AFP = n. The response is a pure P wave, polarized exactly along
# the source-receiver direction, with closed-form amplitude structure.
# These checks pin the kernel coefficients quantitatively — re-baseline
# them if the (frozen) numerics ever change deliberately.
# ---------------------------------------------------------

EXPL_DT = 0.002
EXPL_NT = 1250  # 2.5 s window: covers both P arrivals below
EXPL_VP = 3000.0
EXPL_T0 = 0.2
EXPL_F0 = 10.0
#: Kernel-frame (x, y, z) receivers: two on the x-axis at r and 2r (both
#: in the far field, r = 10 P-wavelengths), one oblique at r = 2500 m.
EXPL_REC_XYZ = np.array(
    [
        [3000.0, 0.0, 0.0],
        [6000.0, 0.0, 0.0],
        [1200.0, 1500.0, 1600.0],
    ]
)


@pytest.fixture
def explosion_setup():
    """Explosion-source propagator and model, receivers in the far field."""
    rec_zyx = EXPL_REC_XYZ[:, ::-1].copy()
    acq = Acquisition(
        src_coord=np.zeros((1, 3)),
        rec_coord=rec_zyx,
        nt=EXPL_NT,
        dt=EXPL_DT,
        rec_comp=("vx", "vy", "vz"),
    )
    prop = AnalyticalPropagator(AnalyticalPropagator.parameter_space(), acq)
    m = torch.tensor(
        [
            EXPL_VP,
            1500.0,
            2500.0,  # medium
            0.0,
            0.0,
            0.0,  # source at the origin
            EXPL_F0,
            EXPL_T0,  # Ricker f0, t0
            1.0,
            1.0,
            1.0,
            0.0,
            0.0,
            0.0,  # M = I (explosion)
        ]
    )
    return prop, prop(m)


def test_explosion_motion_is_radial(explosion_setup):
    """M = I: displacement is polarized along n at every receiver.

    All radiation-pattern vectors that survive (AIP, AFP) are multiples
    of n, so the transverse projection must vanish to rounding error.
    """
    _, d = explosion_setup
    n = torch.tensor([1200.0, 1500.0, 1600.0]) / 2500.0  # oblique receiver
    u = d[:, 2, :]  # (3, nt)
    radial = torch.einsum("c,ct->t", n, u)
    transverse = u - n[:, None] * radial[None, :]
    assert transverse.abs().max() <= 1e-5 * radial.abs().max()


def test_explosion_no_shear_wave(explosion_setup):
    """M = I: AIS = AFS = 0, so no energy arrives at the S traveltime."""
    _, d = explosion_setup
    t_s = EXPL_T0 + 3000.0 / 1500.0  # S traveltime to the r receiver
    i0 = int((t_s - 0.05) / EXPL_DT)
    peak = d[0, 0].abs().max()
    assert d[0, 0, i0 : i0 + 50].abs().max() <= 1e-6 * peak


def test_explosion_far_field_amplitude_scaling(explosion_setup):
    """Far field (r = 10 and 20 wavelengths): amplitude decays as 1/r.

    The intermediate-field (1/r^2) term perturbs the peak by well under
    2 percent at these offsets.
    """
    _, d = explosion_setup
    a_r = d[0, 0].abs().max().item()  # receiver at r
    a_2r = d[0, 1].abs().max().item()  # receiver at 2r
    assert a_r / a_2r == pytest.approx(2.0, rel=0.02)


def test_explosion_p_arrival_time(explosion_setup):
    """The P pulse peaks at t0 + r/vp (up to the |Ricker'| extremum offset).

    The far-field source time function is the Ricker derivative, whose
    absolute extremum sits 0.525/(pi*f0) ~ 0.017 s before the arrival;
    the tolerance covers that offset plus one sample. The r -> 2r moveout
    of the identically shaped pulses is exact to a sample or two.
    """
    _, d = explosion_setup
    t_peak_r = d[0, 0].abs().argmax().item() * EXPL_DT
    t_peak_2r = d[0, 1].abs().argmax().item() * EXPL_DT

    stf1_offset = 0.525 / (torch.pi * EXPL_F0) + EXPL_DT
    assert abs(t_peak_r - (EXPL_T0 + 3000.0 / EXPL_VP)) <= stf1_offset
    assert abs(t_peak_2r - (EXPL_T0 + 6000.0 / EXPL_VP)) <= stf1_offset
    assert abs((t_peak_2r - t_peak_r) - 3000.0 / EXPL_VP) <= 2 * EXPL_DT


# ---------------------------------------------------------
# Test Cases: differentiability
# ---------------------------------------------------------


def test_backward_gives_finite_grads(propagator, physical_model):
    """The full Aki & Richards kernel is differentiable in all 14
    parameters."""
    m = physical_model.clone().requires_grad_(True)
    d = propagator(m)
    d.sum().backward()

    assert m.grad is not None
    assert m.grad.shape == (14,)
    assert torch.isfinite(m.grad).all()
    assert m.grad.abs().max() > 0.0


def test_jacobian_dot_product(physical_model):
    """<J dm, dd> == <dm, J^T dd> at a physical point (float64)."""
    with runtime.use(device="cpu", dtype="float64"):
        prop = AnalyticalPropagator(
            AnalyticalPropagator.parameter_space(), make_acquisition()
        )
        m0 = physical_model.to(torch.float64)
        assert prop.dot_product_test(m0=m0, seed=0)
