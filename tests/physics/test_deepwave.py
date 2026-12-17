"""Tests for the deepwave propagators.

Covers construction/validation on the shared toy fixtures, forward shapes
(full and shot subsets), the per-call wavelet override, acquisition
immutability, the no-tape ``simulate`` path, gradient smoke tests,
moment-tensor source physics (2-D and 3-D), DAS-attached propagation, CPU
task-parallel equivalence, and a committed golden-baseline regression that
pins the scalar numerics (see ``test_scalar_golden_baseline``).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from swit.core import runtime
from swit.core.acquisition import Acquisition
from swit.core.spaces import ModelSpace
from swit.physics.deepwave import (
    AcousticPropagator,
    ElasticPropagator,
    ScalarBornPropagator,
    ScalarPropagator,
)

# The propagators import deepwave lazily, so the module import above is
# safe; skip the whole file when the backend is absent.
pytest.importorskip("deepwave")

_GOLDEN_PATH = Path(__file__).parent / "data" / "deepwave_scalar_golden.npz"


@pytest.fixture(autouse=True)
def _cpu_float32_runtime():
    """Pin runtime defaults so tests are host-independent (CPU/float32)."""
    with runtime.use(device="cpu", dtype="float32"):
        yield


# ---------------------------------------------------------------------------
# Local toy problems
# ---------------------------------------------------------------------------
def _ricker(nt: int, dt: float, f0: float = 15.0, t0: float = 0.03):
    """Ricker wavelet ``(nt,)`` float64."""
    t = np.arange(nt) * dt - t0
    a = (np.pi * f0) ** 2
    return (1.0 - 2.0 * a * t**2) * np.exp(-a * t**2)


def _toy_vp(nz: int = 40, nx: int = 50) -> np.ndarray:
    vp = np.full((nz, nx), 1500.0, dtype=np.float32)
    vp[15:] = 2000.0
    vp[30:] = 2500.0
    return vp


def _toy_geometry(nsrc: int = 2, nrec: int = 25):
    src = np.stack([np.full(nsrc, 10.0), np.array([150.0, 350.0])[:nsrc]], 1)
    rec = np.stack([np.full(nrec, 10.0), np.arange(nrec) * 20.0], axis=1)
    return src, rec


def _toy_problem(fields=("vp",), nsrc=2, nrec=25, nt=100, dt=0.001, **acq_kwargs):
    """(ModelSpace, Acquisition, model tensor) for the tiny 2-D problem."""
    nz, nx = 40, 50
    space = ModelSpace(n=(nz, nx), d=(10.0, 10.0), fields=list(fields))
    src, rec = _toy_geometry(nsrc, nrec)
    wavelet = np.tile(_ricker(nt, dt), (nsrc, 1))
    acq = Acquisition(
        src_coord=src, rec_coord=rec, nt=nt, dt=dt, wavelet=wavelet, **acq_kwargs
    )
    vp = _toy_vp(nz, nx)
    rows = {"vp": vp, "vs": vp / 2.0, "ro": np.full_like(vp, 2000.0)}
    m = torch.tensor(np.stack([rows[f] for f in fields]), dtype=torch.float32)
    return space, acq, m


def _mini_problem(fields=("vp", "vs", "ro"), nsrc=1, nt=80, dt=0.001, **acq_kwargs):
    """A smaller 24 x 30 problem for the fast physics tests."""
    nz, nx = 24, 30
    space = ModelSpace(n=(nz, nx), d=(10.0, 10.0), fields=list(fields))
    src = np.stack([np.full(nsrc, 60.0), np.array([140.0, 200.0])[:nsrc]], 1)
    rec = np.stack([np.full(8, 20.0), 20.0 + np.arange(8) * 30.0], 1)
    wavelet = np.tile(_ricker(nt, dt), (nsrc, 1))
    acq = Acquisition(
        src_coord=src, rec_coord=rec, nt=nt, dt=dt, wavelet=wavelet, **acq_kwargs
    )
    vp = np.full((nz, nx), 1500.0, dtype=np.float32)
    rows = {"vp": vp, "vs": vp / 2.0, "ro": np.full_like(vp, 2000.0)}
    m = torch.tensor(np.stack([rows[f] for f in fields]), dtype=torch.float32)
    return space, acq, m


# ---------------------------------------------------------------------------
# Construction and validation (conftest toy fixtures)
# ---------------------------------------------------------------------------
def test_construction_scalar(toy_model_space, toy_acquisition):
    op = ScalarPropagator(toy_model_space, toy_acquisition)
    assert op.domain is toy_model_space
    assert op.acquisition is toy_acquisition
    assert op.range == toy_acquisition.data_space
    assert op.linearity == "nonlinear"
    assert op.batch_dim == 1


def test_option_defaults_frozen(toy_model_space, toy_acquisition):
    """Numeric-affecting option defaults are frozen (regression gate)."""
    op = ScalarPropagator(toy_model_space, toy_acquisition)
    assert op.npml == 20
    assert op.free_surface is True
    assert op.accuracy == 4
    assert op.grad_interval == 4
    assert op.f0 == 10.0
    assert op.python_backend is False
    assert op.storage_mode == "device"
    assert op.storage_path == "."
    assert op.storage_compression is False
    assert op.pml_width == [0, 20, 20, 20]  # free surface: no top PML
    assert op.nsrc_per_batch == 1  # CPU: tasks_parallel default


def test_no_free_surface_pml(toy_model_space, toy_acquisition):
    op = ScalarPropagator(toy_model_space, toy_acquisition, free_surface=False, npml=10)
    assert op.pml_width == [10, 10, 10, 10]


def test_field_requirements(toy_acquisition):
    two_field = ModelSpace(n=(20, 30), d=(10.0, 10.0), fields=["vp", "ro"])
    with pytest.raises(ValueError, match="fields"):
        ScalarPropagator(two_field, toy_acquisition)
    vp_only = ModelSpace(n=(20, 30), d=(10.0, 10.0), fields=["vp"])
    with pytest.raises(ValueError, match="fields"):
        AcousticPropagator(vp_only, toy_acquisition)
    with pytest.raises(ValueError, match="fields"):
        ElasticPropagator(vp_only, toy_acquisition)
    with pytest.raises(ValueError, match="fields"):
        ScalarBornPropagator(two_field, toy_acquisition)


def test_scalar_requires_pressure_components(toy_model_space, toy_acquisition):
    acq = toy_acquisition.replace(rec_comp=("vx",))
    with pytest.raises(ValueError, match="pr"):
        ScalarPropagator(toy_model_space, acq)
    acq = toy_acquisition.replace(src_comp="fz")
    with pytest.raises(ValueError, match="pr"):
        ScalarPropagator(toy_model_space, acq)


def test_moment_tensor_requires_elastic():
    space, acq, _ = _toy_problem(fields=("vp", "ro"))
    acq = acq.replace(src_comp="mt", moment_tensor=np.eye(3))
    with pytest.raises(ValueError, match="mt"):
        AcousticPropagator(space, acq)


def test_source_outside_model_raises(toy_model_space, toy_acquisition):
    src = toy_acquisition.src_coord.copy()
    src[0, 1] = 1e4  # x far outside the 30 * 10 m grid
    acq = toy_acquisition.replace(src_coord=src)
    with pytest.raises(ValueError, match="outside"):
        ScalarPropagator(toy_model_space, acq)


def test_dimension_mismatch_raises(toy_acquisition):
    space3d = ModelSpace(n=(10, 12, 14), d=(10.0, 10.0, 10.0), fields=["vp"])
    with pytest.raises(ValueError, match="-D"):
        ScalarPropagator(space3d, toy_acquisition)


def test_nsrc_per_rank_validated_on_any_device(toy_model_space, toy_acquisition):
    """Invalid nsrc_per_rank is rejected at construction, also on CPU."""
    for bad in (0, -2):
        with pytest.raises(ValueError, match="nsrc_per_rank"):
            ScalarPropagator(toy_model_space, toy_acquisition, nsrc_per_rank=bad)


# ---------------------------------------------------------------------------
# Forward: shapes, subsets, wavelet override, immutability
# ---------------------------------------------------------------------------
def test_forward_full_shape(toy_model_space, toy_acquisition, toy_layered_model):
    op = ScalarPropagator(toy_model_space, toy_acquisition)
    d = op(toy_layered_model.to("cpu"))
    acq = toy_acquisition
    assert tuple(d.shape) == (1, acq.nsrc, acq.nrec, acq.nt)
    assert torch.isfinite(d).all()
    assert d.abs().max() > 0.0


def test_forward_subset_matches_full(
    toy_model_space, toy_acquisition, toy_layered_model
):
    m = toy_layered_model.to("cpu")
    op = ScalarPropagator(toy_model_space, toy_acquisition)
    d_full = op(m)
    d_sub = op(m, shot_idxs=[0, 2])
    assert tuple(d_sub.shape) == (1, 2, toy_acquisition.nrec, toy_acquisition.nt)
    assert torch.equal(d_sub, d_full[:, [0, 2]])
    # slice selection is accepted too
    d_slice = op(m, shot_idxs=slice(1, 3))
    assert torch.equal(d_slice, d_full[:, 1:3])


def test_shot_idxs_ndarray_and_tensor(
    toy_model_space, toy_acquisition, toy_layered_model
):
    """shot_idxs accepts ndarray/tensor selections and is keyword-only."""
    m = toy_layered_model.to("cpu")
    op = ScalarPropagator(toy_model_space, toy_acquisition)
    d_full = op(m)
    d_np = op(m, shot_idxs=np.array([0, 2]))
    d_pt = op(m, shot_idxs=torch.tensor([0, 2]))
    assert torch.equal(d_np, d_full[:, [0, 2]])
    assert torch.equal(d_pt, d_full[:, [0, 2]])
    # positional shot selection is rejected (keyword-only contract)
    with pytest.raises(TypeError):
        op(m, [0, 2])


def test_wavelet_override_changes_output(
    toy_model_space, toy_acquisition, toy_layered_model
):
    m = toy_layered_model.to("cpu")
    op = ScalarPropagator(toy_model_space, toy_acquisition)
    d_default = op(m)
    # Same wavelet passed explicitly reproduces the default output
    d_same = op(m, wavelet=np.asarray(toy_acquisition.wavelet))
    assert torch.equal(d_same, d_default)
    # A shifted spike produces different data
    w = np.zeros(toy_acquisition.nt)
    w[20] = 1.0
    d_shifted = op(m, wavelet=w)
    assert d_shifted.shape == d_default.shape
    assert not torch.allclose(d_shifted, d_default)


def test_forward_requires_some_wavelet(
    toy_model_space, toy_acquisition, toy_layered_model
):
    acq = toy_acquisition.replace(wavelet=None)
    op = ScalarPropagator(toy_model_space, acq)  # construction is fine
    with pytest.raises(ValueError, match="wavelet"):
        op(toy_layered_model.to("cpu"))
    w = np.zeros(acq.nt)
    w[8] = 1.0
    d = op(toy_layered_model.to("cpu"), wavelet=w)
    assert torch.isfinite(d).all()


def test_wavelet_wrong_nt_raises(toy_model_space, toy_acquisition, toy_layered_model):
    m = toy_layered_model.to("cpu")
    op = ScalarPropagator(toy_model_space, toy_acquisition)
    nt, nsrc = toy_acquisition.nt, toy_acquisition.nsrc
    with pytest.raises(ValueError, match="wavelet"):
        op(m, wavelet=np.zeros(nt + 3))  # 1-D, wrong length
    with pytest.raises(ValueError, match="wavelet"):
        op(m, wavelet=np.zeros((nsrc, nt - 1)))  # 2-D, wrong nt


def test_acquisition_never_mutated(toy_model_space, toy_acquisition, toy_layered_model):
    acq = toy_acquisition
    wav_before = np.array(acq.wavelet)
    src_before = np.array(acq.src_coord)
    op = ScalarPropagator(toy_model_space, acq)
    w = np.zeros(acq.nt)
    w[20] = 1.0
    op(toy_layered_model.to("cpu"), wavelet=w)
    assert op.acquisition is acq
    np.testing.assert_array_equal(acq.wavelet, wav_before)
    np.testing.assert_array_equal(acq.src_coord, src_before)
    assert not acq.wavelet.flags.writeable  # still frozen


def test_rec_mask_not_applied(
    toy_model_space, toy_acquisition, toy_irregular_acquisition, toy_layered_model
):
    """The propagator ignores rec_mask; masking is Problem's job."""
    m = toy_layered_model.to("cpu")
    d_dense = ScalarPropagator(toy_model_space, toy_acquisition)(m)
    d_masked = ScalarPropagator(toy_model_space, toy_irregular_acquisition)(m)
    assert torch.equal(d_dense, d_masked)


# ---------------------------------------------------------------------------
# simulate: no-tape guarantee and batching equivalence
# ---------------------------------------------------------------------------
def test_simulate_no_tape(toy_model_space, toy_acquisition, toy_layered_model):
    m = toy_layered_model.to("cpu").clone().requires_grad_(True)
    op = ScalarPropagator(toy_model_space, toy_acquisition)
    d = op.simulate(m)
    assert d.grad_fn is None
    assert d.requires_grad is False
    assert tuple(d.shape) == tuple(toy_acquisition.data_space.shape)
    # matches the differentiable path exactly
    assert torch.equal(d, op(m).detach())


def test_simulate_batching_equivalence(
    toy_model_space, toy_acquisition, toy_layered_model
):
    m = toy_layered_model.to("cpu")
    op = ScalarPropagator(toy_model_space, toy_acquisition)
    d_default = op.simulate(m)  # nsrc_per_batch=1 (CPU default)
    d_chunk2 = op.simulate(m, nsrc_per_batch=2)
    d_onepass = op.simulate(m, nsrc_per_batch=toy_acquisition.nsrc)
    assert torch.equal(d_default, d_chunk2)
    assert torch.equal(d_default, d_onepass)
    d_sub = op.simulate(m, shot_idxs=[1], nsrc_per_batch=1)
    assert tuple(d_sub.shape) == (1, 1, toy_acquisition.nrec, toy_acquisition.nt)
    assert torch.equal(d_sub, d_default[:, [1]])
    with pytest.raises(ValueError, match="nsrc_per_batch"):
        op.simulate(m, nsrc_per_batch=0)


def test_forward_builds_tape(toy_model_space, toy_acquisition, toy_layered_model):
    m = toy_layered_model.to("cpu").clone().requires_grad_(True)
    op = ScalarPropagator(toy_model_space, toy_acquisition)
    d = op(m)
    assert d.grad_fn is not None


# ---------------------------------------------------------------------------
# Gradient smoke tests (value_and_grad-style)
# ---------------------------------------------------------------------------
@pytest.mark.slow
def test_gradient_smoke_scalar():
    space, acq, m = _toy_problem()
    m = m.clone().requires_grad_(True)
    op = ScalarPropagator(space, acq)
    d = op(m)
    j = (d**2).sum()
    j.backward()
    assert m.grad is not None
    assert m.grad.shape == m.shape
    assert torch.isfinite(m.grad).all()
    assert m.grad.abs().max() > 0.0


@pytest.mark.slow
def test_gradient_flows_to_wavelet_override():
    """Differentiable source estimation hook (wavelet override)."""
    space, acq, m = _toy_problem()
    op = ScalarPropagator(space, acq)
    w = torch.tensor(
        np.tile(_ricker(acq.nt, acq.dt), (acq.nsrc, 1)),
        dtype=torch.float32,
        requires_grad=True,
    )
    d = op(m, wavelet=w)
    (d**2).sum().backward()
    assert w.grad is not None
    assert torch.isfinite(w.grad).all()
    assert w.grad.abs().max() > 0.0


def test_scalar_born_gradient():
    """Born gradient w.r.t. the scattering perturbation exists."""
    space, acq, _ = _mini_problem(fields=("vp",), nsrc=1)
    op = ScalarBornPropagator(space, acq)
    v0 = torch.full((1, 24, 30), 1500.0)
    dm = torch.zeros((1, 24, 30))
    dm[0, 10:14, 12:16] = 100.0
    dm = dm.requires_grad_(True)
    d = op(dm, v=v0)
    (d**2).sum().backward()
    assert dm.grad is not None
    assert torch.isfinite(dm.grad).all()
    assert dm.grad.abs().max() > 0.0


# ---------------------------------------------------------------------------
# Acoustic / elastic / Born physics
# ---------------------------------------------------------------------------
@pytest.mark.slow
def test_acoustic_forward():
    space, acq, m = _toy_problem(fields=("vp", "ro"))
    op = AcousticPropagator(space, acq)
    d = op(m)
    assert tuple(d.shape) == (1, acq.nsrc, acq.nrec, acq.nt)
    assert torch.isfinite(d).all()
    assert d.abs().max() > 0.0


@pytest.mark.slow
def test_elastic_forward_multicomponent():
    space, acq, m = _toy_problem(
        fields=("vp", "vs", "ro"), src_comp="fz", rec_comp=("vx", "vz")
    )
    op = ElasticPropagator(space, acq)
    d = op(m)
    assert tuple(d.shape) == (2, acq.nsrc, acq.nrec, acq.nt)
    assert torch.isfinite(d).all()
    # components follow acquisition.rec_comp order and differ
    assert acq.rec_comp == ("vx", "vz")
    assert not torch.equal(d[0], d[1])


@pytest.mark.slow
def test_elastic_moment_tensor_source():
    """Isotropic moment tensor: in 2-D the Mzz and Mxx dipoles radiate."""
    mt = np.diag([1e6, 1e6, 1e6])
    space, acq, m = _toy_problem(
        fields=("vp", "vs", "ro"),
        src_comp="mt",
        rec_comp=("vx", "vz"),
        moment_tensor=mt,
    )
    op = ElasticPropagator(space, acq)
    d = op(m)
    assert tuple(d.shape) == (2, acq.nsrc, acq.nrec, acq.nt)
    assert torch.isfinite(d).all()
    assert d.abs().max() > 0.0


def test_asymmetric_moment_tensor_rejected():
    mt = np.array([[1e6, 2e5, 0.0], [0.0, 1e6, 0.0], [0.0, 0.0, 1e6]])
    space, acq, _ = _toy_problem(
        fields=("vp", "vs", "ro"),
        src_comp="mt",
        rec_comp=("vx", "vz"),
        moment_tensor=mt,
    )
    with pytest.raises(ValueError, match="symmetric"):
        ElasticPropagator(space, acq)


@pytest.mark.slow
def test_scalar_born_forward():
    """Reference Born path: (background, perturbation) contract kept."""
    space, acq, _ = _toy_problem()
    op = ScalarBornPropagator(space, acq)
    v0 = torch.full((1, 40, 50), 1500.0)  # background
    dm = torch.zeros((1, 40, 50))  # scattering perturbation
    dm[0, 18:22, 23:27] = 100.0
    d = op(dm, v=v0)
    assert tuple(d.shape) == (1, acq.nsrc, acq.nrec, acq.nt)
    assert torch.isfinite(d).all()
    assert d.abs().max() > 0.0
    # the background is mandatory
    with pytest.raises(ValueError, match=r"[Bb]ackground"):
        op(dm)


# ---------------------------------------------------------------------------
# 2-D moment-tensor source physics
# ---------------------------------------------------------------------------
def _mt_forward_2d(mt):
    space, acq, m = _mini_problem(
        src_comp="mt", rec_comp=("vx", "vz"), moment_tensor=mt
    )
    return ElasticPropagator(space, acq)(m)


@pytest.mark.parametrize(
    "name,mt",
    [
        ("Mzz", np.diag([1e6, 0.0, 0.0])),
        ("Mxx", np.diag([0.0, 0.0, 1e6])),
        ("Mzx", np.array([[0.0, 0.0, 1e6], [0.0, 0.0, 0.0], [1e6, 0.0, 0.0]])),
    ],
)
def test_mt_2d_single_components_radiate(name, mt):
    """Each in-plane component injects energy in 2-D (Mzz used to crash,
    Mxx used to be silently dropped)."""
    d = _mt_forward_2d(mt)
    assert torch.isfinite(d).all()
    assert d.abs().max() > 0.0, f"{name} produced no data"


def test_mt_2d_out_of_plane_only_rejected():
    """A 2-D moment tensor with no in-plane component cannot radiate."""
    space, acq, _ = _mini_problem(
        src_comp="mt",
        rec_comp=("vx", "vz"),
        moment_tensor=np.diag([0.0, 1e6, 0.0]),  # Myy only
    )
    with pytest.raises(ValueError, match="in-plane"):
        ElasticPropagator(space, acq)


def test_mt_2d_explosion_mirror_symmetry():
    """Physical sanity: an Mzz dipole above a mirror-symmetric spread
    produces mirror-symmetric vz data (the dipole's x-center sits exactly
    on the source node; vx symmetry is broken by the staggered grid, so
    only its presence is checked)."""
    nz, nx, nt, dt = 40, 50, 100, 0.001
    space = ModelSpace(n=(nz, nx), d=(10.0, 10.0), fields=["vp", "vs", "ro"])
    src = np.array([[200.0, 240.0]])
    offs = np.array([-80.0, -60.0, -40.0, -20.0, 20.0, 40.0, 60.0, 80.0])
    rec = np.stack([np.full(8, 100.0), 240.0 + offs], 1)
    w = np.tile(_ricker(nt, dt), (1, 1))
    acq = Acquisition(
        src_coord=src,
        rec_coord=rec,
        nt=nt,
        dt=dt,
        wavelet=w,
        src_comp="mt",
        rec_comp=("vx", "vz"),
        moment_tensor=np.diag([1e6, 0.0, 0.0]),
    )
    vp = np.full((nz, nx), 1500.0, dtype=np.float32)
    m = torch.tensor(np.stack([vp, vp / 2.0, np.full_like(vp, 2000.0)]))
    d = ElasticPropagator(space, acq, free_surface=False)(m)
    vx, vz = d[0, 0], d[1, 0]  # (nrec, nt)
    assert vz.abs().max() > 0.0
    assert vx.abs().max() > 0.0
    mirrored = vz[[7, 6, 5, 4]]
    scale = vz.abs().max()
    assert torch.allclose(vz[:4], mirrored, atol=1e-6 * float(scale))


def test_mt_3d_forward_smoke():
    """3-D moment-tensor quadrupole build and forward run."""
    nz, ny, nx, nt, dt = 10, 8, 12, 40, 0.001
    space = ModelSpace(n=(nz, ny, nx), d=(10.0, 10.0, 10.0), fields=["vp", "vs", "ro"])
    src = np.array([[40.0, 30.0, 50.0]])
    rec = np.stack([np.full(6, 10.0), np.full(6, 30.0), 10.0 + np.arange(6) * 15.0], 1)
    w = np.tile(_ricker(nt, dt), (1, 1))
    M = 1e6 * np.array([[1.0, 0.2, 0.3], [0.2, 1.1, 0.4], [0.3, 0.4, 1.2]])
    acq = Acquisition(
        src_coord=src,
        rec_coord=rec,
        nt=nt,
        dt=dt,
        wavelet=w,
        src_comp="mt",
        rec_comp=("vx", "vy", "vz"),
        moment_tensor=M,
    )
    vp = np.full((nz, ny, nx), 1500.0, dtype=np.float32)
    m = torch.tensor(np.stack([vp, vp / 2.0, np.full_like(vp, 2000.0)]))
    d = ElasticPropagator(space, acq, npml=10)(m)
    assert tuple(d.shape) == (3, 1, 6, nt)
    assert torch.isfinite(d).all()
    assert d.abs().max() > 0.0


def test_scalar_3d_forward_shape():
    """3-D scalar construction and forward shape."""
    nz, ny, nx, nt, dt = 10, 8, 12, 40, 0.001
    space = ModelSpace(n=(nz, ny, nx), d=(10.0, 10.0, 10.0), fields=["vp"])
    src = np.array([[40.0, 30.0, 50.0]])
    rec = np.stack([np.full(6, 10.0), np.full(6, 30.0), 10.0 + np.arange(6) * 15.0], 1)
    w = np.tile(_ricker(nt, dt), (1, 1))
    acq = Acquisition(src_coord=src, rec_coord=rec, nt=nt, dt=dt, wavelet=w)
    m = torch.full((1, nz, ny, nx), 1500.0)
    d = ScalarPropagator(space, acq, npml=10)(m)
    assert tuple(d.shape) == (1, 1, 6, nt)
    assert torch.isfinite(d).all()
    assert d.abs().max() > 0.0


# ---------------------------------------------------------------------------
# DAS (fiber-cable-attached) propagation
# ---------------------------------------------------------------------------
def _das_acquisition(nt=64, dt=0.002):
    from swit.physics.fibercable.geometry import FiberCableGeometry

    traj = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 400.0]])
    cable = FiberCableGeometry(
        traj, chann_len=10.0, chann_num=20, gauge_len=10.0, order="zyx"
    )
    src = np.array([[10.0, 150.0]])
    wavelet = np.zeros(nt)
    wavelet[4] = 1.0
    acq = Acquisition(
        src_coord=src,
        rec_coord=cable.query_rec_loc(),
        nt=nt,
        dt=dt,
        wavelet=wavelet,
        src_comp="fz",
        rec_comp=("vz", "vx"),
        fiber_cable=cable,
    )
    return cable, acq


def test_das_attached_propagator():
    """A fiber-cable acquisition switches the range to das_space and the
    forward output to DAS channels."""
    cable, acq = _das_acquisition()
    space = ModelSpace(n=(20, 60), d=(10.0, 10.0), fields=["vp", "vs", "ro"])
    vp = np.full((20, 60), 1500.0, dtype=np.float32)
    m = torch.tensor(np.stack([vp, vp / 2.0, np.full_like(vp, 2000.0)]))
    op = ElasticPropagator(space, acq)
    assert op.range == acq.das_space
    d = op(m)
    assert tuple(d.shape) == (1, acq.nsrc, cable.nchann, acq.nt)
    assert torch.isfinite(d).all()
    assert d.abs().max() > 0.0


def test_das_scalar_not_implemented():
    """Scalar physics cannot drive a DAS cable (needs velocity comps)."""
    _, acq = _das_acquisition()
    acq = acq.replace(src_comp="pr", rec_comp=("pr",))
    space = ModelSpace(n=(20, 60), d=(10.0, 10.0), fields=["vp"])
    with pytest.raises(NotImplementedError, match=r"[Ff]iber"):
        ScalarPropagator(space, acq)


# ---------------------------------------------------------------------------
# CPU task parallelism
# ---------------------------------------------------------------------------
def test_tasks_parallel_equivalence():
    """The CPU thread pool (tasks_parallel=2) reproduces the sequential
    result bitwise (per-shot deepwave calls are independent)."""
    space, acq, m = _mini_problem(nsrc=2, src_comp="fz", rec_comp=("vx", "vz"))
    d_seq = ElasticPropagator(space, acq)(m)
    d_par = ElasticPropagator(space, acq, tasks_parallel=2)(m)
    assert torch.equal(d_seq, d_par)


# ---------------------------------------------------------------------------
# Golden-baseline regression (frozen-numerics gate)
# ---------------------------------------------------------------------------
def _golden_problem():
    """The frozen scalar problem behind the committed golden baseline.

    Everything here is deterministic (no RNG): a two-layer 24 x 30 model,
    two shots, ten receivers, a 15 Hz Ricker wavelet, float64 on CPU.
    """
    nz, nx, nt, dt = 24, 30, 80, 0.001
    space = ModelSpace(n=(nz, nx), d=(10.0, 10.0), fields=["vp"])
    src = np.stack([np.full(2, 20.0), np.array([80.0, 200.0])], 1)
    rec = np.stack([np.full(10, 10.0), 10.0 + np.arange(10) * 28.0], 1)
    wavelet = np.tile(_ricker(nt, dt), (2, 1))
    acq = Acquisition(src_coord=src, rec_coord=rec, nt=nt, dt=dt, wavelet=wavelet)
    vp = np.full((nz, nx), 1500.0)
    vp[12:] = 2100.0
    m = torch.tensor(vp[None], dtype=torch.float64)
    return space, acq, m


def _write_golden(path=_GOLDEN_PATH):
    """Regenerate the golden baseline (only after an approved numerics
    change). From the repo root::

        python -c "import runpy; g = runpy.run_path(
            'tests/physics/test_deepwave.py'); g['_write_golden']()"

    then commit the refreshed ``.npz``.
    """
    with runtime.use(device="cpu", dtype="float64"):
        space, acq, m = _golden_problem()
        d = ScalarPropagator(space, acq)(m)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, d=d.detach().cpu().numpy())


def test_scalar_golden_baseline():
    """v2 scalar synthetics match the committed golden baseline.

    The baseline in ``tests/physics/data/deepwave_scalar_golden.npz`` was
    generated by :func:`_write_golden` (float64, CPU) — see its docstring
    for the regeneration recipe. Tolerances allow for cross-platform CPU
    arithmetic differences only.
    """
    assert _GOLDEN_PATH.is_file(), (
        f"missing golden baseline {_GOLDEN_PATH}; regenerate via "
        "_write_golden() (see its docstring)"
    )
    golden = np.load(_GOLDEN_PATH)["d"]
    with runtime.use(device="cpu", dtype="float64"):
        space, acq, m = _golden_problem()
        d = ScalarPropagator(space, acq)(m).detach().cpu().numpy()
    assert d.shape == golden.shape == (1, 2, 10, 80)
    scale = np.abs(golden).max()
    assert scale > 0.0
    np.testing.assert_allclose(d, golden, rtol=1e-4, atol=1e-8 * scale)


def test_staggered_receivers_on_grid_nodes_snap_to_consecutive_nodes():
    """Node-aligned vx receivers must not collapse pairwise (half-cell tie-break)."""
    space, acq, _ = _toy_problem(
        fields=("vp", "vs", "ro"), src_comp="fz", rec_comp=("vx", "vz")
    )
    rec = np.stack([np.full(6, 20.0), 100.0 + np.arange(6) * 10.0], axis=1)
    acq = acq.replace(rec_coord=rec)  # x on nodes: 100, 110, ..., 150
    op = ElasticPropagator(space, acq)
    ix = op.rec_loc["vx"][0, :, 1].cpu().numpy()
    assert np.array_equal(np.diff(ix), np.ones(5, dtype=ix.dtype)), ix
    assert len(set(ix.tolist())) == 6


# ---------------------------------------------------------------------------
# Elastic free surface (vacuum formulation)
# ---------------------------------------------------------------------------
def _rayleigh_pick(free_surface: bool) -> tuple[np.ndarray, float]:
    """Picked surface-wave phase velocities over a homogeneous half-space.

    ``vp/vs = 2`` (Poisson's ratio 1/3): the exact Rayleigh velocity is
    ``0.9325 vs``. Returns the picked curve and the peak amplitude.
    """
    from swit.problem.preprocessors import DispersionExtractor

    nz, nx, dh = 30, 100, 2.0
    vs, vp, ro = 200.0, 400.0, 1760.0
    nt, dt, f0 = 1400, 0.001, 10.0
    space = ModelSpace(n=(nz, nx), d=(dh, dh), fields=["vp", "vs", "ro"])
    m = torch.tensor(
        np.stack([np.full((nz, nx), vp), np.full((nz, nx), vs), np.full((nz, nx), ro)]),
        dtype=torch.float32,
    )
    rec_x = 30.0 + 4.0 * np.arange(36)  # 30-170 m, inside the side PMLs
    acq = Acquisition(
        src_coord=np.array([[0.0, 24.0]]),  # on the free surface
        rec_coord=np.stack([np.zeros_like(rec_x), rec_x], axis=1),
        nt=nt,
        dt=dt,
        wavelet=_ricker(nt, dt, f0=f0, t0=0.12),
        src_comp="fz",
        rec_comp=("vz",),
    )
    op = ElasticPropagator(space, acq, npml=10, f0=f0, free_surface=free_surface)
    d = op.simulate(m)
    ext = DispersionExtractor.from_acquisition(
        acq,
        fmin=7.0,
        fmax=15.0,
        vmin=150.0,
        vmax=250.0,
        dv=0.5,
        dist_min=10.0,
        dist_max=150.0,
    )
    return ext(d)[0].numpy(), float(d.abs().max())


@pytest.mark.slow
def test_elastic_free_surface_carries_a_rayleigh_wave():
    """Vacuum padding gives a traction-free top: the dominant surface
    arrival travels at the Rayleigh velocity, not at ``vs``; a zero-width
    PML alone (``free_surface=False`` here puts a PML there instead) does
    not, and the free surface makes the surface motion far stronger."""
    c_free, amp_free = _rayleigh_pick(free_surface=True)
    c_pml, amp_pml = _rayleigh_pick(free_surface=False)
    c_rayleigh = 0.9325 * 200.0
    assert np.all(np.abs(c_free - c_rayleigh) < 0.03 * c_rayleigh), c_free
    # without a free surface there is no Rayleigh wave to pick
    assert np.mean(np.abs(c_pml - c_rayleigh)) > 0.03 * c_rayleigh
    assert amp_free > 1.5 * amp_pml  # free-surface doubling vs an absorbing top


def test_elastic_free_surface_shifts_indices_by_the_vacuum_rows():
    space, acq, m = _mini_problem(src_comp="fz", rec_comp=("vz",))
    op = ElasticPropagator(space, acq, accuracy=4)
    assert op.n_air == 2 and op.padded_shape == (26, 30)
    assert op.index_origin[0] == pytest.approx(space.oz - 2 * space.dz)
    # a receiver at the model top lands on the first *solid* row
    z_idx = op.rec_loc["vy"][0, :, 0]  # 2-D: vz is recorded on deepwave's y grid
    assert torch.all(z_idx == 2 + int(np.floor(20.0 / 10.0 - 0.5 + 0.5)))
    rigid = ElasticPropagator(space, acq, free_surface=False)
    assert rigid.n_air == 0 and rigid.padded_shape == (24, 30)
    acoustic = AcousticPropagator(*_mini_problem(fields=("vp", "ro"))[:2])
    assert acoustic.n_air == 0
    d = op(m)
    assert torch.isfinite(d).all() and d.abs().max() > 0
