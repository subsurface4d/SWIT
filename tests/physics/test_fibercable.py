"""Tests for the fiber-cable DAS backend.

Covers the torch-free :class:`FiberCableGeometry` layout machinery, the
``nchann`` duck-typed contract consumed by ``Acquisition.das_space``, and
the :class:`FiberCable` sensing operator: space wiring
(``data_space -> das_space``), linearity (the strain/strain-rate map is
projection + differencing + cumsum/diff, all linear), dot-product tests
for every component combination, analytic straight-fiber checks, and a
curved-trajectory golden regression pinning the layout numerics.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from swit.core import runtime
from swit.core.acquisition import Acquisition
from swit.physics.fibercable.cable import FiberCable
from swit.physics.fibercable.geometry import FiberCableGeometry

DATA_DIR = Path(__file__).parent / "data"


@pytest.fixture(autouse=True)
def _cpu_float32_runtime():
    """Pin runtime defaults so tests never touch a GPU."""
    with runtime.use(device="cpu", dtype="float32"):
        yield


# ---------------------------------------------------------------------------
# Builders
# ---------------------------------------------------------------------------
def make_cable_2d(chann_len=10.0, chann_num=40, gauge_len=10.0):
    """Horizontal 2-D fiber along x at z=0 (rows are [z, y, x])."""
    traj = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 500.0]])
    return FiberCableGeometry(
        traj,
        chann_len=chann_len,
        chann_num=chann_num,
        gauge_len=gauge_len,
        order="zyx",
    )


def make_cable_3d():
    """Diagonal 3-D fiber (rows are [z, y, x])."""
    traj = np.array([[0.0, 0.0, 0.0], [200.0, 200.0, 200.0]])
    return FiberCableGeometry(
        traj,
        chann_len=5.0,
        chann_num=20,
        gauge_len=10.0,
        order="zyx",
    )


def make_acquisition(cable, nsrc=3, nt=64, dt=0.002):
    """Acquisition whose receivers are the fiber's sampling points."""
    sdim = cable.ndim
    src = np.zeros((nsrc, sdim))
    src[:, 0] = 10.0  # z
    src[:, -1] = 50.0 + 100.0 * np.arange(nsrc)  # x
    wavelet = np.zeros(nt)
    wavelet[4] = 1.0
    rec_comp = ("vz", "vx") if sdim == 2 else ("vz", "vy", "vx")
    return Acquisition(
        src_coord=src,
        rec_coord=cable.query_rec_loc(),
        nt=nt,
        dt=dt,
        wavelet=wavelet,
        src_comp="fz",
        rec_comp=rec_comp,
        fiber_cable=cable,
    )


# ---------------------------------------------------------------------------
# Geometry construction (torch-free layout machinery)
# ---------------------------------------------------------------------------
def test_geometry_construction_2d():
    cable = make_cable_2d()
    assert cable.ndim == 2
    assert cable.nchann == 40
    assert cable.chann_num == 40

    rec = cable.query_rec_loc()  # (nrec_unique, 2), columns (z, x)
    tan = cable.query_directionality()  # (2 * nchann, 2), columns (tz, tx)
    lut = cable.query_lookup_table()  # (2 * nchann,)

    assert rec.ndim == 2 and rec.shape[1] == 2
    assert tan.shape == (2 * cable.nchann, 2)
    assert lut.shape == (2 * cable.nchann,)
    assert lut.max() < rec.shape[0]

    # Horizontal fiber at z=0: sampling points on the surface, tangent +x
    np.testing.assert_allclose(rec[:, 0], 0.0, atol=1e-6)
    np.testing.assert_allclose(tan[:, 0], 0.0, atol=1e-6)  # tz
    np.testing.assert_allclose(tan[:, 1], 1.0, atol=1e-6)  # tx

    # Layout QC: channel spacing and gauge length honored
    assert cable.dist_cha_err < 1e-3 * cable.chann_len
    assert cable.dis_gauge_err < 1e-3 * cable.gauge_len
    np.testing.assert_allclose(
        np.diff(cable.traj_cha[:, 0]), cable.chann_len, atol=1e-3
    )


def test_geometry_construction_3d():
    cable = make_cable_3d()
    assert cable.ndim == 3
    assert cable.query_rec_loc().shape[1] == 3
    assert cable.query_directionality().shape == (2 * cable.nchann, 3)
    # Diagonal fiber: tangent is the normalized (1,1,1)/sqrt(3) direction
    tan = cable.query_directionality()
    np.testing.assert_allclose(tan, 1.0 / np.sqrt(3.0), atol=1e-3)


def test_geometry_2col_trajectory_matches_3col():
    """A (npts, 2) trajectory is padded with zero y and matches 3-col."""
    traj2 = np.array([[0.0, 0.0], [0.0, 500.0]])  # [z, x]
    cable2 = FiberCableGeometry(traj2, 10.0, 40, 10.0, order="zyx")
    cable3 = make_cable_2d()
    assert cable2.ndim == 2
    np.testing.assert_array_equal(cable2.query_rec_loc(), cable3.query_rec_loc())
    np.testing.assert_array_equal(
        cable2.query_directionality(), cable3.query_directionality()
    )
    np.testing.assert_array_equal(
        cable2.query_lookup_table(), cable3.query_lookup_table()
    )


def test_geometry_xyz_order_matches_zyx_column_swapped():
    """order='xyz' produces the same layout with swapped columns."""
    traj_zyx = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 500.0]])  # [z, y, x]
    traj_xyz = np.array([[0.0, 0.0, 0.0], [500.0, 0.0, 0.0]])  # [x, y, z]
    c_zyx = FiberCableGeometry(traj_zyx, 10.0, 40, 10.0, order="zyx")
    c_xyz = FiberCableGeometry(traj_xyz, 10.0, 40, 10.0, order="xyz")
    assert c_xyz.order == "xyz"
    # 2-D queries: zyx returns [z, x], xyz returns [x, z]
    np.testing.assert_array_equal(c_xyz.query_rec_loc()[:, ::-1], c_zyx.query_rec_loc())
    np.testing.assert_array_equal(
        c_xyz.query_directionality()[:, ::-1], c_zyx.query_directionality()
    )
    np.testing.assert_array_equal(
        c_xyz.query_lookup_table(), c_zyx.query_lookup_table()
    )


def test_geometry_validation():
    traj = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 100.0]])
    with pytest.raises(ValueError):
        FiberCableGeometry(np.array([[0.0, 0.0, 0.0]]), 10, 10, 10)
    with pytest.raises(ValueError):  # duplicate points
        FiberCableGeometry(
            np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 9.0]]),
            1.0,
            2,
            1.0,
        )
    with pytest.raises(ValueError):  # invalid order token
        FiberCableGeometry(traj, 10.0, 5, 10.0, order="xzy")
    with pytest.raises(ValueError):  # first channel before half a gauge
        FiberCableGeometry(traj, 10.0, 5, 10.0, chann_beg=1.0)


def test_geometry_rejects_degenerate_parameters():
    traj = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 500.0]])
    with pytest.raises(ValueError, match="at least 2"):
        FiberCableGeometry(traj, 10.0, 1, 10.0)
    with pytest.raises(ValueError, match="integer"):
        FiberCableGeometry(traj, 10.0, 40.5, 10.0)
    with pytest.raises(ValueError, match="Gauge length"):
        FiberCableGeometry(traj, 10.0, 40, 0.0, chann_beg=5.0)
    with pytest.raises(ValueError, match="Channel length"):
        FiberCableGeometry(traj, 0.0, 40, 10.0)
    with pytest.raises(ValueError, match="Channel length"):
        FiberCableGeometry(traj, -10.0, 40, 10.0)


def test_geometry_auto_shrinks_channel_count():
    # 60 channels x 10 m overrun a 500 m cable: chann_num shrinks so the
    # last channel's positive gauge endpoint stays on the cable.
    cable = make_cable_2d(chann_num=60)
    assert cable.nchann == 48
    assert cable.chann_end <= cable.traj_len
    last_pos_end = (
        cable.chann_beg + (cable.nchann - 1) * cable.chann_len + cable.gauge_len / 2.0
    )
    assert last_pos_end <= cable.traj_len


def test_geometry_auto_shrink_with_wide_gauge():
    # gauge_len > chann_len used to crash with an IndexError during the
    # shrink; the clamp now keeps the last positive gauge endpoint on the
    # cable.
    cable = make_cable_2d(chann_num=60, gauge_len=60.0)
    assert cable.nchann == 45
    last_pos_end = (
        cable.chann_beg + (cable.nchann - 1) * cable.chann_len + cable.gauge_len / 2.0
    )
    assert last_pos_end <= cable.traj_len
    assert cable.dis_gauge_err < 1e-3 * cable.gauge_len


def test_geometry_auto_shrink_too_short_cable_raises():
    # Shrinking below 2 channels is an error, not a crash.
    traj = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 30.0]])
    with pytest.raises(ValueError, match="too short"):
        FiberCableGeometry(traj, 10.0, 5, 20.0, chann_beg=10.0)


def test_geometry_h5_roundtrip(tmp_path):
    h5py = pytest.importorskip("h5py")
    cable = make_cable_2d()
    path = tmp_path / "cable.h5"
    with h5py.File(path, "w") as f:
        cable.save_to_h5(f.create_group("fiber"))
    with h5py.File(path, "r") as f:
        back = FiberCableGeometry.load_from_h5(f["fiber"])
    assert back.nchann == cable.nchann
    assert back.order == cable.order
    np.testing.assert_allclose(back.query_rec_loc(), cable.query_rec_loc())
    np.testing.assert_allclose(
        back.query_directionality(), cable.query_directionality()
    )


# ---------------------------------------------------------------------------
# Curved-trajectory golden regression
# ---------------------------------------------------------------------------
def test_curved_trajectory_golden_regression():
    """Pin the layout numerics on a genuinely curved 3-D trajectory.

    The golden file ``data/fibercable_curved_golden.npz`` holds the
    layout (receiver locations, tangents, lookup table, channel centers,
    QC metadata) and the DAS response to a deterministic analytic input,
    all computed with the validated implementation. To regenerate after
    an intentional numerics change, rebuild the geometry/operator below
    and save the same keys (rec, tan, lut, trajcha, meta, input, das)
    with ``np.savez_compressed``.
    """
    gold = np.load(DATA_DIR / "fibercable_curved_golden.npz")

    traj = np.array(
        [[0.0, 0.0, 0.0], [0.0, 0.0, 150.0], [60.0, 0.0, 260.0], [60.0, 80.0, 380.0]]
    )  # zyx rows, two bends
    cable = FiberCableGeometry(
        traj, chann_len=10.0, chann_num=30, gauge_len=20.0, order="zyx"
    )

    nchann, ndim, cha_err, gauge_err, traj_len = gold["meta"]
    assert cable.nchann == int(nchann)
    assert cable.ndim == int(ndim)
    np.testing.assert_allclose(cable.traj_len, traj_len, rtol=1e-12)
    # Curvature makes the Euclidean QC errors nonzero; pin them.
    np.testing.assert_allclose(cable.dist_cha_err, cha_err, rtol=1e-10)
    np.testing.assert_allclose(cable.dis_gauge_err, gauge_err, rtol=1e-10)

    np.testing.assert_allclose(cable.query_rec_loc(), gold["rec"], rtol=0, atol=1e-10)
    np.testing.assert_allclose(
        cable.query_directionality(), gold["tan"], rtol=0, atol=1e-10
    )
    np.testing.assert_array_equal(cable.query_lookup_table(), gold["lut"])
    np.testing.assert_allclose(cable.traj_cha, gold["trajcha"], rtol=0, atol=1e-10)

    acq = make_acquisition(cable, nsrc=1, nt=24)
    R = FiberCable(acq)
    das = R(torch.as_tensor(gold["input"]))
    np.testing.assert_allclose(das.numpy(), gold["das"], rtol=1e-6, atol=1e-9)


# ---------------------------------------------------------------------------
# nchann contract with Acquisition.das_space
# ---------------------------------------------------------------------------
def test_nchann_contract_with_das_space():
    cable = make_cable_2d()
    acq = make_acquisition(cable, nsrc=3)

    das = acq.das_space
    assert das.shape == (1, 3, cable.nchann, acq.nt)
    assert das.components == ("das",)

    # data_space carries the fiber sampling points as receivers
    assert acq.data_space.shape == (2, 3, cable.query_rec_loc().shape[0], acq.nt)

    # Without a fiber, das_space must not exist
    bare = acq.replace(fiber_cable=None)
    with pytest.raises(AttributeError):
        _ = bare.das_space


# ---------------------------------------------------------------------------
# FiberCable operator: spaces, linearity, adjoint laws
# ---------------------------------------------------------------------------
def test_operator_space_flow():
    cable = make_cable_2d()
    acq = make_acquisition(cable, nsrc=3)
    R = FiberCable(acq)

    assert R.domain == acq.data_space
    assert R.range == acq.das_space
    assert R.linearity == "linear"

    d = acq.data_space.randn()
    das = R(d)
    assert das.shape == (1, 3, cable.nchann, acq.nt)
    assert torch.isfinite(das).all()


@pytest.mark.parametrize(
    ("m_comp", "d_comp"),
    [
        ("vel", "strain_rate"),
        ("vel", "strain"),
        ("disp", "strain"),
        ("disp", "strain_rate"),
    ],
)
def test_operator_dot_product_all_combinations(m_comp, d_comp):
    cable = make_cable_2d(chann_num=20)
    acq = make_acquisition(cable, nsrc=2, nt=48)
    R = FiberCable(acq, m_comp=m_comp, d_comp=d_comp)
    assert R.linearity == "linear"
    assert R.dot_product_test(seed=0)


def test_operator_dot_product_3d():
    cable = make_cable_3d()
    acq = make_acquisition(cable, nsrc=1, nt=48)
    R = FiberCable(acq)
    assert R.dot_product_test(seed=0)


# ---------------------------------------------------------------------------
# Physics sanity on a straight horizontal fiber
# ---------------------------------------------------------------------------
def test_straight_fiber_analytic_strain_rate():
    """On a straight x-fiber, das = (vx(x+) - vx(x-)) / gauge_len."""
    cable = make_cable_2d(chann_num=20)
    acq = make_acquisition(cable, nsrc=1, nt=8)
    R = FiberCable(acq, m_comp="vel", d_comp="strain_rate")

    rec = cable.query_rec_loc()  # (nrec, 2) columns (z, x)
    d = acq.data_space.zeros()

    # (a) Uniform vx field: both gauge ends see the same projection -> 0
    d[1] = 1.0  # comp order ("vz", "vx")
    das = R(d)
    np.testing.assert_allclose(das.numpy(), 0.0, atol=1e-6)

    # (b) vx linear in x with slope s: das == s everywhere, all times
    slope = 3.0e-3
    vx = slope * torch.as_tensor(rec[:, 1], dtype=torch.float32)
    d = acq.data_space.zeros()
    d[1] = vx.view(1, -1, 1)
    das = R(d)
    np.testing.assert_allclose(das.numpy(), slope, rtol=1e-3)

    # (c) vz on a horizontal fiber is invisible (tangent has no z)
    d = acq.data_space.zeros()
    d[0] = 1.0
    das = R(d)
    np.testing.assert_allclose(das.numpy(), 0.0, atol=1e-6)


def test_strain_is_time_integral_of_strain_rate():
    cable = make_cable_2d(chann_num=10)
    acq = make_acquisition(cable, nsrc=1, nt=32)
    R_rate = FiberCable(acq, m_comp="vel", d_comp="strain_rate")
    R_strain = FiberCable(acq, m_comp="vel", d_comp="strain")

    torch.manual_seed(0)
    d = acq.data_space.randn()
    expected = torch.cumsum(R_rate(d), dim=-1) * acq.dt
    torch.testing.assert_close(R_strain(d), expected)


def test_strain_rate_is_time_derivative_of_strain():
    """disp -> strain_rate is the diff/dt of disp -> strain (pass-through)."""
    cable = make_cable_2d(chann_num=10)
    acq = make_acquisition(cable, nsrc=1, nt=32)
    R_strain = FiberCable(acq, m_comp="disp", d_comp="strain")
    R_rate = FiberCable(acq, m_comp="disp", d_comp="strain_rate")

    torch.manual_seed(0)
    d = acq.data_space.randn()
    strain = R_strain(d)
    expected = (
        torch.diff(strain, dim=-1, prepend=torch.zeros_like(strain[..., :1])) / acq.dt
    )
    torch.testing.assert_close(R_rate(d), expected)


def test_shot_subset_passthrough():
    cable = make_cable_2d(chann_num=10)
    acq = make_acquisition(cable, nsrc=3, nt=16)
    R = FiberCable(acq)

    torch.manual_seed(0)
    d = acq.data_space.randn()
    full = R(d)
    sub = R(d[:, [1]], shot_idxs=[1])
    torch.testing.assert_close(sub, full[:, [1]])


# ---------------------------------------------------------------------------
# Constructor validation
# ---------------------------------------------------------------------------
def test_operator_requires_fiber():
    cable = make_cable_2d()
    acq = make_acquisition(cable).replace(fiber_cable=None)
    with pytest.raises(ValueError, match="fiber"):
        FiberCable(acq)


def test_operator_rejects_wrong_components():
    cable = make_cable_2d()
    acq = make_acquisition(cable)
    bad = acq.replace(rec_comp=("vx", "vz"))  # wrong order
    with pytest.raises(ValueError, match="rec_comp"):
        FiberCable(bad)


def test_operator_rejects_mismatched_receivers():
    cable = make_cable_2d()
    acq = make_acquisition(cable)
    shifted = acq.replace(rec_coord=acq.rec_coord + 5.0)
    with pytest.raises(ValueError, match="query_rec_loc"):
        FiberCable(shifted)


def test_operator_rejects_dimension_mismatch():
    # 3-D acquisition with a 2-D fiber geometry attached
    cable3 = make_cable_3d()
    acq3 = make_acquisition(cable3)
    mixed = acq3.replace(fiber_cable=make_cable_2d())
    with pytest.raises(ValueError, match=r"3-D.*2-D"):
        FiberCable(mixed)


def test_operator_rejects_per_source_receivers():
    cable = make_cable_2d()
    acq = make_acquisition(cable, nsrc=3)
    per_src = acq.replace(rec_coord=np.repeat(acq.rec_coord[None], acq.nsrc, axis=0))
    with pytest.raises(ValueError, match="shared receiver spread"):
        FiberCable(per_src)


def test_operator_rejects_non_zyx_fiber():
    traj_xyz = np.array([[0.0, 0.0, 0.0], [500.0, 0.0, 0.0]])  # [x, y, z]
    cable = FiberCableGeometry(traj_xyz, 10.0, 40, 10.0, order="xyz")
    acq = make_acquisition(make_cable_2d()).replace(fiber_cable=cable)
    with pytest.raises(ValueError, match="zyx"):
        FiberCable(acq)


def test_operator_rejects_bad_component_names():
    cable = make_cable_2d()
    acq = make_acquisition(cable)
    with pytest.raises(ValueError, match="m_comp"):
        FiberCable(acq, m_comp="velocity")
    with pytest.raises(ValueError, match="d_comp"):
        FiberCable(acq, d_comp="stress")


def test_operator_rejects_non_acquisition():
    with pytest.raises(TypeError):
        FiberCable(object())
