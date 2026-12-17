"""Tests for the native swit-h5 backend (``swit/io/hdf5.py``).

Covers space round-trips (VectorSpace/ModelSpace/DataSpace, complex kind,
axis-metadata equality), on-disk dtype preservation, shot-aligned chunking,
foreign-file rejection, and the full Acquisition round-trip.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch

from swit.core import runtime
from swit.core.acquisition import Acquisition
from swit.core.spaces import (
    Axis,
    DataSpace,
    ModelSpace,
    ProductSpace,
    VectorSpace,
)
from swit.io import base, hdf5

h5py = pytest.importorskip("h5py")


@pytest.fixture(autouse=True)
def _cpu_runtime():
    """Pin runtime defaults so tests are device/dtype deterministic."""
    with runtime.use(device="cpu", dtype="float32"):
        yield


def _data_space() -> DataSpace:
    return DataSpace(
        nsrc=3, nrec=5, nt=16, dt=0.002, components=("vx", "vz"), label="obs"
    )


def _acq_2d(**overrides) -> Acquisition:
    kwargs = {
        "src_coord": np.stack(
            [np.full(3, 10.0), np.array([0.0, 500.0, 1000.0])], axis=1
        ),
        "rec_coord": np.stack([np.full(5, 5.0), np.arange(5) * 100.0], axis=1),
        "nt": 16,
        "dt": 0.002,
        "rec_comp": ("vx", "vz"),
    }
    kwargs.update(overrides)
    return Acquisition(**kwargs)


def _assert_acq_equal(a: Acquisition, b: Acquisition) -> None:
    assert a.nt == b.nt
    assert a.dt == b.dt
    assert a.src_comp == b.src_comp
    assert a.rec_comp == b.rec_comp
    np.testing.assert_array_equal(a.src_coord, b.src_coord)
    np.testing.assert_array_equal(a.rec_coord, b.rec_coord)
    for name in ("wavelet", "rec_mask", "moment_tensor", "origin"):
        va, vb = getattr(a, name), getattr(b, name)
        if va is None:
            assert vb is None, name
        else:
            np.testing.assert_array_equal(va, vb, err_msg=name)


# ---------------------------------------------------------------------------
# Space + data round-trips
# ---------------------------------------------------------------------------
def test_vector_space_round_trip(tmp_path):
    space = VectorSpace(axes=[Axis("z", 4, 2.0, 1.0, "m"), Axis("trace", 5)], label="v")
    data = space.randn()
    path = tmp_path / "v.h5"
    base.write(path, space, data)  # façade dispatch on .h5
    space2, data2 = base.read(path)

    assert type(space2) is VectorSpace
    assert space2 == space  # axis metadata equality (incl. d=None)
    assert space2.label == "v"
    assert space2.axes[0].unit == "m"
    assert space2.axes[1].d is None
    assert torch.allclose(data2, data)


def test_complex_kind_round_trip(tmp_path):
    space = VectorSpace(shape=(3, 4), kind="complex", label="spec")
    data = space.randn()
    assert data.dtype == torch.complex64
    path = tmp_path / "spec.hdf5"  # .hdf5 alias
    base.write(path, space, data)
    space2, data2 = base.read(path)

    assert space2 == space
    assert space2.kind == "complex"
    assert data2.dtype == torch.complex64
    assert torch.allclose(data2, data)


@pytest.mark.parametrize(
    "n,d,o",
    [
        ((6, 8), (10.0, 20.0), (0.0, 100.0)),
        ((4, 5, 6), (10.0, 10.0, 10.0), (0.0, -50.0, 100.0)),
    ],
)
def test_model_space_round_trip(tmp_path, n, d, o):
    space = ModelSpace(n=n, d=d, o=o, fields=("vp", "rho"))
    data = space.randn()
    path = tmp_path / "m.h5"
    hdf5.write(path, space, data)
    space2, data2 = hdf5.read(path)

    assert type(space2) is ModelSpace
    assert space2 == space  # covers axes, kind, and fields
    assert space2.label == space.label
    assert space2.n == n and space2.d == d and space2.o == o
    assert torch.allclose(data2, data)


def test_data_space_round_trip(tmp_path):
    space = _data_space()
    data = space.randn()
    path = tmp_path / "d.h5"
    hdf5.write(path, space, data)
    space2, data2 = hdf5.read(path)

    assert type(space2) is DataSpace
    assert space2 == space
    assert space2.components == ("vx", "vz")
    assert space2.dt == pytest.approx(0.002)
    assert space2.label == "obs"
    assert torch.allclose(data2, data)


def test_read_space_metadata_only(tmp_path):
    space = _data_space()
    path = tmp_path / "d.h5"
    hdf5.write(path, space, space.zeros())
    assert hdf5.read_space(path) == space


def test_dtype_preserved_on_disk(tmp_path):
    space = ModelSpace(n=(4, 5), d=(10.0, 10.0))
    data = space.randn(dtype=torch.float64)
    path = tmp_path / "m64.h5"
    hdf5.write(path, space, data)

    with h5py.File(path, "r") as f:
        assert f["data"].dtype == np.float64  # dtype preserved on disk
    _, data2 = hdf5.read(path)
    assert data2.dtype == torch.float32  # read converts to runtime dtype
    assert torch.allclose(data2, data.to(torch.float32))


def test_check_vector_rejects_bad_data(tmp_path):
    space = ModelSpace(n=(4, 5), d=(10.0, 10.0))
    with pytest.raises(ValueError, match="shape"):
        hdf5.write(tmp_path / "bad.h5", space, torch.zeros(3, 3))


def test_product_space_raises(tmp_path):
    m = ModelSpace(n=(4, 5), d=(10.0, 10.0))
    ps = ProductSpace([m, m])
    with pytest.raises(NotImplementedError, match="ProductSpace"):
        hdf5.write(tmp_path / "p.h5", ps, ps.zeros())


def test_non_canonical_subset_space_rejected_at_write(tmp_path):
    """Subset views don't round-trip; the write-time self-check rejects them."""
    space = ModelSpace(n=(6, 7), d=(10.0, 10.0)).subset([0, 2, 3], dim=1)
    path = tmp_path / "sub.h5"
    with pytest.raises(ValueError, match="canonically serializable"):
        hdf5.write(path, space, space.randn())
    assert not path.exists()  # rejected before the file is created


# ---------------------------------------------------------------------------
# Chunking
# ---------------------------------------------------------------------------
def test_data_space_chunking_shot_aligned(tmp_path):
    space = _data_space()
    path = tmp_path / "d.h5"
    hdf5.write(path, space, space.randn())
    with h5py.File(path, "r") as f:
        chunks = f["data"].chunks
    assert chunks is not None
    assert chunks[1] == 1  # one shot per chunk
    assert chunks == (space.ncomp, 1, space.nrec, space.nt)


def test_chunk_cap_splits_time_axis():
    space = DataSpace(nsrc=10, nrec=1000, nt=200_000, dt=0.001)
    shape = (1, 10, 1000, 200_000)
    chunks = hdf5._data_chunks(space, shape, itemsize=4)
    assert isinstance(chunks, tuple)
    assert chunks[:3] == (1, 1, 1000)
    assert chunks[3] < 200_000
    assert chunks[3] * 1000 * 4 <= 64 * 2**20  # per-chunk byte cap
    # equal split: last piece is not degenerate
    assert math.ceil(200_000 / chunks[3]) * chunks[3] - 200_000 < chunks[3]


def test_non_data_space_uses_auto_chunking():
    space = ModelSpace(n=(4, 5), d=(10.0, 10.0))
    assert hdf5._data_chunks(space, (1, 4, 5), itemsize=4) is True


# ---------------------------------------------------------------------------
# Foreign files and façade errors
# ---------------------------------------------------------------------------
def test_rejects_foreign_h5(tmp_path):
    path = tmp_path / "foreign.h5"
    with h5py.File(path, "w") as f:
        f.create_dataset("data", data=np.zeros(3))
    with pytest.raises(ValueError, match="not a swit-h5"):
        hdf5.read(path)
    with pytest.raises(ValueError, match="not a swit-h5"):
        hdf5.read_space(path)


def test_root_attrs_carry_format_identity(tmp_path):
    """The format contract: one identity attribute plus the space metadata."""
    space = ModelSpace(n=(4, 5), d=(10.0, 10.0))
    path = tmp_path / "m.h5"
    hdf5.write(path, space, space.zeros())
    with h5py.File(path, "r") as f:
        assert f.attrs["format"] == "swit-h5"
        assert set(f.attrs) == {"format", *base.space_to_meta(space)}


def test_unknown_suffix_lists_known(tmp_path):
    with pytest.raises(ValueError, match=r"\.h5"):
        base.read(tmp_path / "x.xyz")
    with pytest.raises(ValueError, match="no IO backend"):
        base.write(tmp_path / "x.xyz", _data_space(), torch.zeros(1))


# ---------------------------------------------------------------------------
# Acquisition round-trip
# ---------------------------------------------------------------------------
def test_acquisition_round_trip_shared_spread(tmp_path):
    wavelet = np.sin(np.linspace(0.0, 3.0, 16))
    acq = _acq_2d(wavelet=wavelet)
    path = tmp_path / "acq.h5"
    hdf5.write_acquisition(path, acq)
    acq2 = hdf5.read_acquisition(path)

    _assert_acq_equal(acq, acq2)
    assert acq2.wavelet.shape == (3, 16)  # broadcast form round-trips


def test_acquisition_round_trip_per_shot_mask_origin(tmp_path):
    rec = np.stack(
        [
            np.stack([np.full(5, 5.0), np.arange(5) * 100.0 + s], axis=1)
            for s in range(3)
        ],
        axis=0,
    )  # (nsrc, nrec, 2) per-shot spread
    mask = np.ones((3, 5), dtype=bool)
    mask[1, 3:] = False
    acq = _acq_2d(rec_coord=rec, rec_mask=mask, origin=np.array([0.0, 5e5]))
    path = tmp_path / "acq.h5"
    hdf5.write_acquisition(path, acq)
    acq2 = hdf5.read_acquisition(path)

    _assert_acq_equal(acq, acq2)
    assert acq2.rec_coord.shape == (3, 5, 2)
    assert acq2.rec_mask.dtype == bool


def test_acquisition_round_trip_moment_tensor(tmp_path):
    acq = _acq_2d(src_comp="mt", moment_tensor=np.eye(3))
    path = tmp_path / "acq.h5"
    hdf5.write_acquisition(path, acq)
    acq2 = hdf5.read_acquisition(path)
    _assert_acq_equal(acq, acq2)
    assert acq2.moment_tensor.shape == (3, 3, 3)  # broadcast to (nsrc, 3, 3)


def test_write_bundles_data_and_acquisition(tmp_path):
    acq = _acq_2d(rec_mask=np.ones((3, 5), dtype=bool))
    space = acq.data_space
    data = space.randn()
    path = tmp_path / "bundle.h5"
    hdf5.write(path, space, data, acquisition=acq)

    space2, data2 = hdf5.read(path)  # (space, data) contract kept
    assert space2 == space
    assert torch.allclose(data2, data)
    _assert_acq_equal(acq, hdf5.read_acquisition(path))


def test_write_acquisition_appends_without_clobbering_data(tmp_path):
    space = _data_space()
    data = space.randn()
    path = tmp_path / "d.h5"
    hdf5.write(path, space, data)
    hdf5.write_acquisition(path, _acq_2d())  # append mode

    space2, data2 = hdf5.read(path)
    assert space2 == space
    assert torch.allclose(data2, data)
    _assert_acq_equal(_acq_2d(), hdf5.read_acquisition(path))


def test_acquisition_group_handles(tmp_path):
    acq = _acq_2d()
    path = tmp_path / "acq.h5"
    with h5py.File(path, "w") as f:
        hdf5.write_acquisition(f, acq)
        _assert_acq_equal(acq, hdf5.read_acquisition(f))


def test_read_acquisition_missing_group(tmp_path):
    space = _data_space()
    path = tmp_path / "d.h5"
    hdf5.write(path, space, space.zeros())
    with pytest.raises(KeyError, match="acquisition"):
        hdf5.read_acquisition(path)


def test_acquisition_fiber_cable_round_trips(tmp_path):
    pytest.importorskip("scipy")  # FiberCableGeometry interpolation
    from swit.physics.fibercable import FiberCableGeometry

    traj = np.column_stack([np.linspace(0.0, 100.0, 21), np.zeros(21), np.zeros(21)])
    cable = FiberCableGeometry(
        traj, chann_len=10.0, chann_num=8, gauge_len=10.0, order="zyx"
    )
    acq = _acq_2d(fiber_cable=cable)
    path = tmp_path / "acq.h5"
    hdf5.write_acquisition(path, acq)
    acq2 = hdf5.read_acquisition(path)
    assert acq2.fiber_cable is not None
    assert acq2.fiber_cable.nchann == 8
    np.testing.assert_allclose(
        np.asarray(acq2.fiber_cable.traj_cha),
        np.asarray(cable.traj_cha),
    )
