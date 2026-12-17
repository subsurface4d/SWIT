"""Tests for the ShotStore protocol and stores (``swit/io/store.py``).

Covers InMemoryShotStore semantics (index_select on the src dim, mask
defaults, validation), H5ShotStore laziness/pickling/equivalence with the
in-memory store on scrambled indices, and ``as_shot_store`` dispatch.
Pure in-memory tests run without h5py; file-backed fixtures guard with
``pytest.importorskip("h5py")``.
"""

from __future__ import annotations

import pickle

import numpy as np
import pytest
import torch

from swit.core import runtime
from swit.core.acquisition import Acquisition
from swit.core.spaces import DataSpace, ModelSpace
from swit.io.store import (
    H5ShotStore,
    InMemoryShotStore,
    ShotStore,
    as_shot_store,
)

SCRAMBLED = [4, 1, 3, 0, 3]  # unsorted, with a duplicate


@pytest.fixture(autouse=True)
def _cpu_runtime():
    """Pin runtime defaults so tests are device/dtype deterministic."""
    with runtime.use(device="cpu", dtype="float32"):
        yield


@pytest.fixture
def space() -> DataSpace:
    return DataSpace(
        nsrc=5, nrec=4, nt=16, dt=0.001, components=("vx", "vz"), label="obs"
    )


@pytest.fixture
def data(space) -> torch.Tensor:
    return torch.arange(space.size, dtype=torch.float32).reshape(space.shape)


@pytest.fixture
def mask(space) -> np.ndarray:
    m = np.ones((space.nsrc, space.nrec), dtype=bool)
    m[1, 2:] = False
    m[4, 0] = False
    return m


@pytest.fixture
def h5_path(tmp_path, space, data, mask):
    """A swit-h5 file bundling the cube and an acquisition rec_mask."""
    pytest.importorskip("h5py")
    from swit.io import hdf5

    acq = Acquisition(
        src_coord=np.stack([np.full(5, 10.0), np.arange(5) * 500.0], axis=1),
        rec_coord=np.stack([np.full(4, 5.0), np.arange(4) * 100.0], axis=1),
        nt=space.nt,
        dt=space.dt,
        rec_comp=("vx", "vz"),
        rec_mask=mask,
    )
    path = tmp_path / "obs.h5"
    hdf5.write(path, space, data, acquisition=acq)
    return path


@pytest.fixture
def h5_path_no_acq(tmp_path, space, data):
    """A swit-h5 file without an acquisition group (no stored mask)."""
    pytest.importorskip("h5py")
    from swit.io import hdf5

    path = tmp_path / "obs_plain.h5"
    hdf5.write(path, space, data)
    return path


# ---------------------------------------------------------------------------
# InMemoryShotStore
# ---------------------------------------------------------------------------
def test_in_memory_shots_scrambled(space, data):
    store = InMemoryShotStore(space, data)
    batch = store.shots(SCRAMBLED)

    assert batch.shape == (space.ncomp, len(SCRAMBLED), space.nrec, space.nt)
    assert torch.equal(batch, data[:, SCRAMBLED])
    assert batch.device == data.device


def test_in_memory_empty_batch(space, data):
    store = InMemoryShotStore(space, data)
    assert store.shots([]).shape == (space.ncomp, 0, space.nrec, space.nt)
    assert store.rec_mask([]).shape == (0, space.nrec)


def test_in_memory_rec_mask_defaults_all_true(space, data):
    store = InMemoryShotStore(space, data)
    m = store.rec_mask([2, 0])
    assert m.dtype == torch.bool
    assert m.shape == (2, space.nrec)
    assert bool(m.all())


def test_in_memory_rec_mask_slices_rows(space, data, mask):
    store = InMemoryShotStore(space, data, rec_mask=mask)
    m = store.rec_mask([1, 4, 1])
    expected = torch.as_tensor(mask[[1, 4, 1]])
    assert m.dtype == torch.bool
    assert torch.equal(m, expected)


def test_in_memory_validation(space, data):
    with pytest.raises(TypeError, match="DataSpace"):
        InMemoryShotStore(ModelSpace(n=(4, 5), d=(10.0, 10.0)), data)
    with pytest.raises(ValueError, match="shape"):
        InMemoryShotStore(space, torch.zeros(3, 3))
    with pytest.raises(ValueError, match="rec_mask"):
        InMemoryShotStore(space, data, rec_mask=np.ones((2, 2), dtype=bool))


def test_in_memory_index_out_of_range(space, data):
    store = InMemoryShotStore(space, data)
    with pytest.raises(IndexError, match="out of range"):
        store.shots([0, space.nsrc])
    with pytest.raises(IndexError, match="out of range"):
        store.rec_mask([-1])


def test_protocol_is_runtime_checkable(space, data):
    store = InMemoryShotStore(space, data)
    assert isinstance(store, ShotStore)
    assert not isinstance(object(), ShotStore)


# ---------------------------------------------------------------------------
# H5ShotStore
# ---------------------------------------------------------------------------
def test_h5_matches_in_memory_on_scrambled_idxs(h5_path, space, data):
    memory = InMemoryShotStore(space, data)
    with H5ShotStore(h5_path) as lazy:
        assert lazy.space == space
        got = lazy.shots(SCRAMBLED)
        want = memory.shots(SCRAMBLED)
        assert got.dtype == torch.float32  # runtime dtype
        assert torch.equal(got.cpu(), want.cpu())
        assert lazy.shots([]).shape == (space.ncomp, 0, space.nrec, space.nt)


def test_h5_reads_stored_rec_mask(h5_path, space, mask):
    with H5ShotStore(h5_path) as store:
        m = store.rec_mask([1, 4])
        assert m.dtype == torch.bool
        assert torch.equal(m.cpu(), torch.as_tensor(mask[[1, 4]]))


def test_h5_rec_mask_defaults_all_true(h5_path_no_acq, space):
    with H5ShotStore(h5_path_no_acq) as store:
        m = store.rec_mask([0, 2, 3])
        assert m.shape == (3, space.nrec)
        assert bool(m.all())


def test_h5_lazy_open_and_close(h5_path):
    store = H5ShotStore(h5_path)
    assert store._file is None  # init reads metadata only
    store.shots([0])
    assert store._file is not None  # handle cached after first read
    store.close()
    assert store._file is None
    store.shots([1])  # reopens transparently
    store.close()


def test_h5_context_manager_closes(h5_path):
    with H5ShotStore(h5_path) as store:
        store.shots([2])
        assert store._file is not None
    assert store._file is None


def test_h5_pickle_round_trip(h5_path, space, data):
    store = H5ShotStore(h5_path)
    store.shots([0])  # open the handle so pickling must drop it
    clone = pickle.loads(pickle.dumps(store))

    assert clone._file is None  # handle never crosses processes
    assert clone.space == space
    assert torch.equal(
        clone.shots(SCRAMBLED).cpu(), data[:, SCRAMBLED].to(torch.float32)
    )
    assert torch.equal(  # original store unaffected
        store.shots([1]).cpu(), data[:, [1]].to(torch.float32)
    )
    store.close()
    clone.close()


def test_h5_index_out_of_range(h5_path, space):
    with H5ShotStore(h5_path) as store:
        with pytest.raises(IndexError, match="out of range"):
            store.shots([space.nsrc])


def test_h5_rejects_non_data_space_files(tmp_path):
    pytest.importorskip("h5py")
    from swit.io import hdf5

    mspace = ModelSpace(n=(4, 5), d=(10.0, 10.0))
    path = tmp_path / "model.h5"
    hdf5.write(path, mspace, mspace.zeros())
    with pytest.raises(TypeError, match="DataSpace"):
        H5ShotStore(path)


def test_h5_satisfies_protocol(h5_path):
    with H5ShotStore(h5_path) as store:
        assert isinstance(store, ShotStore)


# ---------------------------------------------------------------------------
# as_shot_store dispatch
# ---------------------------------------------------------------------------
def test_as_shot_store_wraps_tensor(space, data, mask):
    store = as_shot_store(data, space=space, rec_mask=mask)
    assert isinstance(store, InMemoryShotStore)
    assert torch.equal(store.shots([0, 4]), data[:, [0, 4]])
    assert torch.equal(store.rec_mask([1]).cpu(), torch.as_tensor(mask[[1]]))


def test_as_shot_store_tensor_requires_space(data):
    with pytest.raises(ValueError, match="space"):
        as_shot_store(data)


def test_as_shot_store_passes_through_stores(space, data):
    store = InMemoryShotStore(space, data)
    assert as_shot_store(store) is store
    assert as_shot_store(store, space=space) is store  # consistency check ok

    other = DataSpace(nsrc=2, nrec=2, nt=4, dt=0.1)
    with pytest.raises(ValueError, match="does not match"):
        as_shot_store(store, space=other)
    with pytest.raises(ValueError, match="rec_mask"):
        as_shot_store(store, rec_mask=np.ones((5, 4), dtype=bool))


def test_as_shot_store_accepts_duck_typed_stores(space):
    class Duck:
        def __init__(self) -> None:
            self.space = space

        def shots(self, idxs):
            return torch.zeros(space.ncomp, len(idxs), space.nrec, space.nt)

        def rec_mask(self, idxs):
            return torch.ones(len(idxs), space.nrec, dtype=torch.bool)

    duck = Duck()
    assert isinstance(duck, ShotStore)
    assert as_shot_store(duck) is duck


def test_as_shot_store_opens_h5_paths(h5_path, space, data):
    store = as_shot_store(str(h5_path))  # str form
    assert isinstance(store, H5ShotStore)
    assert store.space == space
    assert torch.equal(store.shots([3]).cpu(), data[:, [3]])
    store.close()

    store2 = as_shot_store(h5_path, space=space)  # Path form + space check
    assert isinstance(store2, H5ShotStore)
    store2.close()


def test_as_shot_store_rejects_other_paths(tmp_path):
    with pytest.raises(ValueError, match=r"\.h5"):
        as_shot_store(tmp_path / "obs.sgy")


def test_as_shot_store_rejects_unknown_types():
    with pytest.raises(TypeError, match="ShotStore"):
        as_shot_store(42)  # type: ignore[arg-type]
