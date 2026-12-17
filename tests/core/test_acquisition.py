"""Unit tests for swit.core.acquisition."""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from swit.core.acquisition import Acquisition
from swit.core.spaces import DataSpace


def test_regular_2d_layout(toy_acquisition):
    acq = toy_acquisition
    assert (acq.sdim, acq.nsrc, acq.nrec, acq.ncomp) == (2, 3, 11, 1)
    assert acq.src_coord.dtype == np.float64
    assert np.allclose(acq.src_coord[:, 0], 10.0)  # z
    assert np.allclose(acq.src_coord[:, 1], [20.0, 120.0, 220.0])  # x
    assert acq.wavelet.shape == (3, 64)


def test_data_space_derivation(toy_acquisition):
    ds = toy_acquisition.data_space
    assert isinstance(ds, DataSpace)
    assert ds.shape == (1, 3, 11, 64)
    assert ds.dt == 0.002


def test_immutability(toy_acquisition):
    acq = toy_acquisition
    with pytest.raises(dataclasses.FrozenInstanceError):
        acq.nt = 100
    with pytest.raises(ValueError):  # locked arrays
        acq.src_coord[0, 0] = 99.0


def test_replace_is_functional(toy_acquisition):
    acq = toy_acquisition
    w = np.ones(acq.nt)
    acq2 = acq.replace(wavelet=w)
    assert acq2.wavelet.shape == (acq.nsrc, acq.nt)
    assert acq.wavelet[0, 8] == 1.0  # original untouched
    assert acq2 is not acq


def test_rec_mask_flow(toy_irregular_acquisition):
    acq = toy_irregular_acquisition
    assert acq.rec_mask.shape == (3, 11)
    assert acq.live_mask[0, 7:].sum() == 0
    assert acq.live_mask[1].all()


def test_live_mask_default(toy_acquisition):
    assert toy_acquisition.live_mask.all()


def test_wavelet_validation():
    with pytest.raises(ValueError, match="wavelet length"):
        Acquisition.regular_2d(
            nsrc=1,
            src_x0=0,
            src_dx=1,
            src_z=0,
            nrec=1,
            rec_x0=0,
            rec_dx=1,
            rec_z=0,
            nt=10,
            dt=0.01,
            wavelet=np.ones(5),
        )
    with pytest.raises(ValueError, match="non-finite"):
        Acquisition.regular_2d(
            nsrc=1,
            src_x0=0,
            src_dx=1,
            src_z=0,
            nrec=1,
            rec_x0=0,
            rec_dx=1,
            rec_z=0,
            nt=3,
            dt=0.01,
            wavelet=np.array([1.0, np.nan, 0.0]),
        )


def test_component_validation():
    with pytest.raises(ValueError, match="rec_comp"):
        Acquisition.regular_2d(
            nsrc=1,
            src_x0=0,
            src_dx=1,
            src_z=0,
            nrec=1,
            rec_x0=0,
            rec_dx=1,
            rec_z=0,
            nt=3,
            dt=0.01,
            rec_comp=("vy",),  # 3-D-only comp in 2-D
        )
    with pytest.raises(ValueError, match="src_comp"):
        Acquisition.regular_2d(
            nsrc=1,
            src_x0=0,
            src_dx=1,
            src_z=0,
            nrec=1,
            rec_x0=0,
            rec_dx=1,
            rec_z=0,
            nt=3,
            dt=0.01,
            src_comp="fy",
        )


def test_moment_tensor_contract():
    kw = {
        "nsrc": 2,
        "src_x0": 0,
        "src_dx": 1,
        "src_z": 0,
        "nrec": 1,
        "rec_x0": 0,
        "rec_dx": 1,
        "rec_z": 0,
        "nt": 3,
        "dt": 0.01,
    }
    with pytest.raises(ValueError, match="moment_tensor"):
        Acquisition.regular_2d(**kw, src_comp="mt")
    acq = Acquisition.regular_2d(**kw).replace(src_comp="mt", moment_tensor=np.eye(3))
    assert acq.moment_tensor.shape == (2, 3, 3)
    with pytest.raises(ValueError, match='src_comp != "mt"'):
        Acquisition.regular_2d(**kw).replace(moment_tensor=np.eye(3))


def test_per_shot_receivers_and_mask():
    src = np.array([[0.0, 0.0], [0.0, 10.0]])
    rec = np.random.default_rng(0).random((2, 5, 2))
    mask = np.ones((2, 5), dtype=bool)
    mask[1, 3:] = False
    acq = Acquisition(src_coord=src, rec_coord=rec, nt=4, dt=0.01, rec_mask=mask)
    assert acq.nrec == 5
    assert acq.rec_coord_for(1).shape == (5, 2)
    with pytest.raises(ValueError):
        acq.rec_table()  # shared table undefined for per-shot geometry


def test_geometry_shape_validation():
    with pytest.raises(ValueError, match="columns"):
        Acquisition(
            src_coord=np.zeros((2, 4)), rec_coord=np.zeros((3, 2)), nt=4, dt=0.01
        )
    with pytest.raises(ValueError, match="first dim"):
        Acquisition(
            src_coord=np.zeros((2, 2)), rec_coord=np.zeros((3, 5, 2)), nt=4, dt=0.01
        )
    with pytest.raises(ValueError, match="rec_mask"):
        Acquisition(
            src_coord=np.zeros((2, 2)),
            rec_coord=np.zeros((5, 2)),
            nt=4,
            dt=0.01,
            rec_mask=np.ones((2, 4), dtype=bool),
        )


def test_regular_3d():
    acq = Acquisition.regular_3d(
        nsrc_y=2,
        nsrc_x=3,
        src_y0=0,
        src_dy=100,
        src_x0=0,
        src_dx=50,
        src_z=5,
        nrec_y=2,
        nrec_x=4,
        rec_y0=0,
        rec_dy=80,
        rec_x0=0,
        rec_dx=25,
        rec_z=5,
        nt=8,
        dt=0.004,
    )
    assert acq.sdim == 3 and acq.nsrc == 6 and acq.nrec == 8
    assert acq.data_space.shape == (1, 6, 8, 8)


def test_tables(toy_acquisition):
    st = toy_acquisition.src_table()
    rt = toy_acquisition.rec_table()
    assert list(st.columns) == ["src_z", "src_x"]
    assert len(rt) == 11


def test_caller_array_not_locked():
    """Immutability hardening never mutates the caller's arrays."""
    src = np.zeros((2, 2))
    rec = np.zeros((3, 2))
    Acquisition(src_coord=src, rec_coord=rec, nt=4, dt=0.01)
    src[0, 0] = 5.0  # caller's array still writable
    assert src[0, 0] == 5.0


# ---------------------------------------------------------------------------
# Regression: immutability hardening
# ---------------------------------------------------------------------------
def test_frozen_arrays_not_aliased_through_readonly_views():
    """A non-writeable view of a writable base must still be copied —
    otherwise mutating the base mutates the 'frozen' instance."""
    base = np.zeros((3, 2))
    base[:, 1] = [0.0, 500.0, 1000.0]
    view = base.view()
    view.setflags(write=False)
    acq = Acquisition(src_coord=view, rec_coord=np.zeros((4, 2)), nt=100, dt=0.004)
    base[0, 1] = 12345.0
    assert acq.src_coord[0, 1] == 0.0  # unchanged: private copy
