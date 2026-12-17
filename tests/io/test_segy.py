"""SEG-Y backend tests: round-trip, grouping, 2-D/3-D detection.

The synthetic irregular survey (2 shots with 7 and 5 live receivers) is
built in-test through ``write_segy``, then re-read: geometry must match to
the ``coord_scalar=-100`` quantization (half a centimeter, asserted with
0.011 m absolute tolerance), samples bit-exactly (IEEE float32), and the
live-trace mask exactly.
"""

from __future__ import annotations

import logging

import numpy as np
import pytest
import torch

from swit.core import runtime
from swit.core.acquisition import Acquisition
from swit.core.spaces import DataSpace
from swit.io.segy import read, read_segy, write, write_segy

segyio = pytest.importorskip("segyio")

NT = 120
DT = 0.002
ATOL = 0.011  # coord_scalar=-100 stores centimeters -> <= 0.005 m rounding


@pytest.fixture(autouse=True)
def _cpu_float32():
    """Pin runtime defaults so cubes come back float32 on cpu."""
    with runtime.use(device="cpu", dtype="float32"):
        yield


def _irregular_acq() -> tuple[Acquisition, torch.Tensor]:
    """2-shot 2-D layout: 7 and 5 live receivers -> nrec = 7 with pads."""
    nsrc, nrec = 2, 7
    live = np.ones((nsrc, nrec), dtype=bool)
    live[1, 5:] = False
    rec = np.zeros((nsrc, nrec, 2))
    rec[..., 0] = 4.0  # receiver z (positive down)
    rec[..., 1] = 100.0 + 12.5 * np.arange(nrec)
    rec[1, 5:, :] = rec[1, 4, :]  # pad slots repeat the last live receiver
    src = np.array([[10.0, 50.25], [10.0, 275.75]])  # columns (z, x)
    acq = Acquisition(src_coord=src, rec_coord=rec, nt=NT, dt=DT, rec_mask=live)
    gen = torch.Generator().manual_seed(0)
    cube = torch.randn((1, nsrc, nrec, NT), generator=gen, dtype=torch.float32)
    cube[0][~torch.from_numpy(live)] = 0.0  # dead slots are zero-filled
    return acq, cube


def _write(tmp_path, name="shots.sgy"):
    acq, cube = _irregular_acq()
    path = tmp_path / name
    write_segy(path, acq, cube)
    return path, acq, cube


# ---------------------------------------------------------------------------
# Round trip
# ---------------------------------------------------------------------------
def test_round_trip_irregular(tmp_path):
    path, acq, cube = _write(tmp_path)
    acq2, d2 = read_segy(path)

    # regularized sizes and 2-D auto-detection
    assert (acq2.nsrc, acq2.nrec, acq2.nt) == (2, 7, NT)
    assert acq2.sdim == 2
    assert acq2.dt == pytest.approx(DT, rel=1e-9)

    # mask exact, data bit-exact (IEEE float32 end to end)
    assert np.array_equal(acq2.rec_mask, acq.live_mask)
    assert d2.dtype is torch.float32
    assert torch.equal(d2.cpu(), cube)

    # float64 geometry within the centimeter quantization
    assert acq2.src_coord.dtype == np.float64
    assert acq2.rec_coord.shape == (2, 7, 2)  # per-shot table, always
    assert np.allclose(acq2.src_coord, acq.src_coord, atol=ATOL)
    assert np.allclose(acq2.rec_coord, acq.rec_coord, atol=ATOL)
    # pad slots repeat the last live receiver coordinate
    assert np.allclose(acq2.rec_coord[1, 5:], acq2.rec_coord[1, 4], atol=0)


def test_written_traces_and_headers(tmp_path):
    path, _, _ = _write(tmp_path)
    with segyio.open(str(path), ignore_geometry=True) as f:
        assert f.tracecount == 12  # live traces only: 7 + 5
        ffid = f.attributes(segyio.TraceField.FieldRecord)[:]
        assert list(ffid) == [1] * 7 + [2] * 5
        assert int(f.bin[segyio.BinField.Interval]) == round(DT * 1e6)
        assert int(f.bin[segyio.BinField.Format]) == 5
        scalco = f.attributes(segyio.TraceField.SourceGroupScalar)[:]
        assert set(scalco.tolist()) == {-100}


# ---------------------------------------------------------------------------
# Shot grouping
# ---------------------------------------------------------------------------
def test_shot_key_grouping(tmp_path):
    path, acq, cube = _write(tmp_path)
    with segyio.open(str(path), "r+", ignore_geometry=True) as f:
        for t in range(f.tracecount):
            f.header[t] = {segyio.TraceField.EnergySourcePoint: 11 if t < 7 else 5}
    acq2, d2 = read_segy(path, shot_key="EnergySourcePoint")
    assert acq2.nsrc == 2  # first-appearance order: key 11 then key 5
    assert np.array_equal(acq2.rec_mask, acq.live_mask)
    assert torch.equal(d2.cpu(), cube)


def test_constant_key_falls_back_to_source_hash(tmp_path, caplog):
    path, acq, cube = _write(tmp_path)
    with segyio.open(str(path), "r+", ignore_geometry=True) as f:
        for t in range(f.tracecount):
            f.header[t] = {segyio.TraceField.FieldRecord: 1}
    with caplog.at_level(logging.WARNING, logger="swit"):
        acq2, d2 = read_segy(path)
    assert any("constant" in rec.message for rec in caplog.records)
    assert acq2.nsrc == 2  # regrouped by rounded source position
    assert np.array_equal(acq2.rec_mask, acq.live_mask)
    assert np.allclose(acq2.src_coord, acq.src_coord, atol=ATOL)
    assert torch.equal(d2.cpu(), cube)


def test_unknown_shot_key_raises(tmp_path):
    path, _, _ = _write(tmp_path)
    with pytest.raises(ValueError, match="unknown SEG-Y trace header word"):
        read_segy(path, shot_key="NotAHeaderWord")


# ---------------------------------------------------------------------------
# 2-D / 3-D detection
# ---------------------------------------------------------------------------
def test_force_3d_on_2d_file(tmp_path):
    path, _, _ = _write(tmp_path)
    acq2, _ = read_segy(path)  # auto: 2-D
    acq3, _ = read_segy(path, twod=False)  # forced 3-D
    assert acq2.sdim == 2 and acq3.sdim == 3
    assert np.all(acq3.src_coord[:, 1] == 0.0)  # y column of zeros
    assert np.allclose(acq3.src_coord[:, [0, 2]], acq2.src_coord, atol=0)
    assert np.allclose(acq3.rec_coord[..., [0, 2]], acq2.rec_coord, atol=0)


def test_3d_round_trip_auto_detected(tmp_path):
    acq = Acquisition.regular_3d(
        nsrc_y=1,
        nsrc_x=2,
        src_y0=100.0,
        src_dy=50.0,
        src_x0=0.0,
        src_dx=200.0,
        src_z=8.0,
        nrec_y=2,
        nrec_x=3,
        rec_y0=0.0,
        rec_dy=60.0,
        rec_x0=-50.0,
        rec_dx=25.0,
        rec_z=2.0,
        nt=NT,
        dt=DT,
    )
    gen = torch.Generator().manual_seed(1)
    cube = torch.randn(acq.data_space.shape, generator=gen, dtype=torch.float32)
    path = tmp_path / "shots3d.sgy"
    write_segy(path, acq, cube)
    acq2, d2 = read_segy(path)
    assert acq2.sdim == 3  # y varies across the receiver carpet
    assert (acq2.nsrc, acq2.nrec) == (2, 6)
    assert np.array_equal(acq2.rec_mask, acq.live_mask)
    assert np.allclose(acq2.src_coord, acq.src_coord, atol=ATOL)
    for s in range(acq.nsrc):
        assert np.allclose(acq2.rec_coord[s], acq.rec_coord_for(s), atol=ATOL)
    assert torch.equal(d2.cpu(), cube)


# ---------------------------------------------------------------------------
# Wavelet / components / registry façade / validation
# ---------------------------------------------------------------------------
def test_wavelet_and_component_passthrough(tmp_path):
    path, _, _ = _write(tmp_path)
    w = np.sin(np.linspace(0.0, 8.0 * np.pi, NT))
    acq2, _ = read_segy(path, wavelet=w, rec_comp="vz")
    assert acq2.rec_comp == ("vz",)
    assert acq2.wavelet.shape == (2, NT)
    assert np.allclose(acq2.wavelet, np.broadcast_to(w, (2, NT)))
    with pytest.raises(ValueError, match="one recorded component"):
        read_segy(path, rec_comp=("vx", "vz"))


def test_registry_facade(tmp_path):
    path, acq, cube = _write(tmp_path)
    space, d2 = read(path)
    assert isinstance(space, DataSpace)
    assert space.shape == (1, 2, 7, NT)
    assert torch.equal(d2.cpu(), cube)

    out = tmp_path / "copy.sgy"
    write(out, space, cube, acquisition=acq)
    acq3, d3 = read_segy(out)
    assert torch.equal(d3.cpu(), cube)
    assert np.array_equal(acq3.rec_mask, acq.live_mask)

    with pytest.raises(ValueError, match="acquisition"):
        write(tmp_path / "no_geom.sgy", space, cube)
    wrong = DataSpace(nsrc=3, nrec=7, nt=NT, dt=DT)
    with pytest.raises(ValueError, match="does not match"):
        write(tmp_path / "bad_space.sgy", wrong, cube, acquisition=acq)


def test_write_validation_errors(tmp_path):
    acq, cube = _irregular_acq()
    with pytest.raises(ValueError, match="data shape"):
        write_segy(tmp_path / "bad.sgy", acq, cube[..., :-1])
    with pytest.raises(ValueError, match="coord_scalar"):
        write_segy(tmp_path / "bad.sgy", acq, cube, coord_scalar=0)

    dead = acq.live_mask.copy()
    dead[1, :] = False  # a shot with zero live traces
    with pytest.raises(ValueError, match="zero live"):
        write_segy(tmp_path / "bad.sgy", acq.replace(rec_mask=dead), cube)

    multi = Acquisition(
        src_coord=acq.src_coord,
        rec_coord=acq.rec_coord,
        nt=NT,
        dt=DT,
        rec_comp=("vx", "vz"),
    )
    two = torch.zeros(multi.data_space.shape)
    with pytest.raises(ValueError, match="one component per file"):
        write_segy(tmp_path / "bad.sgy", multi, two)
