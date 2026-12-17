"""Tests for :mod:`swit.dashboard._data` — the filesystem-only,
read-only run/output access layer.

Every loader must tolerate missing or unreadable outputs by returning
``None`` / an empty container rather than raising, so the pages can turn
that into informative empty states.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from swit.core.spaces import ModelSpace
from swit.dashboard import _data


# ---------------------------------------------------------------------------
# run discovery
# ---------------------------------------------------------------------------
def test_scan_runs_summarizes(results_root):
    rows = _data.scan_runs(results_root)
    assert len(rows) == 1
    row = rows[0]
    assert row["project"] == "proj"
    assert row["task"] == "fwi"
    assert row["status"] == "completed"
    assert row["niter"] == 42
    assert row["misfit"] == pytest.approx(1.23e-4)
    assert row["date"]  # a formatted timestamp


def test_scan_runs_empty_root(tmp_path):
    assert _data.scan_runs(tmp_path) == []


def test_scan_runs_unreadable_manifest_survives(tmp_path):
    run = tmp_path / "proj" / "bad-run"
    run.mkdir(parents=True)
    (run / "manifest.json").write_text("{ not valid json ")
    rows = _data.scan_runs(tmp_path)
    assert len(rows) == 1
    assert rows[0]["status"] == "unreadable"


def test_load_manifest_ok_and_missing(run_dir, tmp_path):
    assert _data.load_manifest(run_dir) is not None
    assert _data.load_manifest(str(tmp_path / "nope")) is None


# ---------------------------------------------------------------------------
# output listing + loaders
# ---------------------------------------------------------------------------
def test_list_outputs(run_dir):
    arts = _data.list_outputs(run_dir)
    assert "m_final.h5" in arts["model"]
    assert any(n.startswith("d_syn") for n in arts["data"])
    assert arts["figures"] == []


def test_load_model_roundtrip(run_dir):
    loaded = _data.load_model(run_dir, "m_final.h5")
    assert loaded is not None
    space, arr = loaded
    assert isinstance(arr, np.ndarray)
    assert arr.shape == (1, 20, 30)


def test_load_model_missing_returns_none(run_dir):
    assert _data.load_model(run_dir, "does_not_exist.h5") is None


def test_load_d_syn_and_residual_by_prefix(run_dir):
    assert _data.load_d_syn(run_dir) is not None
    assert _data.load_residual(run_dir) is not None


def test_load_d_syn_absent(tmp_path):
    (tmp_path / "data").mkdir()
    assert _data.load_d_syn(str(tmp_path)) is None


def test_corrupt_h5_maps_to_none(tmp_path):
    (tmp_path / "model").mkdir()
    bad = tmp_path / "model" / "m_final.h5"
    bad.write_bytes(b"not an hdf5 file")
    assert _data.load_model(str(tmp_path), "m_final.h5") is None


# ---------------------------------------------------------------------------
# loss history
# ---------------------------------------------------------------------------
def test_load_loss_stages(run_dir):
    records = _data.load_loss(run_dir)
    assert len(records) == 2
    assert records[0]["J_history"] == [1.0, 0.5, 0.25]


def test_load_loss_missing(tmp_path):
    assert _data.load_loss(str(tmp_path)) == ()


def test_load_loss_malformed_json(tmp_path):
    logs = tmp_path / "logs"
    logs.mkdir()
    (logs / "J_history.json").write_text("{bad json")
    assert _data.load_loss(str(tmp_path)) == ()


def test_load_loss_drops_empty_histories(tmp_path):
    logs = tmp_path / "logs"
    logs.mkdir()
    (logs / "J_history.json").write_text(json.dumps({
        "stages": [{"stage": 0, "J_history": []}, {"stage": 1, "J_history": [1.0]}]
    }))
    records = _data.load_loss(str(tmp_path))
    assert len(records) == 1


# ---------------------------------------------------------------------------
# posterior maps
# ---------------------------------------------------------------------------
def test_load_posterior_maps(run_dir):
    post = _data.load_posterior_maps(run_dir)
    assert post is not None
    assert post["mean"] is not None and post["std"] is not None
    assert post["metadata"]["kind"] == "svgd"


def test_load_posterior_maps_fallback_to_model_copies(tmp_path):
    import torch

    from swit.core.spaces import ModelSpace
    from swit.io.base import write

    (tmp_path / "model").mkdir()
    ms = ModelSpace(n=(8, 10), d=(1.0, 1.0), fields=("vp",))
    write(tmp_path / "model" / "posterior_mean.h5", ms, torch.rand(1, 8, 10))
    write(tmp_path / "model" / "posterior_std.h5", ms, torch.rand(1, 8, 10))
    post = _data.load_posterior_maps(str(tmp_path))
    assert post is not None
    assert post["mean"] is not None


def test_load_posterior_maps_absent(tmp_path):
    assert _data.load_posterior_maps(str(tmp_path)) is None


# ---------------------------------------------------------------------------
# optimizer log parsing
# ---------------------------------------------------------------------------
def test_parse_optimizer_log_header_columns(run_dir):
    tables = _data.parse_optimizer_log(run_dir)
    assert "optimizer_stage_0.log" in tables
    rows = tables["optimizer_stage_0.log"]
    assert len(rows) == 3
    assert rows[0]["niter"] == 0
    assert rows[0]["fcost"] == pytest.approx(1.0)
    assert rows[1]["gnorm"] == pytest.approx(1.0)
    # integer columns are ints
    assert isinstance(rows[0]["niter"], int)
    assert isinstance(rows[0]["ngrad"], int)


def test_parse_optimizer_handles_fortran_d_exponent(tmp_path):
    logs = tmp_path / "logs"
    logs.mkdir()
    (logs / "optimizer_x.log").write_text(
        "Niter   fk        ||gk||    fk/f0     alpha     nls   ngrad\n"
        "0       1.0D+00   2.0D-01   1.0D+00   5.0D-01   1     1\n"
    )
    rows = _data.parse_optimizer_log(str(tmp_path))["optimizer_x.log"]
    assert rows[0]["alpha"] == pytest.approx(0.5)
    assert rows[0]["gnorm"] == pytest.approx(0.2)


def test_parse_optimizer_positional_fallback(tmp_path):
    """No header row -> the 7-column LBFGS positional layout is assumed."""
    logs = tmp_path / "logs"
    logs.mkdir()
    (logs / "iterate_LBFGS.log").write_text(
        "0  1.0E+00  2.0E+00  1.0E+00  1.0E+00  1  1\n"
        "1  5.0E-01  1.0E+00  5.0E-01  1.0E+00  2  3\n"
    )
    rows = _data.parse_optimizer_log(str(tmp_path))["iterate_LBFGS.log"]
    assert rows[0]["fcost"] == pytest.approx(1.0)
    assert rows[1]["niter"] == 1


def test_parse_optimizer_skips_non_matching_files(tmp_path):
    logs = tmp_path / "logs"
    logs.mkdir()
    (logs / "notes.log").write_text("0 1.0 2.0 1.0 1.0 1 1\n")
    # only files starting with optimizer/iterate are parsed
    assert _data.parse_optimizer_log(str(tmp_path)) == {}


def test_parse_optimizer_missing_logs_dir(tmp_path):
    assert _data.parse_optimizer_log(str(tmp_path)) == {}


# ---------------------------------------------------------------------------
# survey geometry: from the forward npz, or from any file that carries it
# ---------------------------------------------------------------------------
def test_load_survey_from_the_forward_npz(run_dir):
    np.savez(
        Path(run_dir) / "data" / "acquisition.npz",
        src_coord=np.array([[0.0, 100.0]]),
        rec_coord=np.array([[0.0, 50.0], [0.0, 150.0]]),
        nt=np.array(64),
        dt=np.array(0.002),
    )
    ref = _data.dataset_ref(run_dir, "file", "data/acquisition.npz")
    survey = _data.load_survey(ref)
    assert survey["src_coord"].shape == (1, 2)
    assert survey["rec_coord"].shape == (2, 2)


def test_load_survey_from_an_h5_reads_only_the_geometry(tmp_path):
    import torch

    from swit.core.acquisition import Acquisition
    from swit.io.base import write
    from swit.io.hdf5 import write_acquisition

    space = ModelSpace(n=(8, 10), d=(10.0, 10.0), fields=("vp",))
    path = tmp_path / "with_geometry.h5"
    write(path, space, torch.rand(1, 8, 10))
    acq = Acquisition(
        src_coord=torch.tensor([[0.0, 100.0]]),
        rec_coord=torch.tensor([[0.0, 50.0], [0.0, 150.0]]),
        nt=64,
        dt=0.002,
    )
    write_acquisition(path, acq)

    ref = _data.dataset_ref(str(tmp_path), "file", "with_geometry.h5")
    survey = _data.load_survey(ref)
    assert survey is not None
    assert survey["src_coord"].shape == (1, 2)
    assert survey["rec_coord"].shape == (2, 2)


def test_load_survey_ignores_files_without_geometry(run_dir):
    # a plain model output carries no /acquisition group
    ref = _data.dataset_ref(run_dir, "file", "model/m_final.h5")
    assert _data.load_survey(ref) is None
    assert _data.load_survey("not-a-ref") is None
    assert _data.load_survey(
        _data.dataset_ref(run_dir, "file", "data/missing.npz")
    ) is None


def test_survey_options_lists_only_real_surveys(results_root, run_dir):
    np.savez(
        Path(run_dir) / "data" / "acquisition.npz",
        src_coord=np.array([[0.0, 100.0]]),
        rec_coord=np.array([[0.0, 50.0]]),
        nt=np.array(64),
        dt=np.array(0.002),
    )
    options = _data.survey_options(str(results_root))
    values = [o["value"] for o in options if not o.get("disabled")]
    assert values == [
        _data.dataset_ref(run_dir, "file", "data/acquisition.npz")
    ]


def test_survey_options_empty_without_any_geometry(results_root):
    assert _data.survey_options(str(results_root)) == []
