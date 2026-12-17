"""Flat-layout support: the Runner writes outputs directly into
``cfg.output`` (``m_fwi<tag>.h5``, ``J_history<tag>.json``, ...) with a
``manifest.json`` beside them — no subdirectories. The dashboard must
read those runs exactly like legacy run directories."""

from __future__ import annotations

import json
import time
from pathlib import Path

import pytest
import torch

from swit.core.spaces import DataSpace, ModelSpace
from swit.dashboard import _data
from swit.io.base import write
from swit.workflow.manifest import Manifest


@pytest.fixture()
def flat_run(tmp_path) -> Path:
    """One flat Runner-style output directory under a results root."""
    run = tmp_path / "marmousi" / "outputs"
    run.mkdir(parents=True)

    Manifest(
        project="marmousi", task="inversion", tag="run", status="completed",
        started=time.time() - 30, finished=time.time(),
        extra={"final_misfit": 0.25, "total_iterations": 12},
    ).save(run)

    ms = ModelSpace(n=(20, 30), d=(10.0, 10.0), fields=("vp",))
    write(run / "m_fwi.h5", ms, torch.rand(1, 20, 30))
    write(run / "m_int.h5", ms, torch.rand(1, 20, 30))

    ds = DataSpace(nsrc=3, nrec=11, nt=64, dt=0.002, components=("pr",))
    write(run / "d_fwi.h5", ds, torch.rand(1, 3, 11, 64))

    (run / "J_history.json").write_text(json.dumps({
        "niter": 12, "success": True, "stop_reason": "converged",
        "n_grad_evals": 14, "J_history": [1.0, 0.5, 0.25],
    }))

    write(run / "posterior_mean.h5", ms, torch.rand(1, 20, 30))
    write(run / "posterior_std.h5", ms, torch.rand(1, 20, 30))
    return run


def test_scan_runs_discovers_flat_run(tmp_path, flat_run):
    rows = _data.scan_runs(tmp_path)
    assert len(rows) == 1
    row = rows[0]
    assert row["path"] == str(flat_run)
    assert row["status"] == "completed"
    assert row["niter"] == 12
    assert row["misfit"] == pytest.approx(0.25)


def test_scan_runs_flat_dir_without_manifest(tmp_path, flat_run):
    (flat_run / "manifest.json").unlink()
    rows = _data.scan_runs(tmp_path)
    assert len(rows) == 1
    assert rows[0]["status"] == "no manifest"
    assert rows[0]["path"] == str(flat_run)


def test_list_outputs_classifies_flat_files(flat_run):
    out = _data.list_outputs(str(flat_run))
    assert "m_fwi.h5" in out["model"] and "m_int.h5" in out["model"]
    assert "d_fwi.h5" in out["data"]
    assert "J_history.json" in out["logs"]
    assert "manifest.json" not in out["logs"]
    assert "posterior_mean.h5" in out["model"]


def test_catalog_and_load_dataset_flat(tmp_path, flat_run):
    options = _data.catalog(tmp_path, ("model",))
    values = [o["value"] for o in options if not o.get("disabled")]
    assert values, "flat models should be selectable"
    loaded = _data.load_dataset(values[0])
    assert loaded is not None
    space, array = loaded
    assert array.shape[-2:] == (20, 30)


def test_load_model_and_gather_flat(flat_run):
    assert _data.load_model(str(flat_run), "m_fwi.h5") is not None
    assert _data.load_gather(str(flat_run), "d_fwi.h5") is not None


def test_load_loss_flat_single_record(flat_run):
    records = _data.load_loss(str(flat_run))
    assert len(records) == 1
    assert records[0]["J_history"] == [1.0, 0.5, 0.25]
    assert records[0]["niter"] == 12


def test_load_loss_flat_tagged_files(tmp_path):
    run = tmp_path / "out"
    run.mkdir()
    for tag, history in (("_lo", [3.0, 2.0]), ("_hi", [2.0, 1.0])):
        (run / f"J_history{tag}.json").write_text(
            json.dumps({"niter": 2, "J_history": history})
        )
    records = _data.load_loss(str(run))
    assert len(records) == 2
    assert {r["label"] for r in records} == {"J_history_lo", "J_history_hi"}


def test_load_posterior_maps_flat_copies(flat_run):
    post = _data.load_posterior_maps(str(flat_run))
    assert post is not None
    assert post["mean"] is not None and post["std"] is not None


def test_load_posterior_maps_tagged_directory(tmp_path):
    run = tmp_path / "out"
    ms = ModelSpace(n=(20, 30), d=(10.0, 10.0), fields=("vp",))
    (run / "posterior_run").mkdir(parents=True)
    write(run / "posterior_run" / "mean.h5", ms, torch.rand(1, 20, 30))
    write(run / "posterior_run" / "std.h5", ms, torch.rand(1, 20, 30))
    post = _data.load_posterior_maps(str(run))
    assert post is not None


def test_parse_optimizer_log_reads_flat_table(tmp_path):
    run = tmp_path / "out"
    run.mkdir()
    (run / "FWI.log").write_text(
        "Niter   fk        ||gk||    fk/f0     alpha     nls   ngrad\n"
        "0       1.0E+00   2.0E+00   1.0E+00   1.0D+00   1     1\n"
        "1       5.0E-01   1.0E+00   5.0E-01   1.0D+00   2     3\n"
    )
    (run / "swit.log").write_text("2026-09-08 INFO: running inversion\n")
    tables = _data.parse_optimizer_log(str(run))
    assert list(tables) == ["FWI.log"]  # prose-only logs are omitted
    assert tables["FWI.log"][1]["fcost"] == pytest.approx(0.5)
