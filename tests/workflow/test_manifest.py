"""Manifest tests: create/save/load round-trips, atomic writes, input
hashing, and discovery. Pins the
post-refactor contract: manifests carry no ``schema_version`` /
``manifest_version`` fields and unknown keys on disk are ignored.
"""

from __future__ import annotations

import hashlib
import json

import pytest

from swit.workflow.manifest import MANIFEST_NAME, Manifest

# ---------------------------------------------------------------------------
# creation and lifecycle
# ---------------------------------------------------------------------------


def test_create_stamps_runtime_state():
    m = Manifest.create("proj", "inversion", "t1", config={"task": "inversion"})
    assert m.status == "running"
    assert m.started is not None
    assert m.finished is None
    assert m.config == {"task": "inversion"}
    for key in ("swit", "torch", "numpy", "python", "platform"):
        assert key in m.versions


def test_finish_merges_extra_and_timestamps():
    m = Manifest.create("proj", "forward")
    m.finish("completed", final_misfit=1.5, iterations=3)
    assert m.status == "completed"
    assert m.finished is not None
    assert m.extra == {"final_misfit": 1.5, "iterations": 3}


def test_add_input_hashes_existing_file(tmp_path):
    payload = b"seismic bytes"
    src = tmp_path / "model.npy"
    src.write_bytes(payload)
    m = Manifest(project="p", task="forward")
    m.add_input("model_file", src)
    entry = m.inputs["model_file"]
    assert entry["path"] == str(src)
    assert entry["sha256"] == hashlib.sha256(payload).hexdigest()


def test_add_input_marks_missing_file(tmp_path):
    m = Manifest(project="p", task="forward")
    m.add_input("data_file", tmp_path / "absent.h5")
    assert m.inputs["data_file"]["sha256"] == "missing"


def test_add_output_indexes_relative_path():
    m = Manifest(project="p", task="forward")
    m.add_output("m_final", "model/m_final.h5")
    assert m.outputs == {"m_final": "model/m_final.h5"}


# ---------------------------------------------------------------------------
# save / load
# ---------------------------------------------------------------------------


def test_save_load_round_trip(tmp_path):
    m = Manifest.create("proj", "inversion", "t1", config={"seed": 3})
    m.add_output("m_final", "model/m_final.h5")
    m.finish("completed", final_misfit=0.25)
    path = m.save(tmp_path)
    assert path == tmp_path / MANIFEST_NAME
    loaded = Manifest.load(tmp_path)
    assert loaded == m


def test_save_is_atomic_no_tmp_left_behind(tmp_path):
    m = Manifest(project="p", task="forward")
    path = m.save(tmp_path)
    assert path.is_file()
    assert json.loads(path.read_text())["project"] == "p"
    assert list(tmp_path.glob("*.tmp")) == []


def test_save_creates_run_dir_and_overwrites(tmp_path):
    run_dir = tmp_path / "a" / "b"
    m = Manifest(project="p", task="forward")
    m.save(run_dir)
    m.finish("completed")
    m.save(run_dir)
    assert json.loads((run_dir / MANIFEST_NAME).read_text())["status"] == (
        "completed"
    )


def test_load_accepts_dir_or_file_path(tmp_path):
    m = Manifest(project="p", task="forward")
    path = m.save(tmp_path)
    assert Manifest.load(tmp_path) == Manifest.load(path)


def test_serialized_manifest_has_no_version_fields(tmp_path):
    m = Manifest.create("proj", "forward")
    data = json.loads(m.save(tmp_path).read_text())
    assert "schema_version" not in data
    assert "manifest_version" not in data
    assert "schema_version" not in m.to_dict()


def test_load_ignores_legacy_unknown_keys(tmp_path):
    """Manifests written by older SWITs may carry extra keys — tolerated."""
    m = Manifest.create("proj", "inversion", "t1")
    m.finish("completed")
    path = m.save(tmp_path)
    data = json.loads(path.read_text())
    data["schema_version"] = 1
    data["manifest_version"] = 1
    data["some_future_key"] = {"a": 1}
    path.write_text(json.dumps(data))
    loaded = Manifest.load(tmp_path)
    assert loaded.project == "proj"
    assert loaded.status == "completed"
    assert not hasattr(loaded, "schema_version")


def test_resume_style_status_flip_round_trips(tmp_path):
    """The resume path loads, flips status, and re-saves the manifest."""
    m = Manifest.create("proj", "inversion")
    m.finish("completed")
    m.save(tmp_path)
    resumed = Manifest.load(tmp_path)
    resumed.status = "resumed"
    resumed.finished = None
    resumed.save(tmp_path)
    again = Manifest.load(tmp_path)
    assert again.status == "resumed"
    assert again.finished is None


# ---------------------------------------------------------------------------
# discovery
# ---------------------------------------------------------------------------


def test_discover_finds_run_dirs_sorted(tmp_path):
    for name in ("proj/inversion-b", "proj/forward-a"):
        d = tmp_path / name
        d.mkdir(parents=True)
        Manifest(project="proj", task="x").save(d)
    (tmp_path / "proj" / "not-a-run").mkdir()
    found = Manifest.discover(tmp_path)
    assert found == sorted(found)
    assert [p.name for p in found] == ["forward-a", "inversion-b"]


def test_discover_missing_root_returns_empty(tmp_path):
    assert Manifest.discover(tmp_path / "absent") == []
