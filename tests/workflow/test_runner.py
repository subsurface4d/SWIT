"""Runner tests on a tiny deepwave scalar problem (skipped without deepwave).

One module-scoped forward model feeds every task; each test asserts the
tagged files the task promises and the warm-start / QC semantics.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from swit.core import runtime
from swit.core.acquisition import Acquisition
from swit.core.spaces import ModelSpace
from swit.io.base import read, write
from swit.io.hdf5 import write_acquisition
from swit.workflow.runner import Runner
from swit.workflow.schema import validate_config

_GEOMETRY = {
    "nsrc": 2,
    "nrec": 30,
    "nt": 300,
    "dt": 0.002,
    "src_x0": 100.0,
    "src_dx": 300.0,
    "src_z": 10.0,
    "rec_x0": 0.0,
    "rec_dx": 20.0,
    "rec_z": 10.0,
}


@pytest.fixture(scope="module")
def tiny(tmp_path_factory) -> dict[str, Any]:
    """Survey, true/initial models, bounds, and forward-modeled d_obs."""
    pytest.importorskip("deepwave")
    from swit.signals import wavelets

    root = tmp_path_factory.mktemp("tiny")
    with runtime.use(device="cpu", dtype="float32"):
        space = ModelSpace(n=(40, 60), d=(10.0, 10.0), fields=["vp"])
        m_true = space.full(1500.0)
        m_true[:, 20:, :] = 1800.0
        write(root / "m_true.h5", space, m_true)
        write(root / "m_int.h5", space, space.full(1500.0))
        write(root / "m_lb.h5", space, space.full(1200.0))
        write(root / "m_ub.h5", space, space.full(2200.0))
        wav = wavelets.ricker(f0=10.0, nt=_GEOMETRY["nt"], dt=_GEOMETRY["dt"])
        acq = Acquisition.regular_2d(**_GEOMETRY, wavelet=wav)
        write_acquisition(root / "survey.h5", acq)
        cfg = _config(
            root,
            root / "fwd",
            inputs={"m_syn": "m_true.h5"},
            physics={"propagator": "scalar", "output_path": "d_obs.h5"},
        )
        Runner(cfg).forward()
    assert (root / "d_obs.h5").is_file()
    return {"root": root, "space": space, "acq": acq}


def _config(root: Path, output: Path, **sections: Any):
    raw: dict[str, Any] = {
        "project": "tiny",
        "output": str(output),
        "device": "cpu",
        "seed": 1,
        "inputs": {
            "survey": str(root / "survey.h5"),
            "m_int": str(root / "m_int.h5"),
            "d_obs": str(root / "d_obs.h5"),
        },
        "physics": {"propagator": "scalar", "options": {"npml": 10}},
        "optimizer": {"niter_max": 2, "nls_max": 4},
    }
    for key, value in sections.items():
        if isinstance(value, dict):
            section = raw.setdefault(key, {})
            for k, v in value.items():
                section[k] = (
                    str(root / v) if isinstance(v, str) and v.endswith(".h5") else v
                )
        else:
            raw[key] = value
    return validate_config(raw)


def _names(output: Path) -> set[str]:
    return {p.name for p in output.iterdir()}


# ---------------------------------------------------------------------------
# forward
# ---------------------------------------------------------------------------
def test_forward_writes_output_path_and_tagged_default(tiny, tmp_path):
    root = tiny["root"]
    out = tmp_path / "out"
    cfg = _config(root, out, inputs={"m_syn": "m_true.h5"})
    with runtime.use(device="cpu", dtype="float32"):
        path = Runner(cfg).forward("t")
    assert path == out / "d_syn_t.h5"
    space, d = read(path)
    assert tuple(d.shape) == (1, 2, 30, 300) and hasattr(space, "nsrc")
    _, d_obs = read(root / "d_obs.h5")
    torch.testing.assert_close(d, d_obs)


# ---------------------------------------------------------------------------
# inversion
# ---------------------------------------------------------------------------
def test_single_stage_outputs_and_bounds(tiny, tmp_path):
    root = tiny["root"]
    out = tmp_path / "out"
    cfg = _config(
        root,
        out,
        inputs={"m_lb": "m_lb.h5", "m_ub": "m_ub.h5"},
        optimizer={"bound": True, "niter_max": 2},
        problem={
            "regularizer": {"type": "tikhonov", "reg_weight": 1e-3},
            "preconditioner": {"smoother": [20.0, 20.0]},
        },
    )
    with runtime.use(device="cpu", dtype="float32"):
        m_fwi = Runner(cfg).inversion("x")
    names = _names(out)
    for stem in (
        "m_int_x.h5",
        "m_fwi_x.h5",
        "d_int_x.h5",
        "d_fwi_x.h5",
        "loss_int_x.npy",
        "loss_fwi_x.npy",
        "J_history_x.json",
        "FWI_x.log",
    ):
        assert stem in names, stem
    assert torch.isfinite(m_fwi).all()
    assert float(m_fwi.min()) >= 1200.0 and float(m_fwi.max()) <= 2200.0
    rec = json.loads((out / "J_history_x.json").read_text())
    assert rec["niter"] >= 1 and len(rec["J_history"]) == rec["niter"] + 1
    assert rec["J_history"][-1] < rec["J_history"][0]
    assert np.load(out / "loss_fwi_x.npy").shape == (2, 30)


def test_multiscale_warm_starts_and_tags(tiny, tmp_path):
    root = tiny["root"]
    out = tmp_path / "out"
    cfg = _config(
        root,
        out,
        multiscale=[
            {"tag": "a", "overrides": {"optimizer.niter_max": 1}},
            {
                "tag": "b",
                "overrides": {"optimizer.niter_max": 1, "problem.misfit_fn": "gc"},
            },
        ],
    )
    with runtime.use(device="cpu", dtype="float32"):
        Runner(cfg).run("inversion", "g")
    names = _names(out)
    assert {
        "m_fwi_a_g.h5",
        "m_fwi_b_g.h5",
        "m_int_b_g.h5",
        "FWI_a_g.log",
        "swit_g.log",
    } <= names
    log = (out / "swit_g.log").read_text()
    assert "[inversion_g] Finished in" in log  # task timer
    assert log.count("Finished in") == 3  # + one per stage's minimize
    _, m_fwi_a = read(out / "m_fwi_a_g.h5")
    _, m_int_b = read(out / "m_int_b_g.h5")
    torch.testing.assert_close(m_int_b, m_fwi_a)  # stage b warm-started from a
    _, m_int_a = read(out / "m_int_a_g.h5")
    assert not torch.equal(m_int_a, m_fwi_a)


def test_wavelet_update_and_dynamic_muting(tiny, tmp_path):
    root = tiny["root"]
    out = tmp_path / "out"
    cfg = _config(
        root,
        out,
        optimizer={"niter_max": 1},
        problem={
            "wavelet": {"update": True, "stack_all": True, "taper_percent": 0.1},
            "preprocessor": {"mute_percentile": 0.9},
        },
    )
    with runtime.use(device="cpu", dtype="float32"):
        Runner(cfg).inversion()
    names = _names(out)
    assert {"survey_updated.h5", "loss_int_no_mute.npy", "d_mask_updated.npy"} <= names
    mask = np.load(out / "d_mask_updated.npy")
    assert mask.shape == (2, 30) and set(np.unique(mask)) <= {0.0, 1.0}
    assert mask.sum() < mask.size  # something was muted
    from swit.io.hdf5 import read_acquisition

    acq_new = read_acquisition(out / "survey_updated.h5")
    assert np.asarray(acq_new.wavelet).shape[-1] == _GEOMETRY["nt"]


def test_check_rejects_missing_bounds_and_passes_otherwise(tiny, tmp_path):
    root = tiny["root"]
    cfg = _config(root, tmp_path / "o", optimizer={"bound": True})
    with pytest.raises(ValueError, match="m_lb"):
        Runner(cfg).check("inversion")
    cfg = _config(root, tmp_path / "o")
    files = Runner(cfg).check("inversion")
    assert set(files) == {"survey", "m_int", "d_obs"}


# ---------------------------------------------------------------------------
# monitor
# ---------------------------------------------------------------------------
@pytest.fixture(scope="module")
def monitor_data(tiny):
    """A monitor survey: the true model with a slow anomaly."""
    root = tiny["root"]
    space = tiny["space"]
    with runtime.use(device="cpu", dtype="float32"):
        from swit.physics.deepwave.scalar import ScalarPropagator

        _, m_true = read(root / "m_true.h5")
        m_mon = m_true.clone()
        m_mon[:, 25:32, 20:40] -= 100.0
        F = ScalarPropagator(space, tiny["acq"], npml=10)
        write(root / "d_mon.h5", F.range, F.simulate(m_mon))
        write(root / "m_base.h5", space, m_true)
    return root


@pytest.mark.parametrize("method", ["sequential", "double_difference"])
def test_monitor_methods_write_models_and_nrms(tiny, monitor_data, tmp_path, method):
    root = tiny["root"]
    out = tmp_path / "out"
    cfg = _config(
        root,
        out,
        optimizer={"niter_max": 2},
        problem={"regularizer": {"type": "tikhonov", "reg_weight": 1e-6, "order": 0}},
        monitor={
            "method": method,
            "d_mon": "d_mon.h5",
            "m_base": "m_base.h5",
        },
    )
    with runtime.use(device="cpu", dtype="float32"):
        m_base, m_mon = Runner(cfg).monitor()
    names = _names(out)
    assert {"m_base.h5", "m_mon.h5", "dm.h5", "nrms.npy"} <= names
    assert torch.isfinite(m_mon).all() and m_base.shape == m_mon.shape
    _, dm = read(out / "dm.h5")
    torch.testing.assert_close(dm, m_mon - m_base)
    assert np.load(out / "nrms.npy").shape == (2, 30)
    assert "J_history_monitor.json" in names


def test_monitor_requires_d_mon(tiny, tmp_path):
    cfg = _config(tiny["root"], tmp_path / "o")
    with pytest.raises(ValueError, match=r"monitor\.d_mon"):
        Runner(cfg).monitor()


# ---------------------------------------------------------------------------
# uncertainty
# ---------------------------------------------------------------------------
def test_uncertainty_svgd_writes_posterior(tiny, tmp_path):
    pytest.importorskip("pyro")
    root = tiny["root"]
    out = tmp_path / "out"
    cfg = _config(
        root,
        out,
        problem={
            "sigma": 1.0,
            "prior": {"type": "gaussian", "options": {"mean": 1500.0, "std": 200.0}},
        },
        inference={"strategy": "svgd", "num_samples": 3, "warmup_steps": 2},
    )
    with runtime.use(device="cpu", dtype="float32"):
        post = Runner(cfg).uncertainty("_u")
    assert (out / "posterior_u").is_dir()
    assert {"posterior_mean_u.h5", "posterior_std_u.h5"} <= _names(out)
    assert post.n_draws == 3


# ---------------------------------------------------------------------------
# manifest (run() provenance record)
# ---------------------------------------------------------------------------
def test_run_writes_completed_manifest(tiny, tmp_path):
    root = tiny["root"]
    out = tmp_path / "out"
    cfg = _config(root, out, inputs={"m_syn": "m_true.h5"})
    with runtime.use(device="cpu", dtype="float32"):
        Runner(cfg).run("forward", "t")
    data = json.loads((out / "manifest.json").read_text())
    assert data["status"] == "completed"
    assert data["task"] == "forward"
    assert data["tag"] == "t"
    assert data["started"] is not None and data["finished"] is not None
    assert data["config"]  # full config snapshot rides along


def test_run_marks_failed_manifest(tiny, tmp_path):
    root = tiny["root"]
    out = tmp_path / "out"
    cfg = _config(root, out)  # monitor without d_mon must fail
    with runtime.use(device="cpu", dtype="float32"):
        with pytest.raises(Exception):
            Runner(cfg).run("monitor")
    data = json.loads((out / "manifest.json").read_text())
    assert data["status"] == "failed"
    assert data["finished"] is not None
