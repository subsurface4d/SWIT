"""Fixtures that materialize a realistic read-only results tree on disk
for the dashboard tests (manifest + swit-h5 outputs + logs + posterior).
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import pytest
import torch

from swit.core.spaces import DataSpace, ModelSpace
from swit.io.base import write
from swit.workflow.manifest import Manifest

_OPTIMIZER_LOG = (
    "*******************************************\n"
    "*            L-BFGS optimizer             *\n"
    "*******************************************\n"
    "Niter   fk        ||gk||    fk/f0     alpha     nls   ngrad\n"
    "0       1.0E+00   2.0E+00   1.0E+00   1.0D+00   1     1\n"
    "1       5.0E-01   1.0E+00   5.0E-01   1.0D+00   2     3\n"
    "2       2.5E-01   4.0E-01   2.5E-01   1.0D+00   1     4\n"
    "STOP: convergence reached\n"
)


def _make_run(root: Path, project: str = "proj", task: str = "fwi",
              tag: str = "run", *, status: str = "completed") -> Path:
    run = root / project / f"{task}-{tag}"
    for sub in ("model", "data", "logs", "posterior", "figures"):
        (run / sub).mkdir(parents=True, exist_ok=True)

    Manifest(
        project=project, task=task, tag=tag, status=status,
        started=time.time() - 30, finished=time.time(),
        extra={"final_misfit": 1.23e-4, "total_iterations": 42},
    ).save(run)

    ms = ModelSpace(n=(20, 30), d=(10.0, 10.0), fields=("vp",))
    write(run / "model" / "m_final.h5", ms, torch.rand(1, 20, 30))
    write(run / "model" / "m_init.h5", ms, torch.rand(1, 20, 30))

    ds = DataSpace(nsrc=3, nrec=11, nt=64, dt=0.002, components=("pr",))
    write(run / "data" / "d_syn_stage0.h5", ds, torch.rand(1, 3, 11, 64))
    write(run / "data" / "residual_stage0.h5", ds, torch.rand(1, 3, 11, 64))
    write(run / "data" / "misfit_map.h5",
          DataSpace(nsrc=3, nrec=11, nt=1, dt=1.0), torch.rand(1, 3, 11, 1))

    write(run / "posterior" / "mean.h5", ms, torch.rand(1, 20, 30))
    write(run / "posterior" / "std.h5", ms, torch.rand(1, 20, 30))
    (run / "posterior" / "metadata.json").write_text(json.dumps({
        "kind": "svgd",
        "sample_shape": [8, 1, 20, 30],
        "dtype": "float32",
        "metadata": {"summary": {"m": {"r_hat": 1.01, "ess": 420.0}}, "site": "m"},
    }))

    (run / "logs" / "J_history.json").write_text(json.dumps({
        "stages": [
            {"stage": 0, "freq_band": [0, 5], "J_history": [1.0, 0.5, 0.25]},
            {"stage": 1, "freq_band": [0, 10], "J_history": [0.25, 0.2]},
        ]
    }))
    (run / "logs" / "optimizer_stage_0.log").write_text(_OPTIMIZER_LOG)
    return run


@pytest.fixture()
def results_root(tmp_path) -> Path:
    """A results root with one complete run under it."""
    _make_run(tmp_path)
    return tmp_path


@pytest.fixture()
def run_dir(results_root) -> str:
    """The single run directory inside :func:`results_root` (as a str)."""
    return str(results_root / "proj" / "fwi-run")


@pytest.fixture()
def two_run_root(tmp_path) -> Path:
    """A results root with two runs (for the Compare page)."""
    _make_run(tmp_path, project="proj", task="fwi", tag="a")
    _make_run(tmp_path, project="proj", task="fwi", tag="b")
    return tmp_path
