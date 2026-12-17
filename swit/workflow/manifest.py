"""Run manifest: the ``manifest.json`` provenance record.

:class:`~swit.workflow.runner.Runner` writes one ``manifest.json`` into
its output directory per ``run()`` (status, timestamps, config snapshot,
runtime/version state), and the dashboard discovers runs by scanning a
results root for these files (:meth:`Manifest.discover`). Outputs
themselves land flat in the output directory (``m_fwi_<tag>.h5``,
``J_history_<tag>.json``, ...) — the manifest is metadata beside them,
not a directory layout.
"""

from __future__ import annotations

import hashlib
import json
import platform
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from swit.core import runtime

__all__ = ["MANIFEST_NAME", "Manifest"]

MANIFEST_NAME = "manifest.json"


def _file_sha256(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            block = f.read(chunk)
            if not block:
                break
            h.update(block)
    return h.hexdigest()


def _versions() -> dict[str, str]:
    import importlib
    from importlib import metadata

    import numpy
    import torch

    try:
        swit_version = metadata.version("swit")
    except metadata.PackageNotFoundError:  # source tree, not installed
        swit_version = getattr(
            importlib.import_module("swit"), "__version__", "unknown"
        )

    versions = {
        "swit": swit_version,
        "torch": torch.__version__,
        "numpy": numpy.__version__,
        "python": platform.python_version(),
        "platform": platform.platform(),
    }
    git_sha = _git_sha()
    if git_sha:
        versions["git"] = git_sha
    return versions


def _git_sha() -> str | None:
    """Best-effort git commit of the working tree, else None."""
    import subprocess

    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short=12", "HEAD"],
            capture_output=True,
            text=True,
            timeout=5,
            cwd=Path(__file__).resolve().parent,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    sha = out.stdout.strip()
    return sha if out.returncode == 0 and sha else None


@dataclass
class Manifest:
    """The ``manifest.json`` contract written next to every result.

    Attributes
    ----------
    project, task, tag : str
        Run identity (directory naming: ``<project>/<task>-<tag>``).
    config : dict
        Full config snapshot (the validated schema dump — reproducible).
    seed : int or None
        Seed in effect (``runtime.get_seed()``).
    runtime_state : dict
        Device/dtype/validation + versions (``runtime.get_state()``).
    versions : dict
        Package/interpreter/platform versions.
    plugins : list of dict
        Plugins loaded during the run.
    inputs : dict
        ``name -> {"path", "sha256"}`` for every input file.
    outputs : dict
        ``name -> relative path`` index of produced outputs.
    status : str
        ``"running" | "completed" | "failed" | "resumed"``.
    started, finished : float or None
        POSIX timestamps.
    extra : dict
        Task-specific metadata (final misfit, iterations, chains, ...).
    """

    project: str
    task: str
    tag: str = "run"
    config: dict[str, Any] = field(default_factory=dict)
    seed: int | None = None
    runtime_state: dict[str, Any] = field(default_factory=dict)
    versions: dict[str, str] = field(default_factory=dict)
    plugins: list[dict[str, str]] = field(default_factory=list)
    inputs: dict[str, dict[str, str]] = field(default_factory=dict)
    outputs: dict[str, str] = field(default_factory=dict)
    status: str = "running"
    started: float | None = None
    finished: float | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    # ------------------------------------------------------------------
    @classmethod
    def create(
        cls,
        project: str,
        task: str,
        tag: str = "run",
        *,
        config: dict[str, Any] | None = None,
    ) -> Manifest:
        """A manifest stamped with the current runtime/version state."""
        return cls(
            project=project,
            task=task,
            tag=tag,
            config=config or {},
            seed=runtime.get_seed(),
            runtime_state=runtime.get_state(),
            versions=_versions(),
            started=time.time(),
        )

    def add_input(self, name: str, path: str | Path) -> None:
        """Record an input file with its SHA-256."""
        p = Path(path)
        digest = _file_sha256(p) if p.is_file() else "missing"
        self.inputs[name] = {"path": str(p), "sha256": digest}

    def add_output(self, name: str, relpath: str | Path) -> None:
        """Index a produced output (path relative to the run dir)."""
        self.outputs[name] = str(relpath)

    def finish(self, status: str = "completed", **extra: Any) -> None:
        """Mark the run finished and merge task metadata."""
        self.status = status
        self.finished = time.time()
        self.extra.update(extra)

    # ------------------------------------------------------------------
    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def save(self, run_dir: str | Path) -> Path:
        """Write ``manifest.json`` atomically into ``run_dir``."""
        run_dir = Path(run_dir)
        run_dir.mkdir(parents=True, exist_ok=True)
        path = run_dir / MANIFEST_NAME
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.to_dict(), indent=2, sort_keys=True))
        tmp.replace(path)
        return path

    @classmethod
    def load(cls, run_dir: str | Path) -> Manifest:
        """Read the manifest of a run directory.

        Unknown keys in the file (e.g. from manifests written by other
        SWIT versions) are ignored rather than raised.
        """
        path = Path(run_dir)
        if path.is_dir():
            path = path / MANIFEST_NAME
        data = json.loads(path.read_text())
        fields = cls.__dataclass_fields__  # type: ignore[attr-defined]
        known = set(fields)
        return cls(**{k: v for k, v in data.items() if k in known})

    @staticmethod
    def discover(results_root: str | Path) -> list[Path]:
        """Run directories under ``results_root`` (manifest presence).

        The dashboard's discovery mechanism: filesystem only, no
        databases.
        """
        root = Path(results_root)
        if not root.is_dir():
            return []
        return sorted(p.parent for p in root.glob(f"**/{MANIFEST_NAME}"))
