"""Run the stdlib architecture checker in the suite."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_architecture_clean() -> None:
    proc = subprocess.run(
        [sys.executable, str(REPO_ROOT / "tools" / "check_architecture.py")],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"\n{proc.stdout}\n{proc.stderr}"
