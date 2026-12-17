"""Package-level contracts: version, lazy import hygiene, API surface.

These tests enforce the lazy-import contract from day one: ``import swit``
is fast, has no side effects, and does not pull heavy dependencies until
first use.
"""

from __future__ import annotations

import subprocess
import sys

import swit


def test_version() -> None:
    assert swit.__version__.startswith("1.")


def test_import_swit_does_not_import_heavy_deps() -> None:
    """`import swit` must not load torch/plotly/pydantic (PEP 562 laziness)."""
    code = (
        "import sys; import swit; "
        "heavy = {'torch', 'plotly', 'pydantic', 'pandas', 'h5py', 'segyio'}; "
        "loaded = heavy & set(m.split('.')[0] for m in sys.modules); "
        "assert not loaded, f'import swit eagerly loaded: {loaded}'"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=False
    )
    assert proc.returncode == 0, proc.stderr


def test_dir_matches_all() -> None:
    """Every public name is resolvable and dir() covers __all__."""
    for name in swit.__all__:
        assert hasattr(swit, name)
    assert set(swit.__all__) <= set(dir(swit))


def test_unknown_attribute_raises() -> None:
    try:
        _ = swit.definitely_not_a_name  # lazy __getattr__ must raise
    except AttributeError as exc:
        assert "definitely_not_a_name" in str(exc)
    else:  # pragma: no cover
        raise AssertionError("expected AttributeError")
