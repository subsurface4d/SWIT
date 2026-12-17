"""Unit tests for swit.core.runtime."""

from __future__ import annotations

import pytest
import torch

from swit.core import runtime


def test_dtype_boundary_enforced():
    runtime.set_dtype("float64")
    assert runtime.get_dtype() == torch.float64
    runtime.set_dtype(torch.float32)
    assert runtime.get_dtype() == torch.float32
    with pytest.raises(ValueError):
        runtime.set_dtype(torch.complex64)
    with pytest.raises(ValueError):
        runtime.set_dtype("float16")


def test_complex_pairing():
    assert runtime.complex_dtype(torch.float32) == torch.complex64
    assert runtime.complex_dtype(torch.float64) == torch.complex128


def test_use_scopes_and_restores():
    runtime.set_dtype("float32")
    runtime.validation("strict")
    with runtime.use(dtype="float64", validation="off"):
        assert runtime.get_dtype() == torch.float64
        assert runtime.validation() == "off"
    assert runtime.get_dtype() == torch.float32
    assert runtime.validation() == "strict"


def test_use_restores_on_exception():
    runtime.set_dtype("float32")
    with pytest.raises(RuntimeError):
        with runtime.use(dtype="float64"):
            raise RuntimeError("boom")
    assert runtime.get_dtype() == torch.float32


def test_seed_survives_use_block():
    with runtime.use(dtype="float64"):
        runtime.set_seed(123)
    assert runtime.get_seed() == 123


def test_seed_reproducibility():
    runtime.set_seed(7)
    a = torch.randn(5)
    runtime.set_seed(7)
    b = torch.randn(5)
    assert torch.equal(a, b)


def test_validation_mode_guard():
    with pytest.raises(ValueError):
        runtime.validation("loose")
    assert runtime.validation() in ("strict", "off")


def test_get_state_keys():
    state = runtime.get_state()
    assert {
        "device",
        "dtype",
        "seed",
        "validation",
        "torch_version",
        "numpy_version",
        "cuda",
    } <= set(state)


def test_cuda_request_without_cuda():
    if torch.cuda.is_available():
        pytest.skip("CUDA present")
    with pytest.raises(ValueError):
        runtime.set_device("cuda")


def test_import_does_not_probe_device():
    """The device default resolves lazily, not at import."""
    import subprocess
    import sys

    code = (
        "import swit.core.runtime as rt; "
        "assert rt._state['device'] is None, 'device probed at import'"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=False
    )
    assert proc.returncode == 0, proc.stderr
