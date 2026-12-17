"""Tests for the NumPy backend (``swit/io/npy.py``) and the façade registry.

``.npy`` is raw (anonymous VectorSpace on read, metadata lost by design);
``.npz`` bundles the full space metadata and round-trips like the native
format. Also covers ``swit.io.base`` dispatch: suffix normalization,
unknown-suffix errors, and ``register_backend``.
"""

from __future__ import annotations

import sys
import types
from pathlib import Path

import numpy as np
import pytest
import torch

from swit.core import runtime
from swit.core.spaces import (
    Axis,
    DataSpace,
    ModelSpace,
    ProductSpace,
    VectorSpace,
)
from swit.io import base, npy


@pytest.fixture(autouse=True)
def _cpu_runtime():
    """Pin runtime defaults so tests are device/dtype deterministic."""
    with runtime.use(device="cpu", dtype="float32"):
        yield


# ---------------------------------------------------------------------------
# .npy — raw arrays, anonymous space on read
# ---------------------------------------------------------------------------
def test_npy_round_trip_is_anonymous(tmp_path):
    space = ModelSpace(n=(4, 6), d=(10.0, 10.0), fields=("vp", "rho"))
    data = space.randn()
    path = tmp_path / "model.npy"
    base.write(path, space, data)
    space2, data2 = base.read(path)

    assert type(space2) is VectorSpace  # metadata lost by design
    assert space2.shape == space.shape
    assert space2.label == "model"  # file stem
    assert torch.allclose(data2, data)


def test_npy_complex_kind_inferred(tmp_path):
    space = VectorSpace(shape=(3, 4), kind="complex")
    data = space.randn()
    path = tmp_path / "spec.npy"
    npy.write(path, space, data)
    space2, data2 = npy.read(path)

    assert space2.kind == "complex"
    assert data2.dtype == torch.complex64
    assert torch.allclose(data2, data)


def test_npy_write_validates_against_space(tmp_path):
    space = ModelSpace(n=(4, 6), d=(10.0, 10.0))
    with pytest.raises(ValueError, match="shape"):
        npy.write(tmp_path / "bad.npy", space, torch.zeros(2, 2))


# ---------------------------------------------------------------------------
# .npz — full space round-trip
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "space",
    [
        VectorSpace(axes=[Axis("z", 4, 2.0, 1.0, "m"), Axis("trace", 5)], label="v"),
        VectorSpace(shape=(3, 4), kind="complex", label="spec"),
        ModelSpace(n=(6, 8), d=(10.0, 20.0), o=(0.0, 100.0), fields=("vp", "rho")),
        DataSpace(nsrc=3, nrec=5, nt=16, dt=0.002, components=("vx",), label="obs"),
    ],
    ids=["vector", "complex", "model", "data"],
)
def test_npz_space_round_trip(tmp_path, space):
    data = space.randn()
    path = tmp_path / "bundle.npz"
    base.write(path, space, data)
    space2, data2 = base.read(path)

    assert type(space2) is type(space)
    assert space2 == space  # axis metadata equality
    assert space2.label == space.label
    assert torch.allclose(data2, data)


def test_npz_preserves_dtype_on_disk(tmp_path):
    space = ModelSpace(n=(4, 6), d=(10.0, 10.0))
    data = space.randn(dtype=torch.float64)
    path = tmp_path / "m64.npz"
    npy.write(path, space, data)

    with np.load(path) as npz:
        assert npz["data"].dtype == np.float64
    _, data2 = npy.read(path)
    assert data2.dtype == torch.float32  # runtime dtype on read


def test_npz_rejects_foreign_archive(tmp_path):
    path = tmp_path / "foreign.npz"
    np.savez(path, foo=np.zeros(3))
    with pytest.raises(ValueError, match=r"not a swit .npz bundle"):
        npy.read(path)


def test_product_space_raises(tmp_path):
    m = ModelSpace(n=(4, 5), d=(10.0, 10.0))
    ps = ProductSpace([m, m])
    with pytest.raises(NotImplementedError, match="ProductSpace"):
        npy.write(tmp_path / "p.npz", ps, ps.zeros())
    with pytest.raises(NotImplementedError, match="ProductSpace"):
        npy.write(tmp_path / "p.npy", ps, ps.zeros())


def test_wrong_suffix_rejected(tmp_path):
    space = ModelSpace(n=(4, 5), d=(10.0, 10.0))
    with pytest.raises(ValueError, match="npy"):
        npy.write(tmp_path / "m.h5", space, space.zeros())


# ---------------------------------------------------------------------------
# Façade registry (swit.io.base)
# ---------------------------------------------------------------------------
def test_uppercase_suffix_dispatches_case_insensitively(tmp_path):
    space = ModelSpace(n=(4, 6), d=(10.0, 10.0))
    data = space.randn()
    path = tmp_path / "M.NPY"  # must not become M.NPY.npy
    base.write(path, space, data)
    assert path.exists()
    _, data2 = base.read(path)
    assert torch.allclose(data2, data)


def test_lowercase_h_suffix_is_unknown(tmp_path):
    # ".H" (SEP) is case-sensitive; lowercase ".h" has no backend.
    with pytest.raises(ValueError, match="no IO backend"):
        base.read(tmp_path / "vel.h")


def test_missing_suffix_is_an_error(tmp_path):
    with pytest.raises(ValueError, match="no file suffix"):
        base.read(tmp_path / "noext")


def test_register_backend_validates_arguments():
    with pytest.raises(ValueError, match="suffix"):
        base.register_backend("xyz", "some.module")
    with pytest.raises(ValueError, match="module_path"):
        base.register_backend(".xyz", "")


def test_register_backend_dispatch(tmp_path, monkeypatch):
    calls: dict[str, object] = {}
    mod = types.ModuleType("_fake_swit_io_backend")

    def fake_read(path, **kw):
        calls["read"] = Path(path)
        return "space", "data"

    def fake_write(path, space, data, **kw):
        calls["write"] = (Path(path), space, data)

    mod.read = fake_read  # type: ignore[attr-defined]
    mod.write = fake_write  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "_fake_swit_io_backend", mod)

    base.register_backend(".XYZ", "_fake_swit_io_backend")  # stored lowercase
    try:
        assert ".xyz" in base._BACKENDS
        assert base.read(tmp_path / "a.xyz") == ("space", "data")
        base.write(tmp_path / "b.XYZ", "s", "d")  # lookup lowercases too
        assert calls["read"] == tmp_path / "a.xyz"
        assert calls["write"] == (tmp_path / "b.XYZ", "s", "d")
    finally:
        base._BACKENDS.pop(".xyz", None)
        base._MODULES.pop("_fake_swit_io_backend", None)
