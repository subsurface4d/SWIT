"""SEP ``.H`` backend tests: header round-trip, XDR reads, error paths.

The backend stores header axes Fortran-ordered (``n1`` fastest) while
tensors are C-ordered with reversed axes, so a written ``(nN, ..., n1)``
tensor must read back bit-identically with its axis metadata intact.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from swit.core import runtime
from swit.core.spaces import Axis, VectorSpace
from swit.io import sep


@pytest.fixture(autouse=True)
def _cpu_float32():
    """Pin runtime defaults so tensors come back float32/complex64 on cpu."""
    with runtime.use(device="cpu", dtype="float32"):
        yield


# ---------------------------------------------------------------------------
# Write -> read round trip
# ---------------------------------------------------------------------------
def test_round_trip_with_axis_metadata(tmp_path):
    space = VectorSpace(
        axes=[Axis("x", 3, 12.5, 100.0, "m"), Axis("time", 5, 0.004, 0.0, "s")],
        label="gather",
    )
    data = torch.arange(15, dtype=torch.float32).reshape(3, 5)
    header = tmp_path / "gather.H"
    sep.write(header, space, data)

    assert (tmp_path / "gather.H@").is_file()  # binary next to the header
    text = header.read_text()
    assert "n1=5" in text and "label1=time" in text  # n1 = fastest axis
    assert "n2=3" in text and "label2=x" in text and "unit2=m" in text

    space2, d2 = sep.read(header)
    assert space2.axes == space.axes  # names, n, o, d, units all preserved
    assert space2.kind == "real"
    assert d2.dtype is torch.float32
    assert torch.equal(d2.cpu(), data)


def test_complex_round_trip(tmp_path):
    space = VectorSpace(axes=[Axis("f", 4, 1.0, 0.0, "Hz")], kind="complex")
    data = torch.complex(torch.arange(4.0), torch.ones(4))
    header = tmp_path / "spec.H"
    sep.write(header, space, data)
    assert "esize=8" in header.read_text()

    space2, d2 = sep.read(header)
    assert space2.kind == "complex"
    assert d2.dtype is torch.complex64
    assert torch.equal(d2.cpu(), data)


# ---------------------------------------------------------------------------
# Reading foreign headers
# ---------------------------------------------------------------------------
def test_read_xdr_big_endian(tmp_path):
    expected = torch.arange(6, dtype=torch.float32).reshape(2, 3)
    expected.numpy().astype(">f4").tofile(tmp_path / "be.H@")
    (tmp_path / "be.H").write_text(
        'in="be.H@"\n'  # relative: resolved against the header directory
        "n1=3 o1=-1.0 d1=0.5 label1=x unit1=m\n"
        "n2=2 o2=0.0 d2=2.0 label2=z\n"
        'esize=4 data_format="xdr_float"\n'
    )
    space, d = sep.read(tmp_path / "be.H")
    assert space.shape == (2, 3)  # header axes reversed into C-order
    assert [ax.name for ax in space.axes] == ["z", "x"]
    assert space.axes[1] == Axis("x", 3, 0.5, -1.0, "m")
    assert torch.equal(d.cpu(), expected)


def test_trailing_singletons_dropped_and_defaults(tmp_path):
    np.arange(4, dtype="<f4").tofile(tmp_path / "tr.H@")
    (tmp_path / "tr.H").write_text(
        'in="tr.H@"\nn1=4\nn2=1\nn3=1\nesize=4 data_format="native_float"\n'
    )
    space, d = sep.read(tmp_path / "tr.H")
    assert space.shape == (4,)  # n2=n3=1 dropped; n>1 axes kept
    assert space.axes[0] == Axis("dim0", 4, 1.0, 0.0, "")  # o/d defaults
    assert torch.equal(d.cpu(), torch.arange(4, dtype=torch.float32))


# ---------------------------------------------------------------------------
# Error paths
# ---------------------------------------------------------------------------
def test_missing_in_reference_raises(tmp_path):
    (tmp_path / "no_in.H").write_text('n1=3 esize=4 data_format="native_float"\n')
    with pytest.raises(ValueError, match="in="):
        sep.read(tmp_path / "no_in.H")


def test_missing_n1_raises(tmp_path):
    (tmp_path / "no_n1.H").write_text('in="no_n1.H@" esize=4\n')
    with pytest.raises(ValueError, match="n1"):
        sep.read(tmp_path / "no_n1.H")


def test_missing_binary_raises(tmp_path):
    (tmp_path / "gone.H").write_text(
        'in="/nonexistent/dir/gone.H@"\nn1=3\nesize=4\ndata_format="native_float"\n'
    )
    with pytest.raises(FileNotFoundError):
        sep.read(tmp_path / "gone.H")


def test_short_binary_raises(tmp_path):
    np.arange(4, dtype="<f4").tofile(tmp_path / "short.H@")
    (tmp_path / "short.H").write_text(
        'in="short.H@"\nn1=10\nesize=4 data_format="native_float"\n'
    )
    with pytest.raises(ValueError, match="holds"):
        sep.read(tmp_path / "short.H")


def test_write_validation(tmp_path):
    space = VectorSpace(axes=[Axis("x", 3)])
    with pytest.raises(ValueError, match="shape"):
        sep.write(tmp_path / "bad.H", space, torch.zeros(4))
    with pytest.raises(ValueError, match='kind="real"'):
        sep.write(tmp_path / "bad.H", space, torch.zeros(3, dtype=torch.complex64))
