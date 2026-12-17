"""Unit tests for swit.core.spaces."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from swit.core import runtime
from swit.core.spaces import Axis, DataSpace, ModelSpace, ProductSpace, VectorSpace


@pytest.fixture(autouse=True)
def _cpu32():
    with runtime.use(device="cpu", dtype="float32"):
        yield


class TestAxis:
    def test_coords_and_extent(self):
        ax = Axis("z", 5, 10.0, 100.0, "m")
        assert np.allclose(ax.coords, [100, 110, 120, 130, 140])
        assert ax.extent == (100.0, 140.0)
        assert ax.label == "z (m)"

    def test_categorical(self):
        ax = Axis("comp", 3)
        assert np.allclose(ax.coords, [0, 1, 2])

    def test_subset_slice_updates_origin_spacing(self):
        ax = Axis("x", 10, 2.0, 0.0, "m")
        sub = ax.subset(slice(2, 9, 3))
        assert (sub.n, sub.d, sub.o) == (3, 6.0, 4.0)

    def test_subset_matches_range_semantics(self):
        for sl in (slice(None), slice(1, 7, 2), slice(5, None, -2), slice(8, 2, -3)):
            ax = Axis("x", 9, 1.0)
            assert ax.subset(sl).n == len(range(*sl.indices(9)))

    def test_subset_fancy_is_irregular(self):
        sub = Axis("x", 10, 2.0).subset([1, 4, 5])
        assert (sub.n, sub.d) == (3, None)

    def test_negative_n_rejected(self):
        with pytest.raises(ValueError):
            Axis("x", -1)


class TestVectorSpace:
    def test_shape_from_axes_consistency(self):
        with pytest.raises(ValueError):
            VectorSpace(shape=(2, 3), axes=[Axis("a", 2), Axis("b", 4)])

    def test_flat_structured_roundtrip(self):
        sp = VectorSpace((3, 4))
        x = sp.randn()
        assert torch.equal(sp.to_structured(sp.to_flat(x)), x)

    def test_factories_respect_runtime_and_overrides(self):
        sp = VectorSpace((2, 2))
        assert sp.zeros().dtype == torch.float32
        assert sp.zeros(dtype=torch.float64).dtype == torch.float64
        with runtime.use(dtype="float64"):
            assert sp.ones().dtype == torch.float64

    def test_complex_kind(self):
        sp = VectorSpace((2, 3), kind="complex")
        z = sp.randn()
        assert z.is_complex()
        sp.check_vector(z)
        with pytest.raises(ValueError):
            sp.check_vector(torch.zeros(2, 3))

    def test_check_vector_errors(self):
        sp = VectorSpace((2, 3))
        with pytest.raises(ValueError):
            sp.check_vector(torch.zeros(3, 2))
        with pytest.raises(ValueError):
            sp.check_vector(torch.zeros(2, 3, dtype=torch.int64))
        with pytest.raises(ValueError):
            sp.check_vector("not a tensor")

    def test_to_tensor_shape_guard(self):
        sp = VectorSpace((2, 3))
        t = sp.to_tensor(np.ones((2, 3)))
        assert t.dtype == torch.float32
        with pytest.raises(ValueError):
            sp.to_tensor(np.ones((3, 2)))

    def test_subset_bool_mask_rejected(self):
        sp = VectorSpace((4, 5))
        with pytest.raises(TypeError):
            sp.subset(torch.tensor([True, False, True, False]), dim=0)

    def test_axis_lookup(self):
        sp = VectorSpace(axes=[Axis("a", 2), Axis("b", 3)])
        assert sp.axis("b").n == 3
        assert sp.axis_index("b") == 1
        with pytest.raises(KeyError):
            sp.axis("zz")

    def test_equality_and_hash(self):
        a = VectorSpace((2, 3))
        b = VectorSpace((2, 3))
        assert a == b and hash(a) == hash(b)
        assert a != VectorSpace((2, 3), kind="complex")


class TestModelSpace:
    def test_grid_accessors(self):
        sp = ModelSpace(n=(10, 20), d=(5.0, 4.0), o=(0.0, 100.0), fields=["vp", "ro"])
        assert sp.shape == (2, 10, 20)
        assert (sp.nz, sp.nx, sp.ny) == (10, 20, None)
        assert (sp.dz, sp.dx) == (5.0, 4.0)
        assert sp.ox == 100.0
        assert sp.extent == [(0.0, 45.0), (100.0, 176.0)]
        assert sp.field_index("ro") == 1
        assert sp.units == ("m/s", "kg/m³")

    def test_3d(self):
        sp = ModelSpace(n=(4, 5, 6), d=(1.0, 2.0, 3.0))
        assert sp.spatial_ndim == 3 and sp.ny == 5 and sp.dy == 2.0

    def test_validation(self):
        with pytest.raises(ValueError):
            ModelSpace(n=(10,), d=(1.0,))
        with pytest.raises(ValueError):
            ModelSpace(n=(4, 5), d=(1.0,))
        with pytest.raises(ValueError):
            ModelSpace(n=(4, 5), d=(1.0, 1.0), fields=["vp", "vp"])

    def test_field_subset_keeps_metadata(self):
        sp = ModelSpace(n=(4, 5), d=(1.0, 1.0), fields=["vp", "vs", "ro"])
        sub = sp.subset([0, 2], dim=0)
        assert sub.shape == (2, 4, 5)
        assert sub.fields == ("vp", "ro")

    def test_spatial_subset_keeps_fields(self):
        sp = ModelSpace(n=(4, 5), d=(1.0, 1.0), fields=["vp"])
        sub = sp.subset(slice(0, 2), dim=1)
        assert sub.fields == ("vp",) and sub.nz == 2


class TestDataSpace:
    def test_accessors(self):
        sp = DataSpace(nsrc=4, nrec=8, nt=100, dt=0.002, components=("vx", "vz"))
        assert sp.shape == (2, 4, 8, 100)
        assert (sp.ncomp, sp.nsrc, sp.nrec, sp.nt) == (2, 4, 8, 100)
        assert sp.dt == 0.002 and sp.fs == 500.0
        assert len(sp.time) == 100

    def test_component_subset(self):
        sp = DataSpace(nsrc=2, nrec=3, nt=10, dt=0.001, components=("vx", "vz"))
        sub = sp.subset([1], dim=0)
        assert sub.components == ("vz",) and sub.shape == (1, 2, 3, 10)

    def test_src_subset_for_batching(self):
        sp = DataSpace(nsrc=6, nrec=3, nt=10, dt=0.001)
        sub = sp.subset([0, 4], dim=1)
        assert sub.shape == (1, 2, 3, 10) and sub.components == ("pr",)

    def test_validation(self):
        with pytest.raises(ValueError):
            DataSpace(nsrc=1, nrec=1, nt=1, dt=-1.0)
        with pytest.raises(ValueError):
            DataSpace(nsrc=1, nrec=1, nt=1, dt=0.1, components=())


class TestProductSpace:
    def test_split_concat_roundtrip(self):
        m = ModelSpace(n=(3, 4), d=(1.0, 1.0))
        v = VectorSpace((5,))
        ps = ProductSpace([m, v])
        assert ps.size == m.size + v.size
        x = ps.randn()
        parts = ps.split(x)
        assert parts[0].shape == (1, 3, 4) and parts[1].shape == (5,)
        assert torch.equal(ps.concat(parts), x)

    def test_nested(self):
        v = VectorSpace((3,))
        inner = ProductSpace([v, v])
        outer = ProductSpace([inner, v])
        x = outer.randn()
        parts = outer.split(x)
        assert isinstance(parts[0], tuple) and len(parts[0]) == 2
        assert torch.equal(outer.concat(parts), x)

    def test_mixed_kind_rejected(self):
        with pytest.raises(ValueError):
            ProductSpace([VectorSpace((2,)), VectorSpace((2,), kind="complex")])

    def test_check_vector_both_forms(self):
        v = VectorSpace((3,))
        ps = ProductSpace([v, v])
        ps.check_vector(ps.zeros())
        ps.check_vector((v.zeros(), v.zeros()))
        with pytest.raises(ValueError):
            ps.check_vector((v.zeros(),))

    def test_concat_sequence_for_plain_part_rejected(self):
        v = VectorSpace((3,))
        ps = ProductSpace([v, v])
        with pytest.raises(ValueError):
            ps.concat(([v.zeros()], v.zeros()))

    def test_subset_unsupported(self):
        ps = ProductSpace([VectorSpace((3,))])
        with pytest.raises(NotImplementedError):
            ps.subset([0], dim=0)


# ---------------------------------------------------------------------------
# Regression: validation gaps found in the 1.0 release review
# ---------------------------------------------------------------------------
def test_axis_rejects_zero_spacing():
    with pytest.raises(ValueError, match="nonzero"):
        Axis("z", 8, d=0.0)


def test_vector_space_rejects_duplicate_axis_names():
    with pytest.raises(ValueError, match="duplicate axis names"):
        VectorSpace(axes=[Axis("x", 2), Axis("x", 3)])


def test_subset_fancy_indices_bounds_checked():
    space = VectorSpace((4,))
    with pytest.raises(ValueError, match="out of bounds"):
        space.subset([99])
    with pytest.raises(ValueError, match="out of bounds"):
        space.subset([-1])
    with pytest.raises(TypeError, match="boolean masks"):
        space.subset([True, False, True, False])


def test_product_space_subclass_eq_hash_consistent():
    """Equal objects must hash equal: subclasses never compare equal to a
    base ProductSpace (exact-type semantics, like VectorSpace)."""

    class MyPS(ProductSpace):
        pass

    p1 = ProductSpace([VectorSpace((2,)), VectorSpace((3,))])
    p2 = MyPS([VectorSpace((2,)), VectorSpace((3,))])
    assert p1 != p2
    assert p1 == ProductSpace([VectorSpace((2,)), VectorSpace((3,))])


def test_with_fields_after_irregular_subset_raises():
    M = ModelSpace(n=(8, 8), d=(10.0, 10.0), fields=["vp"])
    sub = M.subset([0, 2, 5], dim=1)  # irregular z-subset -> d=None
    assert sub.d[0] is None
    with pytest.raises(ValueError, match="regular grid"):
        sub.with_fields(["vp", "rho"])


def test_dataspace_dt_none_after_irregular_time_subset():
    D = DataSpace(nsrc=1, nrec=2, nt=16, dt=0.004)
    sub = D.subset([0, 3, 7], dim=3)
    assert sub.dt is None
    assert sub.fs is None
