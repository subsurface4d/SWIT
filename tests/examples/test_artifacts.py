"""Example artifacts must reproduce the actual inversion inputs and objective."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from examples.helper.artifacts import read_bundle, save_inversion, write_bundle
from swit import io
from swit.core import runtime
from swit.core.spaces import DataSpace, ModelSpace, VectorSpace
from swit.operators.base import Operator
from swit.problem.problem import Problem
from swit.problem.preprocessors import TraceNormalizer, TraceWeighter


class Predict(Operator):
    def __init__(self):
        super().__init__(
            ModelSpace(n=(2, 3), d=(10.0, 20.0), fields=["vp"]),
            DataSpace(2, 3, 4, 0.01),
        )

    def forward(self, m, shot_idxs=None, **kw):
        nsrc = self.range.nsrc if shot_idxs is None else len(shot_idxs)
        return m.mean().expand(1, nsrc, 3, 4)


class Uniform(Operator):
    def __init__(self, space):
        super().__init__(VectorSpace((1,)), space)

    def forward(self, x, **kw):
        return x.reshape(1, 1, 1).expand(self.range.shape)


@pytest.mark.parametrize("normalized", [False, True])
def test_inversion_artifacts_roundtrip(tmp_path, normalized):
    with runtime.use(device="cpu", dtype="float64"):
        F = Predict()
        M = Uniform(F.domain)
        x0 = torch.tensor([1.0])
        mask = torch.tensor([[1.0, 0.0, 1.0], [0.0, 1.0, 1.0]])
        W = TraceNormalizer(F.range) if normalized else None
        observed = F(M(torch.tensor([3.0])))
        p = Problem(F, observed, x0, map=M, rec_mask=mask, preprocessor=W)
        result = SimpleNamespace(m=torch.tensor([2.0]), J_history=[4.0, 1.0])
        save_inversion(
            tmp_path,
            p,
            result,
            M(torch.tensor([3.0])),
            observed,
            bounds=(-1.0, 5.0),
            m_mask=torch.ones(1),
            d_mask=mask,
        )
        required = {
            "m_obs",
            "m_int",
            "m_fwi",
            "d_obs",
            "d_int",
            "d_fwi",
            "d_mask",
            "m_mask",
            "m_lb",
            "m_up",
            "misfit_map",
            "loss_history",
            "parameters_int",
            "parameters_fwi",
        }
        assert {f.stem for f in tmp_path.glob("*.h5")} == required
        for name, value in [
            ("m_obs", 3.0),
            ("m_int", 1.0),
            ("m_fwi", 2.0),
            ("d_obs", 3.0),
            ("d_int", 1.0),
            ("d_fwi", 2.0),
        ]:
            space, actual = io.read(tmp_path / f"{name}.h5")
            assert isinstance(space, ModelSpace if name.startswith("m") else DataSpace)
            torch.testing.assert_close(actual, torch.full_like(actual, value))
        torch.testing.assert_close(
            io.read(tmp_path / "misfit_map.h5")[1],
            p.misfit_map(result.m).to(torch.float64),
        )
        assert io.read(tmp_path / "m_up.h5")[1].shape == x0.shape
        assert io.read(tmp_path / "m_up.h5")[1].item() == 5.0


def test_preprocessor_window_is_not_applied_twice(tmp_path):
    with runtime.use(device="cpu", dtype="float64"):
        F = Predict()
        initial, truth = F.domain.ones(), 3 * F.domain.ones()
        window = torch.full(F.range.shape, 0.5)
        W = TraceWeighter(F.range, window)
        p = Problem(F, F(truth), initial, preprocessor=W)
        r = SimpleNamespace(m=2 * initial, J_history=[1.0, 0.25])
        save_inversion(tmp_path, p, r, truth, F(truth), d_mask=window)
        torch.testing.assert_close(
            io.read(tmp_path / "misfit_map.h5")[1], p.misfit_map(r.m)
        )
        assert torch.isneginf(io.read(tmp_path / "m_lb.h5")[1]).all()
        assert torch.isposinf(io.read(tmp_path / "m_up.h5")[1]).all()


def test_stage_bundle_roundtrip(tmp_path):
    with runtime.use(device="cpu", dtype="float64"):
        write_bundle(
            tmp_path / "stage",
            m_obs=np.arange(6).reshape(2, 3),
            nt=12,
            label="synthetic truth",
        )
        loaded = read_bundle(tmp_path / "stage")
        np.testing.assert_array_equal(loaded["m_obs"], np.arange(6).reshape(2, 3))
        assert loaded["nt"] == 12
        assert loaded["label"] == "synthetic truth"


def test_saved_waveforms_plot_without_running_physics(tmp_path, monkeypatch):
    from examples.helper.plotting import plot_results

    with runtime.use(device="cpu", dtype="float64"):
        F = Predict()
        truth = F.domain.full(3.0)
        observed = F(truth)
        p = Problem(F, observed, F.domain.ones())
        result = SimpleNamespace(m=F.domain.full(2.0), J_history=[4.0, 1.0])
        root = tmp_path / "outputs"
        save_inversion(root, p, result, truth, observed)

        def no_forward(*args, **kwargs):
            raise AssertionError("Plotting must not call a forward operator")

        monkeypatch.setattr(F, "forward", no_forward)
        plot_results(root)
        names = {f.stem for f in (tmp_path / "figures").rglob("*.html")}
        assert {"d_obs", "d_int", "d_fwi", "misfit_map", "loss_history"} <= names


def test_volume_models_are_plotted_individually(tmp_path):
    from examples.helper.artifacts import write_array
    from examples.helper.plotting import plot_results

    with runtime.use(device="cpu", dtype="float32"):
        space = ModelSpace(n=(3, 4, 5), d=(10.0, 10.0, 10.0), fields=["vp", "vs"])
        for name in ("m_obs", "m_int", "m_fwi"):
            write_array(tmp_path / "outputs" / f"{name}.h5", space.ones(), space)
        plot_results(tmp_path / "outputs")
        names = {f.stem for f in (tmp_path / "figures").rglob("*.html")}
        assert {
            f"{model}_{field}"
            for model in ("m_obs", "m_int", "m_fwi")
            for field in ("vp", "vs")
        } <= names
