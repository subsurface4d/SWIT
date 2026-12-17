"""The YAML example runner must export complete artifacts for every stage."""

import pytest
import torch

from examples.helper.workflow import ExampleRunner
from swit import Acquisition, ModelSpace, io, runtime
from swit.io.hdf5 import write_acquisition
from swit.signals.wavelets import ricker
from swit.workflow.schema import validate_config


def test_workflow_stage_artifacts(tmp_path):
    pytest.importorskip("deepwave")
    from swit.physics import ScalarPropagator

    with runtime.use(device="cpu", dtype="float32"):
        space = ModelSpace(n=(16, 16), d=(10.0, 10.0), fields=["vp"])
        acq = Acquisition.regular_2d(
            nsrc=1,
            src_x0=30.0,
            src_dx=10.0,
            src_z=10.0,
            nrec=3,
            rec_x0=10.0,
            rec_dx=20.0,
            rec_z=10.0,
            nt=120,
            dt=0.002,
            wavelet=ricker(f0=20.0, nt=120, dt=0.002),
        )
        F = ScalarPropagator(space, acq, npml=5, f0=20.0)
        truth = space.full(1800.0)
        for name, model in [
            ("m_obs", truth),
            ("m_int", space.full(1500.0)),
            ("m_lb", space.full(1200.0)),
            ("m_up", space.full(2200.0)),
        ]:
            io.write(tmp_path / f"{name}.h5", space, model)
        io.write(tmp_path / "d_obs.h5", F.range, F.simulate(truth))
        write_acquisition(tmp_path / "survey.h5", acq)
        cfg = validate_config(
            {
                "output": str(tmp_path / "outputs"),
                "device": "cpu",
                "dtype": "float32",
                "inputs": {
                    "survey": str(tmp_path / "survey.h5"),
                    "m_int": str(tmp_path / "m_int.h5"),
                    "d_obs": str(tmp_path / "d_obs.h5"),
                    "m_lb": str(tmp_path / "m_lb.h5"),
                    "m_ub": str(tmp_path / "m_up.h5"),
                },
                "physics": {"propagator": "scalar", "options": {"npml": 5, "f0": 20.0}},
                "optimizer": {"niter_max": 1, "bound": True},
                "multiscale": [{"tag": "first"}, {"tag": "second"}],
            }
        )
        ExampleRunner(cfg).run("inversion")
        required = {
            "m_obs",
            "m_int",
            "m_fwi",
            "d_obs",
            "d_int",
            "d_fwi",
            "m_mask",
            "d_mask",
            "m_lb",
            "m_up",
            "misfit_map",
            "loss_history",
        }
        for tag in ("first", "second"):
            folder = tmp_path / "outputs" / tag
            assert required <= {p.stem for p in folder.glob("*.h5")}
        first = io.read(tmp_path / "outputs/first/m_fwi.h5")[1]
        second = io.read(tmp_path / "outputs/second/m_int.h5")[1]
        torch.testing.assert_close(first, second)
