"""Schema tests: pure pydantic/yaml — no torch needed."""

from __future__ import annotations

import pytest
import yaml

from swit.workflow.schema import (
    Config,
    apply_overrides,
    load_config,
    stage_config,
    validate_config,
)
from swit.workflow.template import TEMPLATE


def test_defaults_and_case_insensitive_names():
    cfg = validate_config(
        {
            "optimizer": {"method": "LBFGS"},
            "problem": {"misfit_fn": "L2", "regularizer": {"type": "Tikhonov"}},
            "physics": {"propagator": "Scalar"},
            "inference": {"strategy": "NUTS"},
            "monitor": {"method": "Double_Difference"},
        }
    )
    assert cfg.optimizer.method == "lbfgs"
    assert cfg.problem.misfit_fn == "l2"
    assert cfg.problem.regularizer.type == "tikhonov"
    assert cfg.physics.propagator == "scalar"
    assert cfg.inference.strategy == "nuts"
    assert cfg.monitor.method == "double_difference"
    assert cfg.project == "project" and cfg.output == "outputs"
    assert cfg.multiscale == [] and cfg.inputs.survey is None


def test_template_is_a_valid_config():
    raw = yaml.safe_load(TEMPLATE)
    cfg = validate_config(raw)
    assert cfg.inputs.survey == "inputs/survey.h5"
    assert cfg.optimizer.method == "lbfgs"
    assert cfg.problem.regularizer.type is None


@pytest.mark.parametrize(
    ("data", "needle"),
    [
        ({"optimizr": {}}, "did you mean 'optimizer'"),
        ({"optimizer": {"niter_maxx": 3}}, "did you mean 'niter_max'"),
        ({"problem": {"misfit_fn": "l3"}}, "unknown misfit"),
        ({"optimizer": {"method": "adam"}}, "unknown optimizer method"),
        ({"problem": {"preconditioner": {"smoother": [1.0]}}}, "smoother"),
        ({"problem": {"preprocessor": {"mute_percentile": 1.5}}}, "mute_percentile"),
        ({"multiscale": [{"tag": "a"}, {"tag": "a"}]}, "unique"),
        (
            {"multiscale": [{"tag": "a", "inputs": {"d_obss": "x"}}]},
            "unknown input keys",
        ),
    ],
)
def test_invalid_configs_report_dotted_paths(data, needle):
    with pytest.raises(ValueError, match=needle):
        validate_config(data)


def test_load_config_resolves_paths_against_the_file(tmp_path):
    sub = tmp_path / "proj"
    sub.mkdir()
    (sub / "config.yaml").write_text(
        "output: out\ninputs: {survey: in/s.h5}\n"
        "monitor: {d_mon: in/mon.h5}\n"
        "multiscale: [{tag: a, inputs: {d_obs: in/a.h5}}]\n"
    )
    cfg = load_config(sub / "config.yaml")
    assert cfg.output == str(sub / "out")
    assert cfg.inputs.survey == str(sub / "in" / "s.h5")
    assert cfg.monitor.d_mon == str(sub / "in" / "mon.h5")
    assert cfg.multiscale[0].inputs["d_obs"] == str(sub / "in" / "a.h5")


def test_load_config_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_config(tmp_path / "nope.yaml")


def test_apply_overrides_revalidates_and_rejects_unknown_paths():
    cfg = Config()
    cfg2 = apply_overrides(cfg, {"optimizer.niter_max": 30, "problem.misfit_fn": "GC"})
    assert cfg2.optimizer.niter_max == 30 and cfg2.problem.misfit_fn == "gc"
    assert cfg.optimizer.niter_max == 10  # untouched
    with pytest.raises(ValueError, match="no such key"):
        apply_overrides(cfg, {"optimizer.nitermax": 5})
    with pytest.raises(ValueError, match="no section"):
        apply_overrides(cfg, {"optimizr.niter_max": 5})
    with pytest.raises(ValueError, match="unknown misfit"):
        apply_overrides(cfg, {"problem.misfit_fn": "l3"})


def test_stage_config_merges_inputs_and_overrides():
    cfg = validate_config(
        {
            "inputs": {"survey": "s.h5", "m_int": "m.h5", "d_obs": "d.h5"},
            "multiscale": [
                {
                    "tag": "lo",
                    "inputs": {"d_obs": "d_lo.h5"},
                    "overrides": {"optimizer.niter_max": 3},
                },
                {"tag": "hi"},
            ],
        }
    )
    lo = stage_config(cfg, 0)
    assert lo.inputs.d_obs == "d_lo.h5" and lo.inputs.survey == "s.h5"
    assert lo.optimizer.niter_max == 3 and lo.multiscale == []
    hi = stage_config(cfg, 1)
    assert hi.inputs.d_obs == "d.h5" and hi.optimizer.niter_max == 10
