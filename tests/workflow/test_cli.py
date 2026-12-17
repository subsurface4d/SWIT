"""CLI tests through ``main(argv)`` — argument handling and ``init``/``check``
without ever launching physics. ``main`` wraps the Typer app and returns
its exit code, so the tests read like the old argparse ones."""

from __future__ import annotations

import pytest

from swit.workflow.cli import main
from swit.workflow.template import TEMPLATE


def test_version(capsys):
    assert main(["--version"]) == 0
    assert "swit" in capsys.readouterr().out


def test_no_command_shows_usage():
    assert main([]) == 2


def test_help_lists_all_commands(capsys):
    assert main(["--help"]) == 0
    out = capsys.readouterr().out
    for command in ("init", "check", "run", "plot", "dashboard"):
        assert command in out


def test_run_requires_a_known_task(tmp_path):
    (tmp_path / "config.yaml").write_text("project: x\n")
    assert main(["run", str(tmp_path / "config.yaml"), "--task", "migration"]) == 2


def test_init_writes_template_and_refuses_overwrite(tmp_path, capsys):
    dest = tmp_path / "proj"
    assert main(["init", str(dest)]) == 0
    assert (dest / "config.yaml").read_text() == TEMPLATE
    assert main(["init", str(dest)]) == 1
    assert "use --force" in capsys.readouterr().err
    assert main(["init", str(dest), "--force"]) == 0


def test_check_reports_missing_inputs(tmp_path, capsys):
    (tmp_path / "config.yaml").write_text("inputs: {survey: s.h5}\n")
    assert main(["check", str(tmp_path / "config.yaml"), "--task", "inversion"]) == 1
    err = capsys.readouterr().err
    assert "[failed]" in err and "m_int" in err and "d_obs" in err


def test_check_reports_absent_files(tmp_path, capsys):
    (tmp_path / "config.yaml").write_text(
        "inputs: {survey: s.h5, m_int: m.h5, d_obs: d.h5}\n"
    )
    assert main(["check", str(tmp_path / "config.yaml"), "--task", "inversion"]) == 1
    err = capsys.readouterr().err
    assert "input files not found" in err and str(tmp_path / "s.h5") in err


def test_check_passes_when_files_exist(tmp_path, capsys):
    for name in ("s.h5", "m.h5", "d.h5", "lo.h5"):
        (tmp_path / name).write_bytes(b"")
    (tmp_path / "config.yaml").write_text(
        "inputs: {survey: s.h5, m_int: m.h5, d_obs: d.h5}\n"
        "multiscale: [{tag: lo, inputs: {d_obs: lo.h5}}, {tag: hi}]\n"
    )
    assert main(["check", str(tmp_path / "config.yaml"), "--task", "inversion"]) == 0
    out = capsys.readouterr().out
    assert "config OK" in out and "lo.d_obs" in out


def test_check_invalid_yaml_key_is_reported(tmp_path, capsys):
    (tmp_path / "config.yaml").write_text("optimizr: {method: lbfgs}\n")
    assert main(["check", str(tmp_path / "config.yaml"), "--task", "forward"]) == 1
    assert "did you mean 'optimizer'" in capsys.readouterr().err


def test_verbose_reraises(tmp_path):
    (tmp_path / "config.yaml").write_text("optimizr: {}\n")
    with pytest.raises(ValueError):
        main(["-v", "check", str(tmp_path / "config.yaml"), "--task", "forward"])


def test_dashboard_missing_dash_reports(monkeypatch, tmp_path, capsys):
    """Without dash installed the command fails with the install hint."""
    import builtins

    real_import = builtins.__import__

    def no_dash(name, *args, **kwargs):
        if name == "dash" or name.startswith("dash."):
            raise ImportError("No module named 'dash'")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", no_dash)
    assert main(["dashboard", str(tmp_path)]) == 1
    assert "dash" in capsys.readouterr().err
