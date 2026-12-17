"""Typer CLI — the ``swit`` entry point::

    swit init  [dir] [--force]                 # write a commented config.yaml
    swit check config.yaml --task TASK         # validate config + input files
    swit run   config.yaml --task TASK [--tag] # forward|inversion|monitor|uncertainty
    swit plot  <file | output-dir> [--tag]     # quick-look figures (viewer presets)
    swit dashboard [results-root] [--port]     # read-only Dash results browser
    swit --version

Under ``torchrun`` the same ``run`` command is the distributed program
(``torchrun --nproc_per_node=4 -m swit.workflow.cli run config.yaml --task
inversion``). This is the only module in the library that prints (via
``typer.echo``); it is imported exclusively by the console entry point
(``swit = "swit.workflow.cli:app"``), never by ``import swit``.
"""

from __future__ import annotations

import json
import logging
import sys
from pathlib import Path

import typer

__all__ = ["app", "main"]

app = typer.Typer(
    name="swit",
    help="SWIT — Seismic Waveform Inference Toolbox.",
    no_args_is_help=True,
    add_completion=False,
    context_settings={"help_option_names": ["-h", "--help"]},
    pretty_exceptions_enable=False,
)

#: set by the app callback; ``--verbose`` re-raises instead of reporting
_STATE = {"verbose": False}


def _version() -> str:
    from importlib import metadata

    try:
        return metadata.version("swit")
    except metadata.PackageNotFoundError:  # source tree, not installed
        return "dev"


def _version_callback(value: bool) -> None:
    if value:
        typer.echo(f"swit {_version()}")
        raise typer.Exit()


def _task_argument(value: str) -> str:
    from swit.workflow.schema import TASKS

    if value not in TASKS:
        raise typer.BadParameter(
            f"{value!r} is not one of {', '.join(TASKS)}"
        )
    return value


def _fail(exc: Exception) -> None:
    """The CLI boundary reports, never tracebacks (unless ``--verbose``)."""
    if _STATE["verbose"]:
        raise exc
    typer.echo(f"[failed] {type(exc).__name__}: {exc}", err=True)
    raise typer.Exit(code=1) from None


@app.callback()
def main_options(
    version: bool = typer.Option(
        False,
        "--version",
        callback=_version_callback,
        is_eager=True,
        help="Print the SWIT version and exit.",
    ),
    verbose: bool = typer.Option(
        False, "--verbose", "-v", help="Debug logging + full tracebacks."
    ),
) -> None:
    """SWIT — Seismic Waveform Inference Toolbox."""
    _STATE["verbose"] = verbose


# ---------------------------------------------------------------------------
# init
# ---------------------------------------------------------------------------
@app.command()
def init(
    dest: Path = typer.Argument(
        Path("."), help="Project folder (created if missing)."
    ),
    force: bool = typer.Option(
        False, "--force", "-f", help="Overwrite an existing config.yaml."
    ),
) -> None:
    """Scaffold a project folder with a commented config.yaml."""
    from swit.workflow.template import TEMPLATE

    path = dest / "config.yaml"
    if path.exists() and not force:
        typer.echo(f"{path} exists (use --force to overwrite)", err=True)
        raise typer.Exit(code=1)
    try:
        dest.mkdir(parents=True, exist_ok=True)
        path.write_text(TEMPLATE)
    except OSError as exc:
        _fail(exc)
    typer.echo(
        f"wrote {path}\nnext: edit it, then `swit check {path} --task inversion`"
    )


# ---------------------------------------------------------------------------
# check
# ---------------------------------------------------------------------------
@app.command()
def check(
    config: Path = typer.Argument(..., help="Config file to validate."),
    task: str = typer.Option(
        ..., "--task", "-t", callback=_task_argument, help="Task to check for."
    ),
) -> None:
    """Validate a config and its input files."""
    from swit.workflow.runner import Runner

    try:
        runner = Runner.from_yaml(config)
        files = runner.check(task)
    except Exception as exc:
        _fail(exc)
        return
    typer.echo(f"config OK: {config}  [task: {task}]  output: {runner.output}")
    for label, path in files.items():
        typer.echo(f"  {label:<22s} {path}")


# ---------------------------------------------------------------------------
# run
# ---------------------------------------------------------------------------
@app.command()
def run(
    config: Path = typer.Argument(..., help="Config file to run."),
    task: str = typer.Option(
        ..., "--task", "-t", callback=_task_argument, help="Task to run."
    ),
    tag: str = typer.Option(
        "", "--tag", help="Tag for output file names (e.g. 'test' -> m_fwi_test.h5)."
    ),
) -> None:
    """Run a task (works unchanged under ``torchrun``)."""
    from swit.core import distributed, runtime
    from swit.workflow.runner import Runner

    try:
        runner = Runner.from_yaml(config)
        runtime.set_logger(
            logging.DEBUG if _STATE["verbose"] else runner.cfg.log_level
        )
        if distributed.is_main():
            suffix = f" tag={tag}" if tag else ""
            typer.echo(f"running {task!r}{suffix} -> {runner.output}")
        runner.run(task, tag)
    except KeyboardInterrupt:
        typer.echo("[interrupted]", err=True)
        raise typer.Exit(code=130) from None
    except Exception as exc:
        _fail(exc)
        return
    if distributed.is_main():
        typer.echo(f"[done] {task} -> {runner.output}")


# ---------------------------------------------------------------------------
# plot
# ---------------------------------------------------------------------------
@app.command()
def plot(
    target: Path = typer.Argument(
        ..., help="A swit output file, or an output directory."
    ),
    tag: str = typer.Option(
        "", "--tag", help="Output-file tag to plot (directories), e.g. 2_6Hz."
    ),
    isrc: int = typer.Option(0, "--isrc", help="Shot index for data figures."),
    obs: Path | None = typer.Option(
        None, "--obs", help="Observed-data file to compare d_fwi_<tag> against."
    ),
) -> None:
    """Quick-look figures for one file, or an output directory's tagged files."""
    try:
        figures = _collect_figures(target, tag, isrc, obs)
    except Exception as exc:
        _fail(exc)
        return
    if not figures:
        typer.echo(f"nothing to plot in {target} (tag={tag!r})", err=True)
        raise typer.Exit(code=1)
    for fig in figures:
        fig.show()
    typer.echo(f"opened {len(figures)} figure(s)")


def _collect_figures(
    target: Path, tag: str, isrc: int, obs: Path | None
) -> list:
    import numpy as np

    from swit.io.base import read
    from swit.viewer import presets

    figures: list = []
    tag = f"_{tag.lstrip('_')}" if tag else ""
    if target.is_dir():
        for name in ("m_fwi", "dm", "posterior_mean", "posterior_std"):
            if (f := target / f"{name}{tag}.h5").is_file():
                figures.append(presets.plot_model(*reversed(read(f))))
        if (f := target / f"J_history{tag}.json").is_file():
            figures.append(
                presets.plot_loss_curve(json.loads(f.read_text())["J_history"])
            )
        if (f := target / f"d_fwi{tag}.h5").is_file():
            space, syn = read(f)
            if obs is not None:
                observed = read(obs)[1]
                figures.append(
                    presets.plot_data_comparison(observed, syn, space, isrc=isrc)
                )
            else:
                figures.append(presets.plot_data(syn, space, isrc=isrc))
        if (f := target / f"loss_fwi{tag}.npy").is_file():
            figures.append(presets.plot_loss_map(np.load(f)))
    elif target.suffix == ".json":
        figures.append(
            presets.plot_loss_curve(json.loads(target.read_text())["J_history"])
        )
    else:
        space, data = read(target)
        if hasattr(space, "nsrc"):
            figures.append(presets.plot_data(data, space, isrc=isrc))
        else:
            figures.append(presets.plot_model(data, space))
    return figures


# ---------------------------------------------------------------------------
# dashboard
# ---------------------------------------------------------------------------
@app.command()
def dashboard(
    results_root: Path = typer.Argument(
        Path("."), help="Results root to browse (scanned recursively)."
    ),
    port: int = typer.Option(8050, "--port", help="HTTP port."),
    debug: bool = typer.Option(
        False, "--debug", help="Dash dev tools / hot reload."
    ),
) -> None:
    """Launch the read-only Dash results browser (lazy import)."""
    import importlib

    try:
        dash_app = importlib.import_module("swit.dashboard.app")
    except ImportError as exc:  # pragma: no cover - environment-dependent
        typer.echo(
            f"the dashboard extra is not installed ({exc}); "
            f"run: pip install swit-suite[dashboard]",
            err=True,
        )
        raise typer.Exit(code=1) from None
    try:
        dash_app.main(results_root, port=port, debug=debug)
    except ImportError as exc:  # dash itself missing
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=1) from None


def main(argv: list[str] | None = None) -> int:
    """Programmatic entry point: run the app, return an exit code.

    ``--verbose`` failures re-raise out of here (the boundary contract),
    everything else comes back as the process exit code.
    """
    try:
        app(args=argv, prog_name="swit")
    except SystemExit as exc:
        code = exc.code
        return code if isinstance(code, int) else int(bool(code))
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
