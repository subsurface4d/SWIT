"""Iteration reporting and optimization history.

A small, extensible observer layer. The driver emits three events —
``on_start`` / ``on_iteration`` / ``on_finish`` — to a group of
:class:`Reporter` objects. Built-in reporters:

* :class:`HistoryReporter` — always on; collects a structured per-iteration
  record list, returned to the caller as ``result["history"]``.
* :class:`ConsoleReporter` — enabled by ``verbose=True``; prints an aligned
  progress table to the console.
* :class:`FileReporter` — writes the same table (without color) to a log file.

Adding a sink (a TensorBoard writer, a live plot, a metrics push) is a new
:class:`Reporter` subclass passed via ``reporters=[...]`` — no driver changes.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Any, Sequence

from swit.core import distributed

__all__ = [
    "Reporter",
    "HistoryReporter",
    "ConsoleReporter",
    "FileReporter",
    "ReporterGroup",
    "build_reporters",
]


class Reporter:
    """Observer interface. Subclass and override the events you care about."""

    def on_start(self, **info: Any) -> None: ...
    def on_iteration(self, record: dict[str, Any]) -> None: ...
    def on_finish(self, result: dict[str, Any]) -> None: ...


class HistoryReporter(Reporter):
    """Collect per-iteration metric records into ``self.records`` (a list of dicts)."""

    def __init__(self) -> None:
        self.records: list[dict[str, Any]] = []

    def on_iteration(self, record: dict[str, Any]) -> None:
        self.records.append(dict(record))


class ReporterGroup(Reporter):
    """Fan each event out to a list of reporters."""

    def __init__(self, reporters: Sequence[Reporter]) -> None:
        self.reporters = list(reporters)

    def on_start(self, **info: Any) -> None:
        for r in self.reporters:
            r.on_start(**info)

    def on_iteration(self, record: dict[str, Any]) -> None:
        for r in self.reporters:
            r.on_iteration(record)

    def on_finish(self, result: dict[str, Any]) -> None:
        for r in self.reporters:
            r.on_finish(result)

    @property
    def records(self) -> list[dict[str, Any]]:
        for r in self.reporters:
            if isinstance(r, HistoryReporter):
                return r.records
        return []


# --------------------------------------------------------------------------- #
#  Table layout shared by the console and file reporters
# --------------------------------------------------------------------------- #
_WIDTH = 64
_HEADER = f"{'iter':>5} {'cost':>13} {'cost/c0':>11} {'‖grad‖':>11} {'step':>9} {'ls':>4}"
_STATUS = {
    "converged": ("green", "Converged"),
    "max_iter": ("yellow", "Max iteration"),
    "linesearch_failed": ("red", "Line search failed"),
    "nan_cost": ("red", "Objective became NaN"),
    "nonfinite_grad": ("red", "Gradient became NaN"),
    "interrupted": ("yellow", "Interrupted"),
}


class _Style:
    """ANSI helpers; a disabled style returns text unchanged (for files/non-TTY)."""

    def __init__(self, enabled: bool) -> None:
        self.on = enabled

    def _w(self, code: str, s: str) -> str:
        return f"\033[{code}m{s}\033[0m" if self.on else s

    def dim(self, s):    return self._w("2", s)
    def bold(self, s):   return self._w("1", s)
    def green(self, s):  return self._w("32", s)
    def yellow(self, s): return self._w("33", s)
    def red(self, s):    return self._w("31", s)
    def cyan(self, s):   return self._w("36", s)


class _TableReporter(Reporter):
    """Formats the progress table; subclasses send lines to a concrete sink."""

    def __init__(self, color: bool) -> None:
        self.s = _Style(color)
        self._t0 = 0.0

    def _write(self, line: str) -> None:  # pragma: no cover - overridden
        raise NotImplementedError

    def _rule(self, ch: str = "─") -> str:
        return self.s.dim(ch * _WIDTH)

    def on_start(self, **info: Any) -> None:
        self._t0 = time.perf_counter()
        method = str(info.get("method", "")).upper()
        self._write(self._rule("━"))
        self._write(" " + self.s.bold(f"SWIT · {method} optimization"))
        self._write(self._rule("━"))
        self._write(
            f" max iters {info.get('niter_max', '?'):<6}"
            f"  tolerance {info.get('conv', float('nan')):.1e}"
            f"  scale {info.get('scale', float('nan')):.2e}"
        )
        self._write(self._rule())
        self._write(self.s.dim(_HEADER))
        self._write(self._rule())

    def on_iteration(self, r: dict[str, Any]) -> None:
        k = r["niter"]
        step = "     –" if k == 0 else f"{r['alpha']:.2e}"
        nls = "   –" if k == 0 else f"{r['n_ls']:>4d}"
        self._write(
            f"{k:>5d} {r['cost']:>13.6e} {r['rel_cost']:>11.3e} "
            f"{r['g_norm']:>11.3e} {step:>9} {nls}"
        )

    def on_finish(self, result: dict[str, Any]) -> None:
        elapsed = time.perf_counter() - self._t0
        reason = result.get("stop_reason", "")
        color, text = _STATUS.get(reason, ("cyan", reason))
        J = result.get("J_history") or [float("nan")]
        drop = f"{J[0]:.3e} to {J[-1]:.3e}"
        self._write(self._rule())
        self._write(
            " " + getattr(self.s, color)(text)
            + self.s.dim(f"  ·  {result.get('niter', 0)} iters  ·  cost {drop}")
        )
        self._write(self.s.dim(f"   {result.get('n_grad_evals', 0)} gradient evals  ·  {elapsed:.2f} s"))
        self._write(self._rule("━"))


class ConsoleReporter(_TableReporter):
    """Print an aligned progress table to the console (rank 0 only).

    Parameters
    ----------
    stream : text stream, optional
        Defaults to ``sys.stdout``.
    color : bool, optional
        Force ANSI color on/off; default auto-detects a TTY.
    """

    def __init__(self, stream=None, color: bool | None = None) -> None:
        self.stream = stream if stream is not None else sys.stdout
        if color is None:
            color = bool(getattr(self.stream, "isatty", lambda: False)())
        super().__init__(color)

    def _write(self, line: str) -> None:
        if distributed.is_main():
            print(line, file=self.stream, flush=True)


class FileReporter(_TableReporter):
    """Write the progress table (without color) to a log file (rank 0 only)."""

    def __init__(self, path: str | Path) -> None:
        super().__init__(color=False)
        self.path = Path(path)
        self._fh = None

    def on_start(self, **info: Any) -> None:
        if distributed.is_main():
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self._fh = open(self.path, "w")
        super().on_start(**info)

    def on_finish(self, result: dict[str, Any]) -> None:
        super().on_finish(result)
        if self._fh is not None:
            self._fh.close()
            self._fh = None

    def _write(self, line: str) -> None:
        if self._fh is not None:
            self._fh.write(line + "\n")
            self._fh.flush()


def build_reporters(verbose: bool = True, extra: Sequence[Reporter] | None = None) -> ReporterGroup:
    """Assemble the reporter group: always-on history, console if ``verbose``, plus extras."""
    reps: list[Reporter] = [HistoryReporter()]
    if verbose:
        reps.append(ConsoleReporter())
    if extra:
        reps.extend(extra)
    return ReporterGroup(reps)
