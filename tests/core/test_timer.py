"""Light behavior tests for ``swit.core.timer``.

``Timer`` accumulates across cycles, formats durations, and reports via
the ``swit`` logger — never ``print``.
"""

from __future__ import annotations

import logging
import time

from swit.core.timer import Timer


def test_timer_accumulates_across_cycles() -> None:
    t = Timer("bench")
    t.start()
    time.sleep(0.01)
    first = t.stop()
    assert first >= 0.01
    t.start()
    time.sleep(0.01)
    assert t.stop() > first  # accumulated, not restarted
    t.reset()
    assert t.elapsed == 0.0 and not t.running


def test_timer_value_while_running() -> None:
    t = Timer()
    t.start()
    time.sleep(0.005)
    assert t.value > 0.0
    assert t.running
    t.stop()
    assert t.value == t.elapsed


def test_timer_context_manager_logs_not_prints(capsys, caplog) -> None:
    with caplog.at_level(logging.INFO, logger="swit"):
        with Timer("ctx"):
            time.sleep(0.005)
    assert capsys.readouterr().out == ""  # library code never prints
    msgs = [r.getMessage() for r in caplog.records]
    assert any("[ctx] Finished in" in m for m in msgs)
    assert any(m.endswith("h:00m:00s") for m in msgs)  # hh:mm:ss, no millis


def test_timer_custom_logger() -> None:
    records = []

    class _Sink(logging.Handler):
        def emit(self, record):
            records.append(record.getMessage())

    lg = logging.getLogger("swit-test-timer")
    lg.addHandler(_Sink())
    lg.setLevel(logging.INFO)
    lg.propagate = False
    with Timer("custom", logger=lg):
        pass
    assert any("[custom] Finished in" in msg for msg in records)


def test_timer_format_elapsed() -> None:
    t = Timer()
    assert t.format_elapsed(90061.0) == "1 d 1 h 1 m 1 s"
    assert t.format_elapsed(59.0) == "59 s"
    assert t.format_elapsed(0.0) == "0 s"
    t.elapsed = 61.0
    assert t.format_elapsed() == "1 m 1 s"
