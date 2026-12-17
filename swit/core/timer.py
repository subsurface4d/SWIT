"""Timer for benchmarking inversion phases.

A small accumulating stopwatch with context-manager and manual
start/stop usage. Reporting goes through the ``swit`` logger by default
(library code never prints) — pass an explicit logger to redirect.
"""

from __future__ import annotations

import logging
import time

from swit.core import runtime

__all__ = ["Timer"]


class Timer:
    """Accumulating timer for benchmarking phases of the inversion.

    Supports both context-manager and manual start/stop usage, and
    accumulates elapsed time across multiple start/stop cycles.

    Parameters
    ----------
    name : str, optional
        Label used when reporting the elapsed time (default ``"Task"``).
    logger : logging.Logger, optional
        Logger to report to; defaults to the ``swit`` runtime logger
        (silent unless configured via ``runtime.set_logger``).

    Examples
    --------
    >>> with Timer("physics forward"):
    ...     op(m)

    >>> timer = Timer("optimization")
    >>> timer.start()
    >>> timer.stop()
    0.0...
    """

    def __init__(self, name: str = "Task", logger: logging.Logger | None = None):
        self.name = name
        self.logger = logger if logger is not None else runtime.logger
        self.start_time: float | None = None
        self.elapsed: float = 0.0
        self.running: bool = False

    def start(self) -> None:
        """Start the timer if it is not already running."""
        if not self.running:
            self.start_time = time.perf_counter()
            self.running = True

    def stop(self) -> float:
        """Stop the timer and accumulate elapsed time.

        Returns
        -------
        float
            Total accumulated elapsed time in seconds.
        """
        if self.running:
            self.elapsed += time.perf_counter() - self.start_time
            self.running = False
        return self.elapsed

    def reset(self) -> None:
        """Reset the timer to zero."""
        self.elapsed = 0.0
        self.running = False
        self.start_time = None

    def __enter__(self) -> Timer:
        self.start()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.stop()
        self._log()

    def _log(self) -> None:
        """Report the formatted elapsed time to the logger."""
        hours, remainder = divmod(round(self.elapsed), 3600)
        minutes, seconds = divmod(remainder, 60)
        self.logger.info(
            "[%s] Finished in %02dh:%02dm:%02ds", self.name, hours, minutes, seconds
        )

    @property
    def value(self) -> float:
        """Elapsed seconds, including the running interval if active."""
        if self.running:
            return self.elapsed + (time.perf_counter() - self.start_time)
        return self.elapsed

    def format_elapsed(self, t: float | None = None) -> str:
        """Format an elapsed time as a ``"d h m s"`` string.

        Parameters
        ----------
        t : float, optional
            Seconds to format; defaults to the accumulated elapsed time.

        Returns
        -------
        str
            Human-readable duration, e.g. ``"1 d 2 h 3 m 4 s"``.
        """
        t = self.elapsed if t is None else t
        s = int(t)
        d, s = divmod(s, 86400)
        h, s = divmod(s, 3600)
        m, s = divmod(s, 60)

        parts = []
        if d:
            parts.append(f"{d} d")
        if h:
            parts.append(f"{h} h")
        if m:
            parts.append(f"{m} m")
        parts.append(f"{s} s")
        return " ".join(parts)
