"""An in-place progress bar for runs long enough that silence is indistinguishable
from a hang.

A Stage-1 pass over the analysis corpus is tens of thousands of API calls over many
hours, and the failure modes it has actually shown are all gradual: one provider
starts queueing, throughput decays, the extractor begins answering false to
everything. None of those raise, so the only way to see them while there is still
time to act is a line that keeps reporting rate and health rather than only totals.

Two details matter more than the bar itself. The rate is windowed, because a
cumulative average over thousands of fast early items hides a slowdown for hours.
And the bar writes to stderr, leaving stdout clean for the summary JSON, so a run
whose output is redirected still yields a parseable file while the console stays
readable. When stderr is not a terminal the carriage returns are dropped and the
same information is emitted as periodic whole lines, since a log full of overwritten
partial lines is worse than no log.
"""

from __future__ import annotations

import shutil
import sys
import time
from collections import deque
from typing import IO, Mapping


def format_duration(seconds: float) -> str:
    """Compact duration: seconds under a minute, then minutes, then hours."""
    if seconds < 0 or seconds != seconds or seconds == float("inf"):
        return "--"
    if seconds < 60:
        return f"{seconds:.0f}s"
    if seconds < 5400:
        return f"{seconds / 60:.0f}m"
    return f"{seconds / 3600:.1f}h"


class ProgressBar:
    """Single-line progress for a loop with a known item count.

    Not thread-safe by design: it is driven from the one thread that consumes
    completed futures, so adding a lock would only hide a misuse.
    """

    def __init__(
        self,
        total: int,
        *,
        label: str = "",
        mode: str = "auto",
        stream: IO[str] | None = None,
        width: int | None = None,
        min_interval_s: float = 0.4,
        line_every: int = 20,
        window: int = 12,
    ) -> None:
        if mode not in ("auto", "plain", "off"):
            raise ValueError("mode must be 'auto', 'plain' or 'off'")
        self.total = max(0, int(total))
        self.label = label
        self.stream = stream if stream is not None else sys.stderr
        self.min_interval_s = min_interval_s
        self.line_every = max(1, line_every)
        self.done = 0
        self._started = time.monotonic()
        self._last_render = 0.0
        self._last_line_at = 0
        self._painted = False
        self._closed = False
        self._recent: deque[tuple[float, int]] = deque(
            [(self._started, 0)], maxlen=max(2, window)
        )
        self.enabled = mode != "off"
        self._interactive = mode == "auto" and bool(
            getattr(self.stream, "isatty", lambda: False)()
        )
        if width is not None:
            self.width = max(4, width)
        else:
            columns = shutil.get_terminal_size((100, 24)).columns
            # Leave room for the counters and the caller's fields; the bar is the
            # least informative part of the line and so the part that gives way.
            self.width = max(10, min(30, columns - 72))

    @property
    def elapsed_s(self) -> float:
        return time.monotonic() - self._started

    def _windowed_rate(self) -> float:
        """Items per minute over the recent window, not over the whole run."""
        now = time.monotonic()
        oldest_at, oldest_done = self._recent[0]
        span_min = (now - oldest_at) / 60.0
        if span_min <= 0:
            return 0.0
        return (self.done - oldest_done) / span_min

    def _compose(self) -> str:
        fraction = self.done / self.total if self.total else 1.0
        filled = int(round(self.width * fraction))
        bar = "#" * filled + "-" * (self.width - filled)
        rate = self._windowed_rate()
        remaining = self.total - self.done
        eta = remaining / rate * 60.0 if rate > 0 else float("inf")
        head = f"{self.label} " if self.label else ""
        return (
            f"{head}[{bar}] {self.done}/{self.total} {fraction:>4.0%}  "
            f"{rate:>5.1f}/min  eta {format_duration(eta):>5}  "
            f"ran {format_duration(self.elapsed_s):>5}"
        )

    def _clear(self) -> None:
        if self._interactive and self._painted:
            self.stream.write("\r" + " " * shutil.get_terminal_size((100, 24)).columns)
            self.stream.write("\r")
            self._painted = False

    def _emit(self, text: str) -> None:
        if self._interactive:
            self._clear()
            self.stream.write(text)
            self._painted = True
        else:
            self.stream.write(text + "\n")
        self.stream.flush()

    def update(self, done: int | None = None, fields: Mapping[str, object] = {}) -> None:
        """Advance to ``done`` (or by one) and repaint if it is time to."""
        self.done = self.done + 1 if done is None else int(done)
        self._recent.append((time.monotonic(), self.done))
        if self.total and self.done >= self.total:
            self._render(fields, force=True)
            return
        if self._interactive:
            now = time.monotonic()
            if now - self._last_render < self.min_interval_s:
                return
            self._last_render = now
            self._render(fields)
        elif self.done - self._last_line_at >= self.line_every:
            self._last_line_at = self.done
            self._render(fields)

    def _render(self, fields: Mapping[str, object], force: bool = False) -> None:
        if self._closed or not self.enabled or not self.total:
            return
        if force and self._interactive:
            self._last_render = time.monotonic()
        extra = "  ".join(f"{key}={value}" for key, value in fields.items())
        self._emit(self._compose() + (f"  {extra}" if extra else ""))

    def write(self, message: str) -> None:
        """Emit a message without leaving a half-drawn bar behind it."""
        self._clear()
        self.stream.write(message.rstrip("\n") + "\n")
        self.stream.flush()

    def close(self) -> None:
        """Finish the line so whatever prints next starts at column zero."""
        if self._closed:
            return
        self._closed = True
        if self._interactive and self._painted:
            self.stream.write("\n")
            self.stream.flush()
            self._painted = False

    def __enter__(self) -> "ProgressBar":
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()


__all__ = ["ProgressBar", "format_duration"]
