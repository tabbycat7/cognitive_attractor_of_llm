"""The progress bar is diagnostic equipment, so its own failure modes matter.

A bar that stops redrawing, or that emits carriage returns into a log file, removes
the only live signal a multi-hour extraction pass has. These check the two output
modes stay distinct and that the terminal path leaves the line joinable.
"""

from __future__ import annotations

import io

import pytest

from structural_coding.v2.progress import ProgressBar, format_duration


class FakeTTY(io.StringIO):
    def isatty(self) -> bool:
        return True


def _plain_bar(total: int, **kwargs) -> tuple[ProgressBar, io.StringIO]:
    stream = io.StringIO()
    return ProgressBar(total, stream=stream, mode="plain", **kwargs), stream


def test_plain_mode_emits_whole_lines_and_never_carriage_returns():
    bar, stream = _plain_bar(50, line_every=10)
    for _ in range(50):
        bar.update()
    bar.close()

    text = stream.getvalue()
    assert "\r" not in text
    lines = [line for line in text.splitlines() if line.strip()]
    # Ticks at 10, 20, 30, 40 plus the forced render on the final item.
    assert len(lines) == 5
    assert "50/50 100%" in lines[-1]


def test_plain_mode_reports_caller_fields():
    bar, stream = _plain_bar(4, line_every=1)
    bar.update(4, {"spend": "$1.23", "empty": 7})
    bar.close()

    line = stream.getvalue().strip()
    assert "spend=$1.23" in line
    assert "empty=7" in line


def test_terminal_mode_redraws_in_place_and_closes_the_line():
    stream = FakeTTY()
    bar = ProgressBar(3, stream=stream, mode="auto", min_interval_s=0.0)
    bar.update()
    assert "\n" not in stream.getvalue()

    bar.update(3)
    bar.close()
    text = stream.getvalue()
    assert "\r" in text
    assert text.endswith("\n")


def test_write_does_not_leave_a_half_drawn_bar_behind():
    stream = FakeTTY()
    bar = ProgressBar(10, stream=stream, mode="auto", min_interval_s=0.0)
    bar.update()
    bar.write("item 42 failed")
    bar.close()

    text = stream.getvalue()
    # The message has to start its own line, otherwise it appends to the bar.
    assert "\r" in text.split("item 42 failed")[0]
    assert "item 42 failed\n" in text


def test_off_mode_is_silent_but_still_passes_messages_through():
    stream = io.StringIO()
    bar = ProgressBar(10, stream=stream, mode="off")
    for _ in range(10):
        bar.update()
    assert stream.getvalue() == ""

    bar.write("still audible")
    bar.close()
    assert stream.getvalue() == "still audible\n"


def test_empty_workload_is_not_an_error():
    bar, stream = _plain_bar(0)
    bar.update()
    bar.close()
    assert stream.getvalue() == ""


def test_context_manager_closes_the_line():
    stream = FakeTTY()
    with ProgressBar(2, stream=stream, mode="auto", min_interval_s=0.0) as bar:
        bar.update()
    assert stream.getvalue().endswith("\n")


def test_rejects_an_unknown_mode():
    with pytest.raises(ValueError):
        ProgressBar(1, mode="verbose")


@pytest.mark.parametrize(
    "seconds,expected",
    [
        (0.0, "0s"),
        (45.0, "45s"),
        (90.0, "2m"),
        (5399.0, "90m"),
        (5400.0, "1.5h"),
        (float("inf"), "--"),
        (-1.0, "--"),
    ],
)
def test_duration_formatting(seconds: float, expected: str):
    assert format_duration(seconds) == expected
