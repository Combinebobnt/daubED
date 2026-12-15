"""`daubed.core.progress`: the Qt-free half of the long-operation seam.

Cancellation is testable here with no event loop at all: `CancelAfter`
raises from `report` exactly as a user's Cancel press would, so a cancelled
run is an ordinary synchronous call into `apply`.
"""

from __future__ import annotations

import numpy as np
import pytest

from daubed.core.progress import (
    NULL_PROGRESS,
    CancelAfter,
    Cancelled,
    Progress,
    RecordingProgress,
    TimeLeft,
)
from tests.ops_fixtures import RowFillOperation, rgba_doc


def test_null_progress_accepts_reports_and_never_cancels():
    for done in range(5):
        NULL_PROGRESS.report(done, 4, "step")


def test_every_implementation_meets_the_protocol():
    for progress in (NULL_PROGRESS, RecordingProgress(), CancelAfter(1)):
        assert isinstance(progress, Progress)


def test_recording_progress_captures_every_call_in_order():
    progress = RecordingProgress()
    progress.report(1, 3)
    progress.report(2, 3, "halfway")
    assert progress.calls == [(1, 3, ""), (2, 3, "halfway")]


def test_cancel_after_raises_on_the_nth_report_and_not_before():
    progress = CancelAfter(3)
    progress.report(1, 10)
    progress.report(2, 10)
    with pytest.raises(Cancelled):
        progress.report(3, 10)
    assert len(progress.calls) == 3


def test_cancel_after_keeps_raising_once_cancelled():
    progress = CancelAfter(1)
    with pytest.raises(Cancelled):
        progress.report(1, 2)
    with pytest.raises(Cancelled):
        progress.report(2, 2)


def test_cancel_after_refuses_a_count_below_one():
    with pytest.raises(ValueError):
        CancelAfter(0)


# ----------------------------------------------------------------------
# The working-copy discipline, driven straight through `apply`
# ----------------------------------------------------------------------


def test_a_completed_run_writes_and_records_one_item():
    doc = rgba_doc(w=5, h=6)
    progress = RecordingProgress()
    assert RowFillOperation().apply(doc, {}, progress) is True
    assert (doc.layers[0].pixels == RowFillOperation.VALUE).all()
    assert len(doc.history.undo_items()) == 1
    assert progress.calls[-1] == (6, 6, "")


def test_a_cancelled_run_leaves_the_layer_untouched_and_records_nothing():
    """The fill needs six steps and is stopped on the third, so a partial
    result exists in the working copy at the moment `Cancelled` is raised.
    Only an assign-back that the exception skips keeps it out of the layer."""
    doc = rgba_doc(w=5, h=6)
    before = doc.layers[0].pixels.copy()
    with pytest.raises(Cancelled):
        RowFillOperation().apply(doc, {}, CancelAfter(3))
    assert np.array_equal(doc.layers[0].pixels, before)
    assert doc.history.undo_items() == ()


# ---------------------------------------------------------------------------
# TimeLeft


class _Clock:
    def __init__(self) -> None:
        self.now = 100.0

    def __call__(self) -> float:
        return self.now


def _time_left():
    clock = _Clock()
    recording = RecordingProgress()
    return TimeLeft(recording, clock), recording, clock


def test_time_left_says_nothing_before_its_delay_or_one_percent():
    progress, recording, clock = _time_left()
    clock.now += TimeLeft.DELAY - 0.1
    progress.report(50, 100)
    clock.now += 0.1
    progress.report(0, 1000)
    progress.report(9, 1000)
    assert [call[2] for call in recording.calls] == ["", "", ""]
    progress.report(10, 1000)
    assert recording.calls[-1][2] != ""


@pytest.mark.parametrize(
    ("elapsed", "done", "note"),
    [
        (10.0, 1, "About 17 min left"),  # 990 s left, 16.5 min rounds up
        (60.0, 50, "About 1 min left"),  # 60 s
        (60.0, 51, "Less than a minute left"),  # 57.6 s
        (89.0, 50, "About 1 min left"),  # 89 s rounds down
        (90.0, 50, "About 2 min left"),  # 90 s rounds up
        (30.0, 100, "Less than a minute left"),  # finished
    ],
)
def test_time_left_scales_the_time_so_far_by_the_work_left(elapsed, done, note):
    progress, recording, clock = _time_left()
    clock.now += elapsed
    progress.report(done, 100)
    assert recording.calls == [(done, 100, note)]


def test_time_left_keeps_the_callers_note_and_counts():
    progress, recording, clock = _time_left()
    progress.report(3, 7, "Layer 1")
    clock.now += 600.0
    progress.report(1, 2, "Layer 1")
    assert recording.calls == [(3, 7, "Layer 1"), (1, 2, "Layer 1, about 10 min left")]


def test_time_left_lets_a_cancel_through():
    progress = TimeLeft(CancelAfter(2), _Clock())
    progress.report(1, 4)
    with pytest.raises(Cancelled):
        progress.report(2, 4)
    assert isinstance(progress, Progress)
