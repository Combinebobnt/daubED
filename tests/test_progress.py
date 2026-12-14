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
