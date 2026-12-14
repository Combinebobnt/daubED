"""`daubed.ui.progress.DialogProgress`: the Qt adapter over `QProgressDialog`.

No test here lets a modal dialog show. `setValue` is replaced with a recorder
on each instance, since a modal `QProgressDialog` pumps the event queue and
shows itself from inside `setValue`, and the suite treats a modal dialog
under the offscreen platform as a hazard to the whole run. Two exceptions make
the dialog modeless first: an uncancellable one is shown, because Escape and a
close only reach Qt's own handlers on a shown window, and a closed one runs
Qt's real show timer, whose failure is the dialog showing. A fake clock
stands in for `time.monotonic` so the throttle is deterministic, and a fake
pump records the pre-show `processEvents` calls instead of making them.
"""

from __future__ import annotations

import pytest
from PyQt5 import sip
from PyQt5.QtCore import QEvent, QEventLoop, QMimeData, QPoint, Qt, QTimer
from PyQt5.QtGui import QDragEnterEvent, QFontMetrics
from PyQt5.QtTest import QTest
from PyQt5.QtWidgets import QApplication, QLabel, QPushButton, QWidget

from daubed.core.progress import Cancelled, Progress, ProgressSpan
from daubed.ops.kernel import CommitProgress
from daubed.ui import progress as progress_ui
from daubed.ui.progress import MINIMUM_DURATION_MS, THROTTLE_SECONDS, DialogProgress

# Captured at collection, before `conftest.py`'s autouse fixture patches it.
_OPEN_PROGRESS = progress_ui.open_progress


class _Clock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


class _Pump:
    def __init__(self) -> None:
        self.calls: list[QEventLoop.ProcessEventsFlags] = []
        self.during = None

    def __call__(self, flags) -> None:
        self.calls.append(flags)
        if self.during is not None:
            self.during()


@pytest.fixture
def made(qapp):
    """A `DialogProgress` with a fake clock, a fake pump and a recording
    `setValue`."""
    clock = _Clock()
    pump = _Pump()
    progress = DialogProgress(None, "Working", clock=clock, pump=pump)
    values: list[int] = []
    progress.dialog.setValue = values.append
    progress.pump = pump
    yield progress, clock, values
    progress.close()


class _DropTarget(QWidget):
    def __init__(self) -> None:
        super().__init__()
        self.setAcceptDrops(True)
        self.entered = 0

    def dragEnterEvent(self, event) -> None:
        self.entered += 1
        event.accept()


def _drag_enter(target: QWidget) -> QDragEnterEvent:
    """Sent the way Qt itself sends one: not spontaneous. Accepted first, so
    the filter's `ignore()` is visible afterwards."""
    event = QDragEnterEvent(QPoint(1, 1), Qt.CopyAction, QMimeData(), Qt.LeftButton, Qt.NoModifier)
    event.accept()
    QApplication.sendEvent(target, event)
    return event


def test_it_meets_the_progress_protocol(made):
    progress, _, _ = made
    assert isinstance(progress, Progress)


def test_the_three_wrong_defaults_are_overridden(made):
    progress, _, _ = made
    assert progress.dialog.minimumDuration() == MINIMUM_DURATION_MS
    assert progress.dialog.windowModality() == Qt.ApplicationModal
    assert not progress.dialog.isVisible()


def test_the_shipped_delay_before_the_dialog_shows_is_300_ms():
    assert MINIMUM_DURATION_MS == 300


def test_a_report_without_a_cancel_does_not_raise(made):
    progress, _, values = made
    progress.report(1, 4)
    assert values == [1]


def test_a_cancel_press_raises_from_the_next_report(made):
    progress, _, _ = made
    progress.report(1, 4)
    progress.dialog.cancel()
    with pytest.raises(Cancelled):
        progress.report(2, 4)


def test_a_cancel_raises_even_from_a_throttled_report(made):
    """The throttle must decide only whether Qt is updated, never whether a
    Cancel is noticed: a report that skips `setValue` still checks."""
    progress, _, values = made
    progress.report(1, 1000)
    progress.dialog.cancel()
    with pytest.raises(Cancelled):
        progress.report(2, 1000)
    assert values == [1]


def test_reports_inside_one_percent_touch_qt_once(made):
    progress, _, values = made
    for done in range(1, 1000):
        progress.report(done, 100_000)
    # Every one of those is 0%, and the clock never moved.
    assert values == [1]


def test_each_new_percent_touches_qt(made):
    progress, _, values = made
    for done in range(1, 101):
        progress.report(done, 100)
    assert values == list(range(1, 101))


def test_the_throttle_interval_lets_a_report_through_inside_one_percent(made):
    """And with a value Qt has not seen yet, since `setValue` does nothing for
    an unchanged one: a bar ranged 0 to 100 would stall here."""
    progress, clock, values = made
    progress.report(1, 100_000)
    clock.now += THROTTLE_SECONDS / 2
    progress.report(2, 100_000)
    clock.now += THROTTLE_SECONDS
    progress.report(3, 100_000)
    assert values == [1, 3]
    assert progress.dialog.maximum() == 100_000


def test_a_pre_show_report_pumps_without_user_input(made):
    """`setValue` on a hidden dialog pumps nothing, including the call that
    shows it, so `report` pumps by itself, holding input back until modality
    is in force to block it."""
    progress, _, _ = made
    progress.report(1, 4)
    assert progress.pump.calls == [QEventLoop.ExcludeUserInputEvents]


def test_a_shown_dialog_leaves_pumping_to_set_value(made):
    progress, _, values = made
    progress.dialog.isVisible = lambda: True
    progress.report(1, 4)
    assert values == [1]
    assert progress.pump.calls == []


# Control: reverted by always calling `setValue` in `report`; the repeated
# value then pumps nothing, the Cancel is never seen and the test goes red.


def test_a_shown_dialog_pumps_a_repeated_value_itself(made):
    """A long step reports the same `done` again partway through, which Qt's
    `setValue` ignores without pumping, so a Cancel click would wait in the
    queue until the step ends."""
    progress, clock, values = made
    progress.dialog.isVisible = lambda: True
    progress.report(1, 100_000)
    clock.now += 2 * THROTTLE_SECONDS
    progress.pump.during = progress.dialog.cancel
    with pytest.raises(Cancelled):
        progress.report(1, 100_000)
    assert values == [1]
    assert progress.pump.calls == [QEventLoop.AllEvents]


def test_a_throttled_report_does_not_pump(made):
    progress, _, values = made
    progress.report(1, 100_000)
    progress.report(2, 100_000)
    assert values == [1]
    assert len(progress.pump.calls) == 1


def test_new_phase_pumps_a_queued_cancel_even_within_one_group_percent(made):
    progress, _, values = made
    wrapped = CommitProgress(ProgressSpan(progress, index=0, count=3))
    wrapped.report(0, 400)
    wrapped.report(400, 400)
    assert values == [0, 400]
    assert 100 * 400 // 1203 == 100 * 401 // 1203
    # Input becomes available at the next event pump, not at the next report.
    # The fake clock stands still so neither time nor percentage admits it.
    progress.pump.during = progress.dialog.cancel
    with pytest.raises(Cancelled):
        wrapped.before_write()
    assert values == [0, 400, 401]
    assert progress.dialog.labelText() == "Layer 1 of 3: Preparing edit"


def test_a_timer_fires_during_a_pre_show_report(qapp):
    """The real `processEvents`, proving Qt delivers rather than that we
    called it. `setValue` stays stubbed: a real one with `done > 0` and no
    `__enter__` reads Qt's unstarted show clock and shows a modal dialog."""
    progress = DialogProgress(None, "Working", clock=_Clock())
    progress.dialog.setValue = lambda value: None
    fired = []
    try:
        QTimer.singleShot(0, lambda: fired.append(True))
        progress.report(1, 4)
        assert fired == [True]
        assert not progress.dialog.isVisible()
    finally:
        progress.close()


@pytest.mark.parametrize(
    "event_type", [QEvent.DragEnter, QEvent.DragMove, QEvent.Drop, QEvent.Close]
)
def test_the_filter_blocks_what_modality_would_outside_the_dialog(event_type):
    assert progress_ui._blocks(event_type, True, False)
    assert not progress_ui._blocks(event_type, True, True)


@pytest.mark.parametrize("event_type", [QEvent.DragEnter, QEvent.DragMove, QEvent.Drop])
def test_a_drag_is_blocked_though_qt_never_sends_one_spontaneously(event_type):
    assert progress_ui._blocks(event_type, False, False)


def test_a_programmatic_close_is_not_blocked():
    assert not progress_ui._blocks(QEvent.Close, False, False)


@pytest.mark.parametrize("event_type", [QEvent.MouseButtonPress, QEvent.Timer, QEvent.Paint])
def test_the_filter_lets_everything_else_through(event_type):
    assert not progress_ui._blocks(event_type, True, False)


def test_the_filter_is_installed_only_during_the_pump(made):
    """A drag is the one blocked event a test can send for real, since Qt
    sends its own the same non-spontaneous way."""
    progress, _, _ = made
    target = _DropTarget()
    during = []
    progress.pump.during = lambda: during.append(_drag_enter(target).isAccepted())
    try:
        progress.report(1, 4)
        assert during == [False]
        assert target.entered == 0
        assert _drag_enter(target).isAccepted()
        assert target.entered == 1
    finally:
        target.deleteLater()


def test_the_filter_is_removed_when_the_pump_raises(made):
    progress, _, _ = made
    target = _DropTarget()

    def explode():
        raise RuntimeError("pump")

    progress.pump.during = explode
    try:
        with pytest.raises(RuntimeError):
            progress.report(1, 4)
        assert _drag_enter(target).isAccepted()
        assert target.entered == 1
    finally:
        target.deleteLater()


def test_the_filter_lets_a_drag_onto_the_dialog_through(made):
    progress, _, _ = made
    inside = _DropTarget()
    inside.setParent(progress.dialog)
    entered = []
    progress.pump.during = lambda: entered.append(_drag_enter(inside).isAccepted())
    progress.report(1, 4)
    assert entered == [True]
    assert inside.entered == 1


def test_a_note_becomes_the_label(made):
    progress, _, _ = made
    progress.report(1, 4, "Filling")
    assert progress.dialog.labelText() == "Filling"


def test_leaving_the_context_hides_the_dialog(made):
    progress, _, _ = made
    hidden = []
    progress.dialog.hide = lambda: hidden.append(True)
    with progress as reporter:
        assert reporter is progress
        assert hidden == []
    assert hidden == [True]


def test_leaving_the_context_on_cancel_hides_the_dialog(made):
    progress, _, _ = made
    hidden = []
    progress.dialog.hide = lambda: hidden.append(True)
    progress.dialog.cancel()
    with pytest.raises(Cancelled), progress:
        progress.report(1, 4)
    assert hidden == [True]


def test_a_closed_dialog_stays_hidden_through_a_later_nested_event_loop(qapp):
    """A dialog closed inside an event handler is deleted only once that
    handler returns, so a nested loop started meanwhile (a modal dialog
    opening) outlasts its minimum-duration timer. Modeless and with a real
    `setValue`: the timer is Qt's own, and the failure is the dialog showing."""
    progress = DialogProgress(None, "Working")
    progress.dialog.setWindowModality(Qt.NonModal)
    progress.dialog.setMinimumDuration(10)
    outer = QEventLoop()
    seen = []

    def handler():
        try:
            with progress:
                pass
            inner = QEventLoop()
            QTimer.singleShot(100, inner.quit)
            inner.exec_()
            deleted = sip.isdeleted(progress.dialog)
            seen.append((deleted, deleted or progress.dialog.isVisible()))
            if not deleted:
                progress.dialog.hide()
        finally:
            outer.quit()

    QTimer.singleShot(0, handler)
    outer.exec_()
    QApplication.sendPostedEvents(None, QEvent.DeferredDelete)
    # Still alive in the nested loop, which is the premise, and not showing.
    assert seen == [(False, False)]


def test_open_progress_builds_a_dialog_progress(qapp):
    """Called through the original captured at import, since the
    suite-wide fixture replaces the module attribute for every test."""
    built = _OPEN_PROGRESS(None, "Working")
    try:
        assert isinstance(built, DialogProgress)
        assert built.dialog.windowTitle() == "Working"
    finally:
        built.close()


def test_a_macro_title_that_looks_like_markup_labels_the_dialog_as_typed(qapp):
    """A running macro's title is user-typed. A render fact: `<b>x</b>` taken
    as markup lays out as one bold "x", far narrower than the literal text."""
    built = DialogProgress(None, "Macro: <b>x</b>", clock=_Clock())
    built.dialog.setValue = lambda value: None
    try:
        (label,) = built.dialog.findChildren(QLabel)
        assert label.text() == "Macro: <b>x</b>"
        literal = QFontMetrics(label.font()).horizontalAdvance(label.text())
        assert label.sizeHint().width() >= literal
    finally:
        built.close()


# Control: `cancellable=True` here kept the Cancel button, and dropping the
# `reject` or the `closeEvent` override let Escape or the close hide it; red.
def test_an_uncancellable_dialog_has_no_cancel_and_outlasts_escape_and_close(qapp):
    """Shown for real, so Escape and the close reach Qt's own handlers. Made
    modeless first: what is under test is the dialog's answer to each, which
    modality plays no part in, and a shown modal dialog is a suite hazard."""
    built = DialogProgress(None, "Rendering", cancellable=False, clock=_Clock(), pump=_Pump())
    dialog = built.dialog
    try:
        assert dialog.findChildren(QPushButton) == []
        dialog.setWindowModality(Qt.NonModal)
        dialog.show()
        QTest.qWaitForWindowExposed(dialog)

        QTest.keyClick(dialog, Qt.Key_Escape)
        assert dialog.isVisible()
        assert dialog.close() is False
        assert dialog.isVisible()

        assert not dialog.wasCanceled()
        # Even a cancel from code, which no user can reach, is never raised.
        dialog.cancel()
        built.report(1, 4)
    finally:
        built.close()


def test_a_cancellable_dialog_raises_once_cancelled(qapp):
    """The twin above's control: the same cancel does raise here."""
    built = DialogProgress(None, "Rendering", clock=_Clock(), pump=_Pump())
    try:
        built.dialog.cancel()
        with pytest.raises(Cancelled):
            built.report(1, 4)
    finally:
        built.close()


def test_open_progress_passes_cancellable_on(qapp):
    built = _OPEN_PROGRESS(None, "Working", cancellable=False)
    try:
        assert built.dialog.findChildren(QPushButton) == []
    finally:
        built.close()
