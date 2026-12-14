"""`FileOpenRelay`'s own logic: queueing, draining and event routing.

`PyQt5.QtGui.QFileOpenEvent` cannot be constructed under PyQt5, so nothing
here synthesises a real one. A duck-typed stand-in exercises `eventFilter`'s
three lines instead; the actual delivery leg is untestable on any platform.
"""

from pathlib import Path

import pytest
from PyQt5.QtCore import QEvent, QObject, Qt, pyqtSignal
from PyQt5.QtGui import QHideEvent
from PyQt5.QtWidgets import QDialog, QWidget

from daubed.ui.file_open_relay import FileOpenRelay
from daubed.ui.main_window import MainWindow


class _FakeWindow(QObject):
    """The members the relay reads from `MainWindow`. A test toggles
    `_operation_running` and emits `operation_finished` by hand."""

    operation_finished = pyqtSignal()

    # The window's own test, not a copy, so this file pins the one both use.
    is_busy = MainWindow.is_busy

    def __init__(self):
        super().__init__()
        self._operation_running = False
        self.calls = []
        self.status_messages = []

    def finish(self):
        """What `MainWindow`'s setter does on a True to False transition."""
        self._operation_running = False
        self.operation_finished.emit()

    def _handle_dropped_files(self, paths):
        self.calls.append(list(paths))

    def _show_status_message(self, message, ms):
        self.status_messages.append(message)


class _FakeFileOpenEvent:
    """Duck-types the two members `eventFilter` reads from a real
    `QFileOpenEvent`, without being one."""

    def __init__(self, path):
        self._path = path

    def type(self):
        return QEvent.FileOpen

    def file(self):
        return self._path


def test_offer_before_attach_queues_rather_than_dropping_it(qapp):
    relay = FileOpenRelay()
    relay.offer(Path("/tmp/sample.png"))
    window = _FakeWindow()
    relay.attach(window)
    assert window.calls == [[Path("/tmp/sample.png")]]


def test_offer_after_attach_delivers_immediately(qapp):
    relay = FileOpenRelay()
    window = _FakeWindow()
    relay.attach(window)
    relay.offer(Path("/tmp/sample.png"))
    assert window.calls == [[Path("/tmp/sample.png")]]


def test_attach_with_nothing_queued_calls_the_window_with_nothing(qapp):
    relay = FileOpenRelay()
    window = _FakeWindow()
    relay.attach(window)
    assert window.calls == []


def test_attach_with_several_queued_opens_all_of_them(qapp):
    """Inverts `..._opens_only_the_first`: selecting three files in Finder and
    choosing Open With queues three events before a window exists, and this is
    a multi-document program, so all three are handed over in one call."""
    relay = FileOpenRelay()
    relay.offer(Path("/tmp/first.png"))
    relay.offer(Path("/tmp/second.png"))
    window = _FakeWindow()
    relay.attach(window)
    assert window.calls == [[Path("/tmp/first.png"), Path("/tmp/second.png")]]


def test_attach_with_several_queued_says_nothing_about_ignoring_any(qapp):
    """The status message this used to emit named files it was passing over.
    Nothing is passed over now, so the drop handler's own batch report is the
    only message, and the relay adds none of its own."""
    relay = FileOpenRelay()
    relay.offer(Path("/tmp/first.png"))
    relay.offer(Path("/tmp/second.png"))
    relay.offer(Path("/tmp/third.png"))
    window = _FakeWindow()
    relay.attach(window)
    assert window.status_messages == []
    assert len(window.calls[0]) == 3


def test_attach_clears_the_queue_before_handing_it_over(qapp):
    """`_handle_dropped_files` can raise a modal with a nested event loop, and
    `offer()` can fire during it. A queue still holding its old contents at
    that moment would deliver them a second time."""
    relay = FileOpenRelay()
    relay.offer(Path("/tmp/first.png"))

    class _ReentrantWindow(_FakeWindow):
        def _handle_dropped_files(self, paths):
            super()._handle_dropped_files(paths)
            if len(self.calls) == 1:
                relay.offer(Path("/tmp/during.png"))

    window = _ReentrantWindow()
    relay.attach(window)
    assert window.calls == [
        [Path("/tmp/first.png")],
        [Path("/tmp/during.png")],
    ]


def test_attach_with_one_queued_says_nothing_on_the_status_bar(qapp):
    relay = FileOpenRelay()
    relay.offer(Path("/tmp/first.png"))
    window = _FakeWindow()
    relay.attach(window)
    assert window.status_messages == []


def test_event_filter_routes_a_file_open_event_and_consumes_it(qapp):
    relay = FileOpenRelay()
    window = _FakeWindow()
    relay.attach(window)
    consumed = relay.eventFilter(None, _FakeFileOpenEvent("/tmp/sample.png"))
    assert consumed is True
    assert window.calls == [[Path("/tmp/sample.png")]]


def test_event_filter_ignores_an_unrelated_event(qapp):
    relay = FileOpenRelay()
    window = _FakeWindow()
    relay.attach(window)
    event = QEvent(QEvent.User)
    consumed = relay.eventFilter(None, event)
    assert consumed is False
    assert window.calls == []


# ----------------------------------------------------------------------
# Held while an operation runs
# ----------------------------------------------------------------------


def _busy_relay():
    relay = FileOpenRelay()
    window = _FakeWindow()
    relay.attach(window)
    window._operation_running = True
    return relay, window


# Control: dropping the busy check from `offer` delivered the path at once; red.
def test_an_offer_while_an_operation_runs_delivers_nothing(qapp):
    relay, window = _busy_relay()
    relay.offer(Path("/tmp/sample.png"))
    qapp.processEvents()
    assert window.calls == []


def test_the_finish_delivers_every_held_path_in_order_in_one_call(qapp):
    """One call means one destination prompt and one batch status line for
    everything held, the same as the startup queue."""
    relay, window = _busy_relay()
    relay.offer(Path("/tmp/first.png"))
    relay.offer(Path("/tmp/second.png"))

    window.finish()
    qapp.processEvents()

    assert window.calls == [[Path("/tmp/first.png"), Path("/tmp/second.png")]]


# Control: draining straight from the signal delivered before any event ran; red.
def test_the_finish_signal_alone_delivers_nothing_until_events_run(qapp):
    """The flag clears in a `finally` with the operation's caller still on the
    stack, so the drain is posted rather than run inside the emit."""
    relay, window = _busy_relay()
    relay.offer(Path("/tmp/sample.png"))

    window.finish()
    assert window.calls == []

    qapp.processEvents()
    assert window.calls == [[Path("/tmp/sample.png")]]


def test_a_second_operation_started_before_the_drain_keeps_the_queue(qapp):
    relay, window = _busy_relay()
    relay.offer(Path("/tmp/sample.png"))

    window.finish()
    window._operation_running = True
    qapp.processEvents()
    assert window.calls == []

    window.finish()
    qapp.processEvents()
    assert window.calls == [[Path("/tmp/sample.png")]]


def test_an_offer_between_the_finish_and_the_drain_joins_the_held_paths(qapp):
    """The flag is already False while the posted drain waits, so a new offer
    there must queue behind the held paths, not overtake them."""
    relay, window = _busy_relay()
    relay.offer(Path("/tmp/first.png"))

    window.finish()
    relay.offer(Path("/tmp/second.png"))
    assert window.calls == []

    qapp.processEvents()
    assert window.calls == [[Path("/tmp/first.png"), Path("/tmp/second.png")]]


def test_attach_while_an_operation_runs_holds_the_startup_queue(qapp):
    relay = FileOpenRelay()
    relay.offer(Path("/tmp/sample.png"))
    window = _FakeWindow()
    window._operation_running = True

    relay.attach(window)
    assert window.calls == []

    window.finish()
    qapp.processEvents()
    assert window.calls == [[Path("/tmp/sample.png")]]


def test_the_drain_clears_the_queue_before_handing_it_over(qapp):
    """Mirror of `test_attach_clears_the_queue_before_handing_it_over` for the
    drain after an operation. The handover can raise a modal whose nested
    event loop runs another posted drain, and `offer()` can fire during it; a
    queue still holding its old contents would deliver them twice."""
    relay = FileOpenRelay()

    class _ReentrantWindow(_FakeWindow):
        def _handle_dropped_files(self, paths):
            super()._handle_dropped_files(paths)
            if len(self.calls) == 1:
                relay.offer(Path("/tmp/during.png"))
                qapp.processEvents()

    window = _ReentrantWindow()
    relay.attach(window)
    window._operation_running = True
    relay.offer(Path("/tmp/first.png"))

    # Two finishes post two drains, so the second runs inside the first's
    # handover.
    window.finish()
    window._operation_running = True
    window.finish()
    qapp.processEvents()

    assert window.calls == [
        [Path("/tmp/first.png")],
        [Path("/tmp/during.png")],
    ]


# ----------------------------------------------------------------------
# Held while a modal dialog is up
# ----------------------------------------------------------------------


@pytest.fixture
def installed_relay(qapp):
    """A relay installed as an application event filter, as `app.py` installs
    it: a modal's Hide reaches the relay only that way. Removed at teardown so
    it cannot keep filtering a later test."""
    relay = FileOpenRelay()
    qapp.installEventFilter(relay)
    yield relay
    qapp.removeEventFilter(relay)


@pytest.fixture
def modal(qapp):
    """Hands out real `QDialog`s shown with `show()`, which runs no nested
    loop, so the test keeps control. Every one is hidden and deleted at
    teardown: a modal leaked into a later test would make every relay there
    hold.

    A shown top-level `backdrop` stands in for the main window, so an
    application-modal dialog has a window to block and its hide sends
    `WindowUnblocked`, as in the app. Without it no hide here sends one, and a
    drain keyed on `WindowUnblocked` would fail every test, not only the
    parentless window-modal one that pins the difference."""
    backdrop = QWidget()
    backdrop.show()
    made = []

    def make(modality=Qt.ApplicationModal, parent=None):
        dialog = QDialog(parent)
        dialog.setWindowModality(modality)
        dialog.show()
        made.append(dialog)
        return dialog

    yield make
    for dialog in reversed(made):
        dialog.hide()
        dialog.deleteLater()
    backdrop.hide()
    backdrop.deleteLater()
    qapp.processEvents()


def _attached(relay):
    window = _FakeWindow()
    relay.attach(window)
    return window


# Control: dropping the modal term from the busy test delivered the path at once; red.
def test_a_file_open_offer_while_a_modal_is_up_delivers_nothing(
    qapp, installed_relay, modal
):
    window = _attached(installed_relay)
    modal()

    installed_relay.offer(Path("/tmp/sample.png"))
    qapp.processEvents()

    assert window.calls == []


def test_hiding_the_modal_delivers_every_held_file_open_in_order_once_events_run(
    qapp, installed_relay, modal
):
    """One call, as after an operation, and posted rather than run inside the
    hide, whose caller is still on the stack."""
    window = _attached(installed_relay)
    dialog = modal()
    installed_relay.offer(Path("/tmp/first.png"))
    installed_relay.offer(Path("/tmp/second.png"))

    dialog.hide()
    assert window.calls == []

    qapp.processEvents()
    assert window.calls == [[Path("/tmp/first.png"), Path("/tmp/second.png")]]


def test_hiding_an_inner_modal_keeps_a_file_open_held_under_the_outer_one(
    qapp, installed_relay, modal
):
    window = _attached(installed_relay)
    outer = modal()
    inner = modal(parent=outer)
    installed_relay.offer(Path("/tmp/sample.png"))

    inner.hide()
    qapp.processEvents()
    assert window.calls == []

    outer.hide()
    qapp.processEvents()
    assert window.calls == [[Path("/tmp/sample.png")]]


# Control: triggering the drain on WindowUnblocked instead of the modal's Hide
# left the path held after the hide; red.
def test_a_parentless_window_modal_holds_a_file_open_and_its_hide_releases_it(
    qapp, installed_relay, modal
):
    """Such a dialog is on Qt's modal stack, but its hide unblocks nothing, so
    it sends no `WindowUnblocked` anywhere, only `Hide`."""
    window = _attached(installed_relay)
    dialog = modal(Qt.WindowModal)
    installed_relay.offer(Path("/tmp/sample.png"))
    qapp.processEvents()
    assert window.calls == []

    dialog.hide()
    qapp.processEvents()
    assert window.calls == [[Path("/tmp/sample.png")]]


def test_a_modal_hidden_mid_operation_keeps_a_file_open_held_until_the_finish(
    qapp, installed_relay, modal
):
    """An operation's options dialog closes before the operation runs; the
    posted drain re-checks the operation flag rather than trusting the hide."""
    window = _attached(installed_relay)
    window._operation_running = True
    dialog = modal()
    installed_relay.offer(Path("/tmp/sample.png"))

    dialog.hide()
    qapp.processEvents()
    assert window.calls == []

    window.finish()
    qapp.processEvents()
    assert window.calls == [[Path("/tmp/sample.png")]]


def test_the_hide_that_releases_a_file_open_is_not_consumed(qapp, modal):
    """Called by hand, with the relay not installed, so this Hide is the only
    thing that can have scheduled the drain."""
    relay = FileOpenRelay()
    window = _attached(relay)
    dialog = modal()
    relay.offer(Path("/tmp/sample.png"))
    dialog.hide()
    qapp.processEvents()
    assert window.calls == []

    consumed = relay.eventFilter(dialog, QHideEvent())
    qapp.processEvents()

    assert consumed is False
    assert window.calls == [[Path("/tmp/sample.png")]]


def test_attach_while_a_modal_is_up_holds_the_startup_file_open_queue(
    qapp, installed_relay, modal
):
    installed_relay.offer(Path("/tmp/sample.png"))
    dialog = modal()

    window = _attached(installed_relay)
    qapp.processEvents()
    assert window.calls == []

    dialog.hide()
    qapp.processEvents()
    assert window.calls == [[Path("/tmp/sample.png")]]
