"""The Qt side of the long-operation seam: `core.progress.Progress` over an
application-modal `QProgressDialog`.

**Main thread, no worker.** The operation runs on the GUI thread, so the
window stays alive only through events pumped from inside its reports. A
worker thread would put document mutation and the layer's
touch-then-invalidate protocol on a background thread; a modal,
cooperatively-cancellable dialog never has to cross that boundary. The one
hazard pumping events brings is reentrancy (a delivered event starting a
second operation), which the dialog being application-modal and
`MainWindow.run_operation`'s own guard flag both close.

**Who pumps when.** Once the dialog is visible, its own `setValue` pumps, as
a shown modal `QProgressDialog` does for any new value. A report repeating
the last value (a long step reporting again partway through) gets no pump
from Qt, so `report` makes that one itself. Before the show nothing would, not
even the `setValue` that shows it, so the window froze for the whole wait
until the first post-show report. `report` therefore pumps by itself whenever
the dialog was hidden before its `setValue`. That pump excludes user input
because modality is not in force yet, so a click would reach the main window
mid-operation; the input stays queued until the dialog is up to block it.
And it runs with `_ReentryFilter` installed, because modality also blocks a
drop and a window-manager close, which are not input events to Qt.

**Three `QProgressDialog` defaults are wrong here and are set explicitly.**
`minimumDuration` defaults to 4000 ms, so a two-second run would show no
dialog at all; 300 ms keeps a quick run from flashing one while anything a
user would notice gets it. Modality is not inherited from the parent, and a
plain show is modeless.

**Throttled.** A tight inner loop can report thousands of times a second, and
each `setValue` on a visible modal dialog pumps the event queue. Qt is touched
only when the whole-number percentage or phase note changes, or when
`THROTTLE_SECONDS` has passed. A phase boundary can be the last chance to
cancel before a write, even within one percent. The bar's range is the
reported step count rather than 0 to 100, because `setValue` does nothing at
all for an unchanged value: a percentage range would stop the dialog ever
appearing during a long stretch inside one percent. (Once shown, a repeated
value still pumps, from `report` itself.) The pre-show pump rides the same
cadence.

**An uncancellable bar has no way out but finishing.** `cancellable=False`
drops the Cancel button, and with it the Escape shortcut Qt hangs on that
button; Escape and a window close are then ignored rather than left to
`QDialog`, which would hide the dialog mid-run. It is for a render that must
always end in its result, such as a Move piece landing with its chosen filter,
where a half-cancelled commit would leave a caller that assumed the commit
finished holding nothing.

`open_progress` is the patch target rather than the class, for the same reason
`prompts.py` exists: the test suite replaces it wholesale so no test can reach
a real modal dialog under the offscreen platform.
"""

from __future__ import annotations

import time

from PyQt5 import sip
from PyQt5.QtCore import QCoreApplication, QEvent, QEventLoop, QObject, Qt
from PyQt5.QtGui import QWindow
from PyQt5.QtWidgets import QLabel, QProgressDialog, QWidget

from daubed.core.progress import Cancelled

#: How long a run has to last before its dialog appears, in milliseconds.
MINIMUM_DURATION_MS = 300

#: The longest the dialog goes without an update while reports keep coming.
THROTTLE_SECONDS = 0.05

# Qt delivers drag and drop with a plain sendEvent, so they are never
# spontaneous and are blocked either way.
_DRAG_TYPES = frozenset({QEvent.DragEnter, QEvent.DragMove, QEvent.Drop})


def _blocks(event_type, spontaneous: bool, in_dialog: bool) -> bool:
    """Whether the pre-show pump swallows this event: the ones modality
    would block that `ExcludeUserInputEvents` lets through. A close is
    blocked only when spontaneous, so a programmatic `close()` still works."""
    if in_dialog:
        return False
    if event_type in _DRAG_TYPES:
        return True
    return event_type == QEvent.Close and spontaneous


class _ReentryFilter(QObject):
    """An application event filter applying `_blocks` for one pump's
    duration. Ignores what it swallows: a `QCloseEvent` starts accepted, so
    merely filtering it would still let the window close."""

    def __init__(self, dialog: QProgressDialog) -> None:
        super().__init__()
        self._dialog = dialog

    def _in_dialog(self, receiver) -> bool:
        if isinstance(receiver, QWidget):
            return receiver.window() is self._dialog
        if isinstance(receiver, QWindow):
            handle = self._dialog.windowHandle()
            return handle is not None and sip.unwrapinstance(handle) == sip.unwrapinstance(receiver)
        return False

    def eventFilter(self, receiver, event) -> bool:
        if _blocks(event.type(), event.spontaneous(), self._in_dialog(receiver)):
            event.ignore()
            return True
        return False


class _UncancellableDialog(QProgressDialog):
    """A `QProgressDialog` that only its owner can put away."""

    def reject(self) -> None:
        # Escape lands here once the Cancel button and its shortcut are gone.
        pass

    def closeEvent(self, event) -> None:
        # Not passed on: `QProgressDialog`'s own handler cancels and hides.
        event.ignore()


class DialogProgress:
    """A `Progress` shown as an application-modal `QProgressDialog`.

    A context manager: the dialog is torn down on the way out whether the run
    finished, was cancelled or raised, so no exit path leaves a modal dialog
    behind blocking the window.
    """

    def __init__(
        self,
        parent,
        title: str,
        *,
        cancellable: bool = True,
        clock=time.monotonic,
        pump=QCoreApplication.processEvents,
    ) -> None:
        self._clock = clock
        self._pump_events = pump
        self._cancellable = cancellable
        dialog = (QProgressDialog if cancellable else _UncancellableDialog)(parent)
        if not cancellable:
            dialog.setCancelButton(None)
        dialog.setWindowTitle(title)
        # A macro's title is user-typed; a stock label would guess rich text.
        label = QLabel(dialog)
        label.setTextFormat(Qt.PlainText)
        dialog.setLabel(label)
        dialog.setLabelText(title)
        dialog.setRange(0, 0)
        dialog.setMinimumDuration(MINIMUM_DURATION_MS)
        dialog.setWindowModality(Qt.ApplicationModal)
        # Never reset or hide on reaching 100: the context manager's exit is
        # the one place the dialog goes away, and an auto-reset would clear
        # a Cancel pressed on the very last step.
        dialog.setAutoReset(False)
        dialog.setAutoClose(False)
        self.dialog = dialog
        self._filter = _ReentryFilter(dialog)
        self._total = 0
        self._value: int | None = None
        self._percent: int | None = None
        self._note = ""
        self._last_touch = 0.0

    def __enter__(self) -> DialogProgress:
        # Starts QProgressDialog's own minimum-duration clock.
        self.dialog.setValue(0)
        self._value = 0
        self._percent = 0
        self._last_touch = self._clock()
        return self

    def __exit__(self, *exc_info) -> None:
        self.close()

    def close(self) -> None:
        # Stops the minimum-duration timer: left running, it shows the dialog
        # again inside a later nested event loop, where the delete still waits.
        self.dialog.reset()
        self.dialog.hide()
        self.dialog.deleteLater()

    def report(self, done: int, total: int, note: str = "") -> None:
        total = max(total, 1)
        done = max(0, min(done, total))
        percent = done * 100 // total
        now = self._clock()
        if (percent != self._percent or note != self._note
                or now - self._last_touch >= THROTTLE_SECONDS):
            if total != self._total:
                self._total = total
                self.dialog.setMaximum(total)
            if note != self._note:
                self._note = note
                self.dialog.setLabelText(note or self.dialog.windowTitle())
            self._percent = percent
            self._last_touch = now
            # Includes the call that shows the dialog: that one does not pump.
            was_shown = self.dialog.isVisible()
            if was_shown and done == self._value:
                # `setValue` ignores an unchanged value, so it would not pump.
                self._pump_events(QEventLoop.AllEvents)
            else:
                self._value = done
                self.dialog.setValue(done)
            if not was_shown:
                self._pump()
        if self._cancellable and self.dialog.wasCanceled():
            raise Cancelled

    def _pump(self) -> None:
        app = QCoreApplication.instance()
        app.installEventFilter(self._filter)
        try:
            self._pump_events(QEventLoop.ExcludeUserInputEvents)
        finally:
            app.removeEventFilter(self._filter)


def open_progress(parent, title: str, *, cancellable: bool = True) -> DialogProgress:
    """The dialog a long-running operation reports through, as a context
    manager yielding the `Progress`. `MainWindow.run_operation` calls this
    through the module so a test can substitute it. With `cancellable` False
    there is no Cancel, and Escape and a window close are ignored."""
    return DialogProgress(parent, title, cancellable=cancellable)


__all__ = [
    "MINIMUM_DURATION_MS",
    "THROTTLE_SECONDS",
    "DialogProgress",
    "open_progress",
]
