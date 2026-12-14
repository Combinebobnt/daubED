"""Holding files macOS hands the application before a window can take them.

Finder's "Open With" and a drop on the dock icon deliver a `QFileOpenEvent` to
the `QApplication`, not to any window, and can deliver it before `MainWindow`
exists at all. `PyQt5.QtGui.QFileOpenEvent` cannot be constructed or
subclassed (measured in this project's own venv), so no test on any platform
can synthesise the delivery leg; `FileOpenRelay` keeps everything except the
three-line event read in a plain object a test can drive directly instead.

**Held while an operation runs or any modal dialog is up, too.** A modal
(a long operation's progress dialog, Save As, the drop prompt, an error box)
runs a nested event loop, and application modality does not block an event
sent to the application itself, so without the hold an "Open With" there
would switch the active document under a caller still holding the old one: a
Save As would write whichever document the Open With switched to, to the path
picked for the first. A window drop is a window event, which modality already
blocks, so only this route needs it. The held paths open once the operation
announces `operation_finished` or the last modal hides, whichever comes later.
"""

from __future__ import annotations

from pathlib import Path

from PyQt5.QtCore import QEvent, QObject, Qt, QTimer
from PyQt5.QtWidgets import QWidget


class FileOpenRelay(QObject):
    """Queues paths macOS hands the application until a window can take them."""

    def __init__(self) -> None:
        super().__init__()
        self._window = None
        self._queue: list[Path] = []

    def offer(self, path: Path) -> None:
        """Deliver `path` to the attached window, or queue it if there is no
        window yet, an operation is running in it or a modal dialog is up.

        Routes into `_handle_dropped_files([path])`, not `load_path`:
        `load_path` is unguarded on purpose and every caller supplies its own
        guard, so an "Open With" onto a running instance with a dirty
        document would silently discard it. Reusing the drop handler gets the
        discard guard and the destination prompt for free, and each event
        carries one path, so the batch status message never fires from this
        route.

        **Queued while `_operation_running` or a modal is up**: the event
        arrives through the modal's nested event loop, and opening a document
        there would land it under a caller still holding the active one (an
        operation, or a Save As about to write it). It opens once the
        operation finishes or is cancelled and the last modal has hidden. An
        offer arriving after that but before the posted drain joins the held
        paths rather than overtaking them, so everything opens in arrival
        order.
        """
        window = self._window
        if self._busy(window):
            self._queue.append(path)
        elif self._queue:
            self._queue.append(path)
            self._schedule_drain()
        else:
            window._handle_dropped_files([path])

    def attach(self, window) -> None:
        """Drain the queue into `window`, then deliver live from here on.

        **Every queued path opens**, in the order the events arrived.
        Selecting three files in Finder and choosing Open With delivers three
        events before a window exists, and this program is multi-document, so
        passing over two of them would read as those two having failed.

        **Copied and cleared before the call, never after.**
        `_handle_dropped_files` can raise a modal with a nested event loop,
        and `offer()` can fire during it; a queue still holding its old
        contents at that moment would deliver them twice.
        """
        self._window = window
        window.operation_finished.connect(self._schedule_drain)
        self._drain()

    def _schedule_drain(self) -> None:
        # Posted, not run here: the flag clears in a `finally` with the
        # operation's caller still on the stack, and an open there is the same hazard.
        QTimer.singleShot(0, self._drain)

    @staticmethod
    def _busy(window) -> bool:
        # One test for both the hold and the release, and the window's own, so
        # none of them can disagree about what "busy" means.
        return window is None or window.is_busy()

    def _drain(self) -> None:
        window = self._window
        # Busy again means a second operation started, or an outer modal is
        # still up, before the timer fired; its own finish or hide drains.
        if self._busy(window) or not self._queue:
            return
        queued, self._queue = self._queue, []
        window._handle_dropped_files(queued)

    def eventFilter(self, obj, event) -> bool:
        # `return False` directly: this runs for every event in the
        # application, and the base implementation never returns anything else.
        kind = event.type()
        if kind == QEvent.FileOpen:
            self.offer(Path(event.file()))
            return True
        # The modal's own Hide, not WindowUnblocked: a parentless window-modal unblocks nothing.
        # An operation's end posts two drains (progress Hide, finish); the second finds nothing.
        if (
            kind == QEvent.Hide
            and self._queue
            and isinstance(obj, QWidget)
            and obj.isWindow()
            and obj.windowModality() != Qt.NonModal
        ):
            self._schedule_drain()
        return False
