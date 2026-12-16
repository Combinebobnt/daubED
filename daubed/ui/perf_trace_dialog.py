"""Help > Perf Trace: the window that turns recording on and shows the trace.

Kept and re-shown, one per main window, the way Diagnostics is, rather than
built fresh like the Session Log: it shows a trace that grows while it is
open, through the recorder's listener, and a fresh build per open would
restart that view. Closing it does not stop recording; only unticking Record
does, so a session can be traced with the window out of the way.

What the lines mean is in `daubed.perf_trace`'s module docstring.
"""

from __future__ import annotations

from collections import deque
from pathlib import Path

from PyQt5.QtGui import QFont, QTextCursor
from PyQt5.QtWidgets import (
    QApplication,
    QCheckBox,
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPlainTextEdit,
    QPushButton,
    QVBoxLayout,
)

from daubed import perf_trace
from daubed.io.atomic import write_bytes
from daubed.ui import perf_watch

DEFAULT_NAME = "daubED-perf-trace.txt"
RECORD_TIP = (
    "Record strokes, effects, repaints and freezes. Stays on when this "
    "window is closed; untick to stop."
)
MARKER_TIP = "A note in the trace, to say what you were doing. Only while recording."


class PerfTraceDialog(QDialog):
    def __init__(self, window) -> None:
        super().__init__(window)
        self._window = window
        self.setWindowTitle("Perf Trace")

        self.record = QCheckBox("&Record")
        self.record.setToolTip(RECORD_TIP)
        self.record.toggled.connect(self._on_record)
        self.status = QLabel()

        self.view = QPlainTextEdit()
        self.view.setReadOnly(True)
        # An undo stack would keep every trimmed line (`_trim`) alive.
        self.view.setUndoRedoEnabled(False)
        self.view.setLineWrapMode(QPlainTextEdit.NoWrap)
        font = QFont("Monospace")
        font.setStyleHint(QFont.TypeWriter)
        self.view.setFont(font)

        self.marker = QLineEdit()
        self.marker.setPlaceholderText("Marker text")
        self.marker.setToolTip(MARKER_TIP)
        self.marker.returnPressed.connect(self.add_marker)
        self.add_marker_button = QPushButton("Add &Marker")
        self.add_marker_button.setToolTip(MARKER_TIP)
        self.add_marker_button.setAutoDefault(False)
        self.add_marker_button.clicked.connect(self.add_marker)

        self.message = QLabel()
        buttons = QDialogButtonBox(QDialogButtonBox.Close)
        self.copy_button = buttons.addButton("&Copy All", QDialogButtonBox.ActionRole)
        self.copy_button.clicked.connect(self.copy_all)
        self.save_button = buttons.addButton("&Save As...", QDialogButtonBox.ActionRole)
        self.save_button.clicked.connect(self.save_as)
        self.clear_button = buttons.addButton("C&lear", QDialogButtonBox.ActionRole)
        self.clear_button.clicked.connect(self.clear)
        for button in buttons.buttons():
            button.setAutoDefault(False)
        buttons.rejected.connect(self.reject)

        top = QHBoxLayout()
        top.addWidget(self.record)
        top.addWidget(self.status, 1)
        marker_row = QHBoxLayout()
        marker_row.addWidget(self.marker, 1)
        marker_row.addWidget(self.add_marker_button)
        layout = QVBoxLayout(self)
        layout.addLayout(top)
        layout.addWidget(self.view, 1)
        layout.addLayout(marker_row)
        layout.addWidget(self.message)
        layout.addWidget(buttons)
        self.resize(760, 440)

        # Lines per entry in the view, oldest first, so it drops what the ring evicts.
        self._shown: deque[int] = deque()
        # Held through a closure, so removal never reaches into a deleted dialog.
        listener = self._append
        perf_trace.add_listener(listener)
        self.destroyed.connect(lambda: perf_trace.remove_listener(listener))
        self.sync()

    def sync(self) -> None:
        """Brings the box, the view and the status up to the recorder's state."""
        self.record.blockSignals(True)
        self.record.setChecked(perf_trace.is_enabled())
        self.record.blockSignals(False)
        self.view.setPlainText(perf_trace.text())
        self._shown = deque(entry.count("\n") + 1 for _stamp, entry in perf_trace.entries())
        self._scroll_to_bottom()
        self._update_state()

    def showEvent(self, event) -> None:  # noqa: N802, Qt's name
        self.sync()
        super().showEvent(event)

    def _scroll_to_bottom(self) -> None:
        bar = self.view.verticalScrollBar()
        bar.setValue(bar.maximum())

    def _append(self, rendered: str) -> None:
        bar = self.view.verticalScrollBar()
        at_bottom = bar.value() >= bar.maximum()
        self.view.appendPlainText(rendered)
        self._shown.append(rendered.count("\n") + 1)
        self._trim()
        if at_bottom:
            self._scroll_to_bottom()
        self._update_state()

    def _trim(self) -> None:
        """Removes the oldest entries' lines once the view holds more entries
        than the ring, so the view never outgrows it."""
        excess = len(self._shown) - perf_trace.count_entries()
        if excess <= 0:
            return
        lines = sum(self._shown.popleft() for _ in range(excess))
        cursor = QTextCursor(self.view.document())
        cursor.movePosition(QTextCursor.Start)
        cursor.movePosition(QTextCursor.NextBlock, QTextCursor.KeepAnchor, lines)
        cursor.removeSelectedText()

    def _update_state(self) -> None:
        on = perf_trace.is_enabled()
        count = perf_trace.count_entries()
        entries = f"{count} {'entry' if count == 1 else 'entries'}"
        if on:
            since = perf_watch.since()
            state = f"On since {since:%H:%M:%S}" if since is not None else "On"
        else:
            state = "Off"
        self.status.setText(f"{state}, {entries}")
        self.marker.setEnabled(on)
        self.add_marker_button.setEnabled(on)

    def _on_record(self, on: bool) -> None:
        if on != perf_trace.is_enabled():
            if on:
                perf_watch.begin(self._window)
            else:
                perf_watch.end()
        self._update_state()

    def add_marker(self) -> None:
        note = self.marker.text().strip()
        if not note or not perf_trace.is_enabled():
            return
        perf_trace.mark(note)
        self.marker.clear()

    def _full_text(self) -> str:
        perf_trace.flush_pending_op()
        return perf_trace.text()

    def copy_all(self) -> None:
        QApplication.clipboard().setText(self._full_text())
        self.message.setText("Copied to the clipboard.")

    def save_as(self) -> str:
        """Writes the trace where the user chooses; the path, or "" on Cancel."""
        path, _filter = QFileDialog.getSaveFileName(
            self, "Save Perf Trace", DEFAULT_NAME, "Text files (*.txt);;All files (*)"
        )
        if not path:
            return ""
        text = self._full_text()
        try:
            write_bytes(path, (text + "\n").encode("utf-8") if text else b"")
        except OSError as exc:
            self.message.setText(f"Could not save {Path(path).name}: {exc}")
            return ""
        self.message.setText(f"Saved {Path(path).name}.")
        return path

    def clear(self) -> None:
        perf_trace.clear()
        self.view.clear()
        self._shown.clear()
        self.message.clear()
        self._update_state()
