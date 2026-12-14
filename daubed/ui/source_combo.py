"""A combo over `SourceChoice` rows, for a command that reads another image.

The first row is a disabled "Choose a source", so nothing is chosen until the
user picks; an optional row above the sources stands for a value the command
already holds (a stored reference), carrying no `SourceChoice`.

`load_source` is the read every such dialog makes of a chosen row: under a
progress window, keeping the earlier row when it fails or is cancelled.
"""

from __future__ import annotations

from PyQt5.QtCore import pyqtSignal
from PyQt5.QtWidgets import QComboBox

from daubed.core.progress import Cancelled
from daubed.ui import progress

PROMPT = "Choose a source"
LOAD_FAILED = "Could not read that source."


class SourceCombo(QComboBox):
    #: Emitted with the chosen `SourceChoice`, or None for the held-value row.
    chosen = pyqtSignal(object)

    def __init__(self, sources, parent=None, *, held_label: str = "") -> None:
        super().__init__(parent)
        self.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.setMinimumContentsLength(24)
        self._sources = tuple(sources)
        self.addItem(PROMPT)
        self.model().item(0).setEnabled(False)
        self._held_row = -1
        if held_label:
            self._held_row = self.count()
            self.addItem(held_label)
        for source in self._sources:
            self.addItem(source.label)
        self.setCurrentIndex(self._held_row if held_label else 0)
        self._last = self.currentIndex()
        self.activated.connect(self._activated)

    def source_at(self, row: int):
        """The `SourceChoice` at combo `row`, or None for the prompt or held row."""
        first = 2 if self._held_row >= 0 else 1
        index = row - first
        return self._sources[index] if 0 <= index < len(self._sources) else None

    def show_held(self, label: str) -> None:
        """Select the held-value row, adding it as `label` if it is missing."""
        self.blockSignals(True)
        if self._held_row < 0:
            self._held_row = 1
            self.insertItem(1, label)
        self.setCurrentIndex(self._held_row)
        self.blockSignals(False)
        self._last = self._held_row

    def show_prompt(self) -> None:
        """Back to the disabled prompt row, nothing chosen."""
        self.blockSignals(True)
        self.setCurrentIndex(0)
        self.blockSignals(False)
        self._last = 0

    def set_sources(self, sources) -> bool:
        """List `sources` in place of the current rows, for a window that
        stays open while images and layers come and go. Emits nothing.

        Keeps the chosen row when its `SourceChoice.key` is still listed, and
        the prompt or held row when one of those shows. Answers False, showing
        the prompt, when the chosen source is gone: the caller decides what
        stands in for it."""
        first = 2 if self._held_row >= 0 else 1
        row = self.currentIndex()
        chosen = self.source_at(row)
        self.blockSignals(True)
        while self.count() > first:
            self.removeItem(first)
        self._sources = tuple(sources)
        for source in self._sources:
            self.addItem(source.label)
        kept = True
        if chosen is None:
            self.setCurrentIndex(row if 0 <= row < first else 0)
        else:
            row = self._row_of(chosen.key)
            kept = row is not None
            self.setCurrentIndex(row if kept else 0)
        self.blockSignals(False)
        self._last = self.currentIndex()
        return kept

    def _row_of(self, key) -> int | None:
        # A row with no key cannot be offered again: None would match any such row.
        if key is None:
            return None
        first = 2 if self._held_row >= 0 else 1
        for row, source in enumerate(self._sources, start=first):
            if source.key is key:
                return row
        return None

    def select(self, key):
        """Show the row whose `SourceChoice.key` is `key` and return that
        choice, or None, changing nothing, when no row offers it. Emits
        nothing: the caller loads it, as `chosen`'s handler would."""
        if key is None:
            return None
        row = self._row_of(key)
        if row is None:
            return None
        self.blockSignals(True)
        self.setCurrentIndex(row)
        self.blockSignals(False)
        return self.source_at(row)

    def revert(self) -> None:
        """Back to the row chosen before the last pick, for a failed load."""
        self.blockSignals(True)
        self.setCurrentIndex(self._last)
        self.blockSignals(False)

    def accept_current(self) -> None:
        """Make the current row the one `revert` returns to."""
        self._last = self.currentIndex()

    def _activated(self, row: int) -> None:
        if row == self._held_row:
            self._last = row
            self.chosen.emit(None)
            return
        source = self.source_at(row)
        if source is not None:
            self.chosen.emit(source)


def load_source(combo: SourceCombo, source, parent):
    """Take `source`'s snapshot under a progress window, for the row `combo`
    now shows. Returns `(snapshot, "")` and keeps the row, or reverts to the
    earlier row and returns `(None, why)`: "" for a cancel, the error's own
    text for a failed read."""
    try:
        with progress.open_progress(parent, "Reading source") as reporter:
            reporter.report(0, 1)
            snapshot = source.load()
            reporter.report(1, 1)
    except Cancelled:
        combo.revert()
        return None, ""
    except Exception as exc:  # noqa: BLE001, a failed load keeps the previous choice
        combo.revert()
        return None, f"{LOAD_FAILED} {exc}".strip()
    combo.accept_current()
    return snapshot, ""


__all__ = ["LOAD_FAILED", "PROMPT", "SourceCombo", "load_source"]
