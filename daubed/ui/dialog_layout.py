"""Layout helpers shared by more than one dialog.

**A top-level window does not follow a height-for-width label.** Qt sizes a
dialog once, as it opens, and counts a word-wrapped label at its shortest
after that. So a line of text that appears or gains a line while the dialog
is open squeezes every row above it, or is clipped, unless the dialog is
resized by hand: `grow_to_fit` is that resize.
"""

from __future__ import annotations

from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import QLabel


def plain_label(parent, text: str = "") -> QLabel:
    """A word-wrapped label that never reads its text as rich text, for a
    line holding a file name, an error or anything else not written here."""
    label = QLabel(text, parent)
    label.setTextFormat(Qt.PlainText)
    label.setWordWrap(True)
    return label


def grow_to_fit(dialog) -> None:
    """Grow `dialog`, never shrink it, to the height its wrapped lines need
    at its current width. Grow-only so it cannot oscillate, and so a height
    the user dragged it to survives."""
    layout = dialog.layout()
    # Before the first show Qt sizes the dialog itself; a resize then would pin it.
    if not dialog.isVisible() or layout is None or not layout.hasHeightForWidth():
        return
    layout.activate()
    needed = layout.totalHeightForWidth(dialog.width())
    if needed > dialog.height():
        dialog.resize(dialog.width(), needed)


__all__ = ["grow_to_fit", "plain_label"]
