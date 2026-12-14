"""Scroll areas shared by more than one panel.

Kept apart from any one panel so a scroll area that needs the sizing fix below,
but none of the palette grid's row floor, does not have to import the palette
panel to get it.
"""

from __future__ import annotations

from PyQt5.QtCore import QSize
from PyQt5.QtWidgets import QScrollArea


class ContentSizedScrollArea(QScrollArea):
    """A `QScrollArea` whose `sizeHint` tracks its contents.

    `QScrollArea.sizeHint()`, with `widgetResizable` set, reports whatever the
    contained widget was last actually resized to rather than what it asks
    for. Fine once laid out, but self-fulfilling on the *first* pass: the
    layout asks before the contained widget has ever been sized, gets back a
    near-zero answer, allocates near-zero space, and that becomes the resized
    size the next query echoes back. The contents never grow past that first
    guess, and a scrollbar meant as a fallback for a squeezed dock ends up
    permanent instead. Delegating straight to the contained widget's own
    `sizeHint` breaks the loop.
    """

    def sizeHint(self) -> QSize:
        widget = self.widget()
        content = widget.sizeHint() if widget is not None else QSize(0, 0)
        margin = 2 * self.frameWidth()
        return QSize(content.width() + margin, content.height() + margin)
