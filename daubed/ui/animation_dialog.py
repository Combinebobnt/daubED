"""The prompt behind Image > Animation Properties: the document's loop count.

**`JpegSaveDialog`'s shape.** Nothing here touches a pixel, so there
is no schema and no preview: one spin box, OK and Cancel, and `loop_count()`
read back only after `exec_()` returns `Accepted`, so Cancel needs nothing
undone. The window records the edit through `commands.set_loop_count`.

**A dialog rather than a field on the frame row**, so the row stays narrow
and later document-level animation settings have somewhere to go.

**A document that never stated a count shows 0**, the value every animated
save writes for it. The window compares the accepted value with the one the
dialog opened on, so OK without a change records nothing and never turns an
unstated count into an explicit 0.
"""

from __future__ import annotations

from PyQt5.QtWidgets import (
    QDialog,
    QDialogButtonBox,
    QFormLayout,
    QLabel,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from daubed.core.frames import MAX_LOOP_COUNT

#: What the spin box shows at 0, which every animated format reads as forever.
FOREVER_TEXT = "Forever (0)"
LOOP_COUNT_TIP = (
    "The loop count saved with the animation. 0 loops it forever. Players "
    "differ on whether a GIF's count includes the first play."
)


class AnimationPropertiesDialog(QDialog):
    """Ask for the document's loop count."""

    def __init__(self, loop_count: int | None, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Animation Properties")

        layout = QVBoxLayout(self)
        note = QLabel("Saved with the animation as GIF, APNG, WebP or .daub.")
        note.setWordWrap(True)
        layout.addWidget(note)

        self.loop_spin = QSpinBox()
        self.loop_spin.setRange(0, MAX_LOOP_COUNT)
        self.loop_spin.setSpecialValueText(FOREVER_TEXT)
        self.loop_spin.setValue(0 if loop_count is None else loop_count)
        self.loop_spin.setToolTip(LOOP_COUNT_TIP)
        form = QFormLayout()
        form.addRow("&Loop count:", self.loop_spin)
        layout.addLayout(form)

        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def loop_count(self) -> int:
        return self.loop_spin.value()
