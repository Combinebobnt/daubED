"""Image > Color Profile: the document's tag, Assign and Convert to sRGB.

**A label first, a conversion second.** The canvas shows stored numbers raw,
so the tag is a claim the document carries for other programs. Assign
changes the claim and no colour; Convert to sRGB changes the stored colours
so they look under no tag as they did under this one. Both are one undo step,
recorded by the window through `commands.assign_color_profile` and
`commands.convert_to_srgb` after `exec_()` returns `Accepted`, so Close needs
nothing undone. No live preview: Convert has no parameters, and Undo is the
preview.

**Convert is greyed with its reason in words**, not merely greyed: untagged
and sRGB-equivalent images have nothing to convert, and an unreadable or
chunk-only tag, or a Pillow without LittleCMS, cannot be converted from.

**A refused `.icc` file keeps the dialog open** with the reason under the
buttons, so the user can pick another one without starting over.
"""

from __future__ import annotations

from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import (
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from daubed.core import color_profile as cp
from daubed.core.color_profile import ColorProfile

INTRO_TEXT = (
    "A colour profile says which colour space this image's stored numbers "
    "are in. daubED shows and edits the numbers as they are either way."
)
ASSIGN_TIP = "Change what the image claims to be. No colour changes."
UNTAGGED_TIP = "Remove the tag. Every viewer then reads the colours as sRGB."
SRGB_TIP = "Tag the image as sRGB, which is what an untagged image means already."
ICC_TIP = "Tag the image with an RGB profile from an .icc file."
CONVERT_TIP = (
    "Change the stored colours so they look as they do under this tag, then "
    "leave the image untagged (sRGB). An indexed image changes its palette "
    "entries only, never its indices."
)
ICC_FILE_FILTER = "ICC profiles (*.icc *.icm);;All files (*)"
CANNOT_READ_FILE = "cannot read {name}: {error}"


class ColorProfileDialog(QDialog):
    """Show `profile` and ask what to do about it; `choice()` reads back the
    answer once `exec_()` returns `Accepted`."""

    def __init__(self, profile: ColorProfile | None, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Color Profile")
        self._profile = profile
        self._choice: tuple[str, ColorProfile | None] | None = None

        layout = QVBoxLayout(self)
        intro = QLabel(INTRO_TEXT)
        intro.setWordWrap(True)
        layout.addWidget(intro)

        tag_row = QHBoxLayout()
        tag_row.addWidget(QLabel("Tag:"))
        self.tag_label = QLabel(cp.tag_text(profile))
        self.tag_label.setTextInteractionFlags(Qt.TextSelectableByMouse)
        tag_row.addWidget(self.tag_label, 1)
        layout.addLayout(tag_row)

        assign = QGroupBox("Assign")
        assign.setToolTip(ASSIGN_TIP)
        assign_row = QHBoxLayout(assign)
        self.untagged_button = QPushButton("&Untagged")
        self.untagged_button.setToolTip(UNTAGGED_TIP)
        self.untagged_button.setEnabled(profile is not None)
        self.untagged_button.clicked.connect(lambda: self._assign(None))
        self.srgb_button = QPushButton("&sRGB")
        self.srgb_button.setToolTip(SRGB_TIP)
        self.srgb_button.setEnabled(profile != cp.SRGB_TAG)
        self.srgb_button.clicked.connect(lambda: self._assign(cp.SRGB_TAG))
        self.icc_button = QPushButton("&Load an .icc File...")
        self.icc_button.setToolTip(ICC_TIP)
        self.icc_button.clicked.connect(self._assign_from_file)
        for button in (self.untagged_button, self.srgb_button, self.icc_button):
            assign_row.addWidget(button)
        layout.addWidget(assign)

        convert = QGroupBox("Convert")
        convert_layout = QVBoxLayout(convert)
        self.convert_button = QPushButton("Con&vert to sRGB")
        reason = cp.convert_unavailable(profile)
        self.convert_button.setEnabled(reason is None)
        self.convert_button.setToolTip(CONVERT_TIP if reason is None else _sentence(reason))
        self.convert_button.clicked.connect(self._convert)
        convert_layout.addWidget(self.convert_button, 0, Qt.AlignLeft)
        self.convert_reason = QLabel("" if reason is None else _sentence(reason))
        self.convert_reason.setWordWrap(True)
        self.convert_reason.setVisible(reason is not None)
        convert_layout.addWidget(self.convert_reason)
        layout.addWidget(convert)

        self.refusal_label = QLabel("")
        self.refusal_label.setWordWrap(True)
        self.refusal_label.setVisible(False)
        layout.addWidget(self.refusal_label)

        buttons = QDialogButtonBox(QDialogButtonBox.Close)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def choice(self) -> tuple[str, ColorProfile | None] | None:
        """`("assign", profile)`, `("convert", None)`, or None if closed."""
        return self._choice

    def ask_icc_path(self) -> str:
        """The `.icc` file to assign, or "" if cancelled. A seam for tests."""
        path, _filter = QFileDialog.getOpenFileName(
            self, "Load Colour Profile", "", ICC_FILE_FILTER
        )
        return path

    def _assign(self, profile: ColorProfile | None) -> None:
        self._choice = ("assign", profile)
        self.accept()

    def _assign_from_file(self) -> None:
        path = self.ask_icc_path()
        if not path:
            return
        try:
            with open(path, "rb") as handle:
                data = handle.read(cp.MAX_ICC_BYTES + 1)
        except OSError as error:
            self._refuse(CANNOT_READ_FILE.format(name=path, error=error.strerror or error))
            return
        try:
            profile = cp.profile_from_icc_file(data)
        except cp.ProfileFileRefused as refused:
            self._refuse(str(refused))
            return
        self._assign(profile)

    def _refuse(self, reason: str) -> None:
        self.refusal_label.setText(_sentence(reason))
        self.refusal_label.setVisible(True)

    def _convert(self) -> None:
        self._choice = ("convert", None)
        self.accept()


def _sentence(text: str) -> str:
    """A lower-case reason from `core.color_profile` as a sentence on its own."""
    return text[:1].upper() + text[1:] + "."
