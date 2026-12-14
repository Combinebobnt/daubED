"""Color Lookup's dialog: load a `.cube`, set Strength, preview, apply.

A dialog opens holding the table last applied this session, with its
strength (`remembered=`), or nothing on a first use or after Restore
Defaults. A table is read once per explicit Browse or Recent choice and then
held, and a remembered one is never read again: Preview and OK use that snapshot even
if the file changes or disappears while the dialog is open, and only a later
explicit choice reads it again. A failed replacement clears the held table,
so OK can never apply an earlier look while the dialog names a file that
failed. Cancelling the chooser or the load keeps the earlier choice.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

from PyQt5.QtWidgets import (
    QCheckBox,
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QMenu,
    QPushButton,
    QSpinBox,
    QToolButton,
)

from daubed.core.cube_lut import prepare
from daubed.core.progress import Cancelled
from daubed.io.cube_lut import CubeLutError
from daubed.ops.color_lookup import DESCRIPTION, color_lookup_preview
from daubed.ui.dialog_help import install_help_button
from daubed.ui.dialog_layout import plain_label

FILE_FILTER = "Cube lookup tables (*.cube);;All files (*)"
RECENT_LABEL = "&Recent"

#: The help book page and the bold introduction its link jumps to.
HELP_PAGE = "09-changing-the-whole-image"
HELP_FIND = "Adjustments > Color Lookup"

HELP_SUMMARY = (
    "Recolour the image through a .cube lookup table, the file colour-grading "
    "programs and other editors export a \"look\" in."
)
HELP = (
    ("Applies to", "On an indexed image the palette is recoloured: every layer and frame "
     "changes, no pixel index moves, and a selection is refused. On a truecolour image "
     "only the active layer changes, inside the selection if there is one, and alpha is "
     "never touched."),
    ("Browse", "Choose a .cube file: one 1D table (a curve per channel) or one 3D table "
     "(up to 65 x 65 x 65). The table is read once, when you choose it; choose it again "
     "to pick up changes to the file."),
    ("Recent", "Reload one of the last tables applied in this window."),
    ("Strength", "How far to move each colour toward the table's result: 100% is the "
     "table's full look, lower values blend it with the original."),
    ("Preview", "Show the result on the canvas before pressing OK."),
    ("Colour space", "The table is applied to the stored 8-bit colours as they are. A "
     "table made for log footage or linear light expects different input and will "
     "look wrong."),
)


def _menu_text(path: str) -> str:
    """`look.cube (folder)`, so one name in two folders stays distinguishable.
    Ampersands are doubled so none becomes a mnemonic."""
    folder = os.path.basename(os.path.dirname(path)) or os.path.dirname(path)
    return f"{os.path.basename(path)} ({folder})".replace("&", "&&")


@dataclass(frozen=True)
class LookupAnswer:
    """What Color Lookup was accepted with: the held table and its path."""

    lut: object
    path: str
    strength: int


def _summary_text(lut) -> str:
    title = f": {lut.title}" if lut.title else ""
    return f"{lut.summary}{title}"


class ColorLookupDialog(QDialog):
    """`load(path, parent)` reads a table (raising `CubeLutError` or
    `Cancelled`); `preview(spec)` shows or clears the canvas preview."""

    def __init__(self, document, parent, *, preview, load, recent=(), remembered=None):
        super().__init__(parent)
        self.setWindowTitle("Color Lookup")
        self._document = document
        self._preview = preview
        self._load = load
        self._lut = None
        self._path = None
        self._loading = False

        indexed = document.palette is not None
        scope = plain_label(
            self, "Active image palette" if indexed else "Active layer of the active image",
        )
        scope.setToolTip(
            "On an indexed image the palette is recoloured, so every layer and frame changes "
            "and no pixel index moves. On a truecolour image only the active layer changes."
        )

        self.browse = QPushButton("&Browse...", self)
        self.browse.clicked.connect(self._browse)
        # A menu, not a combo box: a closed combo loads on a wheel tick or an
        # arrow key, and a Recent load must be an explicit choice.
        self._recent_paths = list(recent)
        self.recent = QToolButton(self)
        self.recent.setText(RECENT_LABEL)
        self.recent.setPopupMode(QToolButton.InstantPopup)
        self.recent_menu = QMenu(self.recent)
        for path in self._recent_paths:
            action = self.recent_menu.addAction(_menu_text(path))
            action.setToolTip(path)
            action.setData(path)
            action.triggered.connect(lambda _checked=False, p=path: self.load_path(p))
        self.recent_menu.setToolTipsVisible(True)
        self.recent.setMenu(self.recent_menu)
        row = QHBoxLayout()
        row.addWidget(self.browse)
        row.addWidget(self.recent)
        row.addStretch(1)

        self.file_name = plain_label(self, "No lookup table loaded.")
        self.summary = plain_label(self)
        self.error = plain_label(self)
        self.error.setVisible(False)
        self.strength = QSpinBox(self)
        self.strength.setRange(0, 100)
        self.strength.setValue(100)
        self.strength.setSuffix("%")
        self.strength.setToolTip("How far to move each colour toward the table's result.")
        self.preview_box = QCheckBox("Preview", self)
        self.preview_box.setChecked(True)
        buttons = QDialogButtonBox(
            QDialogButtonBox.Ok | QDialogButtonBox.Cancel | QDialogButtonBox.RestoreDefaults,
            self,
        )
        self._ok = buttons.button(QDialogButtonBox.Ok)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        buttons.button(QDialogButtonBox.RestoreDefaults).clicked.connect(self.restore_defaults)
        self.help_button = install_help_button(
            self, buttons, HELP, title=DESCRIPTION, summary=HELP_SUMMARY,
            page=HELP_PAGE, find=HELP_FIND,
        )

        layout = QFormLayout(self)
        layout.addRow("Applies to:", scope)
        layout.addRow("Table:", row)
        layout.addRow("", self.file_name)
        layout.addRow("", self.summary)
        layout.addRow(self.error)
        layout.addRow("&Strength:", self.strength)
        layout.addRow(self.preview_box)
        layout.addRow(buttons)
        if remembered is not None:
            self._hold(remembered.lut, remembered.path, remembered.path)
            self.summary.setText(_summary_text(remembered.lut))
            self.strength.setValue(remembered.strength)
        self.strength.valueChanged.connect(self._settle)
        self.preview_box.toggled.connect(self._settle)
        self._settle()

    @property
    def lut(self):
        return self._lut

    def values(self):
        """`(table, path, strength)` for the held table."""
        return self._lut, self._path, self.strength.value()

    def answer(self) -> LookupAnswer:
        return LookupAnswer(self._lut, self._path, self.strength.value())

    def restore_defaults(self) -> None:
        """Nothing held, strength 100%. Widgets only: the memory moves on OK."""
        if self._loading:
            return
        self._hold(None, None, "")
        self.file_name.setText("No lookup table loaded.")
        self.file_name.setToolTip("")
        self.strength.blockSignals(True)
        self.strength.setValue(100)
        self.strength.blockSignals(False)
        self._settle()

    def load_path(self, path: str) -> None:
        """Read `path` as an explicit choice. Public so a test can drive it
        without a native file chooser."""
        if self._loading:
            return
        self._loading = True
        self._settle()
        try:
            lut = self._load(path, self)
        except Cancelled:
            pass
        except CubeLutError as error:
            self._hold(None, None, path)
            self.error.setText(f"Could not load this table. {error}")
            self.error.setVisible(True)
        else:
            self._hold(lut, path, path)
            self.summary.setText(_summary_text(lut))
        finally:
            self._loading = False
            self._settle()

    def _hold(self, lut, path, shown: str) -> None:
        self._lut = lut
        self._path = path
        self.file_name.setText(os.path.basename(shown))
        self.file_name.setToolTip(shown)
        self.summary.setText("")
        self.error.setText("")
        self.error.setVisible(False)

    def _browse(self) -> None:
        start = os.path.dirname(self._path) if self._path else ""
        if not start and self._recent_paths:
            start = os.path.dirname(self._recent_paths[0])
        path, _filter = QFileDialog.getOpenFileName(self, "Load Lookup Table", start, FILE_FILTER)
        if path:
            self.load_path(path)

    def _settle(self) -> None:
        ready = self._lut is not None and not self._loading
        self._ok.setEnabled(ready)
        self.strength.setEnabled(self._lut is not None)
        self.browse.setEnabled(not self._loading)
        self.recent.setEnabled(not self._loading and bool(self._recent_paths))
        if self._loading:
            return  # The current preview stands until the load settles.
        spec = None
        if self._lut is not None and self.preview_box.isChecked():
            spec = color_lookup_preview(
                self._document, prepare(self._lut, self.strength.value()),
            )
        self._preview(spec)

    def accept(self) -> None:
        if self._lut is None or self._loading:
            return
        super().accept()
