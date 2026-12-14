"""Help > View Licence: the full GPL-3.0-or-later text, read from the
repository's own `LICENSE` file rather than embedded here twice.

Mirrors `diagnostics.py`'s split: a pure text function plus a builder that
does not show the dialog, the same "caller owns showing it" shape
`show_diagnostics`/`show_shortcuts` already use for their own reused window.
"""

from __future__ import annotations

from pathlib import Path

from PyQt5.QtGui import QFont, QFontDatabase, QFontInfo
from PyQt5.QtWidgets import (
    QApplication,
    QDialog,
    QDialogButtonBox,
    QPlainTextEdit,
    QVBoxLayout,
)

#: Platform-conventional monospace families, tried in order. Measured
#: 2026-09-07: `QFontDatabase.systemFont(QFontDatabase.FixedFont)` resolves
#: to a *proportional* font on this machine (its fontconfig substitution
#: for the generic "fixed" alias), `QFontInfo.fixedPitch()` reads `False`,
#: even though real monospace families are installed and resolve correctly
#: on direct request. Named families are more reliable than either that
#: hint or the equally generic "monospace" alias, which resolved the same
#: proportional way here.
_MONOSPACE_FAMILIES = ("DejaVu Sans Mono", "Consolas", "Menlo", "Courier New")


def _monospace_font() -> QFont:
    """The first family in `_MONOSPACE_FAMILIES` that actually resolves
    fixed-pitch on this system, falling back to the `FixedFont` hint if
    none of them do."""
    for family in _MONOSPACE_FAMILIES:
        font = QFont(family)
        if QFontInfo(font).fixedPitch():
            return font
    return QFontDatabase.systemFont(QFontDatabase.FixedFont)

#: Shown in place of the file's own text when it cannot be read. A real
#: case, not hypothetical: the program is documented as runnable straight
#: from the source tree, and a copied `daubed/` package directory with
#: nothing else alongside it hits this every time.
MISSING_LICENCE_NOTICE = (
    "This program is licensed under the GNU General Public License, "
    "version 3 or later (GPL-3.0-or-later).\n\n"
    "The full licence text could not be found alongside the program "
    "(no LICENSE file at the repository root). Read it at:\n"
    "https://www.gnu.org/licenses/gpl-3.0.html"
)


def licence_path() -> Path:
    """Where the licence file is expected: the repository root, three
    directories up from this one (`ui` -> `daubed` -> the repo root)."""
    return Path(__file__).resolve().parents[2] / "LICENSE"


def licence_text() -> str:
    """The licence file's own text, or `MISSING_LICENCE_NOTICE` if it
    cannot be read. Never raises."""
    try:
        return licence_path().read_text(encoding="utf-8")
    except OSError:
        return MISSING_LICENCE_NOTICE


def build_licence_dialog(parent) -> QDialog:
    """Build the dialog. Does not show it: the caller owns that, the same
    reuse contract `build_diagnostics_dialog` documents for itself."""
    text = licence_text()

    dialog = QDialog(parent)
    dialog.setWindowTitle("Licence")

    editor = QPlainTextEdit(text)
    editor.setReadOnly(True)
    # The GPL's hanging indents and numbered clauses are laid out for a
    # fixed pitch; the default proportional font reflows them into
    # nonsense. Default word wrap stays on: NoWrap would force a
    # horizontal scrollbar on every line of a 674-line file.
    editor.setFont(_monospace_font())

    buttons = QDialogButtonBox(QDialogButtonBox.Close)
    copy_button = buttons.addButton("Copy to Clipboard", QDialogButtonBox.ActionRole)
    copy_button.clicked.connect(lambda: QApplication.clipboard().setText(text))
    buttons.rejected.connect(dialog.reject)
    buttons.button(QDialogButtonBox.Close).clicked.connect(dialog.accept)

    layout = QVBoxLayout(dialog)
    layout.addWidget(editor)
    layout.addWidget(buttons)

    # Mandatory, not cosmetic: a QPlainTextEdit is a QAbstractScrollArea
    # with a small size hint, the same trap every other text dialog here
    # has hit.
    dialog.resize(640, 520)
    return dialog


__all__ = [
    "MISSING_LICENCE_NOTICE",
    "build_licence_dialog",
    "licence_path",
    "licence_text",
]
