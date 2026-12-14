"""Help > View Licence.

Modelled on `tests/test_diagnostics.py`'s own shape: a plain-text function
checked headless, a dialog built (never shown) and checked with `qapp`.
"""

from __future__ import annotations

from PyQt5.QtGui import QFontInfo
from PyQt5.QtWidgets import QApplication, QDialogButtonBox, QPlainTextEdit

from daubed.ui import licence


def test_the_text_is_the_gpl_this_repo_ships():
    text = licence.licence_text()
    assert "GNU GENERAL PUBLIC LICENSE" in text
    assert "Version 3" in text


def test_a_missing_licence_file_falls_back_to_a_notice(monkeypatch, tmp_path):
    monkeypatch.setattr(
        "daubed.ui.licence.licence_path", lambda: tmp_path / "does-not-exist"
    )
    text = licence.licence_text()
    assert text == licence.MISSING_LICENCE_NOTICE
    assert "GPL-3.0-or-later" in text
    assert "gnu.org/licenses" in text


def test_the_dialog_shows_the_text(qapp):
    dialog = licence.build_licence_dialog(None)
    try:
        editor = dialog.findChild(QPlainTextEdit)
        assert editor.toPlainText() == licence.licence_text()
        assert editor.isReadOnly()
    finally:
        dialog.close()


def test_the_editors_font_is_genuinely_fixed_pitch(qapp):
    """The eyes-on ask, decided 2026-09-07:
    `QFontDatabase.systemFont(QFontDatabase.FixedFont)` resolved to a
    *proportional* font on this machine (`QFontInfo.fixedPitch()` was
    `False`), silently breaking the GPL's hanging indents the comment above
    says this font exists to preserve. `_monospace_font` requests a named
    family instead. Verified red-then-green against reverting to the old
    `FixedFont` hint."""
    dialog = licence.build_licence_dialog(None)
    try:
        editor = dialog.findChild(QPlainTextEdit)
        assert QFontInfo(editor.font()).fixedPitch() is True
    finally:
        dialog.close()


def test_copy_puts_the_licence_on_the_clipboard(qapp):
    dialog = licence.build_licence_dialog(None)
    try:
        buttons = dialog.findChild(QDialogButtonBox)
        copy_button = next(
            b
            for b in buttons.buttons()
            if buttons.buttonRole(b) == QDialogButtonBox.ActionRole
        )
        copy_button.click()
        assert QApplication.clipboard().text() == licence.licence_text()
    finally:
        dialog.close()
