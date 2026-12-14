"""Diagnostics dialog: the text it builds, and the copy button.

`diagnostics_text` is plain-text-builder-only (no QApplication needed), so
most of this stays free of the `qapp` fixture the way `test_prompts.py`'s
mapping tests do.
"""

import getpass
import os
import platform

from PyQt5.QtWidgets import QApplication, QDialogButtonBox, QPlainTextEdit

from daubed.ui import diagnostics


def test_includes_the_version():
    assert "9.9.9-test" in diagnostics.diagnostics_text("9.9.9-test")


def test_names_python_qt_pyqt_and_numpy():
    text = diagnostics.diagnostics_text("0.0.0")
    assert "Python:" in text
    assert "Qt:" in text
    assert "PyQt5:" in text
    assert "numpy:" in text
    assert "Platform:" in text


def test_carries_no_username_or_home_path():
    """Meant to be pasted into a public bug report: a leaked username or
    home directory would go out with it."""
    text = diagnostics.diagnostics_text("0.0.0")
    assert getpass.getuser() not in text
    assert os.path.expanduser("~") not in text


def test_carries_no_hostname():
    node = platform.node()
    if node:
        assert node not in diagnostics.diagnostics_text("0.0.0")


def test_build_dialog_shows_the_text(qapp):
    dialog = diagnostics.build_diagnostics_dialog(None, "9.9.9-test")
    editor = dialog.findChild(QPlainTextEdit)
    assert editor.toPlainText() == diagnostics.diagnostics_text("9.9.9-test")
    assert editor.isReadOnly()
    dialog.close()


def test_copy_button_puts_the_text_on_the_clipboard(qapp):
    dialog = diagnostics.build_diagnostics_dialog(None, "9.9.9-test")
    buttons = dialog.findChild(QDialogButtonBox)
    copy_button = next(
        b for b in buttons.buttons()
        if buttons.buttonRole(b) == QDialogButtonBox.ActionRole
    )
    copy_button.click()
    assert QApplication.clipboard().text() == diagnostics.diagnostics_text("9.9.9-test")
    dialog.close()
