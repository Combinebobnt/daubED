"""Help > Diagnostics: system and version info a bug report can be built
from, with a one-click copy so nobody retypes a version string by hand.

**No identifying machine detail**, deliberately: no username, no home path,
no hostname. `platform.platform()` gives OS/architecture without any of
those; `platform.node()` (hostname) and anything under `$HOME` (a venv's
`sys.prefix`, `sys.executable`) are left out on purpose.

`diagnostics_text` takes the version as a parameter rather than importing
`main_window.VERSION`, so this module and `main_window` do not import each
other.

**The addon section is scrubbed, not merely assembled.** Every path in it
sits under the home directory (the search root, and every frame of a failing
addon's traceback), so the home prefix is replaced with `~` on the way out,
and a path segment naming the user elsewhere (an addon on a drive mounted
under `/media/<user>/`) with `<user>`.
Without that, the one section of this dialog built from real filesystem paths
would undo the rule the paragraph above states, and it would do so in exactly
the case someone is most likely to paste: a report about an addon.
"""

from __future__ import annotations

import platform

import numpy
from PyQt5.QtCore import PYQT_VERSION_STR, QT_VERSION_STR
from PyQt5.QtGui import QColor, QFont, QPalette, QTextCharFormat, QTextCursor
from PyQt5.QtWidgets import (
    QApplication,
    QDialog,
    QDialogButtonBox,
    QPlainTextEdit,
    QVBoxLayout,
)

from daubed.crash_report import scrub_home

#: Re-exported so the existing callers (and anything importing it from here)
#: keep working: the scrub now lives beside the crash dump, which is the text
#: most likely to carry a home path and cannot import this Qt-bound module.
__all__ = [
    "scrub_home",
    "addon_lines",
    "hook_failure_lines",
    "diagnostics_text",
    "build_diagnostics_dialog",
    "build_session_log_dialog",
]


def addon_lines(report) -> list[str]:
    """The addon section, as `label: value` lines, already scrubbed.

    Always says something, including "the loader has not run", because a
    section that disappears when there is nothing to say is indistinguishable
    from a build too old to have one.
    """
    if report is None:
        return ["Addons: not loaded"]
    if report.disabled_by:
        return [f"Addons: disabled ({report.disabled_by})"]

    lines = []
    counts = [
        f"{len(report.loaded)} loaded",
        f"{len(report.declined)} declined",
        f"{len(report.failed)} failed",
    ]
    lines.append("Addons: " + (", ".join(counts) if report.records else "none"))
    if report.root:
        lines.append(f"Addon root: {scrub_home(report.root)}")
    for record in report.records:
        # The name, not the path: the root is already named above, and a
        # per-addon path would widen the leak surface for nothing.
        summary = f"Addon: {record.name} ({record.status})"
        if record.message:
            summary += f": {scrub_home(record.message)}"
        lines.append(summary)
        for line in scrub_home(record.detail).splitlines():
            lines.append(f"  {line}")
    return lines


def hook_failure_lines(failures) -> list[str]:
    """One line per addon window hook, subscriber or menu row that raised
    this session, scrubbed like the rest of the addon section."""
    return [f"Addon hook failed: {scrub_home(message)}" for message in failures]


def diagnostics_text(version: str, hook_failures=()) -> str:
    """Plain text, one `label: value` line each, meant to be pasted as-is
    into a bug report."""
    from daubed import addons

    lines = [
        f"daubED: {version}",
        f"Python: {platform.python_version()}",
        f"Qt: {QT_VERSION_STR}",
        f"PyQt5: {PYQT_VERSION_STR}",
        f"numpy: {numpy.__version__}",
        f"Platform: {platform.platform()}",
        *addon_lines(addons.last_report()),
        *hook_failure_lines(hook_failures),
    ]
    return "\n".join(lines)


def build_diagnostics_dialog(parent, version: str, hook_failures=()) -> QDialog:
    """Build the dialog. Does not show it: the caller owns that, the same
    way `MainWindow.show_preferences` reuses one `SettingsDialog` instance
    rather than building a fresh window on every open."""
    text = diagnostics_text(version, hook_failures)

    dialog = QDialog(parent)
    dialog.setWindowTitle("Diagnostics")

    editor = QPlainTextEdit(text)
    editor.setReadOnly(True)

    buttons = QDialogButtonBox(QDialogButtonBox.Close)
    copy_button = buttons.addButton("Copy to Clipboard", QDialogButtonBox.ActionRole)
    copy_button.clicked.connect(lambda: QApplication.clipboard().setText(text))
    buttons.rejected.connect(dialog.reject)
    buttons.button(QDialogButtonBox.Close).clicked.connect(dialog.accept)

    layout = QVBoxLayout(dialog)
    layout.addWidget(editor)
    layout.addWidget(buttons)

    dialog.resize(480, 280)
    return dialog


#: Warning and error ink on a dark editor base, then on a light one. Picked
#: for at least 4.5:1 contrast against every built-in theme's Base colour.
LEVEL_COLOURS = {
    "warning": ("#F0C060", "#5C3C00"),
    "error": ("#FFA8A8", "#8A0018"),
}


def level_colour(level: str, palette: QPalette) -> QColor | None:
    """The session-log ink for `level` over `palette`'s Base, or None for
    info, which keeps the editor's own text colour."""
    pair = LEVEL_COLOURS.get(level)
    if pair is None:
        return None
    dark_base = palette.color(QPalette.Base).lightness() < 128
    return QColor(pair[0] if dark_base else pair[1])


def build_session_log_dialog(parent) -> QDialog:
    """Help > Session Log, in the same read-only-plus-copy shape as
    Diagnostics above.

    **Built fresh on every open, unlike the diagnostics dialog.** That one
    shows text that cannot change within a session, so reusing one instance is
    right; this one shows a log that grows with every action the user takes, so
    a reused instance would keep showing the session as it stood the first time
    it was opened.

    Warnings and errors are coloured, but their text also carries the level
    as a prefix, so the colour is never the only cue and Copy to Clipboard
    (plain text) loses nothing.
    """
    from daubed import session_log

    # One snapshot for both the view and Copy, so a line logged in between
    # from another thread cannot make them disagree.
    entries = session_log.entries()
    text = session_log.text_of(entries)

    dialog = QDialog(parent)
    dialog.setWindowTitle("Session Log")

    editor = QPlainTextEdit()
    editor.setReadOnly(True)
    editor.setFont(QFont("Monospace"))
    if not entries:
        editor.setPlainText(text)
    cursor = QTextCursor(editor.document())
    for index, (level, line) in enumerate(entries):
        if index:
            cursor.insertText("\n", QTextCharFormat())
        char_format = QTextCharFormat()
        colour = level_colour(level, editor.palette())
        if colour is not None:
            char_format.setForeground(colour)
        cursor.insertText(line, char_format)

    buttons = QDialogButtonBox(QDialogButtonBox.Close)
    copy_button = buttons.addButton("Copy to Clipboard", QDialogButtonBox.ActionRole)
    copy_button.clicked.connect(lambda: QApplication.clipboard().setText(text))
    buttons.rejected.connect(dialog.reject)
    buttons.button(QDialogButtonBox.Close).clicked.connect(dialog.accept)

    layout = QVBoxLayout(dialog)
    layout.addWidget(editor)
    layout.addWidget(buttons)

    dialog.resize(560, 360)
    return dialog
