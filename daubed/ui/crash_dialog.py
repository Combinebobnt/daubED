"""The crash report dialog: what the user sees after an unhandled exception.

**A `QDialog`, never a `QMessageBox`.** An unpatched message box under the
`offscreen` platform aborts the process outright rather than blocking, which
takes a whole test run down and reads as a segfault somewhere else entirely. A
plain dialog is constructible and inspectable in a test without ever calling
`exec_()`, which is what lets the hook that opens it be tested at all.

**No save button of any kind.** `save_file_as` opens a `QFileDialog`, which
would be a second modal raised from inside this one, from a handler that may
itself have fired inside Qt's own event dispatch; and `save_all` would write
each document over its own file from possibly half-mutated memory. The warning
label pointing at the user's own Save As key is the deliberate stand-in.
"""

from __future__ import annotations

from pathlib import Path

from PyQt5.QtCore import Qt, QUrl
from PyQt5.QtGui import QDesktopServices, QFont
from PyQt5.QtWidgets import (
    QApplication,
    QDialog,
    QDialogButtonBox,
    QLabel,
    QPlainTextEdit,
    QVBoxLayout,
)

#: Why the program is still running, said plainly. The survival is a property
#: of the installed hook, not of PyQt5: without it an exception escaping a
#: reimplemented `paintEvent` or `mousePressEvent` ends the process outright.
LIVE_WARNING = (
    "daubED caught this error instead of closing, so it is still running, but "
    "it may now be in an inconsistent state. Save anything you care about to a "
    "new file (File > Save As) before carrying on, and restart when you can."
)


class CrashDialog(QDialog):
    """Shows one crash report, or the whole set found from a previous session.

    One dialog for the whole set rather than one per report: five pending
    dumps as five sequential modals at startup is a program that looks hung on
    exactly the launch a hard abort produced.
    """

    def __init__(
        self,
        parent,
        *,
        summary: str,
        dump_path: Path,
        dump_text: str,
        from_last_session: bool = False,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle(
            "Crash report from your last session" if from_last_session else "daubED crashed"
        )
        self._dump_path = Path(dump_path)

        layout = QVBoxLayout(self)

        summary_label = QLabel(summary)
        summary_label.setWordWrap(True)
        layout.addWidget(summary_label)

        path_label = QLabel(f"Saved to: {dump_path}")
        path_label.setWordWrap(True)
        # Selectable so the path can be copied out on its own, without taking
        # the whole dump with it.
        path_label.setTextInteractionFlags(Qt.TextSelectableByMouse)
        layout.addWidget(path_label)

        if not from_last_session:
            warning_label = QLabel(LIVE_WARNING)
            warning_label.setWordWrap(True)
            layout.addWidget(warning_label)

        self.text = QPlainTextEdit(dump_text)
        self.text.setReadOnly(True)
        # Monospace so the traceback's own indentation lines up, and no wrap so
        # a long path stays one line rather than pushing the rest off-screen.
        self.text.setFont(QFont("Monospace"))
        self.text.setLineWrapMode(QPlainTextEdit.NoWrap)
        layout.addWidget(self.text, stretch=1)

        buttons = QDialogButtonBox()
        copy_button = buttons.addButton("Copy to Clipboard", QDialogButtonBox.ActionRole)
        copy_button.clicked.connect(self._copy_to_clipboard)
        folder_button = buttons.addButton(
            "Open Containing Folder", QDialogButtonBox.ActionRole
        )
        folder_button.clicked.connect(self._open_containing_folder)
        # Neither action button may answer Return. A `QPushButton` in a dialog
        # is auto-default, and the focused auto-default button wins over the
        # dialog's own default one, so leaving these alone puts Return on
        # whichever of them happens to hold focus.
        copy_button.setAutoDefault(False)
        folder_button.setAutoDefault(False)
        if from_last_session:
            close_button = buttons.addButton(QDialogButtonBox.Close)
            close_button.clicked.connect(self.accept)
        else:
            # Continue is the default because the program did survive, and
            # forcing a quit here would throw away unsaved edits for nothing.
            continue_button = buttons.addButton("Continue", QDialogButtonBox.AcceptRole)
            quit_button = buttons.addButton("Quit", QDialogButtonBox.DestructiveRole)
            quit_button.setAutoDefault(False)
            quit_button.clicked.connect(self._quit)
            buttons.accepted.connect(self.accept)
            continue_button.setDefault(True)
            continue_button.setFocus()
        layout.addWidget(buttons)

        self.resize(720, 520)

    def _copy_to_clipboard(self) -> None:
        QApplication.clipboard().setText(self.text.toPlainText())

    def _open_containing_folder(self) -> None:
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(self._dump_path.parent)))

    def _quit(self) -> None:
        application = QApplication.instance()
        if application is not None:
            application.quit()
        self.reject()
