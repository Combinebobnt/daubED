"""The Python Console: a REPL on the scripting API, in a window of its own.

**A separate top-level window, owned by the main window**, not a dock. Being
its own window is what keeps typing safe: every main-window action uses Qt's
default `WindowShortcut` context, so a tool's single-letter key cannot fire
while the console has focus. It also needs no saved-layout or chrome work.
Closing it ends the session: the namespace goes with it, so a variable
holding a closed image stops keeping it in memory.

**The window only edits text.** Each submitted input goes to
`MainWindow.run_console_statement`, which owns the guards, the progress
dialog and the history refresh, and writes the result back here through
`echo_input`, `write` and `show_result`. Tests drive that entry point with no
key presses at all.

**Enter follows Python's own REPL.** A buffer that is complete runs; one that
needs more (an open bracket, a block header, a block with no blank line after
it yet) gets a newline, indented like the line above, four spaces deeper after
a `:`. Enter on a blank last line always runs, so an unfinished block reports
its error rather than growing. Input with nothing but comments runs nothing.
Shift+Enter always inserts a newline, Backspace over indentation removes one
level, and Up and Down on the first or last line step through what was run
this session.

**Output appears when a statement ends**, not as it prints: standard output
is captured for the whole statement, as a script's is. Streaming it would
mean pumping events from inside `print`.
"""

from __future__ import annotations

from PyQt5.QtCore import Qt
from PyQt5.QtGui import QKeyEvent, QTextCursor
from PyQt5.QtWidgets import (
    QApplication,
    QPlainTextEdit,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from daubed.script_console import INCOMPLETE, ConsoleSession, classify, has_code
from daubed.ui.licence import _monospace_font

#: Lines the output pane keeps, so a long session's memory stays bounded.
OUTPUT_BLOCK_LIMIT = 5000

PROMPT = ">>> "
CONTINUATION = "... "
INDENT = "    "

GREETING = (
    "Python console. daub is the scripting API on the open images "
    "(help: Help > Help Contents > Scripts). Code here runs with your full "
    "user privileges."
)


class _InputEdit(QPlainTextEdit):
    """The input box: hands Enter, Up and Down to the console first."""

    def __init__(self, console: "ConsoleWindow") -> None:
        super().__init__(console)
        self._console = console

    def keyPressEvent(self, event: QKeyEvent) -> None:  # noqa: N802
        if self._console._handle_key(event):
            event.accept()
            return
        super().keyPressEvent(event)


class ConsoleWindow(QWidget):
    """One console session's window. `session` is None once it closed."""

    def __init__(self, window, session: ConsoleSession) -> None:
        super().__init__(window, Qt.Window)
        self.setAttribute(Qt.WA_DeleteOnClose)
        self.setWindowTitle("Python Console")
        # A parented widget does not reliably pick up the application
        # palette on this Qt build, so take it explicitly.
        self.setPalette(QApplication.palette())
        self._window = window
        self.session: ConsoleSession | None = session
        self._ran: list[str] = []
        self._step: int | None = None
        self._draft = ""

        font = _monospace_font()
        self.output = QPlainTextEdit(self)
        self.output.setReadOnly(True)
        self.output.setMaximumBlockCount(OUTPUT_BLOCK_LIMIT)
        self.output.setFont(font)
        self.output.setLineWrapMode(QPlainTextEdit.WidgetWidth)
        self.input = _InputEdit(self)
        self.input.setFont(font)
        self.input.setTabChangesFocus(False)

        splitter = QSplitter(Qt.Vertical, self)
        splitter.addWidget(self.output)
        splitter.addWidget(self.input)
        splitter.setStretchFactor(0, 4)
        splitter.setStretchFactor(1, 1)
        splitter.setChildrenCollapsible(False)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(4, 4, 4, 4)
        layout.addWidget(splitter)

        self.resize(680, 460)
        self.write(GREETING)
        self.input.setFocus()

    # What the main window writes.

    def write(self, text: str) -> None:
        """Append `text` to the pane, one block per line."""
        text = text.rstrip("\n")
        if not text:
            return
        self.output.appendPlainText(text)
        self.output.moveCursor(QTextCursor.End)
        self.output.ensureCursorVisible()

    def echo_input(self, source: str) -> None:
        lines = source.rstrip("\n").split("\n") or [""]
        echoed = [PROMPT + lines[0]] + [CONTINUATION + line for line in lines[1:]]
        self.output.appendPlainText("\n".join(echoed))

    def show_result(self, outcome, short: str, lines: list[str]) -> None:
        """A statement's captured output, then what stopped it, then
        anything the reader may need to act on."""
        self.write(outcome.output)
        if outcome.error:
            self.write(outcome.detail or outcome.error)
        elif outcome.cancelled:
            self.write(short)
        for line in lines:
            self.write(line)

    # Keys.

    def _handle_key(self, event: QKeyEvent) -> bool:
        key = event.key()
        modifiers = event.modifiers() & ~Qt.KeypadModifier
        if key in (Qt.Key_Return, Qt.Key_Enter):
            if modifiers & Qt.ShiftModifier:
                self._newline()
            elif modifiers == Qt.NoModifier:
                self._enter()
            else:
                return False
            return True
        if modifiers != Qt.NoModifier:
            return False
        cursor = self.input.textCursor()
        if key == Qt.Key_Up and cursor.blockNumber() == 0:
            return self._history(-1)
        if key == Qt.Key_Down and cursor.blockNumber() == self.input.blockCount() - 1:
            return self._history(1)
        if key == Qt.Key_Backspace and not cursor.hasSelection():
            return self._dedent(cursor)
        return False

    def _enter(self) -> None:
        text = self.input.toPlainText()
        if not has_code(text):
            self.echo_input(text)
            self.input.clear()
            return
        lines = text.split("\n")
        blank_last = len(lines) > 1 and not lines[-1].strip()
        source = text.rstrip() + "\n" if blank_last else text
        # A blank line ends a block even if it is still incomplete, so the
        # error says what is missing instead of Enter adding lines forever.
        if classify(source) == INCOMPLETE and not blank_last:
            self._newline()
            return
        self.submit(source)

    def submit(self, source: str) -> None:
        """Run `source` as one statement and clear the input."""
        if not self._ran or self._ran[-1] != source:
            self._ran.append(source)
        self._step = None
        self.input.clear()
        self._window.run_console_statement(source)

    def _newline(self) -> None:
        cursor = self.input.textCursor()
        before = cursor.block().text()[: cursor.positionInBlock()]
        indent = before[: len(before) - len(before.lstrip(" "))]
        if before.rstrip().endswith(":"):
            indent += INDENT
        cursor.insertText("\n" + indent)
        self.input.setTextCursor(cursor)

    def _dedent(self, cursor: QTextCursor) -> bool:
        """Backspace over indentation removes one level, not one space."""
        before = cursor.block().text()[: cursor.positionInBlock()]
        if not before or before.strip(" "):
            return False
        width = (len(before) - 1) % len(INDENT) + 1
        for _ in range(width):
            cursor.deletePreviousChar()
        return True

    def _history(self, direction: int) -> bool:
        if not self._ran:
            return False
        if self._step is None:
            if direction > 0:
                return False
            self._draft = self.input.toPlainText()
            step = len(self._ran) - 1
        else:
            step = self._step + direction
        if step < 0:
            return True
        if step >= len(self._ran):
            self._step = None
            self._set_input(self._draft)
            return True
        self._step = step
        self._set_input(self._ran[step].rstrip("\n"))
        return True

    def _set_input(self, text: str) -> None:
        self.input.setPlainText(text)
        self.input.moveCursor(QTextCursor.End)

    def closeEvent(self, event) -> None:  # noqa: N802
        self.session = None
        super().closeEvent(event)


__all__ = ["GREETING", "OUTPUT_BLOCK_LIMIT", "ConsoleWindow"]
