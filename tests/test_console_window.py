"""The Python Console window: its menu row, one window per main window,
Enter's REPL rules, one undo entry per statement, errors in the pane rather
than a box, the guards, and that typing cannot reach the window's keys.

Indexed fixtures put the transparent index at 5, not 0, so a blank written
as zeros would show up as a change rather than passing as transparent."""

from __future__ import annotations

import numpy as np
import pytest
from PyQt5.QtCore import Qt
from PyQt5.QtTest import QTest

from daubed.core.document import Document
from daubed.core.geometry import Rect, Size
from daubed.core.history import commands
from daubed.core.layer import Layer, PixelKind
from daubed.core.palette import Palette
from daubed.core.selection import Selection
from daubed.io import png_doc
from daubed.ui import command_registry
from daubed.ui.main_window import (
    CONSOLE_BUSY,
    CONSOLE_TIP,
    SCRIPTS_DISABLED,
    STOP_RECORDING_FOR_CONSOLE,
)

TRANSPARENT = 5
INVERT = 'daub.run_operation("invert")'


def _palette() -> Palette:
    entries = np.zeros((16, 4), dtype=np.uint8)
    entries[:, 0] = np.arange(16) * 16
    entries[:, 1] = 255 - np.arange(16) * 16
    entries[:, 2] = (np.arange(16) * 37) % 256
    entries[:, 3] = 255
    entries[TRANSPARENT, 3] = 0
    return Palette(entries=entries, trns_length=TRANSPARENT + 1)


def _indexed() -> Document:
    pixels = (np.arange(48).reshape(6, 8) % 16).astype(np.uint8)
    pixels[pixels == TRANSPARENT] = 1
    return Document(
        size=Size(8, 6),
        kind=PixelKind.INDEX8,
        layers=[Layer(pixels=pixels, name="L0")],
        palette=_palette(),
    )


def _open(window, tmp_path, stem="a"):
    path = tmp_path / f"{stem}.png"
    png_doc.save(_indexed(), path)
    assert window.load_path(path)
    return window._docset.active


def _state(document):
    return (
        tuple(layer.pixels.tobytes() for layer in document.layers),
        document.palette.entries.tobytes(),
    )


def _pane(console) -> str:
    return console.output.toPlainText()


def _labels(menu):
    return [action.text() for action in menu.actions() if not action.isSeparator()]


@pytest.fixture(autouse=True)
def _no_failure_box(monkeypatch, script_dir):
    """A box from a console statement fails the test outright."""
    from daubed.ui import prompts

    def refuse(*_args, **_kwargs):
        raise AssertionError("a console statement raised a failure box")

    monkeypatch.setattr(prompts, "show_script_failure", refuse)


# The menu row.


def test_the_row_sits_after_open_scripts_folder_and_needs_no_image(window):
    assert _labels(window._scripts_menu) == [
        "No scripts found",
        "Open Scripts &Folder",
        "Python &Console...",
    ]
    action = window._actions["script-console"]
    assert window._scripts_menu.actions()[-1] is action
    assert window._document is None
    assert action.isEnabled()
    assert action.statusTip() == CONSOLE_TIP


def test_addons_disabled_greys_the_row_and_refuses_an_open_console(window):
    console = window.show_console()
    window.addons_disabled = True

    action = window._actions["script-console"]
    assert action.isEnabled() is False
    assert action.statusTip() == SCRIPTS_DISABLED
    assert window.run_console_statement("1 + 1") is None
    assert _pane(console).endswith(">>> 1 + 1\n" + SCRIPTS_DISABLED)

    window.addons_disabled = False
    assert action.isEnabled()


def test_the_keybind_editor_lists_it_in_the_scripts_section():
    by_id = command_registry.by_id()
    assert by_id["script-console"].label == "Python Console..."
    assert by_id["script-console"].default == ""
    assert command_registry.section_of("script-console") == "Scripts"
    ids = [command.id for command in command_registry.commands()]
    assert ids.index("script-console") == ids.index("script-folder") + 1


# One window.


def test_opening_twice_gives_one_window(window):
    window._actions["script-console"].trigger()
    first = window._console_window
    window._actions["script-console"].trigger()
    assert window._console_window is first
    assert first.isVisible()
    assert first.isWindow() and first.parent() is window


def test_closing_the_console_drops_its_session_and_reopening_starts_fresh(window):
    console = window.show_console()
    window.run_console_statement("kept = 1")
    assert console.session.namespace["kept"] == 1

    console.close()

    assert console.session is None
    assert window.run_console_statement("1") is None
    reopened = window.show_console()
    assert reopened is not console
    assert "kept" not in reopened.session.namespace


# Control: reverted by removing the console close from
# `MainWindow.closeEvent`; the console stays visible and this goes red.
def test_closing_the_main_window_closes_the_console(window):
    window.show()
    console = window.show_console()
    assert console.isVisible()

    window.close()

    assert not console.isVisible()
    assert console.session is None


# Enter.


def test_enter_runs_a_complete_line_and_prints_its_value(window, tmp_path):
    _open(window, tmp_path)
    console = window.show_console()
    QTest.keyClicks(console.input, "daub.document.size.w")
    QTest.keyClick(console.input, Qt.Key_Return)

    assert _pane(console).endswith(">>> daub.document.size.w\n8")
    assert console.input.toPlainText() == ""


def test_enter_on_a_block_header_indents_instead_of_running(window):
    console = window.show_console()
    QTest.keyClicks(console.input, "for i in range(2):")
    QTest.keyClick(console.input, Qt.Key_Return)

    assert console.input.toPlainText() == "for i in range(2):\n    "
    assert ">>> for" not in _pane(console)

    QTest.keyClicks(console.input, "print(i)")
    QTest.keyClick(console.input, Qt.Key_Return)
    assert console.input.toPlainText() == "for i in range(2):\n    print(i)\n    "

    QTest.keyClick(console.input, Qt.Key_Return)
    assert _pane(console).endswith(">>> for i in range(2):\n...     print(i)\n0\n1")
    assert console.input.toPlainText() == ""


def test_shift_enter_always_inserts_a_newline(window):
    console = window.show_console()
    QTest.keyClicks(console.input, "x = 1")
    QTest.keyClick(console.input, Qt.Key_Return, Qt.ShiftModifier)
    assert console.input.toPlainText() == "x = 1\n"
    assert "x" not in console.session.namespace


def test_up_recalls_what_was_run(window):
    console = window.show_console()
    QTest.keyClicks(console.input, "x = 1")
    QTest.keyClick(console.input, Qt.Key_Return)
    QTest.keyClicks(console.input, "draft")
    QTest.keyClick(console.input, Qt.Key_Up)
    assert console.input.toPlainText() == "x = 1"
    QTest.keyClick(console.input, Qt.Key_Down)
    assert console.input.toPlainText() == "draft"


# Undo and errors.


def test_a_statement_is_one_undo_entry_and_undo_restores_it(window, tmp_path):
    entry = _open(window, tmp_path)
    before = _state(entry.document)
    items = len(entry.document.history.undo_items())
    window.show_console()

    outcome = window.run_console_statement(INVERT)

    assert outcome.ok and outcome.changed == (entry.document,)
    assert _state(entry.document) != before
    assert len(entry.document.history.undo_items()) == items + 1
    assert window._actions["edit-undo"].text() == f'&Undo Console "{INVERT}"'
    assert window.status_message == f'Console "{INVERT}" changed 1 image'
    window.undo()
    assert _state(entry.document) == before


def test_a_bare_expression_sets_no_status(window):
    window.show_console()
    window._show_status_message("earlier", 5000)
    window.run_console_statement("1 + 1")
    assert window.status_message == "earlier"


# Control: reverted by routing the outcome through `_report_script`; its
# failure box trips the autouse refusal and this goes red.
def test_an_error_goes_to_the_pane_and_never_a_box(window):
    console = window.show_console()

    outcome = window.run_console_statement("1/0")

    assert outcome.error == "ZeroDivisionError: division by zero"
    pane = _pane(console)
    assert pane.endswith(
        'Traceback (most recent call last):\n  File "<console>", line 1, in <module>\n'
        "ZeroDivisionError: division by zero"
    )


def test_a_failing_statement_rolls_back_only_itself_in_the_window(window, tmp_path):
    entry = _open(window, tmp_path)
    console = window.show_console()
    window.run_console_statement(INVERT)
    after_first = _state(entry.document)

    outcome = window.run_console_statement(f"{INVERT}\nraise RuntimeError('boom')\n")

    assert not outcome.ok
    assert _state(entry.document) == after_first
    assert window._actions["edit-undo"].text() == f'&Undo Console "{INVERT}"'
    assert "Rolled back: a.png" in _pane(console)


# Guards.


def test_a_running_operation_refuses_with_a_pane_message(window, tmp_path):
    entry = _open(window, tmp_path)
    before = _state(entry.document)
    console = window.show_console()
    window._operation_running = True
    try:
        assert window.run_console_statement(INVERT) is None
    finally:
        window._operation_running = False
    assert _pane(console).endswith(CONSOLE_BUSY)
    assert _state(entry.document) == before


def test_macro_recording_refuses_with_a_pane_message(window, tmp_path):
    entry = _open(window, tmp_path)
    before = _state(entry.document)
    console = window.show_console()
    window.start_macro_recording()

    assert window.run_console_statement(INVERT) is None

    assert _pane(console).endswith(STOP_RECORDING_FOR_CONSOLE)
    assert _state(entry.document) == before
    assert window._actions["script-console"].isEnabled()


# Control: reverted by removing the `canvas.commit_tool()` call from
# `run_console_statement`; the statement sees the lifted hole and this goes red.
def test_a_live_tool_is_committed_before_a_statement(window, tmp_path):
    entry = _open(window, tmp_path)
    document = entry.document
    document.layers[0].pixels[3, 3] = 12
    commands.set_selection(document, Selection.from_rect(Rect(2, 2, 3, 3)))
    window._after_selection_change()
    window.select_tool("move")
    context = window.canvas.tool_context()
    window.canvas._stroking = True
    window.canvas.tool.on_press(context, 3, 3)
    window.canvas.tool.on_move(context, 4, 3)
    window.canvas._stroking = False
    assert window.canvas.tool_is_live
    window.show_console()

    outcome = window.run_console_statement("print(int(daub.document.layers[0].pixels[3, 4]))")

    assert outcome.output == "12\n"
    assert not window.canvas.tool_is_live


# Control: set one window action to `Qt.ApplicationShortcut` and this goes red.
def test_no_window_action_reaches_past_its_own_window(window):
    window.show_console()
    widened = [
        command_id
        for command_id, action in window._actions.items()
        if action.shortcutContext() == Qt.ApplicationShortcut
    ]
    assert widened == []


def test_the_help_pages_worked_session_does_what_it_says(window, tmp_path):
    entry = _open(window, tmp_path)
    layer = entry.document.active_layer
    threes = int((layer.pixels == 3).sum())
    assert threes
    items = len(entry.document.history.undo_items())
    console = window.show_console()

    for line in ("layer = daub.document.active_layer", "int((layer.pixels == 3).sum())"):
        QTest.keyClicks(console.input, line)
        QTest.keyClick(console.input, Qt.Key_Return)
    assert _pane(console).endswith(f">>> int((layer.pixels == 3).sum())\n{threes}")

    QTest.keyClicks(console.input, "with daub.edit_pixels() as pixels: pixels[pixels == 3] = 7")
    QTest.keyClick(console.input, Qt.Key_Return)
    assert int((layer.pixels == 3).sum()) == threes
    QTest.keyClick(console.input, Qt.Key_Return)

    assert int((layer.pixels == 3).sum()) == 0
    assert len(entry.document.history.undo_items()) == items + 1
    window.undo()
    assert int((entry.document.active_layer.pixels == 3).sum()) == threes


def test_a_complete_bracketed_input_runs_on_enter(window):
    console = window.show_console()
    QTest.keyClicks(console.input, "(1 +")
    QTest.keyClick(console.input, Qt.Key_Return)
    QTest.keyClicks(console.input, "2)")
    QTest.keyClick(console.input, Qt.Key_Return)
    assert _pane(console).endswith(">>> (1 +\n... 2)\n3")
    assert console.input.toPlainText() == ""


# Control: reverted by letting an incomplete buffer with a blank last line
# take another newline; the input grows and this goes red.
def test_enter_on_a_blank_line_ends_an_unfinished_block_with_its_error(window):
    console = window.show_console()
    QTest.keyClicks(console.input, "for i in range(2):")
    QTest.keyClick(console.input, Qt.Key_Return)
    QTest.keyClick(console.input, Qt.Key_Return)
    assert console.input.toPlainText() == ""
    assert "IndentationError" in _pane(console)


def test_a_comment_is_echoed_and_runs_nothing(window, monkeypatch):
    console = window.show_console()
    ran = []
    monkeypatch.setattr(window, "run_console_statement", ran.append)
    QTest.keyClicks(console.input, "# a note")
    QTest.keyClick(console.input, Qt.Key_Return)
    assert ran == []
    assert _pane(console).endswith(">>> # a note")
    assert console.input.toPlainText() == ""


def test_backspace_over_indentation_removes_one_level(window):
    console = window.show_console()
    QTest.keyClicks(console.input, "if 1:")
    QTest.keyClick(console.input, Qt.Key_Return)
    QTest.keyClicks(console.input, "if 1:")
    QTest.keyClick(console.input, Qt.Key_Return)
    assert console.input.toPlainText() == "if 1:\n    if 1:\n        "
    QTest.keyClick(console.input, Qt.Key_Backspace)
    assert console.input.toPlainText() == "if 1:\n    if 1:\n    "
    QTest.keyClicks(console.input, "  x")
    QTest.keyClick(console.input, Qt.Key_Backspace)
    QTest.keyClick(console.input, Qt.Key_Backspace)
    # Six spaces back to the previous multiple of four.
    assert console.input.toPlainText() == "if 1:\n    if 1:\n    "
