"""The in-memory session log, and the UI-boundary call sites that fill it.

Two halves, and the second is the one that matters: a store nothing writes to
is a store that says nothing in a crash dump, so the window's own call sites
are asserted here rather than trusted to exist.
"""

from __future__ import annotations

import numpy as np
import pytest

from daubed import session_log
from daubed.core.geometry import Size
from daubed.core.layer import Layer, PixelKind
from daubed.core.palette import Palette
from daubed.io import png_doc


def test_the_ring_drops_the_oldest_line_past_its_cap():
    for n in range(session_log.MAX_RING_LINES + 5):
        session_log.log(f"line {n}")
    # Whole lines, never `in text`: "line 4" is a substring of "line 40".
    tails = {line.split("] ", 1)[1] for line in session_log.get_log_text().splitlines()}
    assert len(tails) == session_log.MAX_RING_LINES
    assert "line 4" not in tails
    assert "line 5" in tails
    assert f"line {session_log.MAX_RING_LINES + 4}" in tails


def test_a_header_line_survives_a_full_ring():
    """The whole reason there are two stores: the startup and addon lines a
    bug report is built from are the oldest, so a single ring evicts exactly
    them in the long sessions crashes come from."""
    session_log.log_once("Application started")
    for n in range(session_log.MAX_RING_LINES + 5):
        session_log.log(f"line {n}")
    assert "Application started" in session_log.get_log_text()


def test_the_header_comes_before_the_ring():
    session_log.log("second")
    session_log.log_once("first")
    lines = session_log.get_log_text().splitlines()
    assert "first" in lines[0]
    assert "second" in lines[1]


def test_an_empty_log_says_so_rather_than_returning_nothing():
    assert session_log.get_log_text() == "(empty)"


def test_every_line_is_timestamped():
    session_log.log("did a thing")
    assert session_log.get_log_text().startswith("[")


def _lines() -> list[str]:
    return [line.split("] ", 1)[1] for line in session_log.get_log_text().splitlines()]


def test_an_unknown_level_records_at_info_rather_than_breaking_every_read():
    session_log.at_level("verbose", "odd")
    assert _lines() == ["odd"]


def test_levels_render_as_prefixes_and_info_lines_carry_none():
    session_log.log("plain")
    session_log.warning("careful")
    session_log.error("broke")
    assert _lines() == ["plain", "WARNING: careful", "ERROR: broke"]
    assert [level for level, _ in session_log.entries()] == [
        session_log.INFO, session_log.WARNING, session_log.ERROR
    ]


def test_identical_lines_coalesce_and_a_different_line_breaks_the_run():
    for _ in range(3):
        session_log.log("Edit: Pencil")
    session_log.warning("Edit: Pencil")
    session_log.log("other")
    session_log.log("Edit: Pencil")
    assert _lines() == ["Edit: Pencil (x3)", "WARNING: Edit: Pencil", "other", "Edit: Pencil"]


def test_a_coalesced_run_takes_one_ring_slot():
    for n in range(session_log.MAX_RING_LINES):
        session_log.log(f"line {n}")
    for _ in range(5):
        session_log.log(f"line {session_log.MAX_RING_LINES - 1}")
    tails = _lines()
    assert tails[0] == "line 0"
    assert tails[-1] == f"line {session_log.MAX_RING_LINES - 1} (x6)"


def test_log_state_replaces_only_its_own_keys_previous_line():
    session_log.log_state("tool", "Tool: brush")
    session_log.log_state("tool", "Tool: fill")
    session_log.log_state("doc", "Switched to a.png")
    session_log.log_state("tool", "Tool: move")
    session_log.log("Edit: Move")
    session_log.log_state("tool", "Tool: brush")
    assert _lines() == [
        "Tool: fill", "Switched to a.png", "Tool: move", "Edit: Move", "Tool: brush"
    ]


def test_log_state_never_reaches_into_the_header():
    session_log.log_once("Application started")
    session_log.log_state("tool", "Tool: brush")
    session_log.log_state("tool", "Tool: fill")
    assert _lines() == ["Application started", "Tool: fill"]


# ----------------------------------------------------------------------
# The window's own call sites
# ----------------------------------------------------------------------


def _indexed_document():
    entries = np.array(
        [[0, 0, 0, 0], [255, 0, 0, 255], [0, 255, 0, 255]], dtype=np.uint8
    )
    from daubed.core.document import Document

    return Document(
        size=Size(8, 6),
        kind=PixelKind.INDEX8,
        layers=[Layer(pixels=np.zeros((6, 8), dtype=np.uint8), name="Layer 0")],
        palette=Palette(entries=entries, trns_length=3),
    )


@pytest.fixture
def sample_png(tmp_path):
    path = tmp_path / "sample.png"
    png_doc.save(_indexed_document(), path)
    return path


def test_opening_a_file_names_it_in_the_log(window, sample_png):
    assert window.load_path(sample_png) is True
    assert str(sample_png) in session_log.get_log_text()


def test_a_failed_open_says_so_in_the_log(window, tmp_path):
    """A refusal is as much of "what had the user just done" as a success,
    and it is the half a bug report is more likely to be about."""
    bad = tmp_path / "broken.png"
    bad.write_bytes(b"not a PNG")
    assert window.load_path(bad, report_errors=False) is False
    assert "Open failed" in session_log.get_log_text()
    assert str(bad) in session_log.get_log_text()


def test_saving_names_the_path_and_the_format_in_the_log(window, sample_png, tmp_path):
    window.load_path(sample_png)
    dest = tmp_path / "written.png"
    assert window._write_to(dest) is True
    text = session_log.get_log_text()
    assert f"Saved {dest}" in text
    assert "PNG" in text


def test_selecting_a_tool_names_it_in_the_log(window):
    window.select_tool("fill")
    assert "Tool: fill" in session_log.get_log_text()


def test_help_session_log_shows_what_the_log_holds(window):
    from PyQt5.QtWidgets import QPlainTextEdit

    session_log.log("did a thing")
    dialog = window.show_session_log()
    try:
        editor = dialog.findChild(QPlainTextEdit)
        assert "did a thing" in editor.toPlainText()
    finally:
        dialog.close()


def test_reopening_the_session_log_shows_the_newer_lines(window):
    """The dialog is built fresh every time it is opened, unlike Diagnostics: the
    log grows with every action, so a kept instance would keep showing the
    session as it stood the first time it was opened."""
    from PyQt5.QtWidgets import QPlainTextEdit

    first = window.show_session_log()
    first.close()
    session_log.log("happened afterwards")
    second = window.show_session_log()
    try:
        assert "happened afterwards" in second.findChild(QPlainTextEdit).toPlainText()
    finally:
        second.close()


def test_closing_a_document_says_so_in_the_log(window, sample_png):
    window.load_path(sample_png)
    window.close_document(0)
    assert f"Closed {sample_png}" in session_log.get_log_text()


# ----------------------------------------------------------------------
# Edits, undo and redo, and the other user actions
# ----------------------------------------------------------------------


def _stroke(window, points):
    """Press, moves, release, as `test_editing_window.stroke` drives it."""
    canvas = window.canvas
    context = canvas.tool_context()
    tool = canvas.tool
    canvas._stroking = True
    tool.on_press(context, *points[0])
    for point in points[1:]:
        tool.on_move(context, *point)
    canvas._stroking = False
    tool.on_release(context, *points[-1])
    canvas.stroke_finished.emit()


def test_a_stroke_an_operation_an_undo_and_a_redo_each_log_their_line(window, sample_png):
    window.load_path(sample_png)
    window.select_tool("pencil")
    _stroke(window, [(1, 1), (3, 1)])
    stroke_name = window.document.history.undo_description
    window._apply_operation("invert", {})
    invert_name = window.document.history.undo_description
    window.undo()
    window.redo()
    tail = _lines()[-4:]
    assert tail == [
        f"Edit: {stroke_name}", f"Edit: {invert_name}",
        f"Undo: {invert_name}", f"Redo: {invert_name}",
    ]


def test_a_rewind_logs_one_line_not_one_per_step(window, sample_png):
    window.load_path(sample_png)
    for _ in range(3):
        window._apply_operation("invert", {})
    before = len(_lines())
    window.rewind_to(0)
    assert _lines()[before:] == ["History: rewound to step 0 (start)"]


@pytest.mark.parametrize("grouped, description", [
    (False, "Layer Opacity"), (True, "Layer Group Opacity"),
], ids=["flat", "group"])
def test_an_opacity_drag_logs_one_edit_however_many_ticks(window, grouped, description):
    from daubed.core.document import Document
    from daubed.core.history import commands

    # An indexed image has no opacity gesture: its slider is disabled.
    layer = Layer(pixels=np.full((4, 4, 4), 200, np.uint8), name="Layer 0")
    document = Document(size=Size(4, 4), kind=PixelKind.RGBA8, layers=[layer])
    if grouped:
        commands.group_layers(document, [("layer", layer.uid)])
    window._adopt_document(document, None)
    slider = window.layers_panel.opacity
    assert slider.isEnabled()
    slider.setSliderDown(True)
    for value in range(99, 79, -1):
        slider.setValue(value)
    slider.setSliderDown(False)
    assert [line for line in _lines() if line.startswith("Edit:")] == [f"Edit: {description}"]


def test_a_floating_piece_landed_by_a_tool_switch_logs_between_the_tool_lines(
    window, sample_png
):
    """The tool line is logged after the swap, so the outgoing tool's commit
    reads under the tool that made it, never under the incoming one."""
    window.load_path(sample_png)
    window.select_all()
    window.copy()
    window.paste()
    assert window.canvas.tool_is_live
    outgoing = window.canvas.tool.name
    window.select_tool("pencil")
    lines = _lines()
    assert lines[-1] == "Tool: pencil"
    assert lines[-2].startswith("Edit: ")
    assert lines[-3] == f"Tool: {outgoing}"


def test_a_run_of_tool_switches_collapses_to_the_last(window):
    for name in ("fill", "brush", "eraser"):
        window.select_tool(name)
    assert [line for line in _lines() if line.startswith("Tool:")] == ["Tool: eraser"]


def test_a_macro_over_two_documents_logs_each_documents_edit_by_name(
    window, sample_png, tmp_path, macro_title_prompt
):
    other = tmp_path / "other.png"
    png_doc.save(_indexed_document(), other)
    window.load_path(sample_png)
    window.start_macro_recording()
    window._apply_operation("invert", {})
    macro_title_prompt.answer = "Flip colours"
    assert window.stop_macro_recording() is not None
    window.load_path(other)
    before = len(_lines())
    window.run_macro(window.macros[0].name, "all")
    edits = [line for line in _lines()[before:] if ": Edit: " in line]
    assert sorted(line.split(": Edit: ")[0] for line in edits) == ["other.png", "sample.png"]


def _with_malformed_phys(path):
    """`path` rewritten with a 3-byte pHYs chunk, which loads with a warning."""
    import struct
    import zlib

    data = path.read_bytes()
    at = data.index(b"IDAT") - 4
    body = b"pHYs" + b"\x00\x00\x01"
    chunk = struct.pack(">I", 3) + body + struct.pack(">I", zlib.crc32(body))
    path.write_bytes(data[:at] + chunk + data[at:])
    return path


def test_a_load_warning_reaches_the_log_once_across_palette_edits(window, sample_png):
    window.load_path(_with_malformed_phys(sample_png))
    window._after_palette_change()
    window._after_palette_change()
    warned = [line for line in _lines() if line.startswith("WARNING: ")]
    assert len(warned) == 1
    assert warned[0].startswith("WARNING: sample.png: pHYs chunk dropped")


def test_a_warning_restated_after_the_list_shrank_is_still_logged(window, sample_png):
    """A save rewrites `warnings` in place, so a length count would skip a
    new entry landing at an index already counted."""
    window.load_path(sample_png)
    document = window.document
    document.warnings[:] = ["first", "second"]
    window._report_warnings(document)
    document.warnings[:] = ["third"]
    window._report_warnings(document)
    warned = [line for line in _lines() if line.startswith("WARNING: ")]
    assert warned == [
        "WARNING: sample.png: first", "WARNING: sample.png: second",
        "WARNING: sample.png: third",
    ]


def test_a_tool_step_undo_and_redo_say_so(window, sample_png):
    window.load_path(sample_png)
    window.select_all()
    window.copy()
    window.paste()
    window.canvas.step_back_or_cancel = lambda: True
    window.canvas.step_forward = lambda: True
    window.undo()
    window.redo()
    assert _lines()[-2:] == ["Undo (tool step)", "Redo (tool step)"]


def test_macro_recording_and_theme_changes_are_logged(window, macro_title_prompt):
    window.start_macro_recording()
    window.stop_macro_recording()
    window.set_window_theme("dark")
    window.set_window_theme("light")
    lines = _lines()
    assert "Macro recording started" in lines
    assert "Macro recording stopped: 0 step(s)" in lines
    assert [line for line in lines if line.startswith("Theme:")] == ["Theme: light"]


def test_switching_documents_is_logged_and_a_run_of_switches_collapses(
    window, sample_png, tmp_path
):
    other = tmp_path / "other.png"
    png_doc.save(_indexed_document(), other)
    window.load_path(sample_png)
    window.load_path(other)
    window.activate_document(0)
    window.activate_document(1)
    window.activate_document(0)
    assert [line for line in _lines() if line.startswith("Switched")] == [
        "Switched to sample.png"
    ]


def test_a_copy_names_its_size(window, sample_png):
    window.load_path(sample_png)
    window.select_all()
    assert window.copy()
    assert _lines()[-1] == "Copy: 8x6"


# ----------------------------------------------------------------------
# Colour in the dialog
# ----------------------------------------------------------------------


def _blocks(editor):
    block = editor.document().begin()
    while block.isValid():
        yield block
        block = block.next()


def test_the_dialog_colours_warnings_and_errors_and_leaves_info_alone(window):
    from PyQt5.QtWidgets import QPlainTextEdit

    from daubed.ui.diagnostics import level_colour

    session_log.clear()  # the window's own startup lines
    session_log.log("plain")
    session_log.warning("careful")
    session_log.error("broke")
    dialog = window.show_session_log()
    try:
        editor = dialog.findChild(QPlainTextEdit)
        formats = {}
        for block in _blocks(editor):
            fragment = block.begin().fragment()
            formats[block.text().split("] ", 1)[1]] = fragment.charFormat()
        assert set(formats) == {"plain", "WARNING: careful", "ERROR: broke"}
        assert not formats["plain"].hasProperty(formats["plain"].ForegroundBrush)
        for text, level in (("WARNING: careful", "warning"), ("ERROR: broke", "error")):
            # `.rgb()`: QColor equality also compares the colour spec.
            assert (
                formats[text].foreground().color().rgb()
                == level_colour(level, editor.palette()).rgb()
            )
        assert editor.toPlainText() == session_log.get_log_text()
    finally:
        dialog.close()


def test_copy_to_clipboard_carries_the_level_prefixes(window, qapp):
    from PyQt5.QtWidgets import QDialogButtonBox

    session_log.warning("careful")
    dialog = window.show_session_log()
    try:
        button = next(
            b for b in dialog.findChild(QDialogButtonBox).buttons()
            if b.text() == "Copy to Clipboard"
        )
        button.click()
        assert "WARNING: careful" in qapp.clipboard().text()
    finally:
        dialog.close()


def test_an_empty_log_still_shows_empty(window):
    from PyQt5.QtWidgets import QPlainTextEdit

    session_log.clear()  # the window's own startup lines

    dialog = window.show_session_log()
    try:
        assert dialog.findChild(QPlainTextEdit).toPlainText() == "(empty)"
    finally:
        dialog.close()


def test_level_colours_are_legible_on_every_built_in_theme():
    """Read from each theme's own palette factory, never `apply_theme`, so no
    theme state leaks into the session-wide QApplication."""
    from PyQt5.QtGui import QPalette

    from daubed.ui import themes
    from daubed.ui.diagnostics import level_colour

    failures = []
    for theme in themes.THEMES:
        if theme.palette is None:
            continue
        palette = theme.palette()
        base = palette.color(QPalette.Base)
        for level in ("warning", "error"):
            ratio = themes.contrast_ratio(level_colour(level, palette), base)
            if ratio < 4.5:
                failures.append((theme.name, level, round(ratio, 2)))
    assert failures == []
