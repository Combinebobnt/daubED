"""Liquify in the window: what lands a session, what keeps it and what
throws it away, through the paths the window itself takes.

The tool is installed directly (`_activate_tool`), so these hold whether or
not it has a row in the Tools panel.
"""

from __future__ import annotations

import numpy as np
import pytest
from PyQt5.QtCore import QEvent, QPointF, Qt
from PyQt5.QtGui import QMouseEvent

from daubed.core.document import Document
from daubed.core.geometry import Size
from daubed.core.layer import Layer, PixelKind
from daubed.core.liquify import BLOAT
from daubed.core.warp import BILINEAR
from daubed.io import png_doc
from daubed.tools.liquify import HINT, MODE_OPTION, SAMPLING_OPTION, LiquifyTool

SIDE = 48


def _document(layers: int = 1) -> Document:
    rng = np.random.default_rng(21)
    made = []
    for n in range(layers):
        pixels = rng.integers(0, 256, (SIDE, SIDE, 4), dtype=np.uint8)
        pixels[..., 3] = 255
        made.append(Layer(pixels=pixels, name=f"L{n}"))
    return Document(size=Size(SIDE, SIDE), kind=PixelKind.RGBA8, layers=made)


def _open(window, tmp_path, stem: str = "a", layers: int = 1):
    """A saved truecolour image, open and active, with Liquify selected."""
    path = tmp_path / f"{stem}.png"
    png_doc.save(_document(), path)
    assert window.load_path(path)
    for _ in range(layers - 1):
        window._actions["layer-add"].trigger()
    window.document.active_index = 0
    tool = LiquifyTool()
    window._activate_tool(tool)
    return path, tool


def _drag(window, qapp, start, end, *, release: bool = True) -> None:
    """A real left drag on the canvas, in image coordinates."""
    canvas = window.canvas
    canvas.zoom_actual()
    canvas.center_on_image()
    qapp.processEvents()

    def at(point):
        return QPointF(canvas.mapFromScene(QPointF(*point)))

    left = Qt.LeftButton
    canvas.mousePressEvent(
        QMouseEvent(QEvent.MouseButtonPress, at(start), left, left, Qt.NoModifier)
    )
    canvas.mouseMoveEvent(
        QMouseEvent(QEvent.MouseMove, at(end), Qt.NoButton, left, Qt.NoModifier)
    )
    if release:
        canvas.mouseReleaseEvent(
            QMouseEvent(QEvent.MouseButtonRelease, at(end), left, Qt.NoButton, Qt.NoModifier)
        )


def _live_session(window, qapp, tmp_path, **kwargs):
    """One push stroke made and released. Returns (path, tool, document,
    pixels before, pixels after)."""
    path, tool = _open(window, tmp_path, **kwargs)
    document = window.document
    before = document.layers[0].pixels.copy()
    _drag(window, qapp, (12, 20), (34, 24))
    assert window.canvas.tool_is_live
    after = document.layers[0].pixels.copy()
    assert (after != before).any(), "the stroke moved nothing"
    assert "Liquify" not in _descriptions(document)
    return path, tool, document, before, after


def _descriptions(document) -> list[str]:
    return [item.description for item in document.history.undo_items()]


# ----------------------------------------------------------------------
# What lands it
# ----------------------------------------------------------------------


def _enter(window, tmp_path):
    window.commit_or_deselect()


def _finish(window, tmp_path):
    action = window._actions["edit-commit"]
    assert action.isEnabled()
    action.trigger()


def _tool_switch(window, tmp_path):
    window.select_tool("brush")


def _tab_switch(window, tmp_path):
    other = tmp_path / "other.png"
    png_doc.save(_document(), other)
    liquify = window.canvas.tool
    assert window.load_path(other)
    window.activate_document(0)
    assert window.canvas.tool is liquify or not liquify.is_live


def _deselect(window, tmp_path):
    window.deselect()


def _invert(window, tmp_path):
    window._invert_selection_command()


def _save_all(window, tmp_path):
    window.save_all()


def _console(window, tmp_path):
    window.show_console()
    assert window.run_console_statement("1 + 1").ok


LANDINGS = [_enter, _finish, _tool_switch, _tab_switch, _deselect, _invert, _save_all, _console]


@pytest.mark.parametrize("land", LANDINGS, ids=lambda f: f.__name__.strip("_"))
def test_each_landing_leaves_one_liquify_item_and_nothing_pending(
    window, qapp, tmp_path, script_dir, land
):
    _path, tool, document, before, after = _live_session(window, qapp, tmp_path)

    land(window, tmp_path)

    assert not tool.is_live
    assert _descriptions(document).count("Liquify") == 1
    assert _descriptions(document)[0] == "Liquify"
    np.testing.assert_array_equal(document.layers[0].pixels, after)
    document.history.undo(document)
    while document.history.can_undo:
        document.history.undo(document)
    np.testing.assert_array_equal(document.layers[0].pixels, before)


def test_a_script_run_lands_the_session_first(
    window, qapp, tmp_path, script_dir, script_consent_prompt
):
    _path, tool, document, _before, after = _live_session(window, qapp, tmp_path)
    script_dir.mkdir()
    (script_dir / "T.py").write_text("print('ran')\n")
    window.reload_scripts()
    script_consent_prompt.answer = True

    outcome = window.run_script("T")

    assert outcome is not None and outcome.ok
    assert not tool.is_live
    assert _descriptions(document) == ["Liquify"]
    np.testing.assert_array_equal(document.layers[0].pixels, after)


def test_the_session_shows_its_hint_and_finish_while_live(window, qapp, tmp_path):
    _path, tool = _open(window, tmp_path)
    finish = window._actions["edit-commit"]
    was_enabled = finish.isEnabled()

    _drag(window, qapp, (12, 20), (34, 24))

    assert finish.isEnabled()
    assert window._tool_hint == HINT
    assert window._actions["edit-undo"].isEnabled(), "Ctrl+Z has a stroke to step back"
    window.commit_or_deselect()
    assert finish.isEnabled() == was_enabled
    assert window._tool_hint == ""


# ----------------------------------------------------------------------
# What keeps it
# ----------------------------------------------------------------------


def test_save_writes_the_warp_and_the_session_stays_live_and_dirty(window, qapp, tmp_path):
    path, tool, document, before, after = _live_session(window, qapp, tmp_path)

    assert window.save_file()

    np.testing.assert_array_equal(png_doc.load(path).layers[0].pixels, after)
    assert tool.is_live and not document.history.can_undo
    assert window._entry_is_dirty(window._docset.active)
    window.canvas.cancel_stroke()
    np.testing.assert_array_equal(document.layers[0].pixels, before)


def test_another_layer_made_active_keeps_the_session_until_the_next_press(
    window, qapp, tmp_path
):
    _path, tool, document, _before, after = _live_session(window, qapp, tmp_path, layers=2)
    base = _descriptions(document)

    document.active_index = 1
    window.layers_panel.active_layer_changed.emit()
    assert tool.is_live and _descriptions(document) == base

    _drag(window, qapp, (12, 30), (30, 30))
    assert _descriptions(document) == base + ["Liquify"]
    np.testing.assert_array_equal(document.layers[0].pixels, after)
    assert tool.is_live, "the press began a session on the other layer"


def test_a_colour_change_or_a_size_key_does_not_land_the_session(window, qapp, tmp_path):
    _path, tool, document, _before, _after = _live_session(window, qapp, tmp_path)

    window.colours_panel.primary_changed.emit((1, 2, 3, 255))
    tool.set_option("size", 40)
    window._tool_options_changed()

    assert tool.is_live and not document.history.can_undo


def test_ctrl_z_steps_back_a_stroke_and_the_history_stays_empty(window, qapp, tmp_path):
    _path, tool, document, before, first = _live_session(window, qapp, tmp_path)
    _drag(window, qapp, (30, 12), (20, 36))
    second = document.layers[0].pixels.copy()

    window.undo()
    np.testing.assert_array_equal(document.layers[0].pixels, first)
    assert tool.is_live and not document.history.can_undo
    window.redo()
    np.testing.assert_array_equal(document.layers[0].pixels, second)

    window.undo()
    window.undo()
    np.testing.assert_array_equal(document.layers[0].pixels, before)
    assert tool.is_live
    # One more discards the emptied session; Redo brings the strokes back.
    window.undo()
    assert not tool.is_live
    assert window._actions["edit-redo"].isEnabled()
    window.redo()
    window.redo()
    np.testing.assert_array_equal(document.layers[0].pixels, second)
    assert tool.is_live


# ----------------------------------------------------------------------
# What throws it away
# ----------------------------------------------------------------------


def test_escape_discards_the_whole_session(window, qapp, tmp_path):
    _path, tool, document, before, _after = _live_session(window, qapp, tmp_path)
    _drag(window, qapp, (30, 12), (20, 36))

    assert window.canvas.cancel_stroke()

    assert not tool.is_live and not document.history.can_undo
    np.testing.assert_array_equal(document.layers[0].pixels, before)


def test_a_history_panel_row_click_discards_the_session(window, qapp, tmp_path):
    _path, tool = _open(window, tmp_path)
    document = window.document
    window.select_all()
    window._activate_tool(tool)
    before = document.layers[0].pixels.copy()
    _drag(window, qapp, (12, 20), (34, 24))
    assert tool.is_live

    window.rewind_to(0)

    assert not tool.is_live
    np.testing.assert_array_equal(document.layers[0].pixels, before)
    assert "Liquify" not in _descriptions(document)
    assert "Liquify" not in [item.description for item in document.history.redo_items()]


# ----------------------------------------------------------------------
# A Sampling change
# ----------------------------------------------------------------------


def test_a_sampling_change_lands_the_session_and_the_window_follows(window, qapp, tmp_path):
    """The tool commits from inside `options_changed`, with no stroke ending
    to announce it: the window has to refresh as it does after one."""
    _path, tool, document, _before, after = _live_session(window, qapp, tmp_path)
    finish = window._actions["edit-commit"]
    undo = window._actions["edit-undo"]
    assert finish.isEnabled()
    rows = window.history_panel.list.count()

    tool.set_option(SAMPLING_OPTION, BILINEAR)
    window._tool_options_changed()

    assert not tool.is_live
    assert _descriptions(document) == ["Liquify"]
    np.testing.assert_array_equal(document.layers[0].pixels, after)
    assert "Liquify" in undo.text()
    assert window.history_panel.list.count() == rows + 1
    assert not finish.isEnabled()
    assert window._entry_is_dirty(window._docset.active)


# ----------------------------------------------------------------------
# A focus loss with the button held
# ----------------------------------------------------------------------


def test_a_held_bloat_stops_when_the_canvas_loses_focus(window, qapp, tmp_path):
    from PyQt5.QtGui import QFocusEvent
    from PyQt5.QtTest import QTest

    _path, tool = _open(window, tmp_path)
    tool.set_option(MODE_OPTION, BLOAT)
    document = window.document
    canvas = window.canvas
    _drag(window, qapp, (24, 24), (24, 24), release=False)
    try:
        assert canvas.tick_running
        QTest.qWait(120)
        assert tool._session.field.d.any(), "the held Bloat never dabbed"

        canvas.focusOutEvent(QFocusEvent(QFocusEvent.FocusOut))
        assert not canvas.tick_running
        assert canvas.stroke_in_progress and tool.is_live
        held = document.layers[0].pixels.copy()
        field = tool._session.field.d.copy()
        QTest.qWait(120)
        np.testing.assert_array_equal(tool._session.field.d, field)
        np.testing.assert_array_equal(document.layers[0].pixels, held)

        # The release went to another window: the first bare move ends the stroke.
        at = QPointF(canvas.mapFromScene(QPointF(30, 30)))
        canvas.mouseMoveEvent(
            QMouseEvent(QEvent.MouseMove, at, Qt.NoButton, Qt.NoButton, Qt.NoModifier)
        )
        assert not canvas.stroke_in_progress
        assert tool.is_live
        np.testing.assert_array_equal(document.layers[0].pixels, held)
    finally:
        canvas.cancel_stroke()
