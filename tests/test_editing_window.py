"""The window as an editor: strokes, undo, save, and the palette commands.

Kept out of `test_main_window.py` deliberately: that file is about the shell
(menus present, actions gated, layout persisted), and this one is about the
document changing under it. The two answer different questions and grow at
different rates.

**GUI behaviour cannot be verified from a headless test run**, so nothing here
claims a control looks right. What it does check is that driving the same
methods the controls are wired to produces the right document, the right
history and the right file.
"""

from __future__ import annotations

import numpy as np
import pytest
from PyQt5.QtCore import QPoint, Qt
from PyQt5.QtGui import QMouseEvent
from PyQt5.QtWidgets import QDialog, QMessageBox

from daubed.core.document import Document
from daubed.core.geometry import Size
from daubed.core.layer import Layer, PixelKind
from daubed.core.palette import Palette
from daubed.io import palette_io, png_doc
from daubed.ui.main_window import (
    COLOURS_PANEL_ACTIONS,
    IMAGE_MENU_PALETTE_ACTIONS,
    PALETTE_ACTIONS,
    PALETTE_PANEL_ACTIONS,
)
from daubed.ui.palette_dialogs import LoadPaletteDialog, RecolourEntriesDialog
from tests import png_fixtures

SIZE = Size(8, 6)

#: Not 0 (the transparent entry), not 1 (what the fixture is filled with).
PAINT_INDEX = 2


def _palette() -> Palette:
    entries = np.array(
        [[0, 0, 0, 0], [255, 0, 0, 255], [0, 255, 0, 255], [0, 0, 255, 255]],
        dtype=np.uint8,
    )
    return Palette(entries=entries, trns_length=4)


def _document() -> Document:
    return Document(
        size=SIZE,
        kind=PixelKind.INDEX8,
        layers=[Layer(pixels=np.ones((SIZE.h, SIZE.w), np.uint8), name="Background")],
        palette=_palette(),
    )


@pytest.fixture
def opened(window, tmp_path):
    path = tmp_path / "sprite.png"
    png_doc.save(_document(), path)
    assert window.load_path(path)
    window.palette_panel.strip.set_selected(PAINT_INDEX)
    return window, path


def stroke(window, points):
    """Drive the canvas the way a mouse does: press, moves, release."""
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


# ----------------------------------------------------------------------
# Drawing
# ----------------------------------------------------------------------


def test_a_stroke_paints_the_selected_palette_index(opened):
    window, _ = opened
    stroke(window, [(1, 1), (4, 1)])
    pixels = window.document.layers[0].pixels
    assert (pixels[1, 1:5] == PAINT_INDEX).all()
    assert pixels[0, 0] == 1


def test_a_stroke_is_undoable_and_redoable_through_the_menu_actions(opened):
    window, _ = opened
    before = window.document.layers[0].pixels.copy()
    stroke(window, [(1, 1), (4, 3)])
    after = window.document.layers[0].pixels.copy()
    assert not np.array_equal(before, after)

    window._actions["edit-undo"].trigger()
    np.testing.assert_array_equal(window.document.layers[0].pixels, before)
    window._actions["edit-redo"].trigger()
    np.testing.assert_array_equal(window.document.layers[0].pixels, after)


def test_the_undo_label_names_the_operation(opened):
    window, _ = opened
    assert window._actions["edit-undo"].isEnabled() is False
    assert window._actions["edit-undo"].text() == "&Undo"

    stroke(window, [(2, 2)])
    assert window._actions["edit-undo"].isEnabled() is True
    assert window._actions["edit-undo"].text() == "&Undo Pencil"

    window.undo()
    assert window._actions["edit-redo"].text() == "&Redo Pencil"


def test_undo_and_redo_are_inert_with_nothing_open(window):
    """Calling a disabled action's slot anyway must not raise out of Qt."""
    assert window._actions["edit-undo"].isEnabled() is False
    window.undo()
    window.redo()
    assert window.document is None


def test_a_press_on_the_canvas_reaches_the_tool(opened):
    """The dispatch itself, through real Qt events rather than by calling the
    tool, which is the half `stroke()` above deliberately skips."""
    window, _ = opened
    canvas = window.canvas
    canvas.set_document(window.document)  # rebuild after load, viewport is sized
    position = canvas.mapFromScene(3.5, 2.5)
    press = QMouseEvent(
        QMouseEvent.MouseButtonPress,
        position,
        Qt.LeftButton,
        Qt.LeftButton,
        Qt.NoModifier,
    )
    canvas.mousePressEvent(press)
    assert canvas._stroking is True
    release = QMouseEvent(
        QMouseEvent.MouseButtonRelease,
        position,
        Qt.LeftButton,
        Qt.NoButton,
        Qt.NoModifier,
    )
    canvas.mouseReleaseEvent(release)
    assert canvas._stroking is False
    assert window.document.history.can_undo


def test_the_middle_button_still_pans_rather_than_drawing(opened):
    """The one regression a tool on the left button could cause. The existing
    pan tests do not cover it, because before this there was nothing on the
    left button to get in the way."""
    window, _ = opened
    canvas = window.canvas
    before = window.document.layers[0].pixels.copy()
    press = QMouseEvent(
        QMouseEvent.MouseButtonPress,
        QPoint(20, 20),
        Qt.MiddleButton,
        Qt.MiddleButton,
        Qt.NoModifier,
    )
    canvas.mousePressEvent(press)
    assert canvas._panning is True
    assert canvas._stroking is False
    np.testing.assert_array_equal(window.document.layers[0].pixels, before)
    canvas._end_pan()


def test_cancelling_a_stroke_leaves_no_history_and_no_pixels(opened):
    window, _ = opened
    canvas = window.canvas
    before = window.document.layers[0].pixels.copy()
    context = canvas.tool_context()
    canvas._stroking = True
    canvas.tool.on_press(context, 2, 2)
    canvas.tool.on_move(context, 5, 4)
    canvas.cancel_stroke()

    np.testing.assert_array_equal(window.document.layers[0].pixels, before)
    assert not window.document.history.can_undo


def test_undo_cancels_a_stroke_in_progress_first(opened):
    """Undoing out from under a half-finished stroke would leave the tool
    holding a "before" clone of a layer state that no longer exists."""
    window, _ = opened
    stroke(window, [(1, 1)])
    canvas = window.canvas
    canvas._stroking = True
    canvas.tool.on_press(canvas.tool_context(), 6, 4)

    window.undo()
    assert canvas._stroking is False
    assert window.document.layers[0].pixels[4, 6] == 1


# ----------------------------------------------------------------------
# Save
# ----------------------------------------------------------------------


def test_saving_writes_the_edited_pixels_and_marks_the_document_clean(opened):
    window, path = opened
    stroke(window, [(1, 1), (5, 1)])
    assert not window.document.history.is_clean
    assert window.windowTitle().startswith("*")

    assert window.save_file() is True
    assert window.document.history.is_clean
    assert not window.windowTitle().startswith("*")

    reloaded = png_doc.load(path)
    assert (reloaded.layers[0].pixels[1, 1:6] == PAINT_INDEX).all()


def test_the_modified_marker_follows_the_clean_pointer_not_the_revision(opened):
    """Saving bumps `Document.revision` all by itself, so a revision-based
    marker would show the file as modified the instant it was written."""
    window, _ = opened
    assert not window.windowTitle().startswith("*")
    stroke(window, [(2, 2)])
    assert window.windowTitle().startswith("*")
    window.undo()
    assert not window.windowTitle().startswith("*")


def test_save_is_inert_with_nothing_open(window):
    assert window.save_file() is False
    assert window.save_file_as() is False


def test_a_save_failure_reports_and_leaves_the_document_dirty(
    opened, monkeypatch, qapp
):
    """The window must not mark clean on a path that did not reach disk: a
    document that believes it is saved closes without a prompt."""
    window, path = opened
    stroke(window, [(2, 2)])
    monkeypatch.setattr(
        png_doc, "save", lambda *a, **k: (_ for _ in ()).throw(OSError("nope"))
    )
    monkeypatch.setattr(
        "PyQt5.QtWidgets.QMessageBox.critical", lambda *a, **k: None
    )
    assert window.save_file() is False
    assert not window.document.history.is_clean
    assert window.windowTitle().startswith("*")


# ----------------------------------------------------------------------
# Merge Down
# ----------------------------------------------------------------------


def test_merge_down_is_live_and_undoable(opened):
    window, _ = opened
    window.duplicate_layer()
    assert len(window.document.layers) == 2
    assert window._actions["layer-merge"].isEnabled() is True

    window.merge_layer_down()
    assert len(window.document.layers) == 1
    window.undo()
    assert len(window.document.layers) == 2


def test_merge_down_is_disabled_on_the_bottom_layer(opened):
    window, _ = opened
    window.duplicate_layer()
    window.document.active_index = 0
    window._update_document_actions()
    assert window._actions["layer-merge"].isEnabled() is False


def test_a_refused_merge_is_reported_rather_than_swallowed(opened, monkeypatch):
    """Blend modes are not associative, so merging a pair with layers beneath
    it would not match what is on screen. The message names the condition."""
    window, _ = opened
    window.convert_to_truecolour()
    window.duplicate_layer()
    window.duplicate_layer()
    from daubed.core.layer import BlendMode

    window.document.set_layer_field(2, "blend_mode", BlendMode.MULTIPLY)
    window.document.active_index = 2

    shown = []
    monkeypatch.setattr(
        "PyQt5.QtWidgets.QMessageBox.information",
        lambda parent, title, text, *a, **k: shown.append(text),
    )
    window.merge_layer_down()
    assert len(window.document.layers) == 3
    assert shown and "not associative" in shown[0]


# ----------------------------------------------------------------------
# Flatten Image
# ----------------------------------------------------------------------


def test_flatten_is_live_and_undoable(opened):
    window, _ = opened
    window.duplicate_layer()
    window.duplicate_layer()
    assert window._actions["image-flatten"].isEnabled() is True

    window._actions["image-flatten"].trigger()
    assert len(window.document.layers) == 1
    assert window._actions["image-flatten"].isEnabled() is False
    assert window.document.history.undo_description == "Flatten Image"
    window.undo()
    assert len(window.document.layers) == 3
    assert window._actions["image-flatten"].isEnabled() is True


def test_flatten_is_disabled_on_one_layer_and_records_nothing_if_invoked(opened):
    window, _ = opened
    assert len(window.document.layers) == 1
    assert window._actions["image-flatten"].isEnabled() is False

    window.flatten_image()
    assert len(window.document.layers) == 1
    assert not window.document.history.can_undo


def test_flatten_goes_live_at_two_layers_whichever_way_the_second_arrives(opened):
    """Two layers is the smallest stack with anything to flatten, added from
    the Layers menu or from the Layers dock's own button."""
    window, _ = opened
    flatten = window._actions["image-flatten"]

    window._actions["layer-add"].trigger()
    assert len(window.document.layers) == 2
    assert flatten.isEnabled() is True

    window.delete_layer()
    assert flatten.isEnabled() is False
    window.layers_panel.add_layer()
    assert len(window.document.layers) == 2
    assert flatten.isEnabled() is True


def test_flatten_sits_alone_between_sprite_offsets_and_the_conversions(window):
    image = next(
        action.menu()
        for action in window.menuBar().actions()
        if action.text().replace("&", "") == "Image"
    )
    labels = [
        "---" if action.isSeparator() else action.text().replace("&", "")
        for action in image.actions()
    ]
    at = labels.index("Flatten Image")
    assert labels[at - 12 : at + 3] == [
        "---",
        "Sprite Offsets...",
        "Copy Sprite Offsets",
        "Apply Sprite Offsets",
        "Animation Properties...",
        "Slice into Layers...",
        "Pack into Sheet...",
        "Make Brightmap...",
        "Image Statistics...",
        "Sprite Check...",
        "Color Profile...",
        "---",
        "Flatten Image",
        "---",
        "Convert to Truecolour",
    ]
    assert window._actions["image-flatten"].statusTip()


def test_ctrl_shift_f_flattens_through_the_real_shortcut(opened):
    """Through Qt's shortcut dispatch, which a direct trigger skips: a clash
    or a missing key would leave the command unreachable from the keyboard."""
    from PyQt5.QtTest import QTest
    from PyQt5.QtWidgets import QApplication

    window, _ = opened
    window.duplicate_layer()
    window.show()
    QApplication.setActiveWindow(window)
    QTest.qWaitForWindowExposed(window)
    window.canvas.setFocus(Qt.OtherFocusReason)

    QTest.keyClick(window.canvas, Qt.Key_F, Qt.ControlModifier | Qt.ShiftModifier)

    assert len(window.document.layers) == 1
    assert window.document.history.undo_description == "Flatten Image"


# ----------------------------------------------------------------------
# The interlock: the three layer operations Save dissolved the net under
# ----------------------------------------------------------------------
#
# Add, Duplicate and Delete first shipped before undo existed, on the
# grounds that this build had no Save: nothing they destroyed reached the
# disk, and reopening the file restored it. Save removes that net. These are
# the assertions that it has been *replaced* rather than merely removed, and
# they drive the window's own methods rather than the commands underneath,
# because the menu reaching past the recorded command is exactly the failure
# they exist to catch.


def _stack(window):
    return [layer.uid for layer in window.document.layers]


def test_adding_a_layer_through_the_window_undoes(opened):
    window, _ = opened
    before = _stack(window)
    window.add_layer()
    assert len(window.document.layers) == 2

    window.undo()
    assert _stack(window) == before
    window.redo()
    assert len(window.document.layers) == 2


def test_duplicating_a_layer_through_the_window_undoes(opened):
    window, _ = opened
    before = _stack(window)
    window.duplicate_layer()
    assert len(window.document.layers) == 2

    window.undo()
    assert _stack(window) == before


def test_deleting_a_layer_through_the_window_undoes_to_the_same_object(opened):
    """The same `Layer` object, not an equal one: every other item in the
    stack resolves its target by uid, so a reconstructed layer would leave all
    of them unresolvable."""
    window, _ = opened
    window.duplicate_layer()
    doomed = window.document.layers[0]
    window.document.active_index = 0
    window.delete_layer()
    assert len(window.document.layers) == 1

    window.undo()
    assert window.document.layers[0] is doomed


def test_reordering_a_layer_through_the_window_undoes(opened):
    window, _ = opened
    window.duplicate_layer()
    before = _stack(window)
    window.document.active_index = 0
    window.raise_layer()
    assert _stack(window) == before[::-1]

    window.undo()
    assert _stack(window) == before


def test_a_deleted_layer_survives_a_save_because_it_can_be_undone(
    opened, monkeypatch
):
    """The interlock stated as one sequence: delete, save, undo, save again,
    and the file has the layer back. Without the structural tier this is the
    point where work becomes unrecoverable.

    The second save writes a restored two-layer stack to a PNG, so it asks
    before flattening. Answered here rather than avoided: an unanswered modal
    blocks the whole run under the offscreen platform, and the subject of this
    test is the undo interlock rather than the prompt.
    """
    window, path = opened
    monkeypatch.setattr(
        QMessageBox, "question", staticmethod(lambda *a, **k: QMessageBox.Save)
    )
    window.duplicate_layer()
    window.document.layers[1].pixels[0, 0] = PAINT_INDEX
    window.document.active_index = 1
    window.delete_layer()
    assert window.save_file() is True
    assert png_doc.load(path).layers[0].pixels[0, 0] == 1

    window.undo()
    assert len(window.document.layers) == 2
    assert window.save_file() is True
    assert png_doc.load(path).layers[0].pixels[0, 0] == PAINT_INDEX


# ----------------------------------------------------------------------
# Palette commands
# ----------------------------------------------------------------------


def test_every_palette_command_is_an_action_the_window_owns(window):
    """Built as freestanding `QAction`s, in one place, so re-homing them into
    a menu later is re-parenting an object rather than moving behaviour."""
    for key, label, tip in PALETTE_ACTIONS:
        action = window._actions[key]
        assert action.text() == label
        assert action.statusTip() == tip


def _menu_actions(window):
    from PyQt5.QtWidgets import QMenu

    def walk(node):
        for action in node.actions():
            submenu = action.menu()
            if isinstance(submenu, QMenu):
                yield from walk(submenu)
            else:
                yield action

    return set(walk(window.menuBar()))


def test_the_conversions_live_in_the_image_menu_and_nothing_else_does(window):
    """The split is by how often you reach for it while drawing: converting a
    whole document is a whole-image operation, recolouring an entry is part of
    drawing. Asserted both ways so a command cannot end up in both hosts."""
    in_menus = _menu_actions(window)
    for key in IMAGE_MENU_PALETTE_ACTIONS:
        assert window._actions[key] in in_menus
    for key in (*PALETTE_PANEL_ACTIONS, *COLOURS_PANEL_ACTIONS):
        assert window._actions[key] not in in_menus


def test_every_palette_command_has_exactly_one_host(window):
    """The whole point of building them as freestanding actions. A command in
    neither host is unreachable; one in both has two enabled states to keep in
    step.

    Three hosts now: the Palette panel edits the palette, the Colours panel
    holds the drawing colour, and the Image menu converts the whole document.
    Picking a colour moved to the third of those when it arrived, which cost
    one key in one list because the behaviour was never in the panel.
    """
    keys = {key for key, _label, _tip in PALETTE_ACTIONS}
    hosts = (
        set(PALETTE_PANEL_ACTIONS),
        set(COLOURS_PANEL_ACTIONS),
        set(IMAGE_MENU_PALETTE_ACTIONS),
    )
    assert set().union(*hosts) == keys
    assert sum(len(host) for host in hosts) == len(keys)


def test_exactly_one_conversion_is_offered_at_a_time(opened):
    """The counterpart to `test_main_window.py` excusing these two from its
    exact-equality disabled set. Excusing them is only honest if something
    still asserts they are correctly gated. Otherwise both could go dead and
    nothing would notice."""
    window, _ = opened
    to_rgba = window._actions["palette-to-rgba"]
    to_indexed = window._actions["palette-to-indexed"]
    assert (to_rgba.isEnabled(), to_indexed.isEnabled()) == (True, False)

    window.convert_to_truecolour()
    assert (to_rgba.isEnabled(), to_indexed.isEnabled()) == (False, True)

    window.undo()
    assert (to_rgba.isEnabled(), to_indexed.isEnabled()) == (True, False)


def test_neither_conversion_is_offered_with_nothing_open(window):
    for key in IMAGE_MENU_PALETTE_ACTIONS:
        assert window._actions[key].isEnabled() is False


# ----------------------------------------------------------------------
# Image > Save Back as Indexed
# ----------------------------------------------------------------------


def _writeback(window):
    return window._actions["palette-save-as-indexed"]


def _arm_like_an_open(window):
    """Do to the open document exactly what `load_path` does to an indexed
    file when the open-as-truecolour preference is on.

    Driven directly rather than through the preference because this file's
    `window` fixture is built with no settings store, on which
    `set_open_indexed_as_truecolour` is a no-op by design.
    """
    from daubed.core.history import commands

    commands.convert_to_rgba(window.document, restore_on_save=True)
    window._after_palette_change()
    return window.document


def test_save_back_as_indexed_is_offered_exactly_where_a_palette_remains(opened):
    """The counterpart to `test_main_window.py` excusing this item from its
    exact-equality disabled set, the same bargain
    `test_exactly_one_conversion_is_offered_at_a_time` strikes for the two
    conversions: excusing it is only honest if something still asserts it is
    gated correctly."""
    window, _ = opened
    assert _writeback(window).isEnabled() is False  # indexed

    window.convert_to_truecolour()
    assert _writeback(window).isEnabled() is True

    window.undo()
    assert _writeback(window).isEnabled() is False


def test_save_back_as_indexed_is_not_offered_on_a_document_with_no_palette_behind_it(
    window,
):
    """A blank truecolour document has no `former_palette`, so there is
    nothing to write back into: that would be quantisation."""
    window._document = Document(
        size=SIZE,
        kind=PixelKind.RGBA8,
        layers=[Layer(pixels=np.zeros((SIZE.h, SIZE.w, 4), dtype=np.uint8))],
    )
    window._update_document_actions()
    assert _writeback(window).isEnabled() is False


def test_the_tick_shows_which_way_the_next_save_will_go(opened):
    window, _ = opened
    _arm_like_an_open(window)
    assert _writeback(window).isChecked() is True

    window.undo()
    window.convert_to_truecolour()

    assert window.document.restore_indexed_on_save is False
    assert _writeback(window).isChecked() is False


def test_the_tick_follows_the_active_document_across_a_switch(opened, tmp_path):
    """The control that matters most. A `setChecked` done once at build time
    looks correct in every single-document test and is wrong the moment a
    second document is open."""
    window, _ = opened
    _arm_like_an_open(window)
    armed_index = window._docset.active_index

    second = tmp_path / "second.png"
    png_doc.save(_document(), second)
    assert window.load_path(second)
    window.convert_to_truecolour()
    assert _writeback(window).isChecked() is False

    window.activate_document(armed_index)

    assert _writeback(window).isChecked() is True


def test_the_item_greys_and_unticks_together_after_undoing_the_open_conversion(
    opened,
):
    """The flag itself legitimately survives that undo (`kind` is the real
    save guard), so a tick read from the flag alone would advertise a
    writeback that has already been gated off."""
    window, _ = opened
    document = _arm_like_an_open(window)

    window.undo()

    assert document.restore_indexed_on_save is True
    assert _writeback(window).isEnabled() is False
    assert _writeback(window).isChecked() is False


def test_triggering_the_item_reaches_the_setter_and_changes_the_flag(opened):
    window, _ = opened
    window.convert_to_truecolour()
    document = window.document
    assert document.restore_indexed_on_save is False

    _writeback(window).trigger()

    assert document.restore_indexed_on_save is True
    assert _writeback(window).isChecked() is True


def test_a_programmatic_setcheck_does_not_write_the_flag(opened):
    """`triggered`, not `toggled`: the tick is re-synced from the model on
    every document switch, and a `toggled` connection would take that sync
    for a user action and write the flag back from it.

    The fixture is a document the setter will *not* no-op on (truecolour with
    a `former_palette`, flag clear), or the guard returns early and this
    passes under either connection."""
    window, _ = opened
    window.convert_to_truecolour()
    document = window.document
    assert document.kind is PixelKind.RGBA8
    assert document.former_palette is not None

    _writeback(window).setChecked(True)

    assert document.restore_indexed_on_save is False


def test_the_image_menu_shares_the_action_objects_too(window):
    """Shared, not copied. A menu item with its own handler would have its own
    enabled state, and the two would drift exactly where it matters."""
    menu = next(
        m.menu()
        for m in window.menuBar().actions()
        if m.text() == "&Image"
    )
    entries = {a.text(): a for a in menu.actions() if not a.isSeparator()}
    for key, label, _tip in PALETTE_ACTIONS:
        if key in IMAGE_MENU_PALETTE_ACTIONS:
            assert entries[label] is window._actions[key]


def test_recolouring_an_entry_changes_the_colour_and_not_the_indices(
    opened, monkeypatch
):
    """The answer to "how do I put new colours in a paletted image": no
    conversion to truecolour happens at all."""
    window, _ = opened
    indices = window.document.layers[0].pixels.copy()
    monkeypatch.setattr(
        window, "_ask_for_colour", lambda current, title: (9, 9, 9, 255)
    )

    window.palette_panel.strip.set_selected(1)
    window.recolour_palette_entry()

    np.testing.assert_array_equal(window.document.layers[0].pixels, indices)
    np.testing.assert_array_equal(window.document.palette.entries[1], [9, 9, 9, 255])
    assert window.document.kind is PixelKind.INDEX8


def test_a_recolour_undoes_to_the_same_palette_object(opened, monkeypatch):
    window, _ = opened
    original = window.document.palette
    monkeypatch.setattr(
        window, "_ask_for_colour", lambda current, title: (9, 9, 9, 255)
    )
    window.recolour_palette_entry()
    assert window.document.palette is not original

    window.undo()
    assert window.document.palette is original


def test_a_cancelled_colour_dialog_records_nothing(opened, monkeypatch):
    window, _ = opened
    monkeypatch.setattr(window, "_ask_for_colour", lambda current, title: None)
    window.recolour_palette_entry()
    assert not window.document.history.can_undo


def test_the_double_click_gesture_triggers_the_action(opened, monkeypatch):
    """It triggers the action rather than reimplementing it, so the command
    has exactly one implementation whatever ends up hosting it."""
    window, _ = opened
    fired = []
    monkeypatch.setattr(
        window, "recolour_palette_entry", lambda: fired.append(True)
    )
    window._actions["palette-recolour"].triggered.disconnect()
    window._actions["palette-recolour"].triggered.connect(
        window.recolour_palette_entry
    )
    window.palette_panel.strip.activated.emit(2)
    assert fired == [True]


def test_converting_out_and_back_restores_the_document(opened):
    window, _ = opened
    before = window.document.layers[0].pixels.copy()
    palette = window.document.palette

    window.convert_to_truecolour()
    assert window.document.kind is PixelKind.RGBA8
    assert window._actions["palette-to-indexed"].isEnabled() is True
    assert window._actions["palette-to-rgba"].isEnabled() is False

    window.convert_to_indexed()
    assert window.document.kind is PixelKind.INDEX8
    assert window.document.palette is palette
    np.testing.assert_array_equal(window.document.layers[0].pixels, before)


def test_the_renumbering_message_is_shown_for_the_conversion_just_performed(
    opened,
):
    """`_report_warnings` shows `warnings[-1]`, which is the renumbering
    message only when it happened to be the last thing appended, and the
    second round trip is deduped away, so by then the last entry is an older,
    unrelated message shown as though it described this conversion.

    A stale warning is worse than no warning: it says a file was rewritten
    when it was not, on a conversion the user is watching happen.

    **Run on the fallback path**, with the remembered indices cleared between
    the two conversions. That is now the only way a renumbering happens at
    all, and it is the case the message exists for: with the memory intact the
    way back is exact and its sibling test above pins the silence.
    """
    window, _ = opened
    document = window.document
    # A palette holding one colour at two indices, with the pixel on the
    # higher of the pair so the way back has to move it.
    entries = document.palette.entries.copy()
    entries[3] = entries[1]
    document.palette = Palette(entries=entries, trns_length=4)
    document.layers[0].pixels[0, 0] = 3

    window.convert_to_truecolour()
    document.former_indices = None
    window.convert_to_indexed()
    assert "more than one palette index" in window.status_message
    np.testing.assert_array_equal(document.layers[0].pixels[0, 0], 1)

    # Put the pixel back where it was and let an unrelated warning land after
    # the renumbering one. Now the second trip's message is a repeat, the
    # dedupe drops it, and `warnings[-1]` is the unrelated entry, which is
    # what a status bar reading the list would announce.
    document.layers[0].pixels[0, 0] = 3
    document.warnings.append("a later, unrelated warning")

    window.convert_to_truecolour()
    document.former_indices = None
    window.convert_to_indexed()
    assert "more than one palette index" in window.status_message


def test_a_conversion_that_renumbers_nothing_says_nothing(opened):
    """The negative half: a round trip that renumbers nothing must announce
    nothing, or the status bar contradicts what the document just did.

    **With each layer's pre-conversion indices remembered, that is now every
    round trip on this path**, so the pixel stays on index 3 rather than
    coming home on its twin. The message the status bar must not show is
    therefore the one the *memo* still carries: the memo describes the
    fallback, which is not what happened.
    """
    window, _ = opened
    document = window.document
    entries = document.palette.entries.copy()
    entries[3] = entries[1]
    document.palette = Palette(entries=entries, trns_length=4)
    document.layers[0].pixels[0, 0] = 3

    window.convert_to_truecolour()
    window.convert_to_indexed()
    np.testing.assert_array_equal(document.layers[0].pixels[0, 0], 3)
    assert "more than one palette index" not in window.status_message
    # The memo is still set and still correct about the fallback. Reading it
    # instead of what the conversion announced is exactly the false alarm.
    assert document.former_renumbering_warning is not None

    # And again, to pin that a second trip stays silent too.
    window.convert_to_truecolour()
    window.convert_to_indexed()
    np.testing.assert_array_equal(document.layers[0].pixels[0, 0], 3)
    assert "more than one palette index" not in window.status_message


def _opened_opaque(window):
    """`opened`'s document with every entry opaque, converted to truecolour
    through the command, so its former palette has room and no transparency."""
    document = window.document
    entries = document.palette.entries.copy()
    entries[:, 3] = 255
    document.palette = Palette(entries=entries, trns_length=None)
    window.convert_to_truecolour()
    assert document.former_palette is not None
    assert document.former_palette.transparent_index is None
    return document


def _no_refusal_box(monkeypatch):
    """Record the refusal box rather than let an unexpected one abort the run."""
    shown = []
    monkeypatch.setattr(
        "PyQt5.QtWidgets.QMessageBox.information",
        lambda parent, title, text, *a, **k: shown.append(text),
    )
    return shown


def _erase_one_pixel(document):
    from daubed.core.history import commands

    before = document.layers[0].clone_content()
    document.layers[0].pixels[0, 0] = (0, 0, 0, 0)
    commands.record_snapshot(document, before, 0, description="Eraser")


def test_a_round_trip_that_appends_a_transparent_entry_says_so(opened, monkeypatch):
    """No dialog on this path to have said it beforehand, so the status bar
    does. Revert: read only what the conversion announced, and the bar is
    cleared."""
    shown = _no_refusal_box(monkeypatch)
    window, _ = opened
    document = _opened_opaque(window)
    _erase_one_pixel(document)

    assert window.convert_to_indexed_with(document.former_palette) is True

    assert shown == []
    assert len(document.palette) == 5
    assert "transparent entry was added at 4" in window.status_message


def test_a_chosen_palette_that_gains_a_transparent_entry_says_so_too(
    opened, monkeypatch
):
    """The dialog's path ends in the same seam with a palette of its own, and
    the status bar confirms what the dialog's line promised."""
    shown = _no_refusal_box(monkeypatch)
    window, _ = opened
    document = _opened_opaque(window)
    _erase_one_pixel(document)
    chosen = Palette(entries=document.former_palette.entries.copy(), trns_length=None)

    assert window.convert_to_indexed_with(chosen) is True

    assert shown == []
    assert len(document.palette) == 5
    assert "transparent entry was added at 4" in window.status_message


def test_a_round_trip_that_appends_nothing_clears_the_bar(opened, monkeypatch):
    shown = _no_refusal_box(monkeypatch)
    window, _ = opened
    document = _opened_opaque(window)
    window._show_status_message("an earlier message", 8000)

    assert window.convert_to_indexed_with(document.former_palette) is True

    assert shown == []
    assert len(document.palette) == 4
    assert window.status_message == ""


def test_an_off_palette_pixel_refuses_the_conversion_with_a_message(
    opened, monkeypatch
):
    window, _ = opened
    window.convert_to_truecolour()
    window.colours_panel.set_primary((7, 7, 7, 255))
    stroke(window, [(2, 2), (4, 2)])

    shown = []
    monkeypatch.setattr(
        "PyQt5.QtWidgets.QMessageBox.information",
        lambda parent, title, text, *a, **k: shown.append(text),
    )
    window.convert_to_indexed()
    assert window.document.kind is PixelKind.RGBA8
    assert shown and "no exact entry" in shown[0]


def test_a_conversion_is_undoable(opened):
    window, _ = opened
    palette = window.document.palette
    window.convert_to_truecolour()
    window.undo()
    assert window.document.kind is PixelKind.INDEX8
    assert window.document.palette is palette


# ----------------------------------------------------------------------
# Converting or flattening while a tool is live
# ----------------------------------------------------------------------
#
# A conversion or a flatten mints a new uid for every layer, and a live tool
# latches the uid it started on, so a later commit finds its layer gone and
# drops the content. Each of these runs on an unlocked, visible layer: a
# locked or hidden latched layer cancels rather than lands.


def _pending_shape(window):
    """A filled rectangle from (1, 1) to (4, 3), left pending: outline in the
    selected entry (green), fill in the secondary (blue)."""
    window.palette_panel.strip.set_secondary(3)
    window.select_tool("shapes")
    tool = window.canvas.tool
    tool.set_option("shape", "rectangle")
    tool.set_option("style", "filled_outline")
    tool.set_option("width", 1)
    stroke(window, [(1, 1), (4, 3)])
    assert window.canvas.tool_is_live


def _live_gradient(window):
    """A gradient dragged across the top row and left live. Its pixels are
    already in the layer, which is what makes a bake possible."""
    window.palette_panel.strip.set_secondary(3)
    window.select_tool("gradient")
    stroke(window, [(0, 0), (7, 0)])
    assert window.canvas.tool_is_live


def test_convert_to_truecolour_lands_a_pending_shape_first(opened):
    window, _ = opened
    _pending_shape(window)
    steps = len(window.document.history.undo_items())

    window.convert_to_truecolour()

    assert not window.canvas.tool_is_live
    assert window.document.kind is PixelKind.RGBA8
    assert len(window.document.history.undo_items()) == steps + 2
    pixels = window.document.layers[0].pixels
    assert tuple(pixels[1, 1]) == (0, 255, 0, 255)
    assert tuple(pixels[2, 2]) == (0, 0, 255, 255)


def test_undoing_the_conversion_leaves_the_landed_shape_indexed(opened):
    """The shape is recorded before the conversion, so one Ctrl+Z takes back
    only the conversion. Revert: land the tool after `convert_to_rgba`."""
    window, _ = opened
    original = window.document.layers[0].pixels.copy()
    _pending_shape(window)

    window.convert_to_truecolour()
    window.undo()

    assert window.document.kind is PixelKind.INDEX8
    pixels = window.document.layers[0].pixels
    assert pixels[1, 1] == PAINT_INDEX
    assert pixels[2, 2] == 3
    window.undo()
    np.testing.assert_array_equal(window.document.layers[0].pixels, original)


def test_convert_to_truecolour_records_a_live_gradient_as_its_own_step(opened):
    """Otherwise the conversion bakes the gradient's pixels in with no history
    item of their own, and no undo can take them back out."""
    window, _ = opened
    original = window.document.layers[0].pixels.copy()
    _live_gradient(window)
    graded = window.document.layers[0].pixels.copy()
    assert not np.array_equal(graded, original)
    steps = len(window.document.history.undo_items())

    window.convert_to_truecolour()

    assert not window.canvas.tool_is_live
    assert len(window.document.history.undo_items()) == steps + 2
    window.undo()
    assert window.document.kind is PixelKind.INDEX8
    np.testing.assert_array_equal(window.document.layers[0].pixels, graded)
    window.undo()
    np.testing.assert_array_equal(window.document.layers[0].pixels, original)


def test_convert_to_indexed_lands_a_floating_piece_and_converts_it(opened):
    window, _ = opened
    window.document.layers[0].pixels[3, 3] = PAINT_INDEX
    window.convert_to_truecolour()
    _float_a_piece(window)
    steps = len(window.document.history.undo_items())

    window.convert_to_indexed()

    assert not window.canvas.tool_is_live
    assert window.document.kind is PixelKind.INDEX8
    assert len(window.document.history.undo_items()) == steps + 2
    # Green, dragged from (3, 3) to (3, 4).
    assert window.document.layers[0].pixels[3, 4] == PAINT_INDEX


def _record_information(monkeypatch):
    shown = []
    monkeypatch.setattr(
        "PyQt5.QtWidgets.QMessageBox.information",
        lambda parent, title, text, *a, **k: shown.append(text),
    )
    return shown


def test_a_refused_conversion_leaves_a_live_tool_live_and_records_nothing(
    opened, monkeypatch
):
    """The refusal is found before anything is committed, so a conversion
    that records nothing does not land the piece as a step of its own."""
    window, _ = opened
    window.convert_to_truecolour()
    window.colours_panel.set_primary((7, 7, 7, 255))
    stroke(window, [(0, 5), (7, 5)])
    _float_a_piece(window)
    steps = len(window.document.history.undo_items())
    shown = _record_information(monkeypatch)

    window.convert_to_indexed()

    assert shown and "no exact entry" in shown[0]
    assert window.canvas.tool_is_live
    assert window.document.kind is PixelKind.RGBA8
    assert len(window.document.history.undo_items()) == steps


def test_a_landed_shape_the_palette_cannot_hold_stays_landed_and_is_named(
    opened, monkeypatch
):
    """The shape's own colour is off the palette, so only committing it can
    reveal the refusal. The shape stays as an undoable step and the box says
    why the conversion did not follow."""
    window, _ = opened
    window.convert_to_truecolour()
    window.colours_panel.set_primary((7, 7, 7, 255))
    window.colours_panel.set_secondary((7, 7, 7, 255))
    window.select_tool("shapes")
    stroke(window, [(1, 1), (4, 3)])
    assert window.canvas.tool_is_live
    steps = len(window.document.history.undo_items())
    shown = _record_information(monkeypatch)

    window.convert_to_indexed()

    assert shown and "no exact entry" in shown[0]
    assert not window.canvas.tool_is_live
    assert window.document.kind is PixelKind.RGBA8
    assert len(window.document.history.undo_items()) == steps + 1
    assert tuple(window.document.layers[0].pixels[1, 1]) == (7, 7, 7, 255)


def _blend_the_top_layer(window, field="opacity", value=0.5):
    """Give the topmost layer its own opacity (or blend), through the command
    the Layers panel uses, and return its name."""
    from daubed.core.history import commands

    document = window.document
    top = len(document.layers) - 1
    commands.set_layer_field(document, top, field, value)
    return document.layers[top].name


def test_a_blended_layer_refuses_the_remembered_palette_naming_the_layer(
    opened, monkeypatch
):
    """The pixel advice would be false here: every pixel is on the palette.
    One layer, so Flatten Image (which refuses one layer) is not offered."""
    window, _ = opened
    window.convert_to_truecolour()
    name = _blend_the_top_layer(window)
    document = window.document
    steps = len(document.history.undo_items())
    shown = _record_information(monkeypatch)

    assert window.convert_to_indexed_with(document.former_palette) is False

    assert len(shown) == 1
    assert f'Layer "{name}" has its own opacity or blend mode' in shown[0]
    assert "Set it to 100% opacity and Normal in the Layers panel." in shown[0]
    assert "Recolour those pixels" not in shown[0]
    assert "Flatten Image" not in shown[0]
    assert document.kind is PixelKind.RGBA8
    assert document.layers[0].opacity == 0.5
    assert len(document.history.undo_items()) == steps


@pytest.mark.parametrize("route", ["menu", "exact", "nearest"])
def test_a_faded_group_refusal_advises_pass_through_not_recolouring(opened, monkeypatch, route):
    from daubed.core.convert import MatchStrategy
    from daubed.core.history import commands

    window, _ = opened
    window.convert_to_truecolour()
    document = window.document
    commands.group_layers(document, [("layer", document.active_layer.uid)], name="Glow")
    commands.set_group_field(document, document.active_group, "opacity", 0.5)
    steps = len(document.history.undo_items())
    shown = _record_information(monkeypatch)

    if route == "menu":
        window.convert_to_indexed()
    else:
        strategy = MatchStrategy.EXACT if route == "exact" else MatchStrategy.CLOSEST
        assert window.convert_to_indexed_with(document.former_palette, strategy=strategy) is False

    assert shown == [
        'Layer group "Glow" has its own opacity or blend mode, which an indexed image '
        'cannot keep.\n\nSet the layer group to 100% opacity and Pass Through in the Layers panel.'
    ]
    assert document.kind is PixelKind.RGBA8
    assert len(document.history.undo_items()) == steps


def test_with_two_layers_the_refusal_offers_flatten_image_too(opened, monkeypatch):
    from daubed.core.layer import BlendMode

    window, _ = opened
    window.convert_to_truecolour()
    window.add_layer()
    _blend_the_top_layer(window, "blend_mode", BlendMode.MULTIPLY)
    shown = _record_information(monkeypatch)

    window.convert_to_indexed()

    assert len(shown) == 1
    assert shown[0].endswith(
        "Set it to 100% opacity and Normal in the Layers panel, or run "
        "Image > Flatten Image to keep the look in one layer."
    )
    assert window.document.kind is PixelKind.RGBA8


def test_on_an_animation_the_refusal_does_not_offer_flatten_image(opened, monkeypatch):
    """Flatten Image would merge every frame into one still picture."""
    from daubed.core.history import commands
    from daubed.core.layer import FrameInfo

    window, _ = opened
    window.convert_to_truecolour()
    window.add_layer()
    for index in range(len(window.document.layers)):
        commands.set_layer_field(window.document, index, "frame", FrameInfo(100))
    _blend_the_top_layer(window)
    shown = _record_information(monkeypatch)

    window.convert_to_indexed()

    assert len(shown) == 1
    assert shown[0].endswith("Set it to 100% opacity and Normal in the Layers panel.")
    assert "Flatten Image" not in shown[0]


def test_with_two_blended_layers_the_advice_says_them(opened, monkeypatch):
    from daubed.core.history import commands

    window, _ = opened
    window.convert_to_truecolour()
    window.add_layer()
    for index in range(len(window.document.layers)):
        commands.set_layer_field(window.document, index, "opacity", 0.5)
    shown = _record_information(monkeypatch)

    window.convert_to_indexed()

    assert len(shown) == 1
    assert "and 1 other layer have their own" in shown[0]
    assert "Set them to 100% opacity and Normal in the Layers panel" in shown[0]


def test_a_blended_layer_refuses_before_the_palette_dialog_opens(
    foreign, monkeypatch
):
    """Every palette the dialog offers would refuse, so it is never shown.
    Revert: drop the check ahead of the dialog in `convert_to_indexed`."""
    from daubed.ui.palette_dialogs import ConvertToIndexedDialog

    window = foreign
    window.add_layer()
    window.document.layers[0].set_opacity(0.5)
    _blend_the_top_layer(window, "opacity", 0.75)

    def never(self):
        raise AssertionError("the dialog opened")

    monkeypatch.setattr(ConvertToIndexedDialog, "exec_", never)
    steps = len(window.document.history.undo_items())
    shown = _record_information(monkeypatch)

    window.convert_to_indexed()

    assert len(shown) == 1
    assert "and 1 other layer have their own opacity" in shown[0]
    assert "100% opacity and Normal in the Layers panel" in shown[0]
    assert window.document.kind is PixelKind.RGBA8
    assert len(window.document.history.undo_items()) == steps
    # The action stays live, so the box can say why rather than a grey item.
    assert window._actions["palette-to-indexed"].isEnabled() is True


@pytest.mark.parametrize("route", ["menu", "exact", "nearest"])
def test_a_blend_refusal_leaves_a_live_tool_live(opened, monkeypatch, route):
    """Nothing is committed ahead of the refusal on any route in, and
    Nearest colour shows the layer advice rather than none."""
    from daubed.core.convert import MatchStrategy

    window, _ = opened
    window.convert_to_truecolour()
    _blend_the_top_layer(window)
    document = window.document
    _pending_shape(window)
    steps = len(document.history.undo_items())
    shown = _record_information(monkeypatch)

    if route == "menu":
        window.convert_to_indexed()
    else:
        strategy = MatchStrategy.CLOSEST if route == "nearest" else MatchStrategy.EXACT
        assert window.convert_to_indexed_with(
            document.former_palette, strategy=strategy
        ) is False

    assert len(shown) == 1 and "Layers panel" in shown[0]
    assert window.canvas.tool_is_live
    assert document.kind is PixelKind.RGBA8
    assert len(document.history.undo_items()) == steps


def _offer_a_truecolour_paste(window, monkeypatch, *, accept):
    """Put an off-palette block on the native clipboard and answer the
    truecolour offer with `accept`."""
    from daubed.core.clipboard import PixelBlock
    from daubed.core.geometry import Point
    from daubed.ui import main_window

    block = PixelBlock(
        pixels=np.full((2, 2, 4), (7, 7, 7, 255), dtype=np.uint8),
        kind=PixelKind.RGBA8,
        origin=Point(0, 0),
    )
    window._clipboard.put(block)
    monkeypatch.setattr(window, "_prefer_native_clipboard", lambda: True)
    monkeypatch.setattr(
        main_window.MainWindow,
        "_offer_truecolour_paste",
        lambda self, refusal: accept,
    )


def test_accepting_a_paste_conversion_lands_the_floating_piece_first(
    opened, monkeypatch
):
    window, _ = opened
    window.document.layers[0].pixels[3, 3] = PAINT_INDEX
    _float_a_piece(window)
    steps = len(window.document.history.undo_items())
    _offer_a_truecolour_paste(window, monkeypatch, accept=True)

    assert window.paste() is True

    assert window.document.kind is PixelKind.RGBA8
    # The landed piece, then the conversion; the paste itself now floats.
    assert len(window.document.history.undo_items()) == steps + 2
    assert tuple(window.document.layers[0].pixels[3, 4]) == (0, 255, 0, 255)


def test_declining_a_paste_conversion_leaves_the_piece_floating(
    opened, monkeypatch
):
    window, _ = opened
    _float_a_piece(window)
    steps = len(window.document.history.undo_items())
    _offer_a_truecolour_paste(window, monkeypatch, accept=False)

    assert window.paste() is False

    assert window.canvas.tool_is_live
    assert window.document.kind is PixelKind.INDEX8
    assert len(window.document.history.undo_items()) == steps


def test_flatten_lands_a_pending_shape_first(opened):
    window, _ = opened
    window.add_layer()
    _pending_shape(window)
    steps = len(window.document.history.undo_items())

    window.flatten_image()

    assert not window.canvas.tool_is_live
    assert len(window.document.layers) == 1
    assert len(window.document.history.undo_items()) == steps + 2
    pixels = window.document.layers[0].pixels
    assert pixels[1, 1] == PAINT_INDEX
    assert pixels[2, 2] == 3


def test_flatten_records_a_live_gradient_as_its_own_step(opened):
    """Two undo steps, the flatten then the gradient, rather than a gradient
    baked into the flattened layer. Revert: drop `flatten_image`'s
    `commit_tool` call."""
    window, _ = opened
    window.add_layer()
    stack = [layer.pixels.copy() for layer in window.document.layers]
    _live_gradient(window)
    active = window.document.active_index
    graded = window.document.layers[active].pixels.copy()
    assert not np.array_equal(graded, stack[active])
    steps = len(window.document.history.undo_items())

    window.flatten_image()

    assert not window.canvas.tool_is_live
    assert len(window.document.history.undo_items()) == steps + 2
    window.undo()
    assert len(window.document.layers) == 2
    np.testing.assert_array_equal(window.document.layers[active].pixels, graded)
    window.undo()
    np.testing.assert_array_equal(window.document.layers[active].pixels, stack[active])


# Duplicate, Delete and Merge Down copy, remove or replace the layer a live
# tool latched, from the Layers menu and from the Layers panel's own buttons.
# The panel has no canvas, so it asks the window to land the tool.

LAYER_OPS = {
    ("menu", "duplicate"): lambda window: window.duplicate_layer(),
    ("menu", "delete"): lambda window: window.delete_layer(),
    ("menu", "merge"): lambda window: window.merge_layer_down(),
    ("panel", "duplicate"): lambda window: window.layers_panel.duplicate_layer(),
    ("panel", "delete"): lambda window: window.layers_panel.delete_layer(),
    ("panel", "merge"): lambda window: window.layers_panel.merge_down(),
    ("menu", "merge-selected"): lambda window: window.merge_selected_layers(),
    # The button slot, not `merge_selected`: the slot is what tells the window.
    ("panel", "merge-selected"): lambda window: window.layers_panel.merge_button_clicked(),
}

each_route = pytest.mark.parametrize("route", ["menu", "panel"])
each_layer_op = pytest.mark.parametrize("op", ["duplicate", "delete", "merge"])


@each_route
@each_layer_op
def test_a_layer_op_lands_a_pending_shape_first(opened, route, op):
    """The shape goes where the operation puts its layer: into the merged
    layer, into the original and its copy, or out with the deleted layer and
    back with one undo."""
    window, _ = opened
    window.add_layer()
    _pending_shape(window)
    steps = len(window.document.history.undo_items())

    LAYER_OPS[route, op](window)

    assert not window.canvas.tool_is_live
    assert len(window.document.history.undo_items()) == steps + 2
    layers = window.document.layers
    if op == "duplicate":
        assert len(layers) == 3
        holders = [layers[1], layers[2]]
    elif op == "merge":
        assert len(layers) == 1
        holders = [layers[0]]
    else:
        assert len(layers) == 1
        window.undo()
        layers = window.document.layers
        assert len(layers) == 2
        holders = [layers[1]]
    for layer in holders:
        assert layer.pixels[1, 1] == PAINT_INDEX
        assert layer.pixels[2, 2] == 3


@each_route
@each_layer_op
def test_a_layer_op_records_a_live_gradient_as_its_own_step(opened, route, op):
    """Two undo steps, the operation then the gradient, rather than a gradient
    baked into the layer the operation snapshots. Revert: drop the window
    method's `commit_tool` call, or the `commit_requested` connection."""
    window, _ = opened
    window.add_layer()
    stack = [layer.pixels.copy() for layer in window.document.layers]
    _live_gradient(window)
    active = window.document.active_index
    graded = window.document.layers[active].pixels.copy()
    assert not np.array_equal(graded, stack[active])
    steps = len(window.document.history.undo_items())

    LAYER_OPS[route, op](window)

    assert not window.canvas.tool_is_live
    assert len(window.document.history.undo_items()) == steps + 2
    window.undo()
    assert len(window.document.layers) == 2
    np.testing.assert_array_equal(window.document.layers[active].pixels, graded)
    window.undo()
    for layer, before in zip(window.document.layers, stack):
        np.testing.assert_array_equal(layer.pixels, before)


@each_route
def test_a_refused_merge_leaves_a_live_tool_live_and_records_nothing(
    opened, monkeypatch, route
):
    """The refusal is found before anything is committed, so a merge that
    records nothing does not land the shape as a step of its own. Revert:
    commit ahead of the refusal check."""
    from daubed.core.history import commands
    from daubed.core.layer import BlendMode

    window, _ = opened
    window.convert_to_truecolour()
    window.add_layer()
    window.add_layer()
    document = window.document
    assert document.active_index == 2
    commands.set_layer_field(document, 2, "blend_mode", BlendMode.MULTIPLY)
    _pending_shape(window)
    steps = len(document.history.undo_items())
    shown = _record_information(monkeypatch)

    LAYER_OPS[route, "merge"](window)

    assert len(shown) == 1 and "not associative" in shown[0]
    assert window.canvas.tool_is_live
    assert len(document.layers) == 3
    assert len(document.history.undo_items()) == steps


def _select_members(window, *indices):
    """The bottom member active, since a shape latches the active layer."""
    from tests.test_layer_multi_select_menu import ctrl_select

    window.layers_panel.select_layer(indices[0])
    ctrl_select(window, *indices[1:])
    assert window.layers_panel.selected_indices() == list(indices)


@each_route
def test_a_merge_selected_refused_up_front_leaves_a_live_tool_live(
    opened, monkeypatch, route
):
    """Layer 1 overlaps the background beneath it before anything is drawn,
    so the refusal comes before the tool lands. Revert: commit ahead of the
    panel's first `merge_refusal` call."""
    window, _ = opened
    window.add_layer()
    window.add_layer()
    document = window.document
    document.layers[1].pixels[0, 0] = 3
    document.layers[1].touch()
    _select_members(window, 0, 2)
    _pending_shape(window)
    steps = len(document.history.undo_items())
    shown = _record_information(monkeypatch)

    LAYER_OPS[route, "merge-selected"](window)

    assert len(shown) == 1 and "overlaps" in shown[0]
    assert window.canvas.tool_is_live
    assert len(document.layers) == 3
    assert len(document.history.undo_items()) == steps


@each_route
def test_a_shape_that_creates_an_overlap_lands_and_the_merge_refuses(
    opened, monkeypatch, route
):
    """Nothing overlaps until the pending shape lands on member 1 under
    between layer 2's pixel, so only the command's own check can see it.
    Revert either the panel's `MergeRefused` catch (uncaught) or the
    command's own `merge_refusal` call (the merge goes through)."""
    window, _ = opened
    for _ in range(3):
        window.add_layer()
    document = window.document
    document.layers[2].pixels[2, 2] = 3
    document.layers[2].touch()
    _select_members(window, 1, 3)
    _pending_shape(window)
    before = list(document.layers)
    steps = len(document.history.undo_items())
    shown = _record_information(monkeypatch)

    LAYER_OPS[route, "merge-selected"](window)

    assert len(shown) == 1 and "overlaps" in shown[0]
    assert not window.canvas.tool_is_live
    assert len(document.history.undo_items()) == steps + 1
    assert all(a is b for a, b in zip(document.layers, before, strict=True))
    assert document.layers[1].pixels[1, 1] == PAINT_INDEX


@each_route
def test_a_shape_that_makes_merge_down_round_visibly_lands_and_the_merge_refuses(
    opened, monkeypatch, route
):
    """Layer 1 is empty at half opacity until the shape lands, so the pair
    merges exactly and the query accepts. Once it lands, the merged green is
    half a step off and the Color Dodge layer above magnifies it. Revert the
    `MergeRefused` catch in the caller the route drives (uncaught)."""
    from daubed.core.history import commands
    from daubed.core.layer import BlendMode

    window, _ = opened
    window.convert_to_truecolour()
    window.add_layer()
    window.add_layer()
    document = window.document
    commands.set_layer_field(document, 1, "opacity", 0.5)
    commands.set_layer_field(document, 2, "blend_mode", BlendMode.COLOR_DODGE)
    document.layers[2].pixels[:] = (0, 250, 0, 255)
    document.layers[2].touch()
    window.layers_panel.select_layer(1)
    window.colours_panel.set_primary((0, 5, 0, 255))
    window.colours_panel.set_secondary((0, 5, 0, 255))
    assert document.merge_down_refusal(1) is None
    window.select_tool("shapes")
    window.canvas.tool.set_option("shape", "rectangle")
    window.canvas.tool.set_option("style", "filled_outline")
    stroke(window, [(1, 1), (4, 3)])
    assert window.canvas.tool_is_live
    before = list(document.layers)
    steps = len(document.history.undo_items())
    shown = _record_information(monkeypatch)

    LAYER_OPS[route, "merge"](window)

    assert len(shown) == 1 and "magnifies the small rounding" in shown[0]
    from PyQt5.QtWidgets import QApplication

    assert QApplication.overrideCursor() is None
    assert not window.canvas.tool_is_live
    assert len(document.history.undo_items()) == steps + 1
    assert all(a is b for a, b in zip(document.layers, before, strict=True))
    assert tuple(document.layers[1].pixels[2, 2]) == (0, 5, 0, 255)


@each_route
def test_deleting_a_layer_leaves_a_resting_selection_frame_alone(opened, route):
    """Select Bounds is live with nothing dragged, so the delete commits it
    too. A frame that has not moved has nothing to record."""
    window, _ = opened
    window.add_layer()
    _select_region(window)
    window.select_tool("bounds")
    assert window.canvas.tool_is_live
    bounds = window.document.selection.bounds
    steps = len(window.document.history.undo_items())

    LAYER_OPS[route, "delete"](window)

    assert len(window.document.layers) == 1
    assert len(window.document.history.undo_items()) == steps + 1
    assert window.document.history.undo_description == "Delete Layer"
    assert window.document.selection.bounds == bounds


# ----------------------------------------------------------------------
# Convert to Indexed with no remembered palette
# ----------------------------------------------------------------------

#: Three opaque colours and an erased pixel, which is how a foreign PNG, ORA
#: or WebP arrives: truecolour, with no palette behind it.
FOREIGN = [(200, 10, 10, 255), (10, 200, 10, 255), (10, 10, 200, 255), (5, 6, 7, 0)]


@pytest.fixture
def foreign(window, tmp_path):
    pixels = np.zeros((SIZE.h, SIZE.w, 4), dtype=np.uint8)
    for column in range(SIZE.w):
        pixels[:, column] = FOREIGN[column % len(FOREIGN)]
    path = tmp_path / "foreign.png"
    png_doc.save(
        Document(
            size=SIZE,
            kind=PixelKind.RGBA8,
            layers=[Layer(pixels=pixels, name="Background")],
        ),
        path,
    )
    assert window.load_path(path)
    assert window.document.kind is PixelKind.RGBA8
    assert window.document.former_palette is None
    return window


def test_convert_to_indexed_is_offered_on_a_document_with_no_palette_behind_it(
    foreign,
):
    """Save Back as Indexed stays greyed: it means "the palette I came from",
    and there is none."""
    window = foreign
    assert window._actions["palette-to-indexed"].isEnabled() is True
    assert window._actions["palette-to-rgba"].isEnabled() is False
    assert window._actions["palette-save-as-indexed"].isEnabled() is False


def test_converting_onto_the_images_own_colours_is_exact_and_undoable(foreign):
    from daubed.core import convert

    window = foreign
    before = window.document.layers[0].pixels.copy()
    palette = convert.palette_from_colours(window.document)
    steps = len(window.document.history.undo_items())

    assert window.convert_to_indexed_with(palette) is True

    document = window.document
    assert document.kind is PixelKind.INDEX8
    assert document.palette is palette
    assert len(document.history.undo_items()) == steps + 1
    visible = before[:, :, 3] != 0
    np.testing.assert_array_equal(
        palette.lut_straight[document.layers[0].pixels][visible], before[visible]
    )
    assert (document.layers[0].pixels[~visible] == palette.transparent_index).all()

    window.undo()
    assert window.document.kind is PixelKind.RGBA8
    np.testing.assert_array_equal(window.document.layers[0].pixels, before)


def test_a_palette_missing_a_colour_refuses_with_a_box_and_records_nothing(
    foreign, monkeypatch
):
    window = foreign
    entries = np.array([(0, 0, 0, 0), FOREIGN[0], FOREIGN[1]], dtype=np.uint8)
    palette = Palette(entries=entries, trns_length=1)
    steps = len(window.document.history.undo_items())
    shown = _record_information(monkeypatch)

    assert window.convert_to_indexed_with(palette) is False

    assert shown and "no exact entry" in shown[0]
    assert window.document.kind is PixelKind.RGBA8
    assert len(window.document.history.undo_items()) == steps


def _answer_convert_dialog(monkeypatch, answer, *, pick=None):
    """Patch the dialog's `exec_` to answer `answer`, after `pick(dialog)`."""
    from daubed.ui.palette_dialogs import ConvertToIndexedDialog

    seen = []

    def run(self):
        seen.append(self)
        if pick is not None:
            pick(self)
        return answer

    monkeypatch.setattr(ConvertToIndexedDialog, "exec_", run)
    return seen


def test_convert_to_indexed_asks_where_the_palette_comes_from(foreign, monkeypatch):
    window = foreign
    seen = _answer_convert_dialog(monkeypatch, QDialog.Accepted)

    window.convert_to_indexed()

    assert len(seen) == 1
    assert window.document.kind is PixelKind.INDEX8
    assert len(window.document.palette) == 4


def test_a_remembered_palette_converts_back_with_no_dialog(opened, monkeypatch):
    window, _ = opened
    palette = window.document.palette
    window.convert_to_truecolour()
    seen = _answer_convert_dialog(monkeypatch, QDialog.Accepted)

    window.convert_to_indexed()

    assert seen == []
    assert window.document.palette is palette


def test_a_cancelled_palette_dialog_leaves_a_live_tool_live(foreign, monkeypatch):
    """The commit comes after the dialog, so backing out of it lands nothing."""
    window = foreign
    _float_a_piece(window)
    steps = len(window.document.history.undo_items())
    _answer_convert_dialog(monkeypatch, QDialog.Rejected)

    window.convert_to_indexed()

    assert window.canvas.tool_is_live
    assert window.document.kind is PixelKind.RGBA8
    assert len(window.document.history.undo_items()) == steps


def test_an_accepted_palette_dialog_lands_a_floating_piece_then_converts(
    foreign, monkeypatch
):
    window = foreign
    _float_a_piece(window)
    steps = len(window.document.history.undo_items())
    _answer_convert_dialog(monkeypatch, QDialog.Accepted)

    window.convert_to_indexed()

    assert not window.canvas.tool_is_live
    assert window.document.kind is PixelKind.INDEX8
    assert len(window.document.history.undo_items()) == steps + 2


def test_a_webp_converts_through_each_palette_source_and_undoes(
    window, tmp_path, monkeypatch
):
    """A truecolour file Pillow wrote, not this program: its own colours and
    another open image's palette each convert as one undo step, and a JASC
    palette missing one of the image's colours greys OK. Revert: take the
    own colours in `convert_to_indexed`, whatever the dialog chose."""
    from PIL import Image
    from PyQt5.QtWidgets import QDialogButtonBox

    from daubed.core import convert
    from daubed.ui import palette_dialogs

    pixels = np.zeros((SIZE.h, SIZE.w, 4), dtype=np.uint8)
    for column in range(SIZE.w):
        pixels[:, column] = FOREIGN[column % len(FOREIGN)]
    webp = tmp_path / "foreign.webp"
    Image.fromarray(pixels, "RGBA").save(webp, "WEBP", lossless=True, exact=True)
    held = Palette(
        entries=np.array([(1, 2, 3, 255), (0, 0, 0, 0), *FOREIGN[:3]], dtype=np.uint8),
        trns_length=2,
    )
    indexed = tmp_path / "held.png"
    png_doc.save(
        Document(
            size=SIZE,
            kind=PixelKind.INDEX8,
            layers=[Layer(pixels=np.zeros((SIZE.h, SIZE.w), np.uint8), name="L")],
            palette=held,
        ),
        indexed,
    )
    assert window.load_path(indexed)
    open_palette = window.document.palette
    assert window.load_path(webp)
    document = window.document
    assert document.kind is PixelKind.RGBA8 and document.former_palette is None
    before = document.layers[0].pixels.copy()
    steps = len(document.history.undo_items())

    _answer_convert_dialog(
        monkeypatch, QDialog.Accepted, pick=lambda d: d._own_radio.setChecked(True)
    )
    window.convert_to_indexed()
    assert document.kind is PixelKind.INDEX8
    assert document.palette == convert.palette_from_colours(
        Document(size=SIZE, kind=PixelKind.RGBA8, layers=[Layer(pixels=before)])
    )
    assert len(document.history.undo_items()) == steps + 1
    window.undo()
    assert document.kind is PixelKind.RGBA8
    np.testing.assert_array_equal(document.layers[0].pixels, before)

    _answer_convert_dialog(
        monkeypatch, QDialog.Accepted, pick=lambda d: d._from_open_radio.setChecked(True)
    )
    window.convert_to_indexed()
    assert document.kind is PixelKind.INDEX8
    assert document.palette is open_palette
    window.undo()
    assert document.kind is PixelKind.RGBA8

    jasc = tmp_path / "missing-blue.pal"
    jasc.write_text(
        "JASC-PAL\n0100\n2\n" + "".join(f"{r} {g} {b}\n" for r, g, b, _a in FOREIGN[:2])
    )
    monkeypatch.setattr(
        palette_dialogs.QFileDialog, "getOpenFileName", lambda *a, **k: (str(jasc), "")
    )
    refused = []

    def browse(dialog):
        dialog._browse_for_palette()
        refused.append(not dialog._buttons.button(QDialogButtonBox.Ok).isEnabled())

    _answer_convert_dialog(monkeypatch, QDialog.Rejected, pick=browse)
    window.convert_to_indexed()
    assert refused == [True]
    assert document.kind is PixelKind.RGBA8
    assert len(document.history.undo_items()) == steps
    np.testing.assert_array_equal(document.layers[0].pixels, before)


# ----------------------------------------------------------------------
# Convert to Indexed by nearest colour
# ----------------------------------------------------------------------


def _primaries() -> Palette:
    """Red, green, blue, then the transparent entry at 3 rather than 0."""
    entries = np.array(
        [(255, 0, 0, 255), (0, 255, 0, 255), (0, 0, 255, 255), (0, 0, 0, 0)],
        dtype=np.uint8,
    )
    return Palette(entries=entries, trns_length=4)


def _full_opaque_palette() -> Palette:
    """A PLAYPAL's shape: 256 distinct opaque entries, none transparent."""
    entries = np.zeros((256, 4), dtype=np.uint8)
    entries[:, 0] = np.arange(256)
    entries[:, 1] = 90
    entries[:, 3] = 255
    return Palette(entries=entries)


def _soften_one_pixel(document):
    from daubed.core.history import commands

    before = document.layers[0].clone_content()
    document.layers[0].pixels[0, 0] = (200, 10, 10, 128)
    commands.record_snapshot(document, before, 0, description="Pencil")


def test_nearest_colour_converts_in_one_step_and_undo_restores_truecolour(
    foreign, monkeypatch
):
    from daubed.core.convert import MatchStrategy

    shown = _record_information(monkeypatch)
    window = foreign
    document = window.document
    before = document.layers[0].pixels.copy()
    steps = len(document.history.undo_items())

    assert window.convert_to_indexed_with(_primaries(), strategy=MatchStrategy.CLOSEST)

    assert shown == []
    assert document.kind is PixelKind.INDEX8
    assert len(document.history.undo_items()) == steps + 1
    assert document.history.undo_description == "Convert to Indexed"
    np.testing.assert_array_equal(document.layers[0].pixels[0, :4], [0, 1, 2, 3])
    assert window.status_message == "36 pixels moved to their nearest palette entry."

    window.undo()
    assert document.kind is PixelKind.RGBA8
    np.testing.assert_array_equal(document.layers[0].pixels, before)


def test_a_soft_pixel_refuses_nearest_with_a_box_and_leaves_a_live_tool_live(
    foreign, monkeypatch
):
    """Found before the commit, so the floating piece is not landed as a step
    of its own, and the box names Alpha Threshold rather than repeating the
    exact path's advice."""
    from daubed.core.convert import MatchStrategy

    window = foreign
    _soften_one_pixel(window.document)
    _float_a_piece(window)
    steps = len(window.document.history.undo_items())
    shown = _record_information(monkeypatch)

    converted = window.convert_to_indexed_with(_primaries(), strategy=MatchStrategy.CLOSEST)

    assert converted is False
    assert len(shown) == 1
    assert "Alpha Threshold" in shown[0]
    assert "Recolour those pixels" not in shown[0]
    assert window.canvas.tool_is_live
    assert window.document.kind is PixelKind.RGBA8
    assert len(window.document.history.undo_items()) == steps


def test_nearest_lands_a_floating_piece_first_as_its_own_step(foreign, monkeypatch):
    from daubed.core.convert import MatchStrategy

    shown = _record_information(monkeypatch)
    window = foreign
    _float_a_piece(window)
    steps = len(window.document.history.undo_items())

    assert window.convert_to_indexed_with(_primaries(), strategy=MatchStrategy.CLOSEST)

    assert shown == []
    assert not window.canvas.tool_is_live
    assert window.document.kind is PixelKind.INDEX8
    assert len(window.document.history.undo_items()) == steps + 2


@pytest.mark.parametrize("method", ["floyd-steinberg", "atkinson"])
def test_error_diffusion_runs_behind_the_progress_dialog(
    foreign, monkeypatch, progress_dialog, method
):
    from daubed.core.convert import MatchStrategy

    window = foreign

    assert window.convert_to_indexed_with(
        _primaries(), strategy=MatchStrategy.CLOSEST, method=method, dither=80
    )

    assert progress_dialog.opened == [(window, "Convert to Indexed")]
    assert progress_dialog.progress.calls
    assert window._operation_running is False


def test_ordered_and_undithered_open_no_progress_dialog(foreign, progress_dialog):
    from daubed.core.convert import MatchStrategy

    window = foreign

    assert window.convert_to_indexed_with(
        _primaries(), strategy=MatchStrategy.CLOSEST, method="ordered", dither=100
    )

    assert progress_dialog.opened == []


def test_a_cancelled_error_diffusion_records_nothing(foreign, progress_dialog):
    from daubed.core.convert import MatchStrategy
    from daubed.core.progress import CancelAfter

    window = foreign
    document = window.document
    before = document.layers[0].pixels.copy()
    steps = len(document.history.undo_items())
    progress_dialog.progress = CancelAfter(2)

    converted = window.convert_to_indexed_with(
        _primaries(), strategy=MatchStrategy.CLOSEST, method="floyd-steinberg", dither=100
    )

    assert converted is False
    assert document.kind is PixelKind.RGBA8
    assert len(document.history.undo_items()) == steps
    np.testing.assert_array_equal(document.layers[0].pixels, before)
    assert window._operation_running is False


@pytest.mark.parametrize("hole", [247, 9])
def test_the_hole_follows_the_doom_picture_transparent_index(
    foreign, monkeypatch, tmp_path, hole
):
    """A full palette with no transparent entry: the clear column lands on the
    Settings index, made alpha 0, and the status bar names it."""
    from PyQt5.QtCore import QSettings

    from daubed.core.convert import MatchStrategy
    from daubed.ui.settings import WindowSettings

    shown = _record_information(monkeypatch)
    window = foreign
    backend = QSettings(str(tmp_path / "config.ini"), QSettings.IniFormat)
    monkeypatch.setattr(window, "_settings", WindowSettings(backend))
    window.set_doom_picture_transparent_index(hole)
    palette = _full_opaque_palette()

    assert window.convert_to_indexed_with(palette, strategy=MatchStrategy.CLOSEST)

    assert shown == []
    document = window.document
    assert document.palette.transparent_indices == (hole,)
    assert (document.layers[0].pixels[:, 3] == hole).all()
    assert (document.layers[0].pixels[:, :3] != hole).all()
    assert f"Index {hole} became transparent" in window.status_message


def test_the_dialog_gets_the_hole_index_and_its_match_reaches_the_conversion(
    foreign, monkeypatch
):
    """Nearest colour picked in the dialog converts by nearest colour: the
    palette here holds none of the image's colours, so Exact would refuse."""
    window = foreign
    _record_information(monkeypatch)

    def pick(dialog):
        dialog._file_palettes = (_primaries(),)
        dialog._from_file_radio.setChecked(True)
        dialog._nearest_radio.setChecked(True)

    seen = _answer_convert_dialog(monkeypatch, QDialog.Accepted, pick=pick)

    window.convert_to_indexed()

    assert seen[0]._hole_index == window.doom_picture_transparent_index
    assert window.document.kind is PixelKind.INDEX8
    np.testing.assert_array_equal(window.document.layers[0].pixels[0, :4], [0, 1, 2, 3])


def test_the_primary_colour_is_only_offered_where_it_does_anything(opened):
    """On an indexed document the pencil paints the selected palette entry, so
    a primary colour would be a control with nothing downstream of it."""
    window, _ = opened
    assert window._actions["palette-primary"].isEnabled() is False
    assert window.colours_panel.primary.isEnabled() is False

    window.convert_to_truecolour()
    assert window._actions["palette-primary"].isEnabled() is True
    assert window.colours_panel.primary.isEnabled() is True


def test_double_clicking_a_swatch_edits_that_swatch_precisely(opened):
    """A double-click shows the Colour Wheel dock on whichever swatch was
    actually double-clicked, not whichever was already active, so the dock's
    next edit lands on that swatch."""
    window, _ = opened
    window.convert_to_truecolour()
    panel, dock = window.colours_panel, window.colour_wheel_dock

    panel.set_active_slot(1)
    panel.primary.activated.emit()
    assert panel.active_slot == 0
    assert not dock.isHidden()
    dock.hex_edit.setText("090909FF")
    dock.hex_edit.editingFinished.emit()
    assert panel.primary_color == (9, 9, 9, 255)

    dock.hide()
    panel.secondary.activated.emit()
    assert panel.active_slot == 1
    assert not dock.isHidden()
    dock.hex_edit.setText("050505FF")
    dock.hex_edit.editingFinished.emit()
    assert panel.secondary_color == (5, 5, 5, 255)
    assert panel.primary_color == (9, 9, 9, 255)


def test_a_truecolour_stroke_paints_the_primary_colour(opened):
    window, _ = opened
    window.convert_to_truecolour()
    # The Colours panel, not the Palette panel: the drawing colour moved there
    # when that dock arrived, which is what the Palette panel's swatch was
    # always a stand-in for.
    window.colours_panel.set_primary((10, 20, 30, 255))
    stroke(window, [(3, 3)])
    np.testing.assert_array_equal(
        window.document.layers[0].pixels[3, 3], [10, 20, 30, 255]
    )


def test_the_selected_index_survives_a_recolour(opened, monkeypatch):
    """The panel is rebuilt from the model after an edit, and a rebuild that
    reset the selection would move the colour under the user's hand."""
    window, _ = opened
    window.palette_panel.strip.set_selected(3)
    monkeypatch.setattr(
        window, "_ask_for_colour", lambda current, title: (9, 9, 9, 255)
    )
    window.recolour_palette_entry()
    assert window.palette_panel.selected_index == 3


# ----------------------------------------------------------------------
# The History panel, driving the window
# ----------------------------------------------------------------------


def _visibility_edits(window, count):
    for _ in range(count):
        window.toggle_layer_visibility()


def test_the_history_panel_follows_a_stroke(opened):
    """The panel refreshes wherever the Edit menu's labels do, because the two
    are the same information read from the same stack."""
    window, _ = opened
    assert window.history_panel.list.count() == 1  # the base row alone
    stroke(window, [(1, 1), (3, 1)])
    assert window.history_panel.list.count() == 2
    assert window.history_panel.list.item(1).text() == "Pencil"
    assert window.history_panel.position == 1


def test_clicking_back_in_the_panel_rewinds_the_document(opened):
    window, _ = opened
    before = window.document.layers[0].pixels.copy()
    stroke(window, [(1, 1), (3, 1)])
    stroke(window, [(1, 3), (3, 3)])
    assert window.history_panel.position == 2

    window.history_panel.list.setCurrentRow(0)
    np.testing.assert_array_equal(window.document.layers[0].pixels, before)
    assert window.history_panel.position == 0


def test_clicking_forward_in_the_panel_replays(opened):
    window, _ = opened
    stroke(window, [(1, 1), (3, 1)])
    stroke(window, [(1, 3), (3, 3)])
    after = window.document.layers[0].pixels.copy()
    window.rewind_to(0)

    window.history_panel.list.setCurrentRow(2)
    np.testing.assert_array_equal(window.document.layers[0].pixels, after)
    assert window.history_panel.position == 2


def test_a_rewind_refreshes_the_rest_of_the_window_not_just_the_pixels(opened):
    """**The control this whole arrangement exists for.** A rewind that called
    `history.undo` directly would move the pixels and leave the Layers panel,
    the Edit menu and the title marker describing a document that no longer
    exists. Composing the window's own undo is what keeps them together.
    """
    window, _ = opened
    window.add_layer()
    window.add_layer()
    assert len(window.document.layers) == 3
    assert window.layers_panel.list.count() == 3

    window.rewind_to(0)
    assert len(window.document.layers) == 1
    assert window.layers_panel.list.count() == 1
    assert window._actions["edit-undo"].isEnabled() is False
    assert window._actions["edit-redo"].text() == "&Redo Add Layer"
    assert not window.windowTitle().startswith("*")


def test_rewinding_past_either_end_stops_rather_than_looping(opened):
    window, _ = opened
    _visibility_edits(window, 2)
    window.rewind_to(99)
    assert window.history_panel.position == 2
    window.rewind_to(-5)
    assert window.history_panel.position == 0


def test_rewinding_with_nothing_open_is_inert(window):
    window.rewind_to(3)
    assert window.document is None


# ----------------------------------------------------------------------
# The selection-bounds frame, which is window-level chrome
# ----------------------------------------------------------------------


def _select_region(window):
    from daubed.core.geometry import Rect
    from daubed.core.history import commands
    from daubed.core.selection import Selection

    commands.set_selection(window.document, Selection.from_rect(Rect(2, 2, 3, 3)))
    window._after_selection_change()


def test_picking_the_bounds_tool_raises_the_frame_with_no_press(opened):
    """The window puts the frame up on tool selection, the same way it puts the
    sprite-offset crosshair up, and it has to, because arrow-key nudging is
    dispatched only while a tool is live."""
    window, _ = opened
    _select_region(window)
    window.select_tool("bounds")
    assert window.canvas.transform_frame is not None
    assert window.canvas.tool_is_live


def test_leaving_the_bounds_tool_takes_the_frame_down(opened):
    """Otherwise the next tool owns the canvas with the previous one's frame
    still drawn over it."""
    window, _ = opened
    _select_region(window)
    window.select_tool("bounds")
    window.select_tool("pencil")
    assert window.canvas.transform_frame is None


def test_switching_tools_mid_drag_lands_the_move_rather_than_losing_it(opened):
    """Two paths reach the frame's teardown and their order decides whether a
    drag in flight survives: the canvas commits an outgoing tool *before* it
    installs the incoming one, and `_sync_bounds_frame` stands the tool down
    afterwards. If those ran the other way the move would vanish with no
    history item able to bring it back."""
    window, _ = opened
    _select_region(window)
    window.select_tool("bounds")
    steps = len(window.document.history.undo_items())

    context = window.canvas.tool_context()
    tool = window.canvas.tool
    window.canvas._stroking = True
    tool.on_press(context, 3, 3)
    tool.on_move(context, 5, 4)
    window.select_tool("pencil")

    assert window.canvas.transform_frame is None
    assert window.document.selection.bounds.x == 4
    assert len(window.document.history.undo_items()) == steps + 1


def test_the_frame_follows_a_selection_that_changed_underneath_it(opened):
    """An undo, a Select All or a Deselect all move the selection without the
    tool being touched, and the frame is a view of the selection."""
    window, _ = opened
    _select_region(window)
    window.select_tool("bounds")
    window.deselect()
    assert window.canvas.transform_frame is None
    assert not window.canvas.tool_is_live


def test_nudging_the_bounds_tool_records_one_step_and_moves_no_pixels(opened):
    window, _ = opened
    _select_region(window)
    window.select_tool("bounds")
    before = window.document.layers[0].pixels.copy()
    steps = len(window.document.history.undo_items())

    assert window.canvas.nudge_tool(1, 1) is True
    window.canvas.commit_tool()

    assert window.document.selection.bounds.x == 3
    assert len(window.document.history.undo_items()) == steps + 1
    np.testing.assert_array_equal(window.document.layers[0].pixels, before)


def _bounds_frame_at(window, qapp, scale):
    """The bounds tool on `_select_region`'s square at `scale`, and a function
    sending one canvas mouse event at an exact image position."""
    from PyQt5.QtCore import QEvent, QPointF

    from daubed.ui.canvas_widget import ZOOM_STEPS

    _select_region(window)
    window.select_tool("bounds")
    canvas = window.canvas
    canvas.set_zoom_index(ZOOM_STEPS.index(scale))
    canvas.center_on_image()
    qapp.processEvents()

    def send(kind, x, y, button=Qt.NoButton):
        at = QPointF(canvas.mapFromScene(QPointF(x, y)))
        held = Qt.NoButton if kind == QEvent.MouseButtonRelease else button
        handler = {
            QEvent.MouseButtonPress: canvas.mousePressEvent,
            QEvent.MouseMove: canvas.mouseMoveEvent,
            QEvent.MouseButtonRelease: canvas.mouseReleaseEvent,
        }[kind]
        handler(QMouseEvent(kind, at, button, held, Qt.NoModifier))

    return canvas, send


@pytest.mark.parametrize("scale", [32.0, 64.0])
def test_a_canvas_drag_from_the_rotation_grip_turns_the_frame_at_deep_zoom(
    opened, qapp, scale
):
    """Through the canvas's own mouse handlers, from where the grip is drawn
    (16 screen px past the top edge), so the view's mapping is in the loop."""
    from PyQt5.QtCore import QEvent

    from daubed.core.transform import ROTATION_STALK_PX, rotation_handle

    window, _ = opened
    canvas, send = _bounds_frame_at(window, qapp, scale)
    tool = canvas.tool
    grip = rotation_handle(tool._frame(), ROTATION_STALK_PX / scale)

    send(QEvent.MouseButtonPress, grip.x, grip.y, Qt.LeftButton)
    assert tool._gesture.grip is not None, "the press did not take the grip"
    send(QEvent.MouseMove, grip.x + 1.5, grip.y + 0.5, Qt.LeftButton)
    send(QEvent.MouseButtonRelease, grip.x + 1.5, grip.y + 0.5, Qt.LeftButton)

    assert tool._gesture.transform.angle != pytest.approx(0.0, abs=1e-6)


@pytest.mark.parametrize("scale", [32.0, 64.0])
def test_the_pointer_over_the_grip_and_the_top_handle_differs_at_deep_zoom(
    opened, qapp, scale
):
    """Hovered through the canvas: the grip shows the rotate pointer and the
    top edge's handle, a few screen pixels below it, the vertical resize."""
    from PyQt5.QtCore import QEvent

    from daubed.core.transform import ROTATION_STALK_PX, rotation_handle

    window, _ = opened
    canvas, send = _bounds_frame_at(window, qapp, scale)
    tool = canvas.tool
    frame = tool._frame()
    grip = rotation_handle(frame, ROTATION_STALK_PX / scale)
    top = dict(tool._gesture.handle_points(frame))["top"]

    send(QEvent.MouseMove, grip.x, grip.y)
    assert canvas.viewport().cursor().shape() == Qt.OpenHandCursor
    send(QEvent.MouseMove, top.x, top.y)
    assert canvas.viewport().cursor().shape() == Qt.SizeVerCursor


def test_a_corner_resize_at_deep_zoom_lands_on_the_pixel_under_the_pointer(
    opened, qapp
):
    """Two drags ending a tenth and nine tenths into the same image pixel at
    64x land the same selection: resizing snaps to whole pixels, rotation
    alone follows the sub-pixel pointer."""
    from PyQt5.QtCore import QEvent

    window, _ = opened
    landed = []
    for fraction in (0.1, 0.9):
        canvas, send = _bounds_frame_at(window, qapp, 64.0)
        corner = dict(canvas.tool._gesture.handle_points(canvas.tool._frame()))
        start = corner["bottom-right"]
        send(QEvent.MouseButtonPress, start.x, start.y, Qt.LeftButton)
        send(QEvent.MouseMove, 6 + fraction, 5 + fraction, Qt.LeftButton)
        send(QEvent.MouseButtonRelease, 6 + fraction, 5 + fraction, Qt.LeftButton)
        canvas.commit_tool()
        selection = window.document.selection
        landed.append((selection.bounds, selection.to_mask(window.document.size)))
        window.select_tool("pencil")
        window.undo()

    from daubed.core.geometry import Rect

    (bounds, mask), (other_bounds, other_mask) = landed
    assert bounds != Rect(2, 2, 3, 3), "the resize landed nothing"
    assert bounds == other_bounds
    np.testing.assert_array_equal(mask, other_mask)


def test_m_cycles_between_the_two_move_tools(opened):
    """One key for "move what is selected", with two answers: the pixels under
    the outline, or the outline over them."""
    from daubed.ui import command_registry

    window, _ = opened
    group = next(
        index
        for index, members in enumerate(command_registry.CYCLE_GROUPS)
        if "tool-bounds" in members
    )
    window.select_tool("move")
    window.cycle_tools(group)
    assert window.tools_panel.selected_tool == "bounds"
    window.cycle_tools(group)
    assert window.tools_panel.selected_tool == "move"


# ----------------------------------------------------------------------
# Palette operations: Load Palette, Recolour Entries
#
# `LoadPaletteDialog`/`RecolourEntriesDialog` are real modal QDialogs, so
# every test below patches `exec_` (and whichever value accessor it needs)
# at the class level before calling the window slot, the same way
# `test_geometry_menu.py` patches `GeometryDialog`. An unpatched one reaching
# `exec_()` under `offscreen` aborts the whole pytest process rather than
# failing the one test.
# ----------------------------------------------------------------------


def _accept_recolour(monkeypatch, changes):
    monkeypatch.setattr(RecolourEntriesDialog, "exec_", lambda self: QDialog.Accepted)
    monkeypatch.setattr(RecolourEntriesDialog, "changes", lambda self: dict(changes))


def test_recolour_palette_entries_changes_only_the_marked_entries(opened, monkeypatch):
    window, _ = opened
    window.palette_panel.strip.set_selected(1)
    window.palette_panel.strip._extend_marked_run(2)
    steps = len(window.document.history.undo_items())

    _accept_recolour(monkeypatch, {1: (9, 9, 9, 255), 2: (8, 8, 8, 255)})
    window.recolour_palette_entries()

    np.testing.assert_array_equal(window.document.palette.entries[1], [9, 9, 9, 255])
    np.testing.assert_array_equal(window.document.palette.entries[2], [8, 8, 8, 255])
    np.testing.assert_array_equal(window.document.palette.entries[3], [0, 0, 255, 255])
    assert len(window.document.history.undo_items()) == steps + 1


def test_recolour_palette_entries_is_one_history_item(opened, monkeypatch):
    window, _ = opened
    original = window.document.palette
    _accept_recolour(monkeypatch, {1: (9, 9, 9, 255)})
    window.recolour_palette_entries()
    assert window.document.palette is not original

    window.undo()
    assert window.document.palette is original


def test_recolour_palette_entries_aim_row_can_pick_from_the_image(opened, monkeypatch):
    window, _ = opened
    window.palette_panel.strip.set_selected(1)
    window.palette_panel.strip._extend_marked_run(2)
    seen = []

    def reject(dialog):
        seen.append(dialog.aim_row._picker._pick)
        return QDialog.Rejected

    monkeypatch.setattr(RecolourEntriesDialog, "exec_", reject)
    window.recolour_palette_entries()
    assert seen == [window._pick_document_colour]


def test_recolour_palette_entries_cancelled_records_nothing(opened, monkeypatch):
    window, _ = opened
    steps = len(window.document.history.undo_items())
    monkeypatch.setattr(RecolourEntriesDialog, "exec_", lambda self: QDialog.Rejected)
    window.recolour_palette_entries()
    assert len(window.document.history.undo_items()) == steps


def test_recolour_palette_entries_with_no_document_is_a_no_op(window):
    window.recolour_palette_entries()


def _write_pal(path, blocks=1, seed=1):
    """A raw `.pal`: `blocks` full 256-entry PLAYPAL-style blocks. Never a
    partial one: `palette_io._blocks_from_playpal` refuses anything that is
    not a positive multiple of 768 bytes, so a 4- or 1-entry `.pal` does not
    exist as a file this reader accepts."""
    rng = np.random.default_rng(seed)
    path.write_bytes(bytes(rng.integers(0, 256, size=blocks * 768, dtype=np.uint8)))


def _accept_palette(monkeypatch, palette):
    monkeypatch.setattr(LoadPaletteDialog, "exec_", lambda self: QDialog.Accepted)
    monkeypatch.setattr(LoadPaletteDialog, "chosen_palette", lambda self: palette)


def _forbid_palette_dialog(monkeypatch):
    """`load_palette_path` shows no dialog at all. Reaching one fails the test
    here, where an unpatched modal would abort the whole process instead."""

    def refuse(self):
        pytest.fail("load_palette_path showed LoadPaletteDialog")

    monkeypatch.setattr(LoadPaletteDialog, "exec_", refuse)


def _pick_palette_file(monkeypatch, path):
    """Answer Load Palette's file chooser with `path`."""
    from daubed.ui import main_window

    monkeypatch.setattr(
        main_window.QFileDialog, "getOpenFileName", lambda *a, **k: (str(path), "")
    )


def test_load_palette_path_swaps_the_palette_and_keeps_every_pixel(
    opened, tmp_path, monkeypatch
):
    window, _ = opened
    pal_path = tmp_path / "new.pal"
    _write_pal(pal_path)
    new_palette = palette_io.read_palettes(pal_path).palettes[0]
    _forbid_palette_dialog(monkeypatch)

    before_pixels = window.document.layers[0].pixels.copy()
    original_palette = window.document.palette

    assert window.load_palette_path(pal_path) is True

    np.testing.assert_array_equal(window.document.layers[0].pixels, before_pixels)
    assert window.document.palette == new_palette
    assert window.document.palette is not original_palette

    window.undo()
    assert window.document.palette is original_palette


def test_load_palette_path_never_shows_the_dialog_even_with_blocks_and_consequences(
    opened, tmp_path, monkeypatch
):
    """Three blocks, and a transparent index 0 that a raw `.pal` would make
    opaque: both used to put the dialog up from inside this call. The dialog
    belongs to `load_palette` now, and `block` picks directly."""
    window, _ = opened
    pal_path = tmp_path / "three.pal"
    _write_pal(pal_path, blocks=3)
    third = palette_io.read_palettes(pal_path).palettes[2]
    _forbid_palette_dialog(monkeypatch)

    assert window.load_palette_path(pal_path, block=2) is True
    assert window.document.palette == third


def test_load_palette_always_shows_the_dialog_even_for_a_plain_swap(
    opened, monkeypatch
):
    """One block, no consequences at all: the image's own file. The dialog
    used to be skipped here, which would hide the choice of what loading a
    palette means for exactly the simplest files."""
    window, path = opened
    shown = []

    def accept(self):
        shown.append(self)
        return QDialog.Accepted

    monkeypatch.setattr(LoadPaletteDialog, "exec_", accept)
    _pick_palette_file(monkeypatch, path)

    window.load_palette()

    assert len(shown) == 1


def test_load_palette_cancelled_records_nothing(opened, tmp_path, monkeypatch):
    window, _ = opened
    pal_path = tmp_path / "new.pal"
    _write_pal(pal_path)
    monkeypatch.setattr(LoadPaletteDialog, "exec_", lambda self: QDialog.Rejected)
    _pick_palette_file(monkeypatch, pal_path)
    original_palette = window.document.palette
    steps = len(window.document.history.undo_items())

    window.load_palette()

    assert window.document.palette is original_palette
    assert len(window.document.history.undo_items()) == steps


def test_load_palette_path_refuses_a_too_short_palette(opened, tmp_path, monkeypatch):
    """The fixture document paints with index 1, so a 1-entry palette cannot
    represent it. Nothing is mutated: palette, pixels and history alike.

    A `.png`'s own PLTE, not a `.pal`: a raw `.pal` is always a full 256-entry
    block (see `_write_pal`), so a genuinely short palette needs a source
    format that does not pad to 256.
    """
    window, _ = opened
    png_path = tmp_path / "short.png"
    png_path.write_bytes(
        png_fixtures.build_png(
            2, 2, 8, 3, np.zeros((2, 2), dtype=np.uint8), palette=bytes([10, 20, 30])
        )
    )
    _forbid_palette_dialog(monkeypatch)

    original_palette = window.document.palette
    before_pixels = window.document.layers[0].pixels.copy()
    steps = len(window.document.history.undo_items())

    assert window.load_palette_path(png_path) is False

    assert window.document.palette is original_palette
    np.testing.assert_array_equal(window.document.layers[0].pixels, before_pixels)
    assert len(window.document.history.undo_items()) == steps
    assert "vanish" in window.status_message


def test_a_longer_palette_promotes_the_depth_in_its_own_undo_step(
    window, tmp_path, monkeypatch
):
    """A 256-entry PLAYPAL attached to a 4-bit sprite. The save used to do the
    promotion, unrecorded, so undoing the load after a save put 16 colours
    back on a file that kept saving at 8 bits."""
    entries = np.zeros((16, 4), dtype=np.uint8)
    entries[:, 0] = np.arange(16) * 16
    entries[:, 3] = 255
    entries[5, 3] = 0
    pixels = np.full((SIZE.h, SIZE.w), 5, dtype=np.uint8)
    pixels[0, 0] = 15
    sprite = tmp_path / "sprite.png"
    png_doc.save(
        Document(
            size=SIZE,
            kind=PixelKind.INDEX8,
            layers=[Layer(pixels=pixels, name="Background")],
            palette=Palette(entries=entries, trns_length=6),
            save_bit_depth=4,
        ),
        sprite,
    )
    assert window.load_path(sprite)
    document = window.document
    assert document.save_bit_depth == 4
    original_palette = document.palette
    pal_path = tmp_path / "playpal.pal"
    _write_pal(pal_path)
    _forbid_palette_dialog(monkeypatch)

    assert window.load_palette_path(pal_path) is True
    assert document.save_bit_depth == 8
    assert "promoted to 8" in window.status_message

    out = tmp_path / "out.png"
    assert window._write_to(out) is True
    assert document.history.undo_description == "Load Palette"
    assert len(document.history.undo_items()) == 1
    assert png_doc.load(out).save_bit_depth == 8

    window.undo()
    assert document.palette is original_palette
    assert document.save_bit_depth == 4
    assert window._write_to(out) is True
    assert png_doc.load(out).save_bit_depth == 4


def test_a_4bit_sprite_with_a_playpal_attached_saves_to_tiff_without_a_traceback(
    window, tmp_path, monkeypatch
):
    """Save As `.tif` straight after the attach. TIFF's colour map holds
    exactly 2**bits entries, so a depth left at 4 under a 256-entry palette
    made its losses raise, and TGA's and PCX's described a 4-bit image."""
    from PIL import Image

    entries = np.zeros((16, 4), dtype=np.uint8)
    entries[:, 0] = np.arange(16) * 16
    entries[:, 3] = 255
    entries[5, 3] = 0
    pixels = np.full((SIZE.h, SIZE.w), 5, dtype=np.uint8)
    pixels[0, 0] = 15
    sprite = tmp_path / "sprite.png"
    png_doc.save(
        Document(
            size=SIZE,
            kind=PixelKind.INDEX8,
            layers=[Layer(pixels=pixels, name="Background")],
            palette=Palette(entries=entries, trns_length=6),
            save_bit_depth=4,
        ),
        sprite,
    )
    assert window.load_path(sprite)
    pal_path = tmp_path / "playpal.pal"
    _write_pal(pal_path)
    _forbid_palette_dialog(monkeypatch)
    assert window.load_palette_path(pal_path) is True
    asked = []

    def save_anyway(_parent, _title, text, *args, **kwargs):
        asked.append(text)
        return QMessageBox.Save

    monkeypatch.setattr(QMessageBox, "question", save_anyway)
    shown = []
    monkeypatch.setattr(QMessageBox, "critical", lambda *a, **k: shown.append(a))

    out = tmp_path / "out.tif"
    assert window._write_to(out) is True

    assert shown == []
    assert not any("4-bit" in text for text in asked)
    with Image.open(out) as reread:
        assert reread.mode == "P"
        assert len(reread.getpalette()) == 256 * 3


def test_load_palette_path_with_no_document_is_a_no_op(window, tmp_path):
    pal_path = tmp_path / "new.pal"
    _write_pal(pal_path)
    assert window.load_palette_path(pal_path) is False


def test_load_palette_path_unreadable_file_shows_a_message_and_changes_nothing(
    opened, tmp_path, monkeypatch
):
    window, _ = opened
    original_palette = window.document.palette
    monkeypatch.setattr(QMessageBox, "critical", lambda *a, **k: None)

    assert window.load_palette_path(tmp_path / "missing.pal") is False
    assert window.document.palette is original_palette


def test_a_real_paintnet_txt_load_reaches_the_picker_as_a_sensible_256_entries(
    opened, tmp_path, monkeypatch
):
    """Automated end to end: a genuine 96-colour
    Paint.NET `.txt` export, read for real and carried through the real
    `LoadPaletteDialog.chosen_palette()` (only `exec_` patched, unlike every
    `_accept_palette` test above which patches `chosen_palette` itself and so
    never runs its real implementation), lands on the document as the full
    256-entry result with the trailing 160 slots white."""
    window, _ = opened
    rng = np.random.default_rng(20)
    rows = rng.integers(1, 256, size=(96, 4), dtype=np.uint8)  # alpha never 0
    text = "\n".join(f"{a:02x}{r:02x}{g:02x}{b:02x}" for a, r, g, b in rows)
    pal_path = tmp_path / "paintnet.txt"
    pal_path.write_text(text)
    monkeypatch.setattr(LoadPaletteDialog, "exec_", lambda self: QDialog.Accepted)
    _pick_palette_file(monkeypatch, pal_path)

    window.load_palette()

    entries = window.document.palette.entries
    assert len(entries) == 256
    for i, (a, r, g, b) in enumerate(rows):
        assert tuple(int(v) for v in entries[i]) == (int(r), int(g), int(b), int(a))
    for i in range(96, 256):
        assert tuple(int(v) for v in entries[i]) == (255, 255, 255, 255)


def test_a_4bit_document_promotes_to_8_when_a_256_entry_palette_is_loaded(
    opened, tmp_path, monkeypatch
):
    """Through the dialog this time. The promotion happens at the attach, in
    the same undo step, rather than being left to the save: a document left
    at 4 bits in between fails `validate()`, which Import Layers calls."""
    window, _ = opened
    window.document.save_bit_depth = 4
    wide = Palette(entries=np.full((256, 4), 255, dtype=np.uint8))
    _accept_palette(monkeypatch, wide)
    pal_path = tmp_path / "wide.pal"
    _write_pal(pal_path)
    _pick_palette_file(monkeypatch, pal_path)

    window.load_palette()
    assert window.document.palette is wide
    assert window.document.save_bit_depth == 8
    window.document.validate()
    assert "promoted to 8" in window.status_message

    save_path = tmp_path / "out.png"
    png_doc.save(window.document, save_path)

    assert window.document.save_bit_depth == 8
    reloaded = png_doc.load(save_path)
    assert reloaded.save_bit_depth == 8


# ----------------------------------------------------------------------
# Load Palette's Remap mode, driven through the dialog-free worker
# ----------------------------------------------------------------------


def _write_palette_png(path, rows):
    """A one-pixel PNG whose PLTE is exactly `rows`, with no tRNS: every
    entry opaque, the way a PLAYPAL arrives."""
    palette = bytes(value for row in rows for value in row)
    path.write_bytes(
        png_fixtures.build_png(1, 1, 8, 3, np.zeros((1, 1), np.uint8), palette=palette)
    )
    return path


#: Red moves to 2, green to 3, blue to 1: every colour survives the remap
#: onto a different number, and entry 0 becomes the image's hole again.
SHUFFLED = [(0, 0, 0), (0, 0, 255), (250, 0, 0), (0, 250, 0)]


#: Olive, the image colour in the remap undo test: inside the colour cube,
#: since diffusion clips each wanted colour to 0..255 and a corner colour
#: such as pure red can never carry error anywhere.
OLIVE = (128, 128, 0)

#: Olive lies between 2 and 3 on green and matches neither, nearer 2, so an
#: undithered remap is all 2 and a diffused one has error to carry.
OFF_PALETTE = [(0, 0, 0), (0, 0, 255), (128, 96, 0), (128, 168, 0)]


@pytest.mark.parametrize(
    "method, dither", [("ordered", 0), ("floyd-steinberg", 100), ("atkinson", 100)]
)
def test_a_remap_is_one_undo_for_the_palette_and_every_index(
    window, tmp_path, monkeypatch, method, dither
):
    """A diffused remap builds its layers on its own path, so it is held to
    the same one undo as the undithered one. The target holds no exact match
    for the image's colour, or a diffused leg would diffuse nothing and only
    repeat the undithered result."""
    entries = _palette().entries.copy()
    entries[1, :3] = OLIVE
    source = tmp_path / "olive.png"
    png_doc.save(
        Document(
            size=SIZE,
            kind=PixelKind.INDEX8,
            layers=[Layer(pixels=np.ones((SIZE.h, SIZE.w), np.uint8), name="Background")],
            palette=Palette(entries=entries, trns_length=4),
        ),
        source,
    )
    assert window.load_path(source)
    target = _write_palette_png(tmp_path / "target.png", OFF_PALETTE)
    _forbid_palette_dialog(monkeypatch)
    original_palette = window.document.palette
    before_pixels = window.document.layers[0].pixels.copy()
    steps = len(window.document.history.undo_items())

    assert (
        window.load_palette_path(target, mode="remap", method=method, dither=dither) is True
    )

    assert len(window.document.history.undo_items()) == steps + 1
    assert window.document.history.undo_description == "Remap Palette"
    used = np.unique(window.document.layers[0].pixels)
    if dither:
        assert len(used) > 1, f"the diffused leg diffused nothing: {used}"
    else:
        assert used.tolist() == [2]
    assert tuple(window.document.palette.entries[0]) == (0, 0, 0, 0)
    assert "remapped" in window.status_message

    window.undo()
    assert window.document.palette is original_palette
    np.testing.assert_array_equal(window.document.layers[0].pixels, before_pixels)


def test_an_undithered_remap_onto_an_all_opaque_palette_keeps_the_hole_a_hole(
    window, tmp_path, monkeypatch
):
    """A PLAYPAL carries no alpha, so its entry at the image's transparent
    index is a real colour. The transparent pixels keep their index, that
    entry becomes alpha 0, and the saved file shows a hole there, not the
    target's colour. Transparent at 5, not 0, so a zero-filled buffer cannot
    pass by accident."""
    from PIL import Image

    hole = 5
    entries = np.zeros((8, 4), dtype=np.uint8)
    entries[:, 0] = np.arange(8) * 30
    entries[:, 3] = 255
    entries[hole, 3] = 0
    pixels = np.full((SIZE.h, SIZE.w), hole, dtype=np.uint8)
    pixels[:, :3] = np.array([1, 2, 3], dtype=np.uint8)
    source = tmp_path / "sprite.png"
    png_doc.save(
        Document(
            size=SIZE,
            kind=PixelKind.INDEX8,
            layers=[Layer(pixels=pixels, name="Background")],
            palette=Palette(entries=entries, trns_length=hole + 1),
        ),
        source,
    )
    assert window.load_path(source)
    # Target entry 5 is exactly source entry 3's colour, so a search that
    # ignored the hole would land those pixels on it.
    rows = [(0, 0, 250 - 20 * n) for n in range(8)]
    rows[hole] = (90, 0, 0)
    target = _write_palette_png(tmp_path / "playpal.png", rows)
    _forbid_palette_dialog(monkeypatch)

    assert window.load_palette_path(target, mode="remap", dither=0) is True

    document = window.document
    remapped = document.layers[0].pixels
    assert (remapped[:, 3:] == hole).all()
    assert not (remapped[:, :3] == hole).any()
    assert document.palette.entries[hole, 3] == 0
    out = tmp_path / "out.png"
    assert window._write_to(out) is True
    with Image.open(out) as reread:
        alpha = np.asarray(reread.convert("RGBA"))[:, :, 3]
    assert (alpha[:, 3:] == 0).all()
    assert (alpha[:, :3] == 255).all()


def test_a_remap_prepares_once_per_accept(opened, tmp_path, monkeypatch):
    """The dry run's prepared object is what gets recorded, so a dithered
    build is paid once rather than twice."""
    from daubed.core import palette_remap

    window, _ = opened
    target = _write_palette_png(tmp_path / "target.png", SHUFFLED)
    calls = []
    real = palette_remap.remap

    def counting(*args, **kwargs):
        calls.append(args)
        return real(*args, **kwargs)

    monkeypatch.setattr(palette_remap, "remap", counting)

    assert window.load_palette_path(target, mode="remap", dither=50) is True
    assert len(calls) == 1


def _float_a_piece(window):
    """A genuinely floating Move piece: lifted from (3, 3) and dragged one
    pixel right, not merely the Move tool selected."""
    _select_region(window)
    window.select_tool("move")
    context = window.canvas.tool_context()
    tool = window.canvas.tool
    window.canvas._stroking = True
    tool.on_press(context, 3, 3)
    tool.on_move(context, 4, 3)
    assert window.canvas.tool_is_live


def test_a_no_op_remap_leaves_a_floating_piece_floating_and_records_nothing(
    opened, monkeypatch
):
    """Onto the palette the image already has. Committing before the dry run
    would land the piece as a history item of its own for a remap that then
    records nothing."""
    window, path = opened
    _float_a_piece(window)
    steps = len(window.document.history.undo_items())

    assert window.load_palette_path(path, mode="remap") is True

    assert window.canvas.tool_is_live
    assert len(window.document.history.undo_items()) == steps
    assert "already in that palette" in window.status_message


def test_a_remap_lands_a_floating_piece_and_remaps_it_too(opened, tmp_path):
    """The piece holds indices in the old palette's space. It is landed first
    and the remap prepared after: layers prepared before the landing would
    silently drop the piece."""
    window, _ = opened
    window.document.layers[0].pixels[3, 3] = PAINT_INDEX
    _float_a_piece(window)
    steps = len(window.document.history.undo_items())
    target = _write_palette_png(tmp_path / "target.png", SHUFFLED)

    assert window.load_palette_path(target, mode="remap") is True

    assert not window.canvas.tool_is_live
    assert len(window.document.history.undo_items()) == steps + 2
    # Green, dragged from (3, 3) to (3, 4), is entry 3 in the new palette.
    assert window.document.layers[0].pixels[3, 4] == 3


@pytest.mark.parametrize("method", ["ordered", "floyd-steinberg"])
def test_a_remap_over_a_floating_piece_prepares_once(
    opened, tmp_path, monkeypatch, method
):
    """A cheap precheck stands in for the dry run, so landing the piece costs
    no second prepare: an error diffusion one takes seconds on a large image."""
    from daubed.core import palette_remap

    window, _ = opened
    window.document.layers[0].pixels[3, 3] = PAINT_INDEX
    _float_a_piece(window)
    target = _write_palette_png(tmp_path / "target.png", SHUFFLED)
    calls = []
    real = palette_remap.remap

    def counting(*args, **kwargs):
        calls.append(kwargs.get("method"))
        return real(*args, **kwargs)

    monkeypatch.setattr(palette_remap, "remap", counting)

    assert window.load_palette_path(target, mode="remap", method=method, dither=100)

    assert calls == [method]
    assert not window.canvas.tool_is_live
    assert window.document.history.undo_description == "Remap Palette"


def test_a_cancelled_diffusion_remap_records_nothing(
    opened, tmp_path, progress_dialog
):
    from daubed.core.progress import CancelAfter

    window, _ = opened
    target = _write_palette_png(tmp_path / "target.png", SHUFFLED)
    progress_dialog.progress = CancelAfter(1)
    original_palette = window.document.palette
    before_pixels = window.document.layers[0].pixels.copy()
    steps = len(window.document.history.undo_items())

    assert (
        window.load_palette_path(target, mode="remap", method="atkinson", dither=100)
        is False
    )

    assert progress_dialog.opened == [(window, "Remap Palette")]
    assert window.document.palette is original_palette
    np.testing.assert_array_equal(window.document.layers[0].pixels, before_pixels)
    assert len(window.document.history.undo_items()) == steps


def test_an_operation_asked_for_during_a_diffusion_remap_is_ignored(
    opened, tmp_path, progress_dialog, monkeypatch
):
    """The progress dialog pumps events, so a shortcut can arrive mid-remap.
    It is refused, as it would be during a long-running operation."""
    from daubed.core.progress import RecordingProgress

    window, _ = opened
    target = _write_palette_png(tmp_path / "target.png", SHUFFLED)
    started = []
    monkeypatch.setattr(window, "_run_operation", started.append)

    class AsksForAnOperation(RecordingProgress):
        def report(self, done, total, note=""):
            super().report(done, total, note)
            window.run_operation("invert")

    progress_dialog.progress = AsksForAnOperation()

    assert window.load_palette_path(
        target, mode="remap", method="floyd-steinberg", dither=100
    )

    assert progress_dialog.progress.calls
    assert started == []
    assert not window._operation_running
    window.run_operation("invert")
    assert started == ["invert"]


def test_the_readout_names_the_new_colour_after_a_remap(opened, tmp_path):
    """Green keeps its number, 2, but the colour it names changes. Without the
    forced reselect the strip early-returns on the unchanged number, and the
    readout the document swap just cleared stays blank."""
    window, _ = opened
    target = _write_palette_png(
        tmp_path / "target.png", [(0, 0, 0), (255, 0, 0), (0, 200, 0), (0, 0, 255)]
    )
    assert window.palette_panel.strip.selected_index == PAINT_INDEX

    assert window.load_palette_path(target, mode="remap") is True

    assert window.palette_panel.strip.selected_index == PAINT_INDEX
    assert "#00C800" in window.palette_panel.readout.text().upper()


def test_the_pencil_paints_the_nearest_colour_after_a_remap(opened, tmp_path):
    """The selected entry follows its colour to its new number, the way it
    follows a permutation through a sort."""
    window, _ = opened
    strip = window.palette_panel.strip
    strip.set_secondary(3)
    target = _write_palette_png(tmp_path / "target.png", SHUFFLED)

    assert window.load_palette_path(target, mode="remap") is True

    assert strip.selected_index == 3  # green
    assert strip.secondary_index == 1  # blue
    stroke(window, [(0, 0)])
    assert window.document.layers[0].pixels[0, 0] == 3


def test_a_refused_remap_changes_nothing_and_says_why(opened, tmp_path):
    """A stray index in use renders as a hole today, so it is carried by its
    own number. A 4-entry target has no entry 200 to carry it in."""
    window, _ = opened
    window.document.layers[0].pixels[0, 0] = 200
    target = _write_palette_png(tmp_path / "target.png", SHUFFLED)
    original_palette = window.document.palette
    before_pixels = window.document.layers[0].pixels.copy()
    steps = len(window.document.history.undo_items())

    assert window.load_palette_path(target, mode="remap") is False

    assert window.document.palette is original_palette
    np.testing.assert_array_equal(window.document.layers[0].pixels, before_pixels)
    assert len(window.document.history.undo_items()) == steps
    assert "nowhere to go" in window.status_message


def test_load_palette_passes_the_dialogs_mode_and_dither_through(
    opened, tmp_path, monkeypatch, progress_dialog
):
    """Only `exec_` is patched, so the real radios, combo and slider are read:
    the Remap choice, the dither method and its amount are what reach the
    remap."""
    from daubed.core import palette_remap

    window, _ = opened
    target = _write_palette_png(tmp_path / "target.png", SHUFFLED)
    calls = []
    real = palette_remap.remap

    def counting(document, palette, *, dither=0, method="ordered", **kwargs):
        calls.append((method, dither))
        return real(document, palette, dither=dither, method=method, **kwargs)

    def turn_the_knob(self):
        self._remap_radio.setChecked(True)
        self._method.setCurrentIndex(self._method.findData("floyd-steinberg"))
        self._dither.setValue(50)
        return QDialog.Accepted

    monkeypatch.setattr(palette_remap, "remap", counting)
    monkeypatch.setattr(LoadPaletteDialog, "exec_", turn_the_knob)
    _pick_palette_file(monkeypatch, target)

    window.load_palette()

    assert calls == [("floyd-steinberg", 50)]
    assert progress_dialog.opened == [(window, "Remap Palette")]
    assert window.document.history.undo_description == "Remap Palette"


# ----------------------------------------------------------------------
# Save Palette As
# ----------------------------------------------------------------------


def _pick_palette_save(monkeypatch, path, label):
    """Answer Save Palette As's file chooser with `path` and the filter
    whose label starts with `label`."""
    from daubed.ui import main_window

    selected = next(
        entry
        for entry in main_window.PALETTE_SAVE_FILTER.split(";;")
        if entry.startswith(label)
    )
    monkeypatch.setattr(
        main_window.QFileDialog,
        "getSaveFileName",
        lambda *a, **k: (str(path), selected),
    )


def test_save_palette_as_writes_the_file_and_records_no_history(
    opened, tmp_path, monkeypatch
):
    window, _ = opened
    history = list(window.document.history.undo_items())
    palette = window.document.palette
    target = tmp_path / "exported"
    _pick_palette_save(monkeypatch, target, "JASC palettes")

    assert window.save_palette_as() is True

    written = tmp_path / "exported.pal"
    assert written.read_bytes().startswith(b"JASC-PAL\r\n0100\r\n4\r\n")
    back = palette_io.read_palettes(written).palettes[0]
    np.testing.assert_array_equal(back.entries[:, :3], palette.entries[:, :3])
    assert list(window.document.history.undo_items()) == history
    assert window.document.palette is palette
    assert "exported.pal" in window.status_message
    # The fixture's index 0 is transparent, which JASC cannot hold.
    assert "1 transparent entry saved as opaque colour" in window.status_message


@pytest.mark.parametrize(
    ("label", "lands_as", "starts_with", "size", "not_kept"),
    [
        (
            "Raw palettes", "exported.pal", None, 768,
            (
                "1 transparent entry saved as opaque colour.",
                "Padded from 4 to 256 entries with black.",
            ),
        ),
        (
            "JASC palettes", "exported.pal", b"JASC-PAL", None,
            ("1 transparent entry saved as opaque colour.",),
        ),
        (
            "GIMP palettes", "exported.gpl", b"GIMP Palette", None,
            ("1 transparent entry saved as opaque colour.",),
        ),
        ("Adobe colour tables", "exported.act", None, 772, ()),
        ("Paint.NET palettes", "exported.txt", None, None, ()),
    ],
)
def test_a_name_typed_with_no_extension_lands_under_the_chosen_filter(
    opened, tmp_path, monkeypatch, label, lands_as, starts_with, size, not_kept
):
    """Each filter's own file, and on the status bar exactly what that format
    could not keep. The fixture's 4-entry palette has index 0 transparent: raw,
    JASC and GIMP store no alpha, raw also pads to 256, and ACT keeps one
    transparent index."""
    window, _ = opened
    _pick_palette_save(monkeypatch, tmp_path / "exported", label)

    assert window.save_palette_as() is True

    written = tmp_path / lands_as
    assert sorted(p.name for p in tmp_path.iterdir() if p.stem == "exported") == [
        lands_as
    ]
    data = written.read_bytes()
    if starts_with is not None:
        assert data.startswith(starts_with)
    if size is not None:
        assert len(data) == size
    message = window.status_message
    for sentence in not_kept:
        assert sentence in message
    assert ("Not kept:" in message) is bool(not_kept)


def test_save_palette_as_cancelled_writes_nothing(opened, tmp_path, monkeypatch):
    window, _ = opened
    from daubed.ui import main_window

    monkeypatch.setattr(
        main_window.QFileDialog, "getSaveFileName", lambda *a, **k: ("", "")
    )
    assert window.save_palette_as() is False
    assert list(tmp_path.glob("*.pal")) == []


def test_save_palette_path_refuses_an_unknown_extension(opened, tmp_path, monkeypatch):
    window, _ = opened
    shown = []
    monkeypatch.setattr(QMessageBox, "critical", lambda *a, **k: shown.append(a))

    assert window.save_palette_path(tmp_path / "out.xyz") is False
    assert not (tmp_path / "out.xyz").exists()
    assert "cannot save a palette as .xyz" in shown[0][2]


def test_save_palette_is_offered_exactly_where_load_palette_is(opened):
    window, _ = opened
    save = window._actions["palette-save"]
    load = window._actions["palette-load"]
    assert (save.isEnabled(), load.isEnabled()) == (True, True)

    window.convert_to_truecolour()
    assert (save.isEnabled(), load.isEnabled()) == (False, False)

    window.undo()
    assert (save.isEnabled(), load.isEnabled()) == (True, True)


def test_save_palette_is_greyed_with_nothing_open(window):
    assert window._actions["palette-save"].isEnabled() is False


def test_save_palette_sits_right_after_load_palette_with_no_key(window):
    menu_actions = window._actions["palette-load"].associatedWidgets()[0].actions()
    load_at = menu_actions.index(window._actions["palette-load"])
    assert menu_actions[load_at + 1] is window._actions["palette-save"]
    assert window._actions["palette-save"].shortcut().isEmpty()


# ----------------------------------------------------------------------
# Sorting the palette itself
# ----------------------------------------------------------------------


#: Deliberately not in hue order, unlike `_palette()`, whose four entries
#: already sort to the identity: an identity permutation is refused, so that
#: fixture cannot exercise a real sort at all. Blue, green then red puts the
#: hue order at [0, 3, 2, 1].
def _unsorted_palette() -> Palette:
    entries = np.array(
        [[0, 0, 0, 0], [0, 0, 255, 255], [0, 255, 0, 255], [255, 0, 0, 255]],
        dtype=np.uint8,
    )
    return Palette(entries=entries, trns_length=4)


@pytest.fixture
def sortable(window, tmp_path):
    """An open document whose palette a hue sort actually reorders."""
    document = Document(
        size=SIZE,
        kind=PixelKind.INDEX8,
        layers=[Layer(pixels=np.ones((SIZE.h, SIZE.w), np.uint8), name="Background")],
        palette=_unsorted_palette(),
    )
    document.layers[0].pixels[2, 2] = 3
    path = tmp_path / "unsorted.png"
    png_doc.save(document, path)
    assert window.load_path(path)
    window.palette_panel.strip.set_selected(PAINT_INDEX)
    return window, path


def _sorted_order(window, mode="hue"):
    from daubed.core import palette_sort

    return palette_sort.sort_order(window.document.palette, mode)


def _resolved_image(document):
    """The flatten resolved through the palette: what a reader actually sees.

    `save_flatten` returns indices for an indexed document, and a real sort is
    defined to change those, so comparing them would assert the opposite of
    the property under test.
    """
    from daubed.core.document import save_flatten

    return document.palette.lut_straight[save_flatten(document)].tobytes()


def test_sorting_the_palette_leaves_the_image_alone_and_takes_one_undo(sortable):
    window, _ = sortable
    before = _resolved_image(window.document)
    indices_before = window.document.layers[0].pixels.copy()
    steps = len(window.document.history.undo_items())

    window.sort_palette_by_hue()

    assert len(window.document.history.undo_items()) == steps + 1
    assert _resolved_image(window.document) == before
    assert not np.array_equal(window.document.layers[0].pixels, indices_before)

    window.undo()
    assert window.document.palette == _unsorted_palette()
    np.testing.assert_array_equal(window.document.layers[0].pixels, indices_before)

    window.redo()
    assert _resolved_image(window.document) == before
    assert len(window.document.history.undo_items()) == steps + 1


def test_redo_then_save_and_reopen_comes_back_sorted(sortable):
    """The undo/redo above stays in memory; this drives the same sequence
    through the window's real save and load paths, onto the same file."""
    window, path = sortable
    window.sort_palette_by_hue()
    window.undo()
    window.redo()
    sorted_image = _resolved_image(window.document)
    sorted_entries = [tuple(row) for row in window.document.palette.entries]

    assert window.save_file() is True
    assert window.load_path(path)

    assert _resolved_image(window.document) == sorted_image
    assert [
        tuple(row) for row in window.document.palette.entries
    ] == sorted_entries


def test_the_pencil_paints_the_same_colour_after_a_sort(sortable):
    """The panel clamps its two indices rather than remapping them, with a
    comment saying an undo or a reopen must not move the colour under the
    user's hand. A permutation keeps the number and moves the colour, so both
    indices are pushed through the permutation instead."""
    window, _ = sortable
    strip = window.palette_panel.strip
    strip.set_selected(2)
    strip.set_secondary(3)
    primary_rgba = tuple(window.document.palette.entries[2])
    secondary_rgba = tuple(window.document.palette.entries[3])

    window.sort_palette_by_hue()

    entries = window.document.palette.entries
    assert tuple(entries[strip.selected_index]) == primary_rgba
    assert tuple(entries[strip.secondary_index]) == secondary_rgba


def test_a_real_pencil_stroke_after_a_sort_paints_the_pre_sort_colour(sortable):
    """The previous test only checks the panel's own remapped index; this one
    actually drives a stroke through it, since the pencil reads its colour
    off the strip rather than off a number that could have gone stale."""
    window, _ = sortable
    strip = window.palette_panel.strip
    strip.set_selected(2)
    primary_rgba = tuple(window.document.palette.entries[2])

    window.sort_palette_by_hue()
    stroke(window, [(0, 0)])

    painted_index = window.document.layers[0].pixels[0, 0]
    assert tuple(window.document.palette.entries[painted_index]) == primary_rgba


def test_a_sort_commits_a_floating_move_piece_and_keeps_its_colours(sortable):
    """A floating piece holds indices in the old palette's space, so it is
    landed before the permutation and renumbered with everything else."""
    window, _ = sortable
    window.document.layers[0].pixels[3, 3] = PAINT_INDEX
    _select_region(window)
    window.select_tool("move")

    context = window.canvas.tool_context()
    tool = window.canvas.tool
    window.canvas._stroking = True
    tool.on_press(context, 3, 3)
    tool.on_move(context, 4, 3)
    assert window.canvas.tool_is_live
    steps = len(window.document.history.undo_items())
    moved_colour = tuple(window.document.palette.entries[PAINT_INDEX])

    window.sort_palette_by_hue()

    # Landed as its own item, ahead of the sort's, so the piece is renumbered
    # with everything else rather than being left holding old indices.
    assert not window.canvas.tool_is_live
    assert len(window.document.history.undo_items()) == steps + 2
    landed = window.document.layers[0].pixels[3, 4]
    assert tuple(window.document.palette.entries[landed]) == moved_colour


def test_a_no_op_sort_leaves_a_floating_piece_floating_and_records_nothing(opened):
    """Ordering is load-bearing: committing before the identity check would
    make a command that records nothing silently land the user's piece."""
    window, _ = opened
    _select_region(window)
    window.select_tool("move")
    context = window.canvas.tool_context()
    tool = window.canvas.tool
    window.canvas._stroking = True
    tool.on_press(context, 3, 3)
    tool.on_move(context, 4, 3)
    steps = len(window.document.history.undo_items())

    window.palette_panel.set_sort_mode("index")
    window.sort_palette_by_view_order()

    assert window.canvas.tool_is_live
    assert len(window.document.history.undo_items()) == steps
    assert "already in that order" in window.status_message


def test_sorting_by_the_view_order_in_index_mode_is_refused_with_a_reason(opened):
    """Enabled and refusing, rather than greyed: an item disabled under the
    indexed fixture would need excusing from the disabled-set assertion, and
    an excused entry is one that can go dead unnoticed."""
    window, _ = opened
    window.palette_panel.set_sort_mode("index")
    steps = len(window.document.history.undo_items())

    assert window._actions["palette-sort-view"].isEnabled()
    window.sort_palette_by_view_order()

    assert len(window.document.history.undo_items()) == steps
    assert "already in that order" in window.status_message


def test_the_view_order_entry_bakes_what_the_panel_is_showing(sortable):
    window, _ = sortable
    window.palette_panel.set_sort_mode("hue")
    shown = [
        tuple(window.document.palette.entries[i])
        for i in _sorted_order(window, "hue")
    ]

    window.sort_palette_by_view_order()

    entries = window.document.palette.entries
    assert [tuple(row) for row in entries] == shown


def test_the_view_order_entry_bakes_a_compound_mode_too(window, tmp_path):
    """Hue and hue-then-luminance order these three differently ([2, 1, 0]
    against [1, 0, 2]), so baking the wrong chain cannot pass."""
    from daubed.core import palette_sort

    entries = np.array(
        [[255, 0, 0, 255], [128, 0, 0, 255], [255, 200, 200, 255]], dtype=np.uint8
    )
    document = Document(
        size=SIZE,
        kind=PixelKind.INDEX8,
        layers=[Layer(pixels=np.zeros((SIZE.h, SIZE.w), np.uint8), name="Background")],
        palette=Palette(entries=entries, trns_length=0),
    )
    path = tmp_path / "reds.png"
    png_doc.save(document, path)
    assert window.load_path(path)
    before = window.document.palette.entries.copy()
    order = palette_sort.sort_order(window.document.palette, "hue+luminance")
    window.palette_panel.set_sort_mode("hue+luminance")

    window.sort_palette_by_view_order()

    assert list(order) == [1, 0, 2]
    assert np.array_equal(window.document.palette.entries, before[order])
    assert window.palette_panel.sort_mode == "index"


def test_the_panel_returns_to_index_order_after_a_sort(sortable):
    """Without this the grid does not move at all when sorting in the mode it
    is already showing, and the user cannot tell whether it worked. The view
    mode is not document state, so an undo restores file order while the
    panel stays on Index."""
    window, _ = sortable
    window.palette_panel.set_sort_mode("hue")

    window.sort_palette_by_hue()
    assert window.palette_panel.sort_mode == "index"

    window.undo()
    assert window.palette_panel.sort_mode == "index"


def test_a_sort_says_what_it_did(sortable):
    window, _ = sortable
    window.sort_palette_by_hue()
    assert "renumbered" in window.status_message


def test_a_sort_leaves_the_remembered_palette_alone(sortable):
    """The memo is what an indexed -> truecolour -> indexed round trip comes
    home by. A sort is gated on an indexed document, so it can never reach the
    truecolour restore-on-save path, and the fields it would corrupt are
    pinned here rather than left inferred."""
    window, _ = sortable
    original = window.document.palette
    window.convert_to_truecolour()
    window.convert_to_indexed()
    former = window.document.former_palette
    former_depth = window.document.former_save_bit_depth
    assert former is not None

    window.sort_palette_by_hue()

    assert window.document.former_palette is former
    assert window.document.former_save_bit_depth == former_depth

    # The sorted palette is what a later round trip now comes home to, and it
    # holds the same colours in a different order, so the check is on what the
    # image resolves to rather than on the palette object.
    sorted_image = _resolved_image(window.document)
    window.convert_to_truecolour()
    window.convert_to_indexed()
    assert _resolved_image(window.document) == sorted_image
    assert sorted(map(tuple, window.document.palette.entries)) == sorted(
        map(tuple, original.entries)
    )


def test_the_four_sort_items_are_disabled_on_a_truecolour_document(opened):
    window, _ = opened
    window.convert_to_truecolour()
    for key in (
        "palette-sort-hue",
        "palette-sort-luminance",
        "palette-sort-saturation",
        "palette-sort-view",
    ):
        assert not window._actions[key].isEnabled(), key


def test_sorting_with_nothing_open_is_a_no_op(window):
    window.sort_palette_by_hue()
    window.sort_palette_by_view_order()


def _pending_truecolour_shape(window, colour):
    """A rectangle from (1, 1) to (4, 3) in `colour`, left pending."""
    window.colours_panel.set_primary(colour)
    window.colours_panel.set_secondary(colour)
    window.select_tool("shapes")
    stroke(window, [(1, 1), (4, 3)])
    assert window.canvas.tool_is_live


def test_own_colours_take_in_a_pending_shape_in_a_new_colour(foreign, monkeypatch):
    """The dialog measured the image without the pending shape, so the own
    colours are rebuilt once it lands. Revert: convert onto the dialog's
    `chosen_palette()` instead, and the landed shape's colour has no entry."""
    window = foreign
    new_colour = (7, 7, 7, 255)
    assert new_colour not in FOREIGN
    _pending_truecolour_shape(window, new_colour)
    steps = len(window.document.history.undo_items())
    shown = _record_information(monkeypatch)
    _answer_convert_dialog(monkeypatch, QDialog.Accepted)

    window.convert_to_indexed()

    assert shown == []
    document = window.document
    assert not window.canvas.tool_is_live
    assert document.kind is PixelKind.INDEX8
    assert len(document.history.undo_items()) == steps + 2
    assert document.palette.index_of(new_colour) is not None
    pixel = document.layers[0].pixels[1, 1]
    assert tuple(document.palette.entries[pixel]) == new_colour


def test_a_landed_shape_that_takes_own_colours_past_256_is_named_in_a_box(
    window, tmp_path, monkeypatch
):
    """256 colours fit before the shape lands and 257 after it. The shape
    stays as its own step, as any landed piece a conversion refuses does.
    Every colour appears twice, so the shape covers none of them entirely."""
    width, height = 16, 32
    pixels = np.zeros((height, width, 4), dtype=np.uint8)
    pixels[:, :, 0] = np.arange(width * height).reshape(height, width) % 256
    pixels[:, :, 1] = 100
    pixels[:, :, 3] = 255
    path = tmp_path / "full.png"
    png_doc.save(
        Document(
            size=Size(width, height),
            kind=PixelKind.RGBA8,
            layers=[Layer(pixels=pixels, name="Background")],
        ),
        path,
    )
    assert window.load_path(path)
    _pending_truecolour_shape(window, (7, 7, 7, 255))
    steps = len(window.document.history.undo_items())
    shown = _record_information(monkeypatch)
    _answer_convert_dialog(monkeypatch, QDialog.Accepted)

    window.convert_to_indexed()

    assert shown and "257" in shown[0]
    assert not window.canvas.tool_is_live
    assert window.document.kind is PixelKind.RGBA8
    assert len(window.document.history.undo_items()) == steps + 1


def test_an_opaque_palette_converts_the_erased_column_onto_an_added_entry(
    foreign, monkeypatch
):
    """The fixture's fourth column is `(5, 6, 7, 0)`, which an opaque
    three-colour palette has no entry for. It gains one at 3, and undo puts
    the truecolour image back."""
    window = foreign
    before = window.document.layers[0].pixels.copy()
    palette = Palette(
        entries=np.array([c for c in FOREIGN if c[3] == 255], dtype=np.uint8),
        trns_length=None,
    )
    shown = _record_information(monkeypatch)

    assert window.convert_to_indexed_with(palette) is True

    assert shown == []
    document = window.document
    assert len(document.palette) == 4
    assert document.palette.transparent_index == 3
    assert (document.layers[0].pixels[:, 3] == 3).all()
    window.undo()
    np.testing.assert_array_equal(window.document.layers[0].pixels, before)
