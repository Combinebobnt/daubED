"""The sprite-offset editor, and the window plumbing only a live one exercises.

The offsets *tool* is tested Qt-free in `test_offsets_tool.py` and is untouched
by any of this: what is checked here is the dialog around it, the crosshair the
window shows on its behalf while it is open, and the two-way refresh between
the dialog's boxes and a drag on its own preview pane.
"""

from __future__ import annotations

import numpy as np
import pytest
from PyQt5.QtCore import QEvent, QPointF, QRectF, Qt
from PyQt5.QtGui import QColor, QImage, QKeySequence, QMouseEvent
from PyQt5.QtTest import QTest
from PyQt5.QtWidgets import QAbstractButton, QApplication, QDialogButtonBox, QLabel

from daubed.core.document import Document, PixelKind
from daubed.core.geometry import Point, Size
from daubed.core.layer import Layer
from daubed.core.palette import Palette
from daubed.io import png_doc
from daubed.tools.offsets import OffsetsTool
from daubed.ui import command_registry, themes
from daubed.ui.main_window import MainWindow
from daubed.ui.offsets_dialog import (
    DEFAULT_DIALOG_SIZE,
    HUD_SCREEN_SIZE,
    HUD_STATUS_BAR_ROWS,
    HUD_VIEW_LABEL,
    HUD_VIEW_NOTE,
    PRESET_BOTTOM_CENTRE,
    PRESET_CENTRE,
    PRESET_MONSTER,
    PRESET_MONSTER_GL,
    PRESET_PROJECTILE,
    PRESET_PROMPT,
    PRESET_TOP_LEFT,
    PRESET_WEAPON_DOOM,
    PRESET_WEAPON_FULLSCREEN,
    PRESET_WEAPON_HERETIC,
    PRESET_WEAPON_HEXEN,
    PRESETS,
    PREVIEW_HEIGHT,
    PREVIEW_MARGIN,
    SPRITE_VIEW_LABEL,
    OffsetsDialog,
    preset_offsets,
)
from tests.qt_teardown import dispose


def _document(offsets: Point | None = None) -> Document:
    entries = np.array(
        [[0, 0, 0, 0], [255, 0, 0, 255], [0, 255, 0, 255]], dtype=np.uint8
    )
    return Document(
        size=Size(8, 6),
        kind=PixelKind.INDEX8,
        layers=[
            Layer(pixels=np.arange(48, dtype=np.uint8).reshape(6, 8) % 3, name="Base")
        ],
        palette=Palette(entries=entries, trns_length=3),
        offsets=offsets,
    )


@pytest.fixture
def window(qapp):
    win = MainWindow()
    win.show()
    QApplication.setActiveWindow(win)
    QTest.qWaitForWindowExposed(win)
    yield win
    win.close()
    dispose(qapp, win)


@pytest.fixture
def opened(window):
    """A window with a document that already carries an offset."""
    window._adopt_document(_document(Point(3, 4)), None)
    return window


@pytest.fixture
def dialog(opened):
    opened.show_offsets_editor()
    yield opened._offsets_dialog
    opened._offsets_dialog.close()


# ----------------------------------------------------------------------
# The tool is no longer a peer
# ----------------------------------------------------------------------


def test_the_offsets_tool_is_not_in_the_registry_the_panel_and_keys_read():
    """Both lists move together or the tool comes back as a *disabled* panel
    row, which reads as unimplemented rather than as deliberately absent."""
    from daubed.tools import TOOL_CLASSES
    from daubed.ui.tools_panel import TOOL_ROWS, built_tools

    assert "offsets" not in TOOL_CLASSES
    assert "offsets" not in built_tools()
    assert "offsets" not in {name for name, _icon, _label, _tip in TOOL_ROWS}
    assert "offsets" not in command_registry.TOOL_DEFAULT_KEYS
    assert "tool-offsets" not in command_registry.by_id()


def test_the_o_key_now_opens_the_editor_instead_of_picking_a_tool():
    assert command_registry.defaults()["image-offsets"] == ("O", "")


def test_the_editor_command_files_itself_under_image():
    """`section_of` titles it from the prefix, so no `SECTION_TITLES` row is
    needed and the keybind editor still lists it somewhere sensible."""
    assert command_registry.section_of("image-offsets") == "Image"


# ----------------------------------------------------------------------
# Opening, closing, and the crosshair
# ----------------------------------------------------------------------


def test_opening_the_editor_shows_the_crosshair_but_installs_no_tool(
    opened,
):
    """The dialog's own preview pane is the drag surface now, so opening the
    editor must not touch the canvas's active tool."""
    opened.show_offsets_editor()
    assert not isinstance(opened.canvas.tool, OffsetsTool)
    assert opened.canvas.offset_marker == Point(3, 4)
    opened._offsets_dialog.close()


def test_opening_the_editor_leaves_the_active_tool_alone(opened):
    """Select a real tool first, then confirm opening the editor does not
    swap it out for the (former) offsets tool the way it used to."""
    opened.select_tool("brush")
    opened.show_offsets_editor()
    assert opened.canvas.tool.name == "brush"
    opened._offsets_dialog.close()


def test_the_active_tool_survives_the_editor_being_closed(opened):
    """The other half of `test_opening_the_editor_leaves_the_active_tool_alone`:
    that one only checks the tool while the editor is still open. Nothing in
    this dialog's close path touches `canvas.tool` at all (the whole point of
    dropping `OffsetsTool` out of the registry was to stop the editor doing
    that), but the eyes-on ask was specifically about the state *after*
    closing, not merely during."""
    opened.select_tool("brush")
    opened.show_offsets_editor()
    opened._offsets_dialog.close()
    assert opened.canvas.tool.name == "brush"


def test_reopening_reuses_the_dialog(opened):
    opened.show_offsets_editor()
    first = opened._offsets_dialog
    opened.show_offsets_editor()
    assert opened._offsets_dialog is first
    opened._offsets_dialog.close()


def test_escape_closes_the_editor_and_drops_the_crosshair_like_the_button_does(
    opened,
):
    """`QDialog` maps Escape to `reject()`, which does **not** go through the
    button box's `rejected` signal, so the teardown cannot hang off the Close
    button alone. It hangs off `done()`, which is the one place both arrive;
    this is the half that had no test, and it is still real regression
    coverage even with no tool left to restore: a `closeEvent`-only teardown
    would leave the crosshair up after Escape same as it would leave a tool
    installed."""
    opened.select_tool("brush")
    opened.show_offsets_editor()
    dlg = opened._offsets_dialog
    QTest.keyClick(dlg, Qt.Key_Escape)
    assert not dlg.isVisible()
    assert opened.canvas.offset_marker is None


def _focus_in_active_editor(window, control: str):
    """Open the editor, make it the active window and focus one control.

    Activation matters: a window shortcut is matched against the active
    window, so a test that leaves the main window active proves nothing."""
    window.show_offsets_editor()
    dlg = window._offsets_dialog
    QApplication.setActiveWindow(dlg)
    QTest.qWaitForWindowExposed(dlg)
    if control == "close":
        widget = dlg._buttons.button(QDialogButtonBox.Close)
    else:
        widget = getattr(dlg, control)
    widget.setFocus()
    return dlg, widget


def test_the_editor_is_a_tool_window_of_the_main_window(dialog, opened):
    assert dialog.windowType() == Qt.Tool
    assert dialog.parent() is opened


@pytest.mark.parametrize("control", ["x_box", "has_offset", "presets"])
def test_a_tool_key_reaches_the_window_from_any_control_in_the_editor(
    opened, control
):
    """As a plain dialog the editor was its own top-level window and no window
    shortcut fired from it at all. A focused box must also not take the letter
    as input, and the Preset combo must not type-ahead to a preset."""
    opened.select_tool("brush")
    dlg, widget = _focus_in_active_editor(opened, control)
    QTest.keyClick(widget, Qt.Key_P)
    assert opened.canvas.tool.name == "pencil"
    assert opened.document.offsets == Point(3, 4)
    assert dlg.x_box.value() == 3
    dlg.close()


def test_ctrl_z_from_the_editors_checkbox_undoes_an_offset_edit(opened):
    dlg, widget = _focus_in_active_editor(opened, "has_offset")
    dlg.x_box.setValue(5)
    assert opened.document.offsets == Point(5, 4)
    widget.setFocus()
    QTest.keyClick(widget, Qt.Key_Z, Qt.ControlModifier)
    assert opened.document.offsets == Point(3, 4)
    assert dlg.x_box.value() == 3
    dlg.close()


@pytest.mark.parametrize("control", ["close", "has_offset"])
@pytest.mark.parametrize(
    "key, modifier",
    [(Qt.Key_Return, Qt.NoModifier), (Qt.Key_Enter, Qt.KeypadModifier)],
    ids=["Return", "Enter"],
)
def test_return_closes_the_editor_and_leaves_the_selection_alone(
    opened, control, key, modifier
):
    """The window binds Return and Enter to Commit and Deselect; from the
    editor they stay its own buttons' keys."""
    opened._actions["edit-select-all"].trigger()
    assert opened.document.selection is not None
    dlg, widget = _focus_in_active_editor(opened, control)
    QTest.keyClick(widget, key, modifier)
    assert not dlg.isVisible()
    assert opened.document.selection is not None


def test_delete_in_the_editor_does_not_erase_the_canvas_selection(opened):
    opened._actions["edit-select-all"].trigger()
    pixels = opened.document.layers[0].pixels.copy()
    dlg, widget = _focus_in_active_editor(opened, "has_offset")
    QTest.keyClick(widget, Qt.Key_Delete)
    assert np.array_equal(opened.document.layers[0].pixels, pixels)
    assert opened.document.selection is not None
    assert dlg.isVisible()
    dlg.close()


#: Every Alt mnemonic the editor builds, and what it does: click a button, or
#: focus a label's buddy. Written out so a new mnemonic must be added here.
EDITOR_MNEMONICS = {
    "A": ("apply_button", "click"),
    "O": ("copy_button", "click"),
    "T": ("reference_tint", "click"),
    "U": ("use_its_offsets", "click"),
    "P": ("presets", "focus"),
    "R": ("reference_choice", "focus"),
    "X": ("x_box", "focus"),
    "Y": ("y_box", "focus"),
}


def test_the_table_names_each_editor_mnemonic_and_none_is_shared(dialog):
    """The button box is left out: whether Close carries a mnemonic is the
    platform theme's call, not the editor's."""
    found = {}
    for widget in dialog.findChildren((QAbstractButton, QLabel)):
        sequence = QKeySequence.mnemonic(widget.text())
        if widget.parent() is not dialog._buttons and not sequence.isEmpty():
            found.setdefault(sequence.toString(), []).append(widget)
    assert sorted(found) == sorted(f"Alt+{letter}" for letter in EDITOR_MNEMONICS)
    assert all(len(widgets) == 1 for widgets in found.values()), (
        "a shared mnemonic makes Qt cycle focus instead of activating"
    )


@pytest.mark.parametrize("control", ["has_offset", "x_box", "presets"])
@pytest.mark.parametrize("letter", sorted(EDITOR_MNEMONICS))
def test_an_editor_mnemonic_beats_the_menu_bars_from_any_control(
    opened, letter, control
):
    """As a tool window the menu bar's mnemonics match in the editor too, and
    Qt gave Alt+A to Adjustments over Apply. The key must also not land as
    typing in the focused control, nor in a buddy the mnemonic just focused."""
    name, effect = EDITOR_MNEMONICS[letter]
    dlg, widget = _focus_in_active_editor(opened, control)
    target = getattr(dlg, name)
    # Apply and Use Its Offsets wait on state this test is not about.
    target.setEnabled(True)
    clicks = []
    if effect == "click":
        target.clicked.connect(lambda: clicks.append(letter))
    QTest.keyClick(widget, getattr(Qt, f"Key_{letter}"), Qt.AltModifier)
    popup = QApplication.activePopupWidget()
    if popup is not None:
        popup.close()
    assert popup is None
    if effect == "click":
        QTest.qWait(300)  # a mnemonic clicks through animateClick's 100 ms timer
        assert clicks == [letter]
    else:
        assert QApplication.focusWidget() is target
    assert dlg._pending_mnemonic is None
    assert (dlg.x_box.value(), dlg.y_box.value()) == (3, 4)
    assert dlg.presets.currentIndex() == 0
    assert opened.document.offsets == Point(3, 4)
    dlg.close()


def test_an_alt_letter_the_editor_does_not_use_still_opens_the_windows_menu(
    opened,
):
    dlg, widget = _focus_in_active_editor(opened, "has_offset")
    QTest.keyClick(widget, Qt.Key_F, Qt.AltModifier)
    popup = QApplication.activePopupWidget()
    if popup is not None:
        popup.close()
    assert popup is not None and popup.title().replace("&", "") == "File"
    dlg.close()


def test_the_crosshair_goes_away_when_the_editor_closes(opened):
    opened.select_tool("pencil")
    opened.show_offsets_editor()
    opened._offsets_dialog.close()
    assert opened.canvas.offset_marker is None


# ----------------------------------------------------------------------
# Reading the document
# ----------------------------------------------------------------------


def test_the_boxes_and_checkbox_state_the_documents_offset(dialog):
    assert dialog.has_offset.isChecked()
    assert (dialog.x_box.value(), dialog.y_box.value()) == (3, 4)
    assert dialog.x_box.isEnabled() and dialog.y_box.isEnabled()


def test_a_file_with_no_offset_reads_as_unticked_with_the_boxes_greyed(window):
    window._adopt_document(_document(None), None)
    window.show_offsets_editor()
    dlg = window._offsets_dialog
    assert not dlg.has_offset.isChecked()
    assert not dlg.x_box.isEnabled() and not dlg.y_box.isEnabled()
    # Showing (0, 0) rather than blanking: that is what ticking would commit.
    assert (dlg.x_box.value(), dlg.y_box.value()) == (0, 0)
    dlg.close()


def test_the_range_is_the_grab_chunks_own_signed_32_bit_bound(dialog):
    """Not clamped to the image: an origin outside its own bitmap is ordinary
    sprite data, and over a hundred files in a real sprite set carry one."""
    assert dialog.x_box.minimum() == -(2**31 - 1)
    assert dialog.x_box.maximum() == 2**31 - 1
    assert dialog.y_box.minimum() == -(2**31 - 1)


def test_both_boxes_stop_reporting_every_keystroke(dialog):
    """The guard behind "typing a value is one undo step"; the behavioural
    test is below, this pins the mechanism it rests on."""
    assert dialog.x_box.keyboardTracking() is False
    assert dialog.y_box.keyboardTracking() is False


def test_opening_a_second_document_restates_the_editor_rather_than_closing_it(
    opened,
):
    opened.show_offsets_editor()
    dlg = opened._offsets_dialog
    opened._adopt_document(_document(Point(-9, 12)), None)
    assert dlg.isVisible()
    assert (dlg.x_box.value(), dlg.y_box.value()) == (-9, 12)
    dlg.close()


def test_a_swap_onto_an_offsetted_file_restates_rather_than_overwrites_it(window):
    """The positive control for blocking the checkbox's signal during a
    refresh, and the case that makes it load-bearing rather than defensive.

    Restating the tick emits `toggled` unless it is blocked, and the boxes are
    restated *after* the checkbox, so the handler would commit the outgoing
    document's coordinates onto the incoming one: a real file's origin
    silently replaced with the previous file's, plus an undo step for it.
    """
    window._adopt_document(_document(None), None)
    window.show_offsets_editor()
    dlg = window._offsets_dialog
    window._adopt_document(_document(Point(-9, 12)), None)
    assert window.document.offsets == Point(-9, 12)
    assert window.document.history.undo_items() == ()
    dlg.close()


def test_closing_the_document_greys_the_editor_instead_of_dangling_at_it(opened):
    opened.show_offsets_editor()
    dlg = opened._offsets_dialog
    opened.close_file()
    assert not dlg.has_offset.isEnabled()
    assert not dlg.x_box.isEnabled()
    dlg.close()


def test_the_editor_opens_with_nothing_open_and_says_so(window):
    window.show_offsets_editor()
    dlg = window._offsets_dialog
    assert not dlg.has_offset.isEnabled()
    assert dlg._note.isVisible()
    dlg.close()


# ----------------------------------------------------------------------
# Writing to it
# ----------------------------------------------------------------------


def test_typing_a_value_records_exactly_one_history_item(dialog, opened):
    """The positive control for `setKeyboardTracking(False)`: with tracking on,
    the three digits of `-161` arrive as three separate `valueChanged` signals
    and each records its own step."""
    before = len(opened.document.history.undo_items())
    dialog.show()
    dialog.x_box.setFocus()
    dialog.x_box.lineEdit().selectAll()
    QTest.keyClicks(dialog.x_box, "-161")
    QTest.keyClick(dialog.x_box, Qt.Key_Return)
    assert opened.document.offsets == Point(-161, 4)
    assert len(opened.document.history.undo_items()) == before + 1


def test_setting_a_value_writes_the_pair_not_just_the_box_that_moved(dialog, opened):
    dialog.y_box.setValue(20)
    assert opened.document.offsets == Point(3, 20)


def test_unticking_clears_the_offset_so_the_saved_file_loses_its_chunk(
    dialog, opened, tmp_path
):
    dialog.has_offset.setChecked(False)
    assert opened.document.offsets is None
    path = tmp_path / "cleared.png"
    png_doc.save(opened.document, path)
    assert png_doc.load(path).offsets is None


def test_ticking_commits_the_value_the_boxes_are_showing(window):
    window._adopt_document(_document(None), None)
    window.show_offsets_editor()
    dlg = window._offsets_dialog
    dlg.has_offset.setChecked(True)
    assert window.document.offsets == Point(0, 0)
    assert dlg.x_box.isEnabled()
    dlg.close()


def test_opening_and_closing_on_a_chunkless_file_adds_no_chunk(window, tmp_path):
    """The positive control for the checkbox guard, and the reason the boxes
    show (0, 0) *disabled* rather than as a live value: a file the user only
    meant to look at must round-trip with no `grAb` chunk."""
    source = tmp_path / "plain.png"
    png_doc.save(_document(None), source)
    window.load_path(source)
    window.show_offsets_editor()
    window._offsets_dialog.close()
    assert window.document.offsets is None
    written = tmp_path / "written.png"
    png_doc.save(window.document, written)
    assert png_doc.load(written).offsets is None


def test_a_dialog_edit_reaches_the_canvas_crosshair_and_the_undo_item(dialog, opened):
    """`set_offsets` moves the document and nothing else, so without the
    callback the crosshair, the title marker and Undo all stay stale."""
    dialog.x_box.setValue(-40)
    assert opened.canvas.offset_marker == Point(-40, 4)
    assert opened._actions["edit-undo"].isEnabled()


def test_a_refresh_after_a_commit_does_not_record_a_second_step(dialog, opened):
    """The round trip terminates: the commit calls the window, the window
    restates the dialog, and the restated value must not report as an edit."""
    dialog.x_box.setValue(11)
    assert len(opened.document.history.undo_items()) == 1
    assert opened.document.offsets == Point(11, 4)


def test_an_undo_puts_the_old_value_back_in_the_boxes(dialog, opened):
    dialog.x_box.setValue(99)
    opened.undo()
    assert opened.document.offsets == Point(3, 4)
    assert (dialog.x_box.value(), dialog.y_box.value()) == (3, 4)


def test_the_editor_is_inert_with_no_document(window):
    """Every write path checks: the controls are disabled, but a stray signal
    must not raise on the way through."""
    dlg = OffsetsDialog(window)
    dlg._commit(Point(1, 2))
    dlg._on_value_changed(1)
    assert window.document is None
    dlg.close()


# ----------------------------------------------------------------------
# Presets
# ----------------------------------------------------------------------


def test_the_preset_arithmetic_is_half_up_like_every_other_offset_transform():
    """Borrowed from `offset_after_resize` rather than chosen here, so an odd
    width centres the same way whichever route the number arrives by. Python's
    own `round` is banker's rounding and would put width 5 and width 7 on
    different sides of their middle."""
    assert preset_offsets(Size(8, 6), PRESET_TOP_LEFT) == Point(0, 0)
    assert preset_offsets(Size(8, 6), PRESET_CENTRE) == Point(4, 3)
    assert preset_offsets(Size(8, 6), PRESET_BOTTOM_CENTRE) == Point(4, 6)
    assert preset_offsets(Size(5, 5), PRESET_CENTRE) == Point(3, 3)
    assert preset_offsets(Size(7, 7), PRESET_CENTRE) == Point(4, 4)


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        (PRESET_MONSTER, Point(2, 5)),
        (PRESET_MONSTER_GL, Point(2, 9)),
        (PRESET_PROJECTILE, Point(2, 4)),
        (PRESET_WEAPON_FULLSCREEN, Point(-157, -191)),
        (PRESET_WEAPON_DOOM, Point(-157, -159)),
        (PRESET_WEAPON_HERETIC, Point(-157, -149)),
        (PRESET_WEAPON_HEXEN, Point(-157, -153)),
    ],
)
def test_each_slade_preset_truncates_on_an_odd_by_odd_image(name, expected):
    """Written out by hand for a 5x9 image, where every half has a fraction
    to drop and no two of the seven coincide. Truncation is SLADE's, so 5/2 is
    2 here where this program's own Image centre rounds it up to 3, and a
    weapon's x is SLADE's int(-160 + 2.5), -157, not 2 - 160."""
    assert preset_offsets(Size(5, 9), name) == expected


@pytest.mark.parametrize(
    ("width", "x"),
    [(5, -157), (6, -157), (319, 0), (320, 0), (321, 0), (641, 160)],
)
def test_a_weapon_preset_truncates_its_x_sum_toward_zero(width, x):
    """SLADE's Modify Offsets dialog assigns `-160 + width * 0.5` to an int,
    so the sum truncates toward zero: odd widths under 320 round up, odd
    widths over it round down, and 319 lands on 0 rather than -1."""
    for name in (
        PRESET_WEAPON_FULLSCREEN,
        PRESET_WEAPON_DOOM,
        PRESET_WEAPON_HERETIC,
        PRESET_WEAPON_HEXEN,
    ):
        assert preset_offsets(Size(width, 10), name).x == x


@pytest.mark.parametrize(
    ("name", "bar_top"),
    [
        (PRESET_WEAPON_FULLSCREEN, 200),
        (PRESET_WEAPON_DOOM, HUD_STATUS_BAR_ROWS[0]),
        (PRESET_WEAPON_HEXEN, HUD_STATUS_BAR_ROWS[1]),
        (PRESET_WEAPON_HERETIC, HUD_STATUS_BAR_ROWS[2]),
    ],
)
def test_a_weapon_preset_stands_the_image_on_its_status_bar(name, bar_top):
    """Read through the HUD placement rather than restated: the image's bottom
    edge, at minus the offset plus its height, is the bar's top row, and it is
    centred on the 320 screen to within the truncated half pixel."""
    size = Size(61, 47)
    at = preset_offsets(size, name)
    assert -at.y + size.h == bar_top
    assert abs((-at.x + size.w / 2) - 160) <= 0.5


def test_an_unknown_preset_name_is_refused():
    with pytest.raises(KeyError):
        preset_offsets(Size(8, 6), "Nowhere in particular")


def test_every_preset_is_offered_live_in_order(dialog):
    model = dialog.presets.model()
    offered = [dialog.presets.itemText(i) for i in range(1, dialog.presets.count())]
    assert offered == list(PRESETS)
    assert len(PRESETS) == 10
    assert all(model.item(i).isEnabled() for i in range(1, dialog.presets.count()))


def test_a_slade_preset_picked_from_the_combo_lands_in_the_document(dialog, opened):
    _pick_preset(dialog, PRESET_WEAPON_DOOM)
    assert opened.document.offsets == Point(4 - 160, 6 - 200 + 32)
    assert (dialog.x_box.value(), dialog.y_box.value()) == (-156, -162)


def _pick_preset(dialog, name: str) -> None:
    """Pick `name` the way a user does, not by emitting the signal alone.

    Qt sets `currentIndex` *and then* emits `activated`, so a test that only
    emits leaves the combo on the prompt by accident and cannot tell whether
    the handler puts it back. That made the round-trip assertion vacuous.
    """
    index = [dialog.presets.itemText(i) for i in range(dialog.presets.count())].index(
        name
    )
    dialog.presets.setCurrentIndex(index)
    dialog.presets.activated.emit(index)


def test_the_combo_starts_on_a_prompt_rather_than_naming_a_preset(dialog):
    """An offset the user typed is not "Top-left" because it reads (0, 0)."""
    assert dialog.presets.itemText(0) == PRESET_PROMPT
    assert dialog.presets.currentIndex() == 0


def test_picking_a_preset_records_it_and_returns_the_combo_to_the_prompt(
    dialog, opened
):
    """Returning to the prompt is what makes picking the same preset twice
    work: a sticky combo emits nothing on re-picking the entry it shows."""
    _pick_preset(dialog, PRESET_BOTTOM_CENTRE)
    assert opened.document.offsets == Point(4, 6)
    assert dialog.presets.currentIndex() == 0
    assert (dialog.x_box.value(), dialog.y_box.value()) == (4, 6)


def test_re_picking_a_preset_that_changes_nothing_still_clears_the_combo(dialog):
    """The case the handler's own reset is for, and the only one: a pick that
    lands on the value already stored records nothing, so no refresh fires and
    nothing else would put the combo back. It would then sit on a preset name
    while the *next* pick of that same name emitted nothing at all.
    """
    _pick_preset(dialog, PRESET_BOTTOM_CENTRE)
    _pick_preset(dialog, PRESET_BOTTOM_CENTRE)
    assert dialog.presets.currentIndex() == 0


def test_a_preset_gives_a_chunkless_file_an_origin(window):
    """One of the three gestures that creates an offset, alongside ticking the
    box and dragging on the canvas, so the combo is live while unticked."""
    window._adopt_document(_document(None), None)
    window.show_offsets_editor()
    dlg = window._offsets_dialog
    assert dlg.presets.isEnabled()
    assert not dlg.has_offset.isChecked()
    _pick_preset(dlg, PRESET_CENTRE)
    assert window.document.offsets == Point(4, 3)
    assert dlg.has_offset.isChecked()
    dlg.close()


def test_a_preset_records_one_history_item(dialog, opened):
    _pick_preset(dialog, PRESET_TOP_LEFT)
    assert len(opened.document.history.undo_items()) == 1


def test_the_presets_are_dead_with_no_document(window):
    window.show_offsets_editor()
    dlg = window._offsets_dialog
    assert not dlg.presets.isEnabled()
    dlg.presets.activated.emit(1)
    assert window.document is None
    dlg.close()


# ----------------------------------------------------------------------
# The context panes
# ----------------------------------------------------------------------


def test_the_two_context_views_are_offered_with_the_sprite_one_showing(dialog):
    labels = [dialog.view_choice.itemText(i) for i in range(dialog.view_choice.count())]
    assert labels == [SPRITE_VIEW_LABEL, HUD_VIEW_LABEL]
    assert dialog.views.currentWidget() is dialog.sprite_preview


def test_picking_the_hud_view_shows_the_screen_and_says_what_it_is_not(dialog):
    """The note is the pane's honesty: this is a plain `screen = -offset`
    placement, and a weapon on a 320x200 screen otherwise reads as an in-game
    render."""
    dialog.view_choice.setCurrentIndex(1)
    assert dialog.views.currentWidget() is dialog.hud_page
    assert dialog.hud_note.text() == HUD_VIEW_NOTE
    assert dialog.hud_note.isVisible()
    assert "WEAPONTOP" in HUD_VIEW_NOTE
    assert "bob" in HUD_VIEW_NOTE


def _marker_document(offsets: Point, marker: Point = Point(0, 0)) -> Document:
    """A 5x9 image, transparent except one red pixel at `marker`, so where that
    pixel lands on the HUD screen says where the image went."""
    entries = np.array([[0, 0, 0, 0], [255, 0, 0, 255]], dtype=np.uint8)
    pixels = np.zeros((9, 5), dtype=np.uint8)
    pixels[marker.y, marker.x] = 1
    return Document(
        size=Size(5, 9),
        kind=PixelKind.INDEX8,
        layers=[Layer(pixels=pixels, name="Base")],
        palette=Palette(entries=entries, trns_length=2),
        offsets=offsets,
    )


RED = 0xFFFF0000


def _hud_red_pixels(dialog) -> tuple[list[tuple[int, int]], object]:
    """Render the HUD pane at a size where the screen fits at scale 1, and
    return every pure-red pixel with the transform that placed them."""
    dialog.view_choice.setCurrentIndex(1)
    pane = dialog.hud_preview
    pane.resize(340, 220)
    image = _render(pane)
    red = [
        (x, y)
        for y in range(image.height())
        for x in range(image.width())
        if image.pixel(x, y) == RED
    ]
    return red, pane._transform()


def test_the_hud_pane_puts_the_images_corner_at_minus_the_offset(window):
    """The placement control: an offset of (-100, -50) puts the image's
    top-left pixel at screen (100, 50). Revert the sign and the image lands at
    (-100, -50), off the screen and clipped, so no red pixel is drawn at all."""
    window._adopt_document(_marker_document(Point(-100, -50)), None)
    window.show_offsets_editor()
    dlg = window._offsets_dialog
    assert dlg.hud_preview.image_rect() == QRectF(100.0, 50.0, 5.0, 9.0)
    red, transform = _hud_red_pixels(dlg)
    assert transform.scale == 1.0
    expected = transform.to_pane(100.0, 50.0)
    assert red == [(int(expected.x()), int(expected.y()))]
    dlg.close()


def test_a_file_with_no_offset_sits_at_the_screen_corner_and_saves_no_chunk(
    window, tmp_path
):
    """No origin reads as (0, 0), the canvas crosshair's own default, so the
    image's corner is the screen's; looking at the HUD view writes nothing."""
    source = tmp_path / "plain.png"
    png_doc.save(_document(None), source)
    window.load_path(source)
    window.show_offsets_editor()
    dlg = window._offsets_dialog
    dlg.view_choice.setCurrentIndex(1)
    assert dlg.views.currentWidget() is dlg.hud_page

    assert dlg.hud_preview.image_rect() == QRectF(0.0, 0.0, 8.0, 6.0)
    dlg.close()
    assert window.document.offsets is None
    written = tmp_path / "written.png"
    png_doc.save(window.document, written)
    assert b"grAb" not in written.read_bytes()


def test_raising_the_offset_moves_the_hud_image_left_and_up(window):
    """One sign rule for both panes: the image sits at minus the offset from
    its anchor. The Sprite pane shows it as the crosshair moving right over a
    still image; here the anchor is the screen's corner, so the image moves.

    The marker is the image's bottom-right pixel and the offsets are small, so
    it stays on screen under either sign: with the sign reverted the image
    moves right and down instead, and this fails on direction, not on the
    marker being clipped away."""
    window._adopt_document(_marker_document(Point(-2, -2), Point(4, 8)), None)
    window.show_offsets_editor()
    dlg = window._offsets_dialog
    before, _ = _hud_red_pixels(dlg)
    dlg.x_box.setValue(2)
    dlg.y_box.setValue(2)
    after, _ = _hud_red_pixels(dlg)
    assert len(before) == len(after) == 1
    assert after[0][0] == before[0][0] - 4
    assert after[0][1] == before[0][1] - 4
    dlg.close()


def _solid_red_document(size: Size, offsets: Point) -> Document:
    entries = np.array([[0, 0, 0, 0], [255, 0, 0, 255]], dtype=np.uint8)
    return Document(
        size=size,
        kind=PixelKind.INDEX8,
        layers=[Layer(pixels=np.ones((size.h, size.w), dtype=np.uint8), name="Base")],
        palette=Palette(entries=entries, trns_length=2),
        offsets=offsets,
    )


@pytest.mark.parametrize(
    "size, offsets",
    [(Size(400, 300), Point(0, 0)), (Size(100, 80), Point(-250, -150))],
    ids=["larger-than-the-screen", "pushed-past-the-corner"],
)
def test_a_hud_image_spilling_off_the_screen_is_clipped_to_it(window, size, offsets):
    """What falls outside the 320x200 screen is not on screen, so no image
    pixel may land in the pane's margin around it."""
    window._adopt_document(_solid_red_document(size, offsets), None)
    window.show_offsets_editor()
    dlg = window._offsets_dialog
    red, transform = _hud_red_pixels(dlg)
    assert transform.scale == 1.0
    corner = transform.to_pane(0.0, 0.0)
    screen = QRectF(corner.x(), corner.y(), 320.0, 200.0)
    visible = QRectF(-offsets.x, -offsets.y, size.w, size.h).intersected(
        QRectF(0.0, 0.0, 320.0, 200.0)
    )
    assert red
    assert all(screen.contains(x + 0.5, y + 0.5) for x, y in red)
    # The on-screen part still draws; the outline and dashed guides cover a few.
    assert len(red) >= 0.9 * visible.width() * visible.height()
    dlg.close()


def test_the_hud_pane_is_an_empty_screen_with_no_document(window):
    window.show_offsets_editor()
    dlg = window._offsets_dialog
    assert dlg.hud_preview.image_rect().isEmpty()
    _render(dlg.hud_preview)
    dlg.close()


@pytest.mark.parametrize("theme", themes.NAMES[1:])
def test_the_hud_status_bar_guides_clear_3_to_1_against_the_checkerboard(
    window, qapp, theme
):
    """Each dashed guide's ink against both checkerboard colours, on rendered
    pixels. The screen outline (windowText) already clears it in every theme,
    and the guides must not simply become it: they are the secondary mark."""
    from daubed.ui.document_strip import contrast_ratio
    from daubed.ui.theme import apply_theme

    apply_theme(qapp, theme)
    window.show_offsets_editor()
    dlg = window._offsets_dialog
    dlg.view_choice.setCurrentIndex(1)
    pane = dlg.hud_preview
    outline = pane.palette().windowText().color().rgb()
    pane.resize(340, 220)
    image = _render(pane)
    transform = pane._transform()
    assert transform.scale == 1.0
    left = int(transform.to_pane(0.0, 0.0).x()) + 2
    right = int(transform.to_pane(320.0, 0.0).x()) - 2
    clear_row = int(transform.to_pane(0.0, 100.0).y())
    checker = {image.pixel(x, clear_row) for x in range(left, right)}
    assert len(checker) == 2
    shortfalls = []
    for row in HUD_STATUS_BAR_ROWS:
        y = int(transform.to_pane(0.0, float(row)).y())
        rows = ({image.pixel(x, yy) for x in range(left, right)} for yy in (y - 1, y, y + 1))
        ink = max((found - checker for found in rows), key=len)
        assert ink, f"row {row} drew no guide"
        assert outline not in ink, f"row {row} is drawn in the outline's colour"
        for dash in ink:
            for square in checker:
                ratio = contrast_ratio(QColor(dash), QColor(square))
                if ratio < 3.0:
                    shortfalls.append(f"row {row}: {ratio:.2f}:1")
    dlg.close()
    assert not shortfalls, f"{theme}: " + ", ".join(shortfalls)


def test_the_sprite_pane_frames_the_image_when_the_origin_is_inside_it(dialog):
    assert dialog.sprite_preview.content_rect() == QRectF(0.0, 0.0, 8.0, 6.0)


def test_the_sprite_pane_widens_to_hold_an_origin_outside_the_image(dialog):
    """The case the pane exists for: over a hundred files in a real sprite set
    carry an origin outside their own bitmap, and framing on the image rect
    alone would pin the crosshair to an edge on exactly those."""
    dialog.x_box.setValue(-20)
    dialog.y_box.setValue(30)
    assert dialog.sprite_preview.content_rect() == QRectF(-20.0, 0.0, 28.0, 30.0)


def test_the_pane_follows_an_undo_like_every_other_control(dialog, opened):
    dialog.x_box.setValue(-20)
    opened.undo()
    assert dialog.sprite_preview.content_rect() == QRectF(0.0, 0.0, 8.0, 6.0)


def test_the_pane_is_empty_with_no_document_rather_than_raising(window):
    window.show_offsets_editor()
    dlg = window._offsets_dialog
    assert dlg.sprite_preview.content_rect().isEmpty()
    _render(dlg.sprite_preview)
    dlg.close()


def test_the_crosshair_reach_here_is_the_canvas_constant_not_a_third_copy():
    """`GRAB_RADIUS_PX` and `OFFSET_CROSSHAIR_REACH` already had to stay equal
    with only a comment linking them. The preview would have been a third."""
    from daubed.tools.offsets import GRAB_RADIUS_PX
    from daubed.ui.canvas_widget import OFFSET_CROSSHAIR_REACH

    assert GRAB_RADIUS_PX == OFFSET_CROSSHAIR_REACH


def _render(widget) -> QImage:
    """Paint `widget` into an image so what it drew can be measured.

    Measured rather than eyeballed: "the pane draws something" and "the pane
    draws the *origin*" look identical in a screenshot of an 8x6 sprite.
    """
    image = QImage(widget.size(), QImage.Format_ARGB32)
    image.fill(0)
    widget.render(image)
    return image


def _ink_columns(image: QImage, y: int) -> list[int]:
    """Which columns of row `y` differ from the pane's background.

    The background is read from a corner rather than assumed: this pane fills
    with the palette's window colour, which the active theme decides.
    """
    background = image.pixel(0, 0)
    return [x for x in range(image.width()) if image.pixel(x, y) != background]


def _rows_with_ink_at(image: QImage, x: int) -> list[int]:
    background = image.pixel(0, 0)
    return [y for y in range(image.height()) if image.pixel(x, y) != background]


def _place_origin(dialog, x: int, y: int) -> QImage:
    """Put the origin at (x, y) and render the pane at a known width.

    Both test cases below park the origin *above* the image, which is what
    makes them measurable: the crosshair's upper arm and the ground line are
    then the only things painted in the pane's top band and left margin, so
    each can be located without the sprite's own ink in the way.
    """
    pane = dialog.sprite_preview
    pane.resize(240, PREVIEW_HEIGHT)
    dialog.x_box.setValue(x)
    dialog.y_box.setValue(y)
    return _render(pane)


def test_the_crosshair_is_drawn_where_the_offset_is_not_merely_somewhere(dialog):
    """The discriminating check: move the origin from the image's left edge to
    its right, and the crosshair's column has to move with it.

    A pane that drew the sprite and forgot the crosshair passes any "is
    anything painted" assertion, which is why this compares two states.
    Measured in the band above the ground line, where the vertical arm is the
    only ink: the ground line spans the pane's full width at every offset, so
    a leftmost/rightmost-ink measurement cannot see the crosshair at all.
    """

    def arm_centre(image):
        top = min(y for y in range(image.height()) if _ink_columns(image, y))
        columns = _ink_columns(image, top)
        return sum(columns) / len(columns)

    # Framing is identical in both: an 8-wide image with the origin five rows
    # above it is 8x11 either way, so only the crosshair moves.
    left = arm_centre(_place_origin(dialog, 0, -5))
    right = arm_centre(_place_origin(dialog, 8, -5))
    assert right > left, "the crosshair did not move with the offset"


def test_the_ground_line_sits_on_the_origins_row(dialog):
    """The other half: the line is the pane's only ink out in the left margin,
    so where it lands is readable without the sprite confusing it."""
    above = _place_origin(dialog, 0, -5)
    below = _place_origin(dialog, 0, 11)
    assert _rows_with_ink_at(above, 1), "no ground line reached the left margin"
    assert min(_rows_with_ink_at(below, 1)) > min(_rows_with_ink_at(above, 1))


# ----------------------------------------------------------------------
# Layout: the pane grows with the dialog
# ----------------------------------------------------------------------


def test_growing_the_dialog_paints_the_pane_into_its_lower_half(dialog):
    """The pane is now the expanding widget, not a fixed-height strip with a
    spacer below it: growing the dialog well past its default height has to
    grow the pane along with it, into the dialog's lower half.

    A render check, not a `sizeHint()` read: this repo has already measured a
    widget whose reported size did not match what it actually painted (a
    rebuilt toolbar strip that painted no ink at all), so geometry alone is
    not trusted here. **The ink assertion has to be the thing that can fail.**
    An earlier draft of this test derived its sample point from the pane's
    own (post-layout) geometry, which made the ink check true unconditionally
    (fit-to-content always centres ink in whatever rect the pane reports) and
    the geometry compare do all the discriminating instead - the same trap
    named above, reintroduced by accident. This version samples a band fixed
    to the *dialog's* own coordinates instead, blind to the pane's geometry.
    """
    dialog.resize(DEFAULT_DIALOG_SIZE[0], 1400)
    QApplication.processEvents()

    image = _render(dialog)
    background = image.pixel(0, 0)
    x = image.width() // 2
    # Below the dialog's midpoint, and above the button box pinned to the
    # very bottom regardless of whether the pane grew.
    band = range(image.height() // 2, int(image.height() * 0.85))
    assert [y for y in band if image.pixel(x, y) != background], (
        "no ink in the dialog's lower half; the pane did not grow into it"
    )


# ----------------------------------------------------------------------
# The pane is a drag surface
# ----------------------------------------------------------------------


def _send_pane_mouse(pane, kind, pos) -> None:
    """Drive the pane's own handlers directly, the pattern
    `test_canvas_widget.py`'s `send_mouse` already uses for the canvas."""
    event = QMouseEvent(kind, QPointF(pos), Qt.LeftButton, Qt.LeftButton, Qt.NoModifier)
    {
        QEvent.MouseButtonPress: pane.mousePressEvent,
        QEvent.MouseMove: pane.mouseMoveEvent,
        QEvent.MouseButtonRelease: pane.mouseReleaseEvent,
    }[kind](event)


def _prepare_pane(dialog):
    """Give the pane a known size and return its resting (pre-drag)
    transform, so a test can compute pane-pixel press/drag targets that map
    back to exact image coordinates."""
    pane = dialog.sprite_preview
    pane.resize(240, PREVIEW_HEIGHT)
    return pane, pane._transform()


def _drag(pane, transform, press_at: Point, drag_to: Point) -> None:
    """Press on `press_at` (in image pixels), move and release at `drag_to`,
    with every pane coordinate computed through `transform`, the frozen
    transform a real gesture would hold throughout.

    **The move is sent twice.** `OffsetsTool.on_release` ignores the (x, y)
    it is handed and commits whatever `on_move` last recorded, so a single
    move already lands the drag before an unfrozen transform has anything to
    have drifted from: at that first move, `content_rect` still reflects the
    press-time offset, since the tool has not yet reported the new one back.
    A second move at the *same* pane pixel is what exposes a transform that
    was recomputed rather than held: by then `content_rect` has widened to
    the first move's point, and a fresh transform maps the unchanged pane
    pixel somewhere else entirely.
    """
    press = transform.to_pane(float(press_at.x), float(press_at.y))
    target = transform.to_pane(float(drag_to.x), float(drag_to.y))
    _send_pane_mouse(pane, QEvent.MouseButtonPress, press.toPoint())
    _send_pane_mouse(pane, QEvent.MouseMove, target.toPoint())
    _send_pane_mouse(pane, QEvent.MouseMove, target.toPoint())
    _send_pane_mouse(pane, QEvent.MouseButtonRelease, target.toPoint())


def test_a_pane_drag_lands_in_the_document_and_the_boxes_as_one_history_item(
    dialog, opened
):
    """The happy path the other pane-drag controls below assume works."""
    pane, transform = _prepare_pane(dialog)
    _drag(pane, transform, Point(3, 4), Point(6, 2))
    assert opened.document.offsets == Point(6, 2)
    assert (dialog.x_box.value(), dialog.y_box.value()) == (6, 2)
    assert len(opened.document.history.undo_items()) == 1


def test_a_pane_drag_off_image_lands_at_the_press_time_scale(dialog, opened):
    """The frozen-transform control. A drag that stays inside the image rect
    cannot discriminate: `content_rect` never changes, so a frozen and an
    unfrozen transform agree either way. This one carries the origin outside
    the 8x6 image, which is what makes `content_rect` grow mid-drag and,
    unfrozen, shrink the fit scale under the cursor while it is still
    pressed. Revert the freeze (recompute the transform in `mouseMoveEvent`/
    `mouseReleaseEvent` instead of reusing `self._press_transform`) and this
    goes red: the release recomputes a shrunk-scale transform and maps the
    same raw pane point to a different image coordinate.
    """
    pane, transform = _prepare_pane(dialog)
    _drag(pane, transform, Point(3, 4), Point(-20, 30))
    assert opened.document.offsets == Point(-20, 30)


def test_a_pane_drag_tracks_on_the_canvas_crosshair(dialog, opened):
    """The fan-out control. Revert the second call in `_on_drag_preview`
    (the `self._window.canvas.set_offset_preview(point)` line) and this goes
    red: the canvas crosshair sits frozen at the old value for the whole drag
    while both surfaces are on screen.
    """
    pane, transform = _prepare_pane(dialog)
    press = transform.to_pane(3.0, 4.0)
    target = transform.to_pane(6.0, 2.0)
    _send_pane_mouse(pane, QEvent.MouseButtonPress, press.toPoint())
    _send_pane_mouse(pane, QEvent.MouseMove, target.toPoint())
    assert opened.canvas.offset_preview == Point(6, 2)


def test_the_boxes_track_a_pane_drag_before_release(dialog, opened):
    """Live tracking, asserted mid-gesture so a release's own restate cannot
    be the thing making it pass. The happy-path test already checks the
    boxes *after* release, where `_on_pane_release` triggers
    `refresh_from_document` regardless of whether `_on_drag_preview` ever
    touched them itself; that path alone would pass even with no live
    tracking at all. Revert the two `box.show_value(...)` calls in
    `_on_drag_preview` and this goes red, with the boxes stuck at (3, 4).
    """
    pane, transform = _prepare_pane(dialog)
    press = transform.to_pane(3.0, 4.0)
    target = transform.to_pane(6.0, 2.0)
    _send_pane_mouse(pane, QEvent.MouseButtonPress, press.toPoint())
    _send_pane_mouse(pane, QEvent.MouseMove, target.toPoint())
    assert (dialog.x_box.value(), dialog.y_box.value()) == (6, 2)


def test_a_pane_click_on_the_handle_without_moving_records_nothing(window):
    """`OffsetsTool.on_release`'s existing grabbed-and-not-moved guard,
    reached through the new pane handlers rather than through the canvas:
    the case that stops merely opening the editor from adding a `grAb` chunk
    to a file that never had one.
    """
    window._adopt_document(_document(None), None)
    window.show_offsets_editor()
    dialog = window._offsets_dialog
    pane, transform = _prepare_pane(dialog)
    handle = transform.to_pane(0.0, 0.0).toPoint()
    _send_pane_mouse(pane, QEvent.MouseButtonPress, handle)
    _send_pane_mouse(pane, QEvent.MouseButtonRelease, handle)
    assert window.document.offsets is None
    assert len(window.document.history.undo_items()) == 0
    dialog.close()


# ----------------------------------------------------------------------
# The HUD pane drags the image on the screen
# ----------------------------------------------------------------------

HUD_SCALE = 2


def _prepare_hud_pane(dialog):
    """The HUD pane at exactly `HUD_SCALE` pane pixels per screen pixel, so a
    travel in screen pixels converts to whole pane pixels."""
    dialog.view_choice.setCurrentIndex(1)
    pane = dialog.hud_preview
    width, height = HUD_SCREEN_SIZE
    pane.resize(
        width * HUD_SCALE + 2 * PREVIEW_MARGIN, height * HUD_SCALE + 2 * PREVIEW_MARGIN
    )
    assert pane._transform().scale == HUD_SCALE
    return pane


def _hud_press_and_move(pane, dx: int, dy: int):
    """Press mid-screen and move by (dx, dy) screen pixels; returns the
    release position so the caller decides when to let go."""
    start = QPointF(100.0, 80.0)
    end = QPointF(start.x() + dx * HUD_SCALE, start.y() + dy * HUD_SCALE)
    _send_pane_mouse(pane, QEvent.MouseButtonPress, start.toPoint())
    _send_pane_mouse(pane, QEvent.MouseMove, end.toPoint())
    return end.toPoint()


def test_a_hud_drag_moves_the_image_and_records_one_history_item(dialog, opened):
    """Grab-and-move: dragging right and down by (5, 7) screen pixels moves
    the image's top-left by the same amount, so the offset goes from (3, 4)
    to (3 - 5, 4 - 7). Flip the sign in `HudPreview._reflected` and this
    goes red with (8, 11)."""
    pane = _prepare_hud_pane(dialog)
    end = _hud_press_and_move(pane, 5, 7)
    _send_pane_mouse(pane, QEvent.MouseButtonRelease, end)
    assert opened.document.offsets == Point(-2, -3)
    assert len(opened.document.history.undo_items()) == 1


def test_a_hud_drag_tracks_live_before_release(dialog, opened):
    """Mid-gesture, the boxes, the HUD placement and the Sprite pane's
    crosshair already show the dragged value."""
    pane = _prepare_hud_pane(dialog)
    end = _hud_press_and_move(pane, -4, 6)
    try:
        assert (dialog.x_box.value(), dialog.y_box.value()) == (7, -2)
        assert pane.image_rect() == QRectF(-7.0, 2.0, 8.0, 6.0)
        assert dialog.sprite_preview._shown_at == Point(7, -2)
        assert opened.document.offsets == Point(3, 4)
    finally:
        _send_pane_mouse(pane, QEvent.MouseButtonRelease, end)


def test_a_hud_sub_pixel_jiggle_records_nothing(dialog, opened):
    """Under one screen pixel of travel, either way, is not a move."""
    pane = _prepare_hud_pane(dialog)
    start = QPointF(100.0, 80.0).toPoint()
    _send_pane_mouse(pane, QEvent.MouseButtonPress, start)
    _send_pane_mouse(pane, QEvent.MouseMove, start - QPointF(1.0, 1.0).toPoint())
    _send_pane_mouse(pane, QEvent.MouseButtonRelease, start - QPointF(1.0, 1.0).toPoint())
    assert opened.document.offsets == Point(3, 4)
    assert len(opened.document.history.undo_items()) == 0


def test_a_hud_click_without_moving_adds_no_offset(window):
    """A press anywhere grabs rather than places, so a click on a file with
    no `grAb` chunk leaves it without one."""
    window._adopt_document(_document(None), None)
    window.show_offsets_editor()
    dialog = window._offsets_dialog
    pane = _prepare_hud_pane(dialog)
    at = QPointF(200.0, 150.0).toPoint()
    _send_pane_mouse(pane, QEvent.MouseButtonPress, at)
    _send_pane_mouse(pane, QEvent.MouseButtonRelease, at)
    assert window.document.offsets is None
    assert len(window.document.history.undo_items()) == 0
    dialog.close()


def test_a_hud_drag_undoes_in_one_step(dialog, opened):
    pane = _prepare_hud_pane(dialog)
    end = _hud_press_and_move(pane, 10, 0)
    _send_pane_mouse(pane, QEvent.MouseButtonRelease, end)
    assert opened.document.offsets == Point(-7, 4)
    opened.undo()
    assert opened.document.offsets == Point(3, 4)
    assert (dialog.x_box.value(), dialog.y_box.value()) == (3, 4)
