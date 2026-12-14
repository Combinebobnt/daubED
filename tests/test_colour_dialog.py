"""The colour picker dialog: one colour, shown as wheel, rows, hex and swatch.

Driven by `accept()`/`reject()` and by the fields' own signals rather than by
`exec_()`, which would block offscreen (`conftest.py`'s guard fails a test
that reaches it unpatched). The one exception is Enter in the hex field,
which needs the real key and the real default button, so that test shows the
dialog non-modally.
"""

from __future__ import annotations

import pytest
from PyQt5.QtCore import QCoreApplication, QEvent, QPoint, Qt
from PyQt5.QtGui import QMouseEvent
from PyQt5.QtTest import QTest
from PyQt5.QtWidgets import QApplication, QDialog, QDialogButtonBox

from daubed.ui import colour_dialog
from daubed.ui.colour_dialog import (
    CAPTION_GAP,
    RECENT_EMPTY_TIP,
    ColourDialog,
    ColourSwatches,
    PickerSwatchGrid,
    ask_colour,
    ask_colour_hsv,
)
from daubed.ui.colours_panel import HEX_TIP, hs_at, hsv_to_rgb
from daubed.ui.favourites_strip import FavouritesScrollArea
from daubed.ui.theme import apply_theme


@pytest.fixture
def dialog(qapp):
    widget = ColourDialog((51, 102, 153, 128), "Primary colour")
    yield widget
    widget.close()
    widget.deleteLater()


def _shown(dialog):
    return [dialog.fields[key].value() for key in "rgbhsva"]


# ----------------------------------------------------------------------
# Opening
# ----------------------------------------------------------------------


def test_it_opens_on_the_colour_it_was_given(dialog):
    assert dialog.windowTitle() == "Primary colour"
    assert dialog.rgba == (51, 102, 153, 128)
    assert dialog.hex_edit.text() == "33669980"
    assert _shown(dialog) == [51, 102, 153, 210, 67, 60, 128]
    assert dialog.old_swatch.color == dialog.new_swatch.color == (51, 102, 153, 128)


def test_the_rows_use_the_docks_scales(dialog):
    """H in degrees, S and V in percent, the rest 0-255: the dock's own
    sliders, where Qt's dialog ran S and V 0-255."""
    maxima = {key: dialog.fields[key].spin.maximum() for key in "rgbhsva"}
    assert maxima == {"r": 255, "g": 255, "b": 255, "h": 359, "s": 100, "v": 100, "a": 255}


def test_the_hex_field_is_the_docks(dialog):
    assert dialog.hex_edit.maxLength() == 8
    assert dialog.hex_edit.toolTip() == HEX_TIP


def test_an_hsv_seed_shows_the_remembered_hue_for_a_grey(qapp):
    """A grey has no hue of its own, so without the seed the dialog would
    open on red whatever the dock's H slider said."""
    widget = ColourDialog((128, 128, 128, 255), "Primary colour", hsv=(240, 0, 128))
    try:
        assert widget.fields["h"].value() == 240
        widget.fields["s"].setValue(100)
        assert widget.rgba == (0, 0, 128, 255)
    finally:
        widget.deleteLater()


# ----------------------------------------------------------------------
# Every field follows every other
# ----------------------------------------------------------------------


def test_hex_moves_every_row_the_wheel_and_the_new_swatch(dialog):
    dialog.hex_edit.setText("FF000040")
    dialog.hex_edit.editingFinished.emit()
    assert dialog.rgba == (255, 0, 0, 0x40)
    assert _shown(dialog) == [255, 0, 0, 0, 100, 100, 0x40]
    assert dialog.wheel.marker == (0, 255)
    assert dialog.wheel.value == 255
    assert dialog.new_swatch.color == (255, 0, 0, 0x40)
    assert dialog.old_swatch.color == (51, 102, 153, 128)


def test_a_spin_box_moves_hex_and_the_wheel_marker(dialog):
    dialog.fields["h"].spin.setValue(90)
    hue, saturation, value = dialog.hsv
    assert hue == 90
    assert dialog.rgba == (*hsv_to_rgb(90, saturation, value), 128)
    assert dialog.hex_edit.text() == "{:02X}{:02X}{:02X}80".format(*dialog.rgba[:3])
    assert dialog.wheel.marker == (90, saturation)


def test_a_slider_moves_its_spin_box_and_the_colour(dialog):
    dialog.fields["r"].slider.setValue(200)
    assert dialog.fields["r"].spin.value() == 200
    assert dialog.rgba == (200, 102, 153, 128)


def test_a_wheel_pick_sets_hue_and_saturation_and_keeps_value_and_alpha(dialog):
    _hue, _saturation, value = dialog.hsv
    dialog.wheel.picked_hs.emit(120, 255)
    assert dialog.hsv == (120, 255, value)
    assert dialog.rgba == (*hsv_to_rgb(120, 255, value), 128)
    assert [dialog.fields[key].value() for key in "hs"] == [120, 100]


def test_a_click_on_the_wheel_picks_where_it_lands(dialog):
    """Through the real widget, so the wheel's edge in the dialog is the one
    `hs_at` is asked about."""
    QTest.mouseClick(dialog.wheel, Qt.LeftButton, Qt.NoModifier, QPoint(170, 60))
    assert dialog.hsv[:2] == hs_at(dialog.wheel.width(), 170, 60)
    assert dialog.rgba[3] == 128


def test_the_wheel_dims_with_value(dialog):
    dialog.fields["v"].setValue(50)
    assert dialog.wheel.value == 128


def test_the_s_and_v_bars_follow_the_hue(dialog):
    dialog.fields["h"].setValue(120)
    assert "rgb(0, 255, 0)" in dialog.fields["s"].slider.styleSheet()
    assert "rgb(0, 255, 0)" in dialog.fields["v"].slider.styleSheet()


def test_a_grey_typed_as_hex_keeps_the_hue(dialog):
    dialog.hex_edit.setText("808080")
    dialog.hex_edit.editingFinished.emit()
    assert dialog.hsv == (210, 0, 128)


def test_leaving_the_hex_field_unchanged_keeps_an_exact_hue(dialog):
    """Focus-out also finishes editing. Re-applying the same RGB would
    recompute hue from it and lose one set exactly at low saturation."""
    dialog.fields["s"].setValue(1)
    dialog.fields["h"].setValue(37)
    exact = dialog.hsv
    dialog.hex_edit.editingFinished.emit()
    assert dialog.hsv == exact


def test_clicking_old_restores_the_start_colour(qapp):
    widget = ColourDialog((128, 128, 128, 200), "Primary colour", hsv=(300, 0, 128))
    try:
        widget.hex_edit.setText("00FF00")
        widget.hex_edit.editingFinished.emit()
        assert widget.rgba == (0, 255, 0, 255)
        QTest.mouseClick(widget.old_swatch, Qt.LeftButton)
        assert widget.rgba == (128, 128, 128, 200)
        assert widget.hsv == (300, 0, 128)
        assert widget.hex_edit.text() == "808080C8"
        assert widget.fields["h"].value() == 300
    finally:
        widget.deleteLater()


# ----------------------------------------------------------------------
# Results
# ----------------------------------------------------------------------


def test_ask_colour_returns_none_on_cancel(qapp, monkeypatch):
    monkeypatch.setattr(ColourDialog, "exec_", lambda self: QDialog.Rejected)
    assert ask_colour(None, (1, 2, 3, 4), "Primary colour") is None
    assert ask_colour_hsv(None, (1, 2, 3, 4), "Primary colour") is None


def test_ask_colour_returns_the_new_colour_on_ok(qapp, monkeypatch):
    def pick(self):
        self.hex_edit.setText("11223380")
        self.hex_edit.editingFinished.emit()
        return QDialog.Accepted

    monkeypatch.setattr(ColourDialog, "exec_", pick)
    assert ask_colour(None, (1, 2, 3, 4), "Primary colour") == (0x11, 0x22, 0x33, 0x80)


def test_the_result_carries_the_dialogs_exact_hsv(qapp, monkeypatch):
    """Recomputing HSV from the rounded RGB would move this hue."""

    def pick(self):
        self.fields["h"].setValue(37)
        return QDialog.Accepted

    monkeypatch.setattr(ColourDialog, "exec_", pick)
    rgba, hsv = ask_colour_hsv(None, (100, 98, 98, 255), "Primary colour", hsv=(0, 5, 100))
    assert hsv == (37, 5, 100)
    assert rgba == (*hsv_to_rgb(37, 5, 100), 255)


# ----------------------------------------------------------------------
# Keyboard
# ----------------------------------------------------------------------


def _focused_control(expected):
    """The control holding focus, read through a spin box's inner line edit."""
    widget = QApplication.focusWidget()
    while widget is not None and widget not in expected:
        widget = widget.parentWidget()
    return widget


def test_the_tab_order_is_hex_then_each_row_then_old_then_the_buttons(dialog):
    """Each row is one Tab stop (its spin box: the slider takes click focus
    only), and the wheel and the New swatch take none. Pressed for real, on
    a shown dialog, round the whole cycle back to the hex field."""
    expected = [dialog.hex_edit]
    expected += [dialog.fields[key].spin for key in "rgbhsva"]
    expected.append(dialog.old_swatch)
    expected += dialog.buttons.buttons()

    dialog.show()
    QApplication.setActiveWindow(dialog)
    dialog.hex_edit.setFocus()
    QApplication.processEvents()
    seen = [_focused_control(expected)]
    for _ in expected:
        QTest.keyClick(QApplication.focusWidget(), Qt.Key_Tab)
        seen.append(_focused_control(expected))
    assert seen == [*expected, dialog.hex_edit]
    assert dialog.wheel.focusPolicy() == Qt.NoFocus
    assert all(
        dialog.fields[key].slider.focusPolicy() == Qt.ClickFocus for key in "rgbhsva"
    )


def test_every_row_label_is_a_mnemonic_buddy(dialog):
    from PyQt5.QtWidgets import QLabel

    buddies = {
        label.text(): label.buddy() for label in dialog.findChildren(QLabel) if label.buddy()
    }
    assert buddies == {
        "He&x": dialog.hex_edit,
        **{f"&{key.upper()}": dialog.fields[key].spin for key in "rgbhsva"},
    }


def test_enter_in_the_hex_field_applies_it_and_accepts(qapp):
    """For real: the default button exists only once the dialog is shown, and
    Return must reach it after the line edit has applied the value.

    Revert: disconnect `_on_hex_edited`; the accepted colour is then the
    start colour.
    """
    widget = ColourDialog((1, 2, 3, 255), "Primary colour")
    try:
        widget.show()
        QApplication.processEvents()
        assert widget.buttons.button(QDialogButtonBox.Ok).isDefault()
        widget.hex_edit.setFocus()
        widget.hex_edit.selectAll()
        QTest.keyClicks(widget.hex_edit, "336699")
        QTest.keyClick(widget.hex_edit, Qt.Key_Return)
        assert widget.result() == QDialog.Accepted
        assert not widget.isVisible()
        assert widget.rgba == (0x33, 0x66, 0x99, 255)
    finally:
        widget.close()
        widget.deleteLater()


def test_escape_cancels(qapp):
    widget = ColourDialog((1, 2, 3, 255), "Primary colour")
    try:
        widget.show()
        QApplication.processEvents()
        QTest.keyClick(widget.hex_edit, Qt.Key_Escape)
        assert widget.result() == QDialog.Rejected
        assert not widget.isVisible()
    finally:
        widget.close()
        widget.deleteLater()


def test_the_dialog_does_not_import_back_into_the_panel():
    """The dialog builds on `colours_panel` and `option_fields`; neither may
    import it, or the two modules would load each other."""
    import inspect

    from daubed.ui import colours_panel, option_fields

    for module in (colours_panel, option_fields):
        source = inspect.getsource(module)
        assert "daubed.ui.colour_dialog" not in source
        assert "import colour_dialog" not in source
    assert colour_dialog.ColourDialog is ColourDialog


# Optional picker grids

PICK = (17, 34, 51, 128)
GREY = (128, 128, 128, 255)
GRIDS = ("recent", "defaults", "favourites")


@pytest.fixture
def swatch_dialog(qapp):
    apply_theme(qapp)
    snapshot = ColourSwatches(*[(PICK, GREY)] * 3)
    widget = ColourDialog((51, 102, 153, 255), "Primary colour", swatches=snapshot)
    yield widget
    _dispose(widget)


def _dispose(widget):
    widget.close()
    widget.deleteLater()
    QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)


def _grid_click(dialog, key, slot=0, button=Qt.LeftButton, *, double=False):
    grid = dialog.swatch_grids[key]
    click = QTest.mouseDClick if double else QTest.mouseClick
    centre = grid.slot_rect(slot).center()
    click(grid, button, Qt.NoModifier, centre)
    if double:
        QTest.mouseRelease(grid, button, Qt.NoModifier, centre)


def test_without_a_snapshot_no_grid_or_scroll_area_is_constructed(dialog):
    assert dialog.swatch_grids == {}
    assert dialog.favourites_scroll is None
    assert not dialog.findChildren(PickerSwatchGrid)
    assert not dialog.findChildren(FavouritesScrollArea)


def test_the_swatch_snapshot_is_frozen():
    snapshot = ColourSwatches((PICK,), (), ())
    assert snapshot.remember is None
    with pytest.raises(AttributeError):
        snapshot.recent = ()


@pytest.mark.parametrize("key", GRIDS)
def test_a_grid_click_syncs_all_colour_views_without_accepting(swatch_dialog, key):
    dialog = swatch_dialog
    accepted = []
    dialog.accepted.connect(lambda: accepted.append(dialog.rgba))
    _grid_click(dialog, key)
    assert dialog.rgba == PICK
    assert dialog.hex_edit.text() == "11223380"
    assert _shown(dialog) == [17, 34, 51, 210, 67, 20, 128]
    assert dialog.new_swatch.color == PICK
    assert dialog.old_swatch.color == (51, 102, 153, 255)
    assert dialog.wheel.marker == (210, 170)
    assert accepted == []


@pytest.mark.parametrize("key", GRIDS)
def test_a_grey_grid_pick_keeps_the_current_hue(swatch_dialog, key):
    swatch_dialog.fields["h"].setValue(123)
    _grid_click(swatch_dialog, key, 1)
    assert swatch_dialog.rgba == GREY
    assert swatch_dialog.hsv == (123, 0, 128)


@pytest.mark.parametrize("key", GRIDS)
def test_a_grid_double_click_sets_the_colour_and_accepts(swatch_dialog, key):
    dialog = swatch_dialog
    dialog.show()
    QApplication.processEvents()
    _grid_click(dialog, key, double=True)
    assert dialog.rgba == PICK
    assert dialog.result() == QDialog.Accepted
    assert not dialog.isVisible()


# Control: remove `EDITABLE = False` from `PickerSwatchGrid`; the drag arms
# and asks to move the colour. (The dialog's filter takes a double-click on a
# swatch before the grid sees it, so that half holds either way.)
@pytest.mark.parametrize("key", GRIDS)
def test_a_grid_drag_moves_nothing_and_a_double_click_still_picks(swatch_dialog, key):
    """The grids subclass the favourites strip but own none of its colours."""
    dialog = swatch_dialog
    dialog.show()
    QApplication.processEvents()
    grid = dialog.swatch_grids[key]
    moves, edits = [], []
    grid.move_requested.connect(lambda *args: moves.append(args))
    grid.edit_requested.connect(edits.append)
    start = grid.slot_rect(0).center()
    end = grid.slot_rect(1).topRight() + QPoint(-1, 2)
    QTest.mousePress(grid, Qt.LeftButton, Qt.NoModifier, start)
    QApplication.sendEvent(
        grid,
        QMouseEvent(
            QEvent.MouseMove, end, grid.mapToGlobal(end),
            Qt.LeftButton, Qt.LeftButton, Qt.NoModifier,
        ),
    )
    dragging = grid.is_dragging
    QTest.mouseRelease(grid, Qt.LeftButton, Qt.NoModifier, end)
    assert dragging is False
    assert moves == []
    assert grid.favourites.colours == (PICK, GREY)

    _grid_click(dialog, key, double=True)
    assert edits == []
    assert dialog.rgba == PICK
    assert dialog.result() == QDialog.Accepted


@pytest.mark.parametrize("key", GRIDS)
def test_a_grid_right_click_does_not_move_the_colour_or_any_ring(swatch_dialog, key):
    dialog = swatch_dialog
    _grid_click(dialog, "recent")
    before = (dialog.rgba, dialog.hsv, dialog.hex_edit.text())
    for double in (False, True):
        _grid_click(dialog, key, 1, Qt.RightButton, double=double)
        assert (dialog.rgba, dialog.hsv, dialog.hex_edit.text()) == before
        assert all(grid.selected_slot == 0 for grid in dialog.swatch_grids.values())
        assert dialog.result() == QDialog.Rejected


def test_double_clicking_empty_grid_space_does_not_accept(swatch_dialog):
    grid = swatch_dialog.swatch_grids["recent"]
    grid.resize(200, grid.swatch_edge())
    QTest.mouseDClick(grid, Qt.LeftButton, Qt.NoModifier, QPoint(199, 1))
    QTest.mouseRelease(grid, Qt.LeftButton, Qt.NoModifier, QPoint(199, 1))
    assert swatch_dialog.rgba == (51, 102, 153, 255)
    assert swatch_dialog.result() == QDialog.Rejected


def test_a_favourite_outside_an_indexed_palette_is_still_clickable(window):
    import numpy as np

    from daubed.core.document import Document
    from daubed.core.geometry import Size
    from daubed.core.layer import Layer, PixelKind
    from daubed.core.palette import Palette

    palette = Palette(
        entries=np.array([(0, 0, 0, 255)] * 5 + [(0, 0, 0, 0)], dtype=np.uint8),
        trns_length=6,
    )
    document = Document(
        size=Size(2, 2), kind=PixelKind.INDEX8, palette=palette,
        layers=[Layer(pixels=np.full((2, 2), 5, dtype=np.uint8))],
    )
    window._adopt_document(document, None)
    assert document.palette.transparent_index == 5
    assert document.palette.index_of(PICK) is None
    dialog = ColourDialog(
        (0, 0, 0, 255), "Recolour Entry", window,
        swatches=ColourSwatches((), (), (PICK,)),
    )
    try:
        grid = dialog.swatch_grids["favourites"]
        assert grid._document is None
        _grid_click(dialog, "favourites")
        assert dialog.rgba == PICK
        assert grid.availability(0).enabled
        assert document.palette.index_of(PICK) is None
        assert document.history.is_clean
    finally:
        _dispose(dialog)


def test_rings_follow_exact_rgba_through_click_spin_and_hex(swatch_dialog):
    dialog = swatch_dialog
    assert all(grid.selected_slot == -1 for grid in dialog.swatch_grids.values())
    _grid_click(dialog, "defaults")
    assert all(grid.selected_slot == 0 for grid in dialog.swatch_grids.values())
    dialog.fields["a"].spin.setValue(129)
    assert all(grid.selected_slot == -1 for grid in dialog.swatch_grids.values())
    dialog.hex_edit.setText("11223380")
    dialog.hex_edit.editingFinished.emit()
    assert all(grid.selected_slot == 0 for grid in dialog.swatch_grids.values())


@pytest.mark.parametrize("key, name, prefix", [
    ("recent", "Recent colours", "Recent"),
    ("defaults", "Default colours", "Defaults"),
    ("favourites", "Favourite colours", "Favourites"),
])
def test_grid_accessible_names_and_hover_tips_name_the_section_and_rgba(
    swatch_dialog, key, name, prefix,
):
    grid = swatch_dialog.swatch_grids[key]
    assert grid.accessibleName() == name
    original_tip = grid.toolTip()
    event = QMouseEvent(
        QEvent.MouseMove, grid.slot_rect(0).center(),
        Qt.NoButton, Qt.NoButton, Qt.NoModifier,
    )
    QApplication.sendEvent(grid, event)
    assert grid.toolTip() == f"{prefix}: 11223380"
    QApplication.sendEvent(grid, QEvent(QEvent.Leave))
    assert grid.toolTip() == original_tip


def test_each_grid_is_captioned_directly_above_it(qapp):
    dialog = ColourDialog(PICK, "Pick", swatches=ColourSwatches((), (), ()))
    try:
        dialog.show()
        qapp.processEvents()
        assert list(dialog.swatch_captions) == list(dialog.swatch_grids)
        bottom = dialog.wheel.geometry().bottom()
        for key, caption in dialog.swatch_captions.items():
            grid = dialog.swatch_grids[key]
            shown = dialog.favourites_scroll if key == "favourites" else grid
            assert caption.text() == grid._section
            assert caption.isVisible()
            assert bottom < caption.geometry().top()
            assert caption.geometry().bottom() < shown.geometry().top()
            bottom = shown.geometry().bottom()
    finally:
        _dispose(dialog)


def test_empty_grids_reserve_a_row_and_explain_what_fills_them(qapp):
    dialog = ColourDialog(PICK, "Pick", swatches=ColourSwatches((), (), ()))
    try:
        assert dialog.swatch_grids["recent"].toolTip() == RECENT_EMPTY_TIP
        assert "Default drawing colours" in dialog.swatch_grids["defaults"].toolTip()
        assert "Favourites" in dialog.swatch_grids["favourites"].toolTip()
        for grid in dialog.swatch_grids.values():
            assert grid.rows_for(200) == 1
            assert grid.heightForWidth(200) == grid.swatch_edge()
    finally:
        _dispose(dialog)


@pytest.mark.parametrize("ask", [ask_colour, ask_colour_hsv])
@pytest.mark.parametrize("outcome", ["changed", "unchanged", "cancelled"])
def test_remember_records_once_only_for_a_changed_accept(qapp, monkeypatch, ask, outcome):
    remembered = []
    snapshot = ColourSwatches((PICK,), (), (), remember=remembered.append)

    def pick(dialog):
        assert dialog.swatch_grids["recent"].favourites.colours == (PICK,)
        if outcome != "unchanged":
            _grid_click(dialog, "recent")
        return QDialog.Rejected if outcome == "cancelled" else QDialog.Accepted

    monkeypatch.setattr(ColourDialog, "exec_", pick)
    result = ask(None, (1, 2, 3, 4), "Pick", swatches=snapshot)
    assert remembered == ([PICK] if outcome == "changed" else [])
    if outcome == "cancelled":
        assert result is None
    else:
        rgba = PICK if outcome == "changed" else (1, 2, 3, 4)
        assert (result if ask is ask_colour else result[0]) == rgba


def test_an_hsv_only_change_is_not_remembered(qapp, monkeypatch):
    remembered = []

    def pick(dialog):
        dialog.fields["h"].setValue(123)
        return QDialog.Accepted

    monkeypatch.setattr(ColourDialog, "exec_", pick)
    result = ask_colour_hsv(
        None, GREY, "Pick", hsv=(240, 0, 128),
        swatches=ColourSwatches((), (), (), remembered.append),
    )
    assert result == (GREY, (123, 0, 128))
    assert remembered == []


def test_with_swatches_the_tab_order_still_skips_all_grids_and_the_scroll_area(
    swatch_dialog,
):
    dialog = swatch_dialog
    expected = [dialog.hex_edit]
    expected += [dialog.fields[key].spin for key in "rgbhsva"]
    expected.append(dialog.old_swatch)
    expected += dialog.buttons.buttons()
    assert all(grid.focusPolicy() == Qt.NoFocus for grid in dialog.swatch_grids.values())
    assert dialog.favourites_scroll.focusPolicy() == Qt.NoFocus
    dialog.show()
    QApplication.setActiveWindow(dialog)
    dialog.hex_edit.setFocus()
    QApplication.processEvents()
    seen = [_focused_control(expected)]
    for _ in expected:
        QTest.keyClick(QApplication.focusWidget(), Qt.Key_Tab)
        seen.append(_focused_control(expected))
    assert seen == [*expected, dialog.hex_edit]


@pytest.mark.parametrize("theme", ["light", "dark"])
def test_full_grids_fit_the_width_and_two_row_height_budget(qapp, theme):
    apply_theme(qapp, theme)
    baseline = ColourDialog(PICK, "Pick")
    snapshot = ColourSwatches(
        tuple((i, 20, 30, 255) for i in range(10)),
        tuple((i, 40, 50, 255) for i in range(27)),
        tuple((i, 60, 70, 255) for i in range(256)),
    )
    full = ColourDialog(PICK, "Pick", swatches=snapshot)
    # First run still has Defaults; only Recent and Favourites can be empty.
    empty = ColourDialog(PICK, "Pick", swatches=ColourSwatches((), snapshot.defaults, ()))
    try:
        for dialog in (baseline, full, empty):
            dialog.show()
        qapp.processEvents()
        edge = full.swatch_grids["recent"].swatch_edge()
        spacing = full.swatch_grids["recent"].parentWidget().layout().spacing()
        captions = sum(
            label.height() + CAPTION_GAP + spacing for label in full.swatch_captions.values()
        )
        assert full.width() == baseline.width() == empty.width()
        assert full.height() <= baseline.height() + 2 * edge + captions, (
            f"{theme}: {baseline.size()} -> {full.size()}, edge={edge}, captions={captions}"
        )
        assert full.height() == empty.height()
        assert full.swatch_grids["recent"].rows_for(200) == 1
        # Row count follows the font-derived swatch edge (2 under xcb, 3 offscreen).
        assert full.swatch_grids["defaults"].rows_for(200) > 1
        for key in ("recent", "defaults"):
            grid = full.swatch_grids[key]
            assert grid.height() >= grid.heightForWidth(grid.width())
        assert full.favourites_scroll.preferred_rows == 2
        assert full.favourites_scroll.verticalScrollBar().isVisible()
        assert full.favourites_scroll.horizontalScrollBarPolicy() == Qt.ScrollBarAlwaysOff
        full.favourites_scroll.verticalScrollBar().setValue(
            full.favourites_scroll.verticalScrollBar().maximum()
        )
        qapp.processEvents()
        grid = full.swatch_grids["favourites"]
        last = grid.slot_rect(255)
        assert -grid.y() <= last.top()
        assert last.bottom() < -grid.y() + full.favourites_scroll.viewport().height()
    finally:
        for dialog in (baseline, full, empty):
            _dispose(dialog)


# The window's side: what it hands the picker, and what it records

BLACK, WHITE, CLEAR = (0, 0, 0, 255), (255, 255, 255, 255), (0, 0, 0, 0)


def _stored_window(qapp, ini):
    from PyQt5.QtCore import QSettings

    from daubed.ui.main_window import MainWindow
    from daubed.ui.settings import WindowSettings

    return MainWindow(settings=WindowSettings(QSettings(str(ini), QSettings.IniFormat)))


def _close_window(qapp, win):
    from tests.qt_teardown import dispose

    win.close()
    dispose(qapp, win)


def _truecolour_document():
    import numpy as np

    from daubed.core.document import Document
    from daubed.core.geometry import Size
    from daubed.core.layer import Layer, PixelKind

    pixels = np.zeros((2, 2, 4), dtype=np.uint8)
    return Document(size=Size(2, 2), kind=PixelKind.RGBA8, layers=[Layer(pixels=pixels)])


def _indexed_document():
    import numpy as np

    from daubed.core.document import Document
    from daubed.core.geometry import Size
    from daubed.core.layer import Layer, PixelKind
    from daubed.core.palette import Palette

    palette = Palette(
        entries=np.array([(9, 9, 9, 255)] * 5 + [CLEAR], dtype=np.uint8), trns_length=6
    )
    return Document(
        size=Size(2, 2), kind=PixelKind.INDEX8, palette=palette,
        layers=[Layer(pixels=np.full((2, 2), 5, dtype=np.uint8))],
    )


def test_window_defaults_lead_with_the_settings_defaults_then_clear_then_starters(
    qapp, tmp_path,
):
    """Stock defaults are starters and collapse into their first place; a
    non-starter default leads instead. Favourites are the live set."""
    from daubed.core.favourites import STARTER_COLOURS, FavouriteColours

    win = _stored_window(qapp, tmp_path / "config.ini")
    try:
        stock = win.colour_swatches()
        rest = tuple(c for c in STARTER_COLOURS if c not in (BLACK, WHITE, CLEAR))
        assert stock.defaults == (BLACK, WHITE, CLEAR, *rest)
        assert stock.favourites == win.favourites.colours
        assert stock.recent == ()
        assert stock.remember == win.remember_colour

        win.set_default_primary_colour("#11223380")
        win.set_default_secondary_colour("#445566ff")
        win._set_favourites(FavouriteColours((PICK,)))
        changed = win.colour_swatches()
        assert changed.defaults == (
            (0x11, 0x22, 0x33, 0x80), (0x44, 0x55, 0x66, 255), CLEAR,
            *(c for c in STARTER_COLOURS if c != CLEAR),
        )
        assert changed.favourites == (PICK,)
    finally:
        _close_window(qapp, win)


def test_a_window_with_no_store_builds_defaults_from_the_panel_defaults(window):
    from daubed.ui.colours_panel import parse_hex_input
    from daubed.ui.settings import (
        DEFAULT_DEFAULT_PRIMARY_COLOUR,
        DEFAULT_DEFAULT_SECONDARY_COLOUR,
    )

    assert window._settings is None
    defaults = window.colour_swatches().defaults
    assert defaults[:3] == (
        parse_hex_input(DEFAULT_DEFAULT_PRIMARY_COLOUR),
        parse_hex_input(DEFAULT_DEFAULT_SECONDARY_COLOUR),
        CLEAR,
    )


def _open_recolour_entry(win, _settings_dialog):
    if win._document is None:
        win._adopt_document(_indexed_document(), None)
    win.recolour_palette_entry()


def _open_default_primary(_win, settings_dialog):
    settings_dialog._choose_default_primary_colour()


def _open_default_secondary(_win, settings_dialog):
    settings_dialog._choose_default_secondary_colour()


@pytest.mark.parametrize("open_picker, allowed", [
    (_open_recolour_entry, set()),
    (_open_default_primary, {"colours/default_primary"}),
    (_open_default_secondary, {"colours/default_secondary"}),
])
def test_every_window_picker_shows_the_grids_and_records_a_changed_ok_for_the_session(
    qapp, tmp_path, monkeypatch, open_picker, allowed,
):
    """Each entry point opens with the window's live snapshot; a changed OK
    heads Recent, a Cancel does not, and no store key records it. A restart
    on the same file starts with Recent empty again."""
    from daubed.core.favourites import FavouriteColours
    from daubed.ui.settings_dialog import SettingsDialog

    ini = tmp_path / "config.ini"
    win = _stored_window(qapp, ini)
    settings_dialog = SettingsDialog(win)
    seen = []

    def drive(dialog, answer):
        # Never raise here: the drawing picker runs this inside a QAction
        # slot, where an exception aborts the whole pytest process.
        grids = dialog.swatch_grids
        seen.append(tuple(grids[key].favourites.colours for key in grids))
        if not grids:
            return QDialog.Rejected
        _grid_click(dialog, "favourites")
        return answer

    try:
        win._set_favourites(FavouriteColours((PICK,)))
        win.remember_colour(GREY)
        stock_defaults = win.colour_swatches().defaults
        backend = win._settings.backend
        backend.sync()
        stored_before = {key: backend.value(key) for key in backend.allKeys()}

        monkeypatch.setattr(ColourDialog, "exec_", lambda d: drive(d, QDialog.Rejected))
        open_picker(win, settings_dialog)
        assert win.recent_colours.colours == (GREY,)

        monkeypatch.setattr(ColourDialog, "exec_", lambda d: drive(d, QDialog.Accepted))
        open_picker(win, settings_dialog)
        assert win.recent_colours.colours == (PICK, GREY)
        assert seen == [((GREY,), stock_defaults, (PICK,))] * 2

        backend.sync()
        stored_after = {key: backend.value(key) for key in backend.allKeys()}
        changed = {
            key for key in stored_before.keys() | stored_after.keys()
            if stored_before.get(key) != stored_after.get(key)
        }
        assert changed <= allowed
    finally:
        settings_dialog.close()
        settings_dialog.deleteLater()
        _close_window(qapp, win)

    restarted = _stored_window(qapp, ini)
    try:
        assert restarted.recent_colours.colours == ()
        assert restarted.colour_swatches().recent == ()
    finally:
        _close_window(qapp, restarted)
