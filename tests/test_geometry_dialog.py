"""The Resize Image / Canvas Size dialog.

Structure, arithmetic and wiring only: whether the real layout looks right is
an eyes-on question no headless run can answer, so it is left to a manual pass.
"""

from __future__ import annotations

import pytest
from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import QDialog, QDialogButtonBox, QLabel

from daubed.core.geom_ops import Anchor
from daubed.core.geometry import Size
from daubed.core.layer import PixelKind
from daubed.core.transform import RESAMPLE_TIPS, Resample
from daubed.ui.geometry_dialog import (
    FILL_INDEXED_UNAVAILABLE,
    FILL_ORDER,
    RESAMPLE_INDEXED_UNAVAILABLE,
    RESAMPLE_ORDER,
    UNIT_PERCENT,
    AnchorSelector,
    FillChoice,
    GeometryDialog,
    Mode,
    aspect_locked_height,
    aspect_locked_width,
    percent_to_pixels,
    pixels_to_percent,
    scaled_by_percent,
)

# ----------------------------------------------------------------------
# Pure arithmetic (Qt-free, no qapp needed)
# ----------------------------------------------------------------------


def test_percent_to_pixels_and_back_round_trip_on_a_clean_ratio():
    assert percent_to_pixels(50, 200) == 100
    assert pixels_to_percent(100, 200) == 50


def test_percent_to_pixels_never_rounds_below_one_pixel():
    assert percent_to_pixels(1, 3) == 1


def test_pixels_to_percent_never_rounds_below_one_percent():
    assert pixels_to_percent(1, 1000) == 1


def test_aspect_locked_height_keeps_the_original_ratio():
    original = Size(200, 100)
    assert aspect_locked_height(original, 50) == 25


def test_aspect_locked_width_keeps_the_original_ratio():
    original = Size(200, 100)
    assert aspect_locked_width(original, 25) == 50


def test_aspect_locked_dimensions_never_round_to_zero():
    # A 1000-wide, 1-tall original asked for a 1px width would compute
    # height 0.001, which has to floor up to a pixel rather than a Size the
    # rest of the program cannot build.
    original = Size(1000, 1)
    assert aspect_locked_height(original, 1) == 1


# ----------------------------------------------------------------------
# The dialog itself
# ----------------------------------------------------------------------


def test_the_dialog_title_is_the_modes_own(qapp):
    resize = GeometryDialog(Size(64, 48), Mode.RESIZE)
    assert resize.windowTitle() == "Resize Image"
    resize.deleteLater()

    canvas_size = GeometryDialog(Size(64, 48), Mode.CANVAS_SIZE)
    assert canvas_size.windowTitle() == "Canvas Size"
    canvas_size.deleteLater()


def test_it_seeds_the_boxes_from_the_original_size(qapp):
    dialog = GeometryDialog(Size(64, 48), Mode.RESIZE)
    assert dialog.width_box.value() == 64
    assert dialog.height_box.value() == 48
    assert dialog.result_size() == Size(64, 48)
    dialog.deleteLater()


def test_the_anchor_selector_only_shows_in_canvas_size_mode(qapp):
    """`isHidden()` rather than `isVisible()`: neither dialog is ever shown
    here, so `isVisible()` reads False for both regardless of `setVisible`,
    since it also requires the whole window chain to be on screen.
    `isHidden()` reflects the widget's own explicit hide state instead."""
    resize = GeometryDialog(Size(64, 48), Mode.RESIZE)
    assert resize.anchor.isHidden() is True
    resize.deleteLater()

    canvas_size = GeometryDialog(Size(64, 48), Mode.CANVAS_SIZE)
    assert canvas_size.anchor.isHidden() is False
    canvas_size.deleteLater()


def test_the_anchor_selector_defaults_to_centre(qapp):
    selector = AnchorSelector()
    assert selector.selected is Anchor.CENTER
    selector.deleteLater()


# ----------------------------------------------------------------------
# The Fill row (Canvas Size only)
# ----------------------------------------------------------------------


def test_the_fill_row_only_shows_in_canvas_size_mode(qapp):
    resize = GeometryDialog(Size(64, 48), Mode.RESIZE)
    assert resize.fill_row.isHidden() is True
    resize.deleteLater()

    canvas_size = GeometryDialog(Size(64, 48), Mode.CANVAS_SIZE)
    assert canvas_size.fill_row.isHidden() is False
    canvas_size.deleteLater()


def test_the_fill_combo_defaults_to_transparent_and_offers_all_five(qapp):
    dialog = GeometryDialog(Size(64, 48), Mode.CANVAS_SIZE)
    assert dialog.fill_choice() is FillChoice.TRANSPARENT
    assert dialog.fill_combo.count() == len(FILL_ORDER)
    for index, choice in enumerate(FILL_ORDER):
        assert dialog.fill_combo.itemData(index) is choice
    dialog.deleteLater()


def test_picking_a_fill_reaches_fill_choice(qapp):
    dialog = GeometryDialog(Size(64, 48), Mode.CANVAS_SIZE)
    dialog.fill_combo.setCurrentIndex(dialog.fill_combo.findData(FillChoice.WHITE))
    assert dialog.fill_choice() is FillChoice.WHITE
    dialog.deleteLater()


def test_only_transparent_is_enabled_on_an_indexed_document(qapp):
    """**The defect this guards against**: `Primary`/`Secondary`/`White`/
    `Black` would silently accept a pick that `_canvas_size_command` cannot
    honour on an indexed document (no built path from an arbitrary colour to
    a palette index), so they must be unpickable, not merely unhonoured."""
    dialog = GeometryDialog(Size(64, 48), Mode.CANVAS_SIZE, kind=PixelKind.INDEX8)
    model = dialog.fill_combo.model()
    for index, choice in enumerate(FILL_ORDER):
        enabled = model.item(index).isEnabled()
        assert enabled == (choice is FillChoice.TRANSPARENT), choice
    dialog.deleteLater()


def test_the_disabled_fill_choices_carry_the_indexed_unavailable_tooltip(qapp):
    """The tooltip, not just the disabled state: nothing before this read
    `Qt.ToolTipRole` back, so the string was deletable with the suite still
    green."""
    dialog = GeometryDialog(Size(64, 48), Mode.CANVAS_SIZE, kind=PixelKind.INDEX8)
    model = dialog.fill_combo.model()
    for index, choice in enumerate(FILL_ORDER):
        tooltip = model.item(index).data(Qt.ToolTipRole)
        if choice is FillChoice.TRANSPARENT:
            assert tooltip is None
        else:
            assert tooltip == FILL_INDEXED_UNAVAILABLE
    dialog.deleteLater()


def test_every_fill_choice_is_enabled_on_a_truecolour_document(qapp):
    dialog = GeometryDialog(Size(64, 48), Mode.CANVAS_SIZE, kind=PixelKind.RGBA8)
    model = dialog.fill_combo.model()
    for index in range(dialog.fill_combo.count()):
        assert model.item(index).isEnabled() is True
    dialog.deleteLater()


def test_the_fill_row_is_hidden_regardless_of_kind_in_resize_mode(qapp):
    dialog = GeometryDialog(Size(64, 48), Mode.RESIZE, kind=PixelKind.INDEX8)
    assert dialog.fill_row.isHidden() is True
    dialog.deleteLater()


# ----------------------------------------------------------------------
# The Resample row (Resize Image, either kind)
# ----------------------------------------------------------------------


def test_the_resample_row_shows_for_a_resize_of_either_kind(qapp):
    truecolour_resize = GeometryDialog(Size(64, 48), Mode.RESIZE, kind=PixelKind.RGBA8)
    assert truecolour_resize.resample_row.isHidden() is False
    truecolour_resize.deleteLater()

    # Control: keeping the `RGBA8` allow-list hid it here; red.
    indexed_resize = GeometryDialog(Size(64, 48), Mode.RESIZE, kind=PixelKind.INDEX8)
    assert indexed_resize.resample_row.isHidden() is False
    indexed_resize.deleteLater()

    canvas_size = GeometryDialog(Size(64, 48), Mode.CANVAS_SIZE, kind=PixelKind.RGBA8)
    assert canvas_size.resample_row.isHidden() is True
    canvas_size.deleteLater()


def test_a_dialog_built_without_a_kind_keeps_the_resample_row_hidden(qapp):
    """The safety default: a caller that forgot `kind` gets no combo whose
    modes the document might not honour."""
    no_kind = GeometryDialog(Size(64, 48), Mode.RESIZE)
    assert no_kind.resample_row.isHidden() is True
    no_kind.deleteLater()


def test_the_resample_combo_defaults_to_nearest_and_offers_every_mode(qapp):
    dialog = GeometryDialog(Size(64, 48), Mode.RESIZE, kind=PixelKind.RGBA8)
    assert dialog.resample_filter() is Resample.NEAREST
    assert dialog.resample_combo.count() == len(RESAMPLE_ORDER) == 6
    for index, filter in enumerate(RESAMPLE_ORDER):
        assert dialog.resample_combo.itemData(index) is filter
        assert dialog.resample_combo.model().item(index).isEnabled() is True
    labels = [dialog.resample_combo.itemText(i) for i in range(dialog.resample_combo.count())]
    assert labels == [
        "Nearest Neighbor", "Bilinear", "Bicubic", "Lanczos", "Supersampling", "RotSprite",
    ]
    dialog.deleteLater()


# Control: dropping the per-item disable left all six pickable; red.
def test_an_indexed_resize_greys_the_four_blending_modes_with_the_reason(qapp):
    dialog = GeometryDialog(Size(64, 48), Mode.RESIZE, kind=PixelKind.INDEX8)
    model = dialog.resample_combo.model()
    assert dialog.resample_combo.count() == 6
    for index, filter in enumerate(RESAMPLE_ORDER):
        item = model.item(index)
        tip = item.data(Qt.ToolTipRole)
        if filter in (Resample.NEAREST, Resample.ROTSPRITE):
            assert item.isEnabled() is True, filter
            assert tip == RESAMPLE_TIPS[filter]
        else:
            assert item.isEnabled() is False, filter
            assert tip == RESAMPLE_INDEXED_UNAVAILABLE
    dialog.deleteLater()


# Control: dropping the per-item `setItemData(..., ToolTipRole)` left every
# entry without a tip; red.
def test_every_resample_entry_carries_its_mode_tip(qapp):
    dialog = GeometryDialog(Size(64, 48), Mode.RESIZE, kind=PixelKind.RGBA8)
    for index, filter in enumerate(RESAMPLE_ORDER):
        tip = dialog.resample_combo.itemData(index, Qt.ToolTipRole)
        assert tip == RESAMPLE_TIPS[filter]
    dialog.deleteLater()


def test_picking_a_resample_filter_reaches_resample_filter(qapp):
    dialog = GeometryDialog(Size(64, 48), Mode.RESIZE, kind=PixelKind.RGBA8)
    dialog.resample_combo.setCurrentIndex(
        dialog.resample_combo.findData(Resample.BICUBIC)
    )
    assert dialog.resample_filter() is Resample.BICUBIC
    dialog.deleteLater()


def test_an_indexed_resize_answers_nearest_by_default_and_can_pick_rotsprite(qapp):
    """A caller reading `resample_filter()` need not branch on document kind
    first: only the two legal choices can be picked there."""
    dialog = GeometryDialog(Size(64, 48), Mode.RESIZE, kind=PixelKind.INDEX8)
    assert dialog.resample_filter() is Resample.NEAREST
    dialog.resample_combo.setCurrentIndex(
        dialog.resample_combo.findData(Resample.ROTSPRITE)
    )
    assert dialog.resample_filter() is Resample.ROTSPRITE
    dialog.deleteLater()


def test_the_anchor_selector_reports_the_clicked_button(qapp):
    selector = AnchorSelector()
    selector.set_selected(Anchor.TOP_RIGHT)
    assert selector.selected is Anchor.TOP_RIGHT
    selector.deleteLater()


def test_every_anchor_button_has_an_accessible_name(qapp):
    """What a screen reader or an AT-SPI driver finds each blank-looking
    button by. Checked state needs no help: a checkable button exposes it."""
    selector = AnchorSelector()
    names = {anchor: button.accessibleName() for anchor, button in selector._buttons.items()}
    assert names == {
        Anchor.TOP_LEFT: "Anchor top left",
        Anchor.TOP: "Anchor top",
        Anchor.TOP_RIGHT: "Anchor top right",
        Anchor.LEFT: "Anchor left",
        Anchor.CENTER: "Anchor centre",
        Anchor.RIGHT: "Anchor right",
        Anchor.BOTTOM_LEFT: "Anchor bottom left",
        Anchor.BOTTOM: "Anchor bottom",
        Anchor.BOTTOM_RIGHT: "Anchor bottom right",
    }
    selector.deleteLater()


def _glyphs(selector) -> dict[Anchor, str]:
    return {anchor: selector.glyph(anchor) for anchor in Anchor}


def test_the_anchor_glyphs_mark_the_choice_and_point_away_from_it(qapp):
    """Paint.NET's grid: the marker on the chosen button, an arrow pointing
    straight away from it on each neighbour, and nothing two steps away.
    Driven both ways a choice can arrive, `set_selected` and a click."""
    selector = AnchorSelector()
    assert _glyphs(selector) == {
        Anchor.TOP_LEFT: "anchor-arrow-up-left",
        Anchor.TOP: "anchor-arrow-up",
        Anchor.TOP_RIGHT: "anchor-arrow-up-right",
        Anchor.LEFT: "anchor-arrow-left",
        Anchor.CENTER: "anchor-marker",
        Anchor.RIGHT: "anchor-arrow-right",
        Anchor.BOTTOM_LEFT: "anchor-arrow-down-left",
        Anchor.BOTTOM: "anchor-arrow-down",
        Anchor.BOTTOM_RIGHT: "anchor-arrow-down-right",
    }

    selector.set_selected(Anchor.TOP_LEFT)
    assert _glyphs(selector) == {
        Anchor.TOP_LEFT: "anchor-marker",
        Anchor.TOP: "anchor-arrow-right",
        Anchor.TOP_RIGHT: "",
        Anchor.LEFT: "anchor-arrow-down",
        Anchor.CENTER: "anchor-arrow-down-right",
        Anchor.RIGHT: "",
        Anchor.BOTTOM_LEFT: "",
        Anchor.BOTTOM: "",
        Anchor.BOTTOM_RIGHT: "",
    }

    selector._buttons[Anchor.BOTTOM].click()
    assert selector.selected is Anchor.BOTTOM
    assert _glyphs(selector) == {
        Anchor.TOP_LEFT: "",
        Anchor.TOP: "",
        Anchor.TOP_RIGHT: "",
        Anchor.LEFT: "anchor-arrow-up-left",
        Anchor.CENTER: "anchor-arrow-up",
        Anchor.RIGHT: "anchor-arrow-up-right",
        Anchor.BOTTOM_LEFT: "anchor-arrow-left",
        Anchor.BOTTOM: "anchor-marker",
        Anchor.BOTTOM_RIGHT: "anchor-arrow-right",
    }
    for anchor, button in selector._buttons.items():
        assert button.icon().isNull() is (selector.glyph(anchor) == ""), anchor
    selector.deleteLater()


def _ink_halves(button, ink) -> tuple[int, int, int, int]:
    """Opaque ink pixels in the button's icon, counted in its top, bottom,
    left and right halves. `.rgb()`, since `QColor ==` also compares spec."""
    image = button.icon().pixmap(16, 16).toImage()
    top = bottom = left = right = 0
    for y in range(image.height()):
        for x in range(image.width()):
            pixel = image.pixelColor(x, y)
            if pixel.alpha() != 255 or pixel.rgb() != ink.rgb():
                continue
            top += y < 8
            bottom += y >= 8
            left += x < 8
            right += x >= 8
    return top, bottom, left, right


def test_an_anchor_arrows_ink_sits_on_the_side_it_points_to(qapp):
    """Names alone would pass with the artwork for "up" drawn pointing down;
    this reads the pixels the buttons actually wear."""
    from daubed.ui import icon_art
    from daubed.ui.theme import apply_palette

    apply_palette(qapp, "light")
    selector = AnchorSelector()
    ink = icon_art.ink_colour()

    top, bottom, _, _ = _ink_halves(selector._buttons[Anchor.TOP], ink)
    assert top > bottom > 0
    _, _, left, right = _ink_halves(selector._buttons[Anchor.LEFT], ink)
    assert left > right > 0
    top, bottom, left, right = _ink_halves(selector._buttons[Anchor.BOTTOM_RIGHT], ink)
    assert bottom > top and right > left
    selector.deleteLater()


def test_a_theme_switch_re_inks_the_anchor_glyphs_in_an_open_dialog(qapp):
    """No explicit reload: the palette change alone has to reach the selector
    inside the dialog, the way `theme.apply_palette` delivers it."""
    from daubed.ui import icon_art
    from daubed.ui.theme import apply_palette

    apply_palette(qapp, "light")
    dialog = GeometryDialog(Size(8, 8), Mode.CANVAS_SIZE)
    top = dialog.anchor._buttons[Anchor.TOP]
    light_ink = icon_art.ink_colour()
    assert sum(_ink_halves(top, light_ink)) > 0

    apply_palette(qapp, "dark")
    dark_ink = icon_art.ink_colour()
    assert dark_ink.rgb() != light_ink.rgb()
    assert sum(_ink_halves(top, dark_ink)) > 0
    assert sum(_ink_halves(top, light_ink)) == 0
    dialog.deleteLater()


def test_the_selected_anchor_re_inks_when_only_its_button_face_changes(qapp):
    from PyQt5.QtGui import QColor, QPalette

    from daubed.ui.theme import apply_theme

    apply_theme(qapp, "light")
    dialog = GeometryDialog(Size(8, 8), Mode.CANVAS_SIZE)
    dialog.show()
    button = dialog.anchor._buttons[Anchor.CENTER]
    palette = button.palette()
    # The marker is checked. Its recessed face, not Window, must control its ink.
    palette.setColor(QPalette.Window, QColor("white"))
    palette.setColor(QPalette.ButtonText, QColor("black"))
    rasters = []
    # The blue raw Button wants white, but the lighter painted face wants black.
    for raw_face, ink in (("#efefef", "black"), ("#5050be", "black"), ("#303030", "white"),
                          ("#efefef", "black")):
        palette.setColor(QPalette.Button, QColor(raw_face))
        button.setPalette(palette)
        assert button.isChecked()
        assert sum(_ink_halves(button, QColor(ink))) >= 20
        rasters.append(button.icon().pixmap(16, 16).toImage())
        visible = button.grab().toImage()
        assert sum(visible.pixelColor(x, y).rgb() == QColor(ink).rgb()
                   for x in range(8, 20) for y in range(8, 20)) >= 20
    assert rasters[0] == rasters[-1] and rasters[0] != rasters[-2]
    dialog.close()
    dialog.deleteLater()


def test_editing_width_with_aspect_locked_moves_height_to_match(qapp):
    dialog = GeometryDialog(Size(200, 100), Mode.RESIZE)
    assert dialog.maintain_aspect.isChecked() is True
    dialog.width_box.setValue(100)
    assert dialog.height_box.value() == 50
    assert dialog.result_size() == Size(100, 50)
    dialog.deleteLater()


def test_editing_height_with_aspect_locked_moves_width_to_match(qapp):
    dialog = GeometryDialog(Size(200, 100), Mode.RESIZE)
    dialog.height_box.setValue(25)
    assert dialog.width_box.value() == 50
    assert dialog.result_size() == Size(50, 25)
    dialog.deleteLater()


def test_unchecking_maintain_aspect_lets_the_two_move_independently(qapp):
    dialog = GeometryDialog(Size(200, 100), Mode.RESIZE)
    dialog.maintain_aspect.setChecked(False)
    dialog.width_box.setValue(150)
    assert dialog.height_box.value() == 100
    assert dialog.result_size() == Size(150, 100)
    dialog.deleteLater()


def test_switching_to_percent_shows_100_for_the_unchanged_size(qapp):
    dialog = GeometryDialog(Size(200, 100), Mode.RESIZE)
    dialog.unit_combo.setCurrentText("Percent")
    assert dialog.width_box.value() == 100
    assert dialog.height_box.value() == 100
    dialog.deleteLater()


def test_a_percent_edit_converts_to_pixels_in_the_result(qapp):
    dialog = GeometryDialog(Size(200, 100), Mode.RESIZE)
    dialog.unit_combo.setCurrentText("Percent")
    dialog.maintain_aspect.setChecked(False)
    dialog.width_box.setValue(50)
    dialog.height_box.setValue(200)
    assert dialog.result_size() == Size(100, 200)
    dialog.deleteLater()


def test_switching_units_and_back_is_exact(qapp):
    """A round trip through Percent must not compound rounding: 50% of 200
    is exactly 100, and switching back to Pixels must read 100, not drift
    from re-deriving a percentage of a percentage."""
    dialog = GeometryDialog(Size(200, 100), Mode.RESIZE)
    dialog.unit_combo.setCurrentText("Percent")
    dialog.maintain_aspect.setChecked(False)
    dialog.width_box.setValue(50)
    dialog.unit_combo.setCurrentText("Pixels")
    assert dialog.width_box.value() == 100
    dialog.deleteLater()


def test_ok_and_cancel_buttons_are_present(qapp):
    dialog = GeometryDialog(Size(64, 48), Mode.RESIZE)
    buttons = dialog.findChild(QDialogButtonBox)
    assert buttons is not None
    assert buttons.button(QDialogButtonBox.Ok) is not None
    assert buttons.button(QDialogButtonBox.Cancel) is not None
    dialog.deleteLater()


def test_accept_and_reject_set_the_dialogs_result(qapp):
    dialog = GeometryDialog(Size(64, 48), Mode.RESIZE)
    dialog.accept()
    assert dialog.result() == QDialog.Accepted
    dialog.deleteLater()

    dialog2 = GeometryDialog(Size(64, 48), Mode.RESIZE)
    dialog2.reject()
    assert dialog2.result() == QDialog.Rejected
    dialog2.deleteLater()


# ----------------------------------------------------------------------
# A size over several images
# ----------------------------------------------------------------------


def test_scaled_by_percent_scales_each_dimension_and_clamps():
    assert scaled_by_percent(Size(64, 64), 50, 50) == Size(32, 32)
    assert scaled_by_percent(Size(30, 17), 50, 50) == Size(15, 8)
    assert scaled_by_percent(Size(3, 3), 10, 10) == Size(1, 1)


def _percent_dialog(qapp, value: int) -> GeometryDialog:
    dialog = GeometryDialog(Size(128, 128), Mode.RESIZE)
    dialog.unit_combo.setCurrentText(UNIT_PERCENT)
    dialog.width_box.setValue(value)
    return dialog


def test_percent_gives_each_image_its_own_scaled_size(qapp):
    """Named control: answering `result_size()` for every size fails the 30x17 row."""
    dialog = _percent_dialog(qapp, 50)
    assert dialog.result_size() == Size(64, 64)
    assert dialog.result_size_for(Size(128, 128)) == Size(64, 64)
    assert dialog.result_size_for(Size(64, 64)) == Size(32, 32)
    assert dialog.result_size_for(Size(30, 17)) == Size(15, 8)
    dialog.deleteLater()


def test_pixels_gives_every_image_the_same_size(qapp):
    dialog = GeometryDialog(Size(128, 128), Mode.RESIZE)
    dialog.maintain_aspect.setChecked(False)
    dialog.width_box.setValue(40)
    dialog.height_box.setValue(20)
    for size in (Size(128, 128), Size(64, 64), Size(30, 17)):
        assert dialog.result_size_for(size) == Size(40, 20)
    dialog.deleteLater()


def test_the_size_note_shows_only_when_given(qapp):
    plain = GeometryDialog(Size(8, 8), Mode.RESIZE)
    noted = GeometryDialog(Size(8, 8), Mode.CANVAS_SIZE, size_note="They differ.")
    assert plain.size_note.isHidden()
    assert not noted.size_note.isHidden()
    assert noted.size_note.text() == "They differ."
    plain.deleteLater()
    noted.deleteLater()


def test_every_mnemonic_label_has_a_buddy_so_qt_hides_its_ampersand(qapp):
    """A QLabel with no buddy renders its `&` literally ("&Units:")."""
    for mode in Mode:
        dialog = GeometryDialog(Size(64, 48), mode, kind=PixelKind.RGBA8)
        buddies = {
            label.text(): label.buddy()
            for label in dialog.findChildren(QLabel)
            if "&" in label.text().replace("&&", "")
        }
        assert all(buddies.values()), (mode, buddies)
        assert buddies["&Units:"] is dialog.unit_combo
        assert buddies["&Fill:"] is dialog.fill_combo
        assert buddies["&Resample:"] is dialog.resample_combo
        dialog.deleteLater()


def test_resize_says_shrinking_widens_the_filtered_modes_reach(qapp):
    """The shared resample table describes the kernel at its own size; Resize
    stretches it by the scale when shrinking, so its items must say so."""
    from daubed.core.transform import Resample

    dialog = GeometryDialog(Size(64, 48), Mode.RESIZE, kind=PixelKind.RGBA8)
    for filter in (Resample.BILINEAR, Resample.BICUBIC, Resample.LANCZOS3):
        index = RESAMPLE_ORDER.index(filter)
        assert "shrinking" in dialog.resample_combo.itemData(index, Qt.ToolTipRole)
    dialog.deleteLater()


@pytest.mark.parametrize("by_selection", [False, True])
def test_a_greyed_item_says_which_image_is_indexed(qapp, by_selection):
    from daubed.ui.geometry_dialog import (
        FILL_SELECTION_INDEXED_UNAVAILABLE,
        RESAMPLE_SELECTION_INDEXED_UNAVAILABLE,
    )

    expected_resample, expected_fill = (
        (RESAMPLE_SELECTION_INDEXED_UNAVAILABLE, FILL_SELECTION_INDEXED_UNAVAILABLE)
        if by_selection
        else (RESAMPLE_INDEXED_UNAVAILABLE, FILL_INDEXED_UNAVAILABLE)
    )
    for mode, combo, expected in (
        (Mode.RESIZE, "resample_combo", expected_resample),
        (Mode.CANVAS_SIZE, "fill_combo", expected_fill),
    ):
        dialog = GeometryDialog(
            Size(64, 48), mode, kind=PixelKind.INDEX8, indexed_by_selection=by_selection
        )
        box = getattr(dialog, combo)
        greyed = [
            box.itemData(i, Qt.ToolTipRole)
            for i in range(box.count())
            if not box.model().item(i).isEnabled()
        ]
        assert greyed and set(greyed) == {expected}
        dialog.deleteLater()
