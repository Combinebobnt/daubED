"""`HueSaturationDialog`: the range selector, the re-pointed fields, the range
bar's drags and the output strip.

Built through `dialog_for(HueSaturationOperation.dialog)` wherever the key
matters, the way `tests/test_levels_dialog.py` builds Levels.
"""

from __future__ import annotations

import numpy as np
import pytest
from ops_fixtures import indexed_doc, rgba_doc
from PyQt5.QtCore import QEvent, QPoint, QPointF, Qt
from PyQt5.QtGui import QMouseEvent
from PyQt5.QtTest import QTest
from PyQt5.QtWidgets import QApplication, QDialog, QDialogButtonBox

from daubed import preset_store
from daubed.core.preview import TransformPreview
from daubed.ops.hue_saturation import HueSaturationOperation, option_name
from daubed.ui import preset_row
from daubed.ui.custom_dialogs import dialog_for
from daubed.ui.hue_range_bar import HueRangeBar
from daubed.ui.hue_saturation_dialog import (
    EDITED_MARK,
    SECTIONS,
    SPECTRUM,
    HueSaturationDialog,
)

RED = np.array([[255, 0, 0]], dtype=np.uint8)
BLUE = np.array([[0, 0, 255]], dtype=np.uint8)


class _Spy:
    def __init__(self):
        self.specs = []

    def __call__(self, spec):
        self.specs.append(spec)

    @property
    def last(self):
        return self.specs[-1]


def _open(document=None, operation=None, spy=None, section="master"):
    """Build the dialog the way `run_operation` does, by the operation's key,
    showing `section`."""
    operation = operation or HueSaturationOperation()
    dialog = dialog_for(operation.dialog)(operation, document, None, preview=spy)
    _show_section(dialog, section)
    dialog.adjustSize()
    dialog.layout().activate()
    return dialog


def _show_section(dialog, section: str) -> None:
    dialog.range_combo.setCurrentIndex(dialog.range_combo.findData(section))


def _core_drag(bar, *angles: float) -> None:
    """Press on the core row at the first angle, move through the rest by the
    same travel (unwrapped, so past the strip's ends too), release."""
    y = bar.SPECTRUM_HEIGHT + bar.BAND_HEIGHT // 2
    first = bar.x_for_hue(angles[0]) if isinstance(bar, HueRangeBar) else bar.x_for_angle(angles[0])
    scale = bar._plot_width() / bar.SPAN
    points = [QPoint(round(first + (angle - angles[0]) * scale), y) for angle in angles]
    QTest.mousePress(bar, Qt.LeftButton, Qt.NoModifier, points[0])
    for point in points[1:]:
        # Sent directly: `QTest.mouseMove` moves the real cursor, which reaches
        # no widget that has not been shown.
        move = QMouseEvent(
            QEvent.MouseMove, QPointF(point), Qt.NoButton, Qt.LeftButton, Qt.NoModifier
        )
        QApplication.sendEvent(bar, move)
    QTest.mouseRelease(bar, Qt.LeftButton, Qt.NoModifier, points[-1])


def _core(dialog, section: str) -> tuple[int, int]:
    values = dialog.values()
    return values[option_name(section, "core_start")], values[option_name(section, "core_end")]


# ----------------------------------------------------------------------
# The named control
# ----------------------------------------------------------------------


# Control: reverted by pointing the fields at Master whatever the selector
# shows; this goes red.
def test_a_field_edit_lands_on_the_showing_range(qapp):
    """Reds' hue +120 takes pure red to pure green and leaves pure blue alone,
    and Master's own hue stays 0."""
    spy = _Spy()
    dialog = _open(rgba_doc(), spy=spy, section="reds")
    dialog.fields["hue"].setValue(120)
    assert dialog.values()["reds_hue"] == 120
    assert dialog.values()["hue"] == 0
    assert spy.last.transform(RED).tolist() == [[0, 255, 0]]
    assert spy.last.transform(BLUE).tolist() == BLUE.tolist()


# ----------------------------------------------------------------------
# The seam
# ----------------------------------------------------------------------


def test_the_hue_saturation_key_names_this_dialog():
    assert HueSaturationOperation.dialog == "hue_saturation"
    assert dialog_for("hue_saturation") is HueSaturationDialog


def test_running_hue_saturation_opens_the_hand_built_dialog_and_applies_on_accept(
    window, monkeypatch
):
    import daubed.ui.operation_dialog as operation_dialog

    def refuse(self):
        raise AssertionError("the generated dialog was opened")

    def accept(self):
        # Blues, since the fixture palette is bluish greys that Reds never reaches.
        self._set("blues_hue", 120)
        return QDialog.Accepted

    monkeypatch.setattr(operation_dialog.OperationDialog, "exec_", refuse)
    monkeypatch.setattr(HueSaturationDialog, "exec_", accept)
    document = indexed_doc()
    before = np.asarray(document.palette.entries).copy()
    window._document = document
    window.run_operation("hue_saturation")

    assert np.asarray(document.palette.entries)[0].tolist() == [16, 10, 30, 255]
    assert before[0].tolist() == [10, 20, 30, 255]
    assert [item.description for item in document.history.undo_items()] == ["Hue / Saturation"]
    assert window.canvas.preview is None
    assert window._operation("hue_saturation").option("blues_hue") == 120


def test_ctrl_shift_u_opens_the_hand_built_dialog_through_the_real_shortcut(
    window, tmp_path, monkeypatch
):
    import daubed.ui.operation_dialog as operation_dialog
    from daubed.io import png_doc

    opened = []

    def refuse(self):
        raise AssertionError("the generated dialog was opened")

    def reject(self):
        opened.append(type(self))
        return QDialog.Rejected

    monkeypatch.setattr(operation_dialog.OperationDialog, "exec_", refuse)
    monkeypatch.setattr(HueSaturationDialog, "exec_", reject)
    path = tmp_path / "indexed.png"
    png_doc.save(indexed_doc(), path)
    window.load_path(path)
    window.show()
    QApplication.setActiveWindow(window)
    QTest.qWaitForWindowExposed(window)
    window.canvas.setFocus(Qt.OtherFocusReason)

    QTest.keyClick(window.canvas, Qt.Key_U, Qt.ControlModifier | Qt.ShiftModifier)

    assert opened == [HueSaturationDialog]
    assert window.document.history.undo_items() == ()
    assert window.canvas.preview is None


def test_cancel_after_an_edit_records_nothing_and_one_undo_restores_an_accepted_run(
    window, monkeypatch
):
    answers = iter([QDialog.Rejected, QDialog.Accepted])
    previews = []

    def exec_(self):
        self._set("blues_hue", 120)
        self._changed()
        previews.append(window.canvas.preview)
        return next(answers)

    monkeypatch.setattr(HueSaturationDialog, "exec_", exec_)
    document = indexed_doc()
    window._document = document
    before = np.asarray(document.palette.entries).copy()
    indices = document.layers[0].pixels.copy()

    window.run_operation("hue_saturation")
    assert isinstance(previews[0], TransformPreview)
    assert window.canvas.preview is None
    assert document.history.undo_items() == ()
    np.testing.assert_array_equal(np.asarray(document.palette.entries), before)

    window.run_operation("hue_saturation")
    assert not np.array_equal(np.asarray(document.palette.entries), before)
    window._actions["edit-undo"].trigger()
    assert document.history.undo_items() == ()
    np.testing.assert_array_equal(np.asarray(document.palette.entries), before)
    np.testing.assert_array_equal(document.layers[0].pixels, indices)
    assert document.kind.name == "INDEX8"


def test_a_reopened_dialog_starts_from_the_last_accepted_values(qapp):
    operation = HueSaturationOperation()
    operation.set_option("saturation", -30)
    operation.set_option("greens_lightness", 25)
    dialog = _open(rgba_doc(), operation)
    assert dialog.fields["saturation"].value() == -30
    _show_section(dialog, "greens")
    assert dialog.fields["lightness"].value() == 25
    assert dialog.fields["saturation"].value() == 0


def test_the_preview_is_pushed_on_open_before_any_edit(qapp):
    operation = HueSaturationOperation()
    operation.set_option("reds_hue", 120)
    spy = _Spy()
    _open(rgba_doc(), operation, spy)
    assert len(spy.specs) == 1
    assert spy.last.transform(RED).tolist() == [[0, 255, 0]]


def test_no_document_and_no_preview_still_builds(qapp):
    dialog = _open(section="blues")
    assert dialog.range_bar.bounds() == (225, 255, 30, 30)


def test_the_dialog_fits_the_same_width_cap_as_a_generated_one(qapp):
    """The generated dialogs' 500 pixel cap, on Master and with the range bar
    showing."""
    assert _open(rgba_doc()).sizeHint().width() <= 500
    assert _open(rgba_doc(), section="reds").sizeHint().width() <= 500


def test_the_dialog_carries_a_checked_preview_checkbox(qapp):
    spy = _Spy()
    dialog = _open(rgba_doc(), spy=spy)
    assert dialog.preview_box is not None and dialog.preview_box.isChecked()
    assert dialog.layout().indexOf(dialog.preview_box) >= 0
    dialog.preview_box.setChecked(False)
    assert spy.last is None
    dialog.preview_box.setChecked(True)
    assert isinstance(spy.last, TransformPreview)


# ----------------------------------------------------------------------
# The selector
# ----------------------------------------------------------------------


def test_switching_range_shows_that_ranges_values_and_bounds(qapp):
    operation = HueSaturationOperation()
    operation.set_option("blues_saturation", -40)
    dialog = _open(rgba_doc(), operation)
    assert dialog.fields["saturation"].value() == 0
    _show_section(dialog, "blues")
    assert dialog.fields["saturation"].value() == -40
    assert dialog.range_bar.bounds() == (225, 255, 30, 30)
    _show_section(dialog, "reds")
    assert dialog.fields["saturation"].value() == 0
    assert dialog.range_bar.bounds() == (345, 15, 30, 30)


def test_the_range_bar_is_hidden_on_master_and_shown_on_a_range(qapp):
    dialog = _open(rgba_doc())
    assert dialog.range_bar.isHidden()
    assert dialog.output_strip.isHidden()
    _show_section(dialog, "cyans")
    assert not dialog.range_bar.isHidden()
    assert not dialog.output_strip.isHidden()
    _show_section(dialog, "master")
    assert dialog.range_bar.isHidden()


def test_a_range_with_edits_is_marked_in_the_selector(qapp):
    operation = HueSaturationOperation()
    operation.set_option("yellows_hue", 10)
    dialog = _open(rgba_doc(), operation)
    texts = {
        dialog.range_combo.itemData(i): dialog.range_combo.itemText(i)
        for i in range(dialog.range_combo.count())
    }
    assert texts["yellows"] == "Yellows" + EDITED_MARK
    assert texts["reds"] == "Reds"
    _show_section(dialog, "magentas")
    dialog.fields["midtones"].setValue(5)
    assert dialog.range_combo.itemText(dialog.range_combo.findData("magentas")).endswith(
        EDITED_MARK
    )
    dialog.fields["midtones"].setValue(0)
    assert dialog.range_combo.itemText(dialog.range_combo.findData("magentas")) == "Magentas"


def test_the_whole_image_entry_reads_all_and_still_loads_master_values(qapp, preset_dir):
    """Only the label moved: a preset stored under the flat master names
    loads into the All entry and replays the same values. Revert: put the
    "Master" title back."""
    held = {"hue": 30, "saturation": -20}
    preset_store.save("Whole", "hue_saturation", held, preset_dir)
    operation = HueSaturationOperation()
    dialog = _open(rgba_doc(), operation)
    combo = dialog.range_combo
    assert (combo.itemText(0), combo.itemData(0)) == ("All", "master")
    assert combo.findText("Master") == -1
    _choose_preset(dialog, "Whole")
    assert combo.currentText() == "All"
    assert dialog.fields["hue"].value() == 30
    assert dialog.fields["saturation"].value() == -20
    assert dialog.values() == {**operation.options, **held}

    replayed, direct = rgba_doc(), rgba_doc()
    HueSaturationOperation().apply(replayed, dialog.values())
    HueSaturationOperation().apply(direct, {**operation.options, **held})
    assert np.array_equal(replayed.layers[0].pixels, direct.layers[0].pixels)
    dialog.deleteLater()


def test_restore_defaults_resets_all_101_and_pushes_the_preview(qapp):
    operation = HueSaturationOperation()
    operation.set_option("method", "hsl")
    operation.set_option("hue", 30)
    operation.set_option("reds_hue", 120)
    operation.set_option("cyans_core_end", 250)
    operation.set_option("blues_falloff_left", 90)
    operation.set_option("reds_lightness_high", 30)
    operation.set_option("midtones", 25)
    operation.set_option("reds_midtones", -50)
    spy = _Spy()
    dialog = _open(rgba_doc(), operation, spy, section="reds")
    dialog.findChild(QDialogButtonBox).button(QDialogButtonBox.RestoreDefaults).click()
    defaults = {option.name: option.default for option in operation.options_schema()}
    assert len(defaults) == 101
    assert dialog.values() == defaults
    assert spy.last.transform(RED).tolist() == RED.tolist()
    assert dialog.fields["hue"].value() == 0
    assert dialog.fields["midtones"].value() == 0
    assert dialog.method_field.currentData() == "perceptual"


def test_method_reruns_the_preview_is_recorded_and_restyles_the_saturation_bar(qapp):
    operation = HueSaturationOperation()
    operation.set_option("saturation", 50)
    spy = _Spy()
    dialog = _open(rgba_doc(), operation, spy)
    pushed = len(spy.specs)
    sample = np.array([[200, 60, 60]], dtype=np.uint8)
    before = spy.last.transform(sample).tolist()
    css = dialog.fields["saturation"]._gradient_css
    dialog.method_field.setCurrentIndex(dialog.method_field.findData("hsl"))
    assert dialog.values()["method"] == "hsl"
    assert len(spy.specs) == pushed + 1
    assert spy.last.transform(sample).tolist() != before
    assert dialog.fields["saturation"]._gradient_css != css
    assert dialog.method_field not in dialog.fields.values()
    dialog.deleteLater()


def test_a_preset_naming_the_other_method_moves_the_combo(qapp):
    dialog = _open(rgba_doc())
    assert dialog.method_field.currentData() == "perceptual"
    dialog._apply_preset({"method": "hsl", "saturation": 20})
    assert dialog.method_field.currentData() == "hsl"
    assert dialog.values()["method"] == "hsl"
    dialog._apply_preset({"method": "perceptual"})
    assert dialog.method_field.currentData() == "perceptual"
    dialog.deleteLater()


def test_a_preset_without_midtones_zeros_all_seven_midtones_values(qapp, preset_dir):
    preset_store.save("Old", "hue_saturation", {"saturation": 20}, preset_dir)
    dialog = _open(rgba_doc(), _edited_hue_saturation(), section="reds")
    keys = ["midtones", *(f"{section}_midtones" for section in SECTIONS[1:])]
    assert all(dialog.values()[key] != 0 for key in keys)

    _choose_preset(dialog, "Old")

    assert all(dialog.values()[key] == 0 for key in keys)
    assert dialog.fields["midtones"].value() == 0
    assert dialog.values()["saturation"] == 20
    dialog.deleteLater()


def test_method_does_not_change_with_the_range(qapp):
    dialog = _open(rgba_doc())
    dialog.method_field.setCurrentIndex(dialog.method_field.findData("hsl"))
    _show_section(dialog, "blues")
    assert dialog.method_field.currentData() == "hsl"
    assert "blues_method" not in dialog.values()
    dialog.deleteLater()


#: Each delta knob moved off zero, everywhere, so a reset of one is visible.
HUE_SAT_EDITED = {"hue": 40, "saturation": -30, "lightness": 25, "midtones": -50}


def _edited_hue_saturation():
    """Every section's deltas moved, and the Greens' bounds moved too."""
    from daubed.core.palette_ops import RANGE_NAMES

    operation = HueSaturationOperation()
    for section in ("master", *RANGE_NAMES):
        for knob, value in HUE_SAT_EDITED.items():
            name = knob if section == "master" else option_name(section, knob)
            operation.set_option(name, value)
    operation.set_option("greens_core_start", 100)
    operation.set_option("greens_falloff_right", 40)
    return operation


@pytest.mark.parametrize("section", SECTIONS)
@pytest.mark.parametrize("knob", sorted(HUE_SAT_EDITED))
def test_a_reset_puts_one_knob_in_the_showing_range_back(qapp, section, knob):
    """Only that range's knob changes: bounds, other ranges and All keep
    theirs, and the field, output strip and preview follow. Positive control:
    name the knob on All when the button is built rather than when pressed."""
    spy = _Spy()
    dialog = _open(rgba_doc(), _edited_hue_saturation(), spy, section=section)
    before = dialog.values()
    pushed = len(spy.specs)

    dialog.reset_buttons[knob].click()

    name = knob if section == "master" else option_name(section, knob)
    assert dialog.values() == {**before, name: 0}
    assert dialog.fields[knob].value() == 0
    assert len(spy.specs) == pushed + 1
    transform = HueSaturationOperation().preview_transform(dialog.values(), None)
    assert np.array_equal(spy.last.transform(SPECTRUM), transform(SPECTRUM))
    if section != "master":
        assert np.array_equal(dialog.output_strip.colours(), transform(SPECTRUM))


def _edited_marks(dialog) -> dict:
    return {
        dialog.range_combo.itemData(i): dialog.range_combo.itemText(i).endswith(EDITED_MARK)
        for i in range(dialog.range_combo.count())
    }


def test_resetting_a_ranges_last_delta_clears_its_mark_and_keeps_its_bounds(qapp):
    operation = HueSaturationOperation()
    operation.set_option("greens_lightness", 20)
    operation.set_option("greens_core_start", 100)
    operation.set_option("blues_hue", 15)
    dialog = _open(rgba_doc(), operation, section="greens")
    assert _edited_marks(dialog)["greens"] and _edited_marks(dialog)["blues"]
    dialog.reset_buttons["lightness"].click()
    assert not _edited_marks(dialog)["greens"] and _edited_marks(dialog)["blues"]
    assert dialog.values()["greens_core_start"] == 100
    assert dialog.range_bar.bounds()[0] == 100


def test_a_hue_saturation_reset_is_named_for_the_showing_range(qapp):
    dialog = _open(rgba_doc())
    assert dialog.reset_buttons["hue"].accessibleName() == "Reset Hue for All to default (0 deg)"
    _show_section(dialog, "reds")
    names = {knob: button.accessibleName() for knob, button in dialog.reset_buttons.items()}
    assert names == {
        "hue": "Reset Hue for Reds to default (0 deg)",
        "saturation": "Reset Saturation for Reds to default (0 %)",
        "lightness": "Reset Lightness for Reds to default (0 %)",
        "midtones": "Reset Midtones for Reds to default (0)",
    }


def test_a_hue_saturation_reset_resyncs_the_preset_row(qapp, preset_dir):
    preset_store.save("Warm", "hue_saturation", {"reds_hue": 20}, preset_dir)
    dialog = _open(rgba_doc(), section="reds")
    _choose_preset(dialog, "Warm")
    assert dialog.preset_row.combo.currentText() == "Warm"
    dialog.reset_buttons["hue"].click()
    assert dialog.preset_row.combo.currentText() == preset_row.CUSTOM


def test_an_unchanged_hue_saturation_reset_pushes_nothing(qapp):
    spy = _Spy()
    dialog = _open(rgba_doc(), spy=spy, section="cyans")
    dialog.fields["saturation"].spin.lineEdit().setText("44")
    assert dialog.fields["saturation"].spin.text() == "44"
    pushed = len(spy.specs)
    dialog.reset_buttons["saturation"].click()
    assert len(spy.specs) == pushed
    assert dialog.fields["saturation"].spin.text() == "0"


def test_hue_saturation_units_sit_beside_their_boxes(qapp):
    dialog = _open(rgba_doc())
    units = {knob: field.unit_label.text() for knob, field in dialog.fields.items()}
    assert units == {"hue": "deg", "saturation": "%", "lightness": "%", "midtones": ""}
    assert all(field.spin.suffix() == "" for field in dialog.fields.values())
    widths = {field.unit_label.minimumWidth() for field in dialog.fields.values()}
    assert len(widths) == 1 and widths.pop() > 0


@pytest.mark.parametrize("key", [Qt.Key_Return, Qt.Key_Enter, Qt.Key_Space])
def test_a_focused_hue_saturation_reset_takes_its_key_without_accepting(qapp, key):
    dialog = _open(rgba_doc(), _edited_hue_saturation(), section="blues")
    dialog.show()
    QApplication.setActiveWindow(dialog)
    QTest.qWaitForWindowExposed(dialog)
    button = dialog.reset_buttons["hue"]
    button.setFocus(Qt.TabFocusReason)
    modifiers = Qt.KeypadModifier if key == Qt.Key_Enter else Qt.NoModifier
    QTest.keyClick(button, key, modifiers)
    assert dialog.values()["blues_hue"] == 0
    assert dialog.isVisible() and dialog.result() == QDialog.Rejected
    dialog.close()


# ----------------------------------------------------------------------
# The range bar and the output strip
# ----------------------------------------------------------------------


def test_a_core_drag_stores_the_showing_ranges_bounds_and_previews(qapp):
    spy = _Spy()
    dialog = _open(rgba_doc(), spy=spy, section="yellows")
    dialog.fields["hue"].setValue(60)
    before = len(spy.specs)
    _core_drag(dialog.range_bar, 75, 90)
    start, end = _core(dialog, "yellows")
    # Within a degree: the pointer lands on whole pixels, not whole degrees.
    assert start == 45 and abs(end - 90) <= 1
    assert _core(dialog, "reds") == (345, 15)
    assert dialog.range_bar.bounds() == (45, end, 30, 30)
    assert len(spy.specs) > before


def test_a_core_start_dragged_past_the_end_swaps_and_stores_the_swapped_core(qapp):
    dialog = _open(rgba_doc(), section="yellows")
    _core_drag(dialog.range_bar, 45, 90)
    start, end = _core(dialog, "yellows")
    assert start == 75 and abs(end - 90) <= 1
    assert dialog.values()[option_name("yellows", "falloff_left")] == 30


def test_a_core_end_dragged_past_the_start_swaps(qapp):
    dialog = _open(rgba_doc(), section="yellows")
    _core_drag(dialog.range_bar, 75, 40, 20)
    start, end = _core(dialog, "yellows")
    assert abs(start - 20) <= 1 and end == 45


def test_a_range_round_red_can_be_set_by_dragging_through_the_seam(qapp):
    """Greens' start pulled left past 0 to 330 and its end after it to 30:
    the core straddles red without either edge refusing."""
    dialog = _open(rgba_doc(), section="greens")
    _core_drag(dialog.range_bar, 105, -30)
    start, end = _core(dialog, "greens")
    assert abs(start - 330) <= 1 and end == 135
    _core_drag(dialog.range_bar, 135, 30)
    start, end = _core(dialog, "greens")
    assert abs(start - 330) <= 1 and abs(end - 30) <= 1


def test_a_widening_core_edge_stops_one_short_of_a_full_turn(qapp):
    """Reds' start dragged left all the way round past its own end, the
    pointer travelling well beyond the widget's edge: the core stops at 359
    wide rather than wrapping to nothing."""
    dialog = _open(rgba_doc(), section="reds")
    _core_drag(dialog.range_bar, 345, 200, 10, -100)
    assert _core(dialog, "reds") == (16, 15)


def test_a_whole_core_move_keeps_its_width(qapp):
    dialog = _open(rgba_doc(), section="greens")
    _core_drag(dialog.range_bar, 120, 200)
    start, end = _core(dialog, "greens")
    assert abs(start - 185) <= 1 and end - start == 30


def test_the_bar_draws_the_normalised_bounds(qapp):
    """A 180-degree core leaves 180 for the falloffs, so 180 each shows as 90."""
    operation = HueSaturationOperation()
    operation.set_option("reds_core_start", 0)
    operation.set_option("reds_core_end", 180)
    operation.set_option("reds_falloff_left", 180)
    operation.set_option("reds_falloff_right", 180)
    dialog = _open(rgba_doc(), operation, section="reds")
    assert dialog.range_bar.bounds() == (0, 180, 90, 90)


def test_the_output_strip_is_the_spectrum_through_the_whole_edit(qapp):
    dialog = _open(rgba_doc(), section="blues")
    assert np.array_equal(dialog.output_strip.colours(), SPECTRUM)
    _show_section(dialog, "reds")
    dialog.fields["hue"].setValue(120)
    colours = dialog.output_strip.colours()
    assert colours[0].tolist() == [0, 255, 0]
    assert colours[180].tolist() == SPECTRUM[180].tolist()
    # Master shifts every hue, and the strip under a range still shows it.
    _show_section(dialog, "master")
    dialog.fields["hue"].setValue(-120)
    _show_section(dialog, "blues")
    assert dialog.output_strip.colours()[180].tolist() == SPECTRUM[60].tolist()


def test_the_output_strip_and_the_bar_draw(qapp):
    dialog = _open(rgba_doc(), section="reds")
    dialog.range_bar.grab()
    dialog.output_strip.grab()
    assert SPECTRUM[0].tolist() == [255, 0, 0]
    assert SPECTRUM[120].tolist() == [0, 255, 0]
    assert SPECTRUM[240].tolist() == [0, 0, 255]


def _choose_preset(dialog, name):
    combo = dialog.preset_row.combo
    index = combo.findText(name)
    combo.setCurrentIndex(index)
    combo.activated.emit(index)


def test_a_preset_sets_a_range_not_showing_and_marks_it(qapp, preset_dir):
    held = {option_name("blues", "saturation"): -40, "hue": 15}
    preset_store.save("Muted", "hue_saturation", held, preset_dir)
    operation = HueSaturationOperation()
    operation.set_option("lightness", 12)
    specs = []
    dialog = HueSaturationDialog(operation, rgba_doc(), preview=specs.append)
    specs.clear()
    _choose_preset(dialog, "Muted")
    values = dialog.values()
    assert values[option_name("blues", "saturation")] == -40
    assert values["hue"] == 15 and values["lightness"] == 12
    assert dialog.fields["hue"].value() == 15
    assert dialog.range_combo.itemText(5).endswith(EDITED_MARK)
    assert len(specs) == 1
    dialog.deleteLater()


def test_an_edit_and_restore_defaults_flip_the_preset_to_custom(qapp, preset_dir):
    preset_store.save("Turned", "hue_saturation", {"hue": 15}, preset_dir)
    dialog = HueSaturationDialog(HueSaturationOperation(), rgba_doc())
    combo = dialog.preset_row.combo
    _choose_preset(dialog, "Turned")
    assert combo.currentText() == "Turned"
    dialog.fields["hue"].setValue(16)
    assert combo.currentText() == preset_row.CUSTOM
    dialog.fields["hue"].setValue(15)
    assert combo.currentText() == "Turned"
    dialog._restore_defaults()
    assert combo.currentText() == preset_row.CUSTOM
    dialog.deleteLater()


# ----------------------------------------------------------------------
# Band bars, the readout and the centred view
# ----------------------------------------------------------------------


def _band_drag(dialog, band, *values):
    _core_drag(dialog.band_bars[band], *values)


def test_band_rows_and_readout_hide_on_all_and_show_on_a_range(qapp):
    dialog = _open(rgba_doc(), section="master")
    rows = (*dialog.band_rows.values(), dialog.readout)
    assert not any(widget.isVisibleTo(dialog) for widget in rows)
    _show_section(dialog, "reds")
    assert all(widget.isVisibleTo(dialog) for widget in rows)


def test_all_gives_the_range_area_back_and_a_range_takes_it_again(qapp):
    """Catches the blank range area kept on All, and a shown dialog that
    grows for a range but never shrinks back."""
    dialog = _open(rgba_doc(), section="master")
    dialog.show()
    QTest.qWaitForWindowExposed(dialog)
    on_all = dialog.height()
    width = dialog.width()
    _show_section(dialog, "reds")
    QApplication.processEvents()
    on_range = dialog.height()
    range_area = sum(widget.height() for widget in dialog._range_widgets)
    assert on_range - on_all >= range_area
    _show_section(dialog, "master")
    QApplication.processEvents()
    assert dialog.height() == on_all
    assert dialog.width() == width
    dialog.close()


def test_a_range_growing_the_dialog_past_the_screen_foot_moves_it_up(qapp):
    """Catches OK pushed off screen: a dialog opened short on All grows
    downward when a range is picked."""
    dialog = _open(rgba_doc(), section="master")
    dialog.show()
    QTest.qWaitForWindowExposed(dialog)
    area = dialog.screen().availableGeometry()
    dialog.move(dialog.x(), area.bottom() - dialog.frameGeometry().height() - 10)
    QApplication.processEvents()
    _show_section(dialog, "reds")
    QApplication.processEvents()
    assert dialog.frameGeometry().bottom() <= area.bottom()
    assert dialog.frameGeometry().top() >= area.top()
    dialog.close()


def test_a_band_drag_lands_on_the_showing_ranges_keys_only(qapp):
    dialog = _open(rgba_doc(), section="blues")
    _band_drag(dialog, "lightness", 100, 60)
    values = dialog.values()
    assert abs(values["blues_lightness_high"] - 60) <= 1
    assert values["reds_lightness_high"] == 100
    assert values["blues_saturation_high"] == 100


def test_the_readout_states_the_whole_range(qapp):
    operation = HueSaturationOperation()
    dialog = _open(rgba_doc(), operation, section="reds")
    assert dialog.readout.text() == (
        "Hue 345 to 15 deg, falloff 30 and 30. Saturation any. Lightness any."
    )
    for name, value in (
        ("reds_lightness_high", 40),
        ("reds_lightness_falloff_high", 10),
        ("reds_saturation_low", 20),
        ("reds_saturation_falloff_low", 5),
        ("reds_saturation_falloff_high", 7),
    ):
        dialog._set(name, value)
    dialog._changed()
    assert dialog.readout.text() == (
        "Hue 345 to 15 deg, falloff 30 and 30. Saturation 20 to 100 %, falloff 5 below. "
        "Lightness 0 to 40 %, falloff 10 above."
    )


def test_a_drag_that_rewraps_the_readout_does_not_resize_the_dialog(qapp):
    dialog = _open(rgba_doc(), section="reds")
    hint = dialog.sizeHint()
    height = dialog.readout.height()
    _band_drag(dialog, "lightness", 100, 40)
    _band_drag(dialog, "saturation", 0, 30)
    dialog.layout().activate()
    assert dialog.sizeHint() == hint
    assert dialog.readout.height() == height


def test_the_spectrum_sample_is_spectrum_until_a_band_is_set(qapp):
    dialog = _open(rgba_doc(), section="reds")
    assert dialog.range_bar.spectrum() is SPECTRUM
    _band_drag(dialog, "lightness", 100, 30)
    sample = dialog.range_bar.spectrum()
    assert sample is not SPECTRUM and int(sample.max()) < 200


def test_the_output_strip_follows_the_bar_after_a_recentre(qapp):
    dialog = _open(rgba_doc(), section="reds")
    dialog.fields["hue"].setValue(60)
    bar, strip = dialog.range_bar, dialog.output_strip
    assert bar.view_start() == 180 and strip.view_start() == 180
    _show_section(dialog, "blues")
    assert strip.view_start() == bar.view_start() == 60
    _show_section(dialog, "reds")
    strip.resize(bar.width(), strip.STRIP_HEIGHT)
    image = strip.grab().toImage()
    colours = strip.colours()
    for hue in (0, 10, 90, 200, 350):
        pixel = image.pixelColor(int(bar.x_for_hue(hue + 0.5)), strip.STRIP_HEIGHT // 2)
        assert [pixel.red(), pixel.green(), pixel.blue()] == colours[hue].tolist(), hue


def test_restore_defaults_or_a_preset_moving_the_range_recentres(qapp, preset_dir):
    preset_store.save(
        "Blue reds", "hue_saturation", {"reds_core_start": 200, "reds_core_end": 240}, preset_dir
    )
    operation = HueSaturationOperation()
    dialog = _open(rgba_doc(), operation, section="reds")
    assert dialog.range_bar.view_start() == 180
    _choose_preset(dialog, "Blue reds")
    assert dialog.range_bar.view_start() == 40
    dialog.findChild(QDialogButtonBox).button(QDialogButtonBox.RestoreDefaults).click()
    assert dialog.range_bar.view_start() == 180


# Control: drop the band keys from `legacy_preset_defaults` and this goes red.
def test_a_preset_without_band_keys_clears_set_bands(qapp, preset_dir):
    preset_store.save("Old", "hue_saturation", {"reds_hue": 20}, preset_dir)
    operation = HueSaturationOperation()
    operation.set_option("reds_lightness_high", 30)
    operation.set_option("blues_saturation_low", 50)
    dialog = _open(rgba_doc(), operation, section="reds")
    _choose_preset(dialog, "Old")
    values = dialog.values()
    assert values["reds_hue"] == 20
    assert values["reds_lightness_high"] == 100
    assert values["blues_saturation_low"] == 0


@pytest.mark.parametrize(
    "band,low,high", [("saturation", 0, 30), ("saturation", 0, 45), ("lightness", 0, 45)]
)
def test_a_hard_band_edge_still_shows_the_range_working_on_the_strips(qapp, band, low, high):
    """The strips' sample must land inside the band after rounding to bytes,
    or the result strip shows the range changing nothing."""
    operation = HueSaturationOperation()
    operation.set_option("reds_hue", 60)
    operation.set_option(f"reds_{band}_low", low)
    operation.set_option(f"reds_{band}_high", high)
    dialog = _open(rgba_doc(), operation, section="reds")
    sample, out = dialog.range_bar.spectrum(), dialog.output_strip.colours()
    reds = [h for h in range(-15, 16)]
    assert all(not np.array_equal(sample[h], out[h]) for h in reds)


@pytest.mark.parametrize("theme", ["light", "dark"])
def test_the_longest_readout_fits_its_reserved_height(qapp, theme):
    from daubed.ui import themes
    from daubed.ui.theme import apply_theme

    assert theme in themes.NAMES
    apply_theme(qapp, theme)
    operation = HueSaturationOperation()
    for band in ("saturation", "lightness"):
        for knob, value in (("low", 20), ("high", 80), ("falloff_low", 10), ("falloff_high", 10)):
            operation.set_option(f"reds_{band}_{knob}", value)
    operation.set_option("reds_core_start", 345)
    operation.set_option("reds_falloff_left", 150)
    operation.set_option("reds_falloff_right", 150)
    dialog = _open(rgba_doc(), operation, section="reds")
    # An unshown dialog's children keep their pre-`adjustSize` geometry.
    dialog.layout().setGeometry(dialog.rect())
    readout = dialog.readout
    assert readout.width() < dialog.width()
    assert "falloff 10 below and 10 above. Lightness" in readout.text()
    assert readout.heightForWidth(readout.width()) <= readout.height()


def test_a_falloff_past_the_end_of_a_band_goes_unsaid(qapp):
    operation = HueSaturationOperation()
    operation.set_option("reds_lightness_high", 40)
    operation.set_option("reds_lightness_falloff_low", 20)
    dialog = _open(rgba_doc(), operation, section="reds")
    assert dialog.readout.text().endswith("Lightness 0 to 40 %.")


def test_after_an_old_preset_setting_a_band_drops_the_row_to_custom(qapp, preset_dir):
    preset_store.save("Old", "hue_saturation", {"reds_hue": 20}, preset_dir)
    dialog = _open(rgba_doc(), section="reds")
    _choose_preset(dialog, "Old")
    assert dialog.preset_row.combo.currentText() == "Old"
    _band_drag(dialog, "lightness", 100, 50)
    assert dialog.preset_row.combo.currentText() == preset_row.CUSTOM


def test_off_the_range_the_hue_bar_and_result_strip_explain_themselves(qapp, monkeypatch):
    """The bar's own hover names a part of the range and its value; anywhere
    else it falls back to the ? popup's text for the bar."""
    from PyQt5.QtCore import QEvent as _QEvent
    from PyQt5.QtGui import QHelpEvent

    from daubed.ui import hue_range_bar

    dialog = _open(rgba_doc(), section="reds")
    help_text = {e.label: e.text for e in HueSaturationOperation().help_entries()}
    assert dialog.range_bar.toolTip() == help_text["Hue bar"]
    assert dialog.output_strip.toolTip() == help_text["Result strip"]

    shown = []
    monkeypatch.setattr(
        hue_range_bar.QToolTip, "showText", lambda pos, text, *rest: shown.append(text)
    )
    bar = dialog.range_bar
    off = next(
        QPoint(x, bar.height() // 2)
        for x in range(bar.width())
        if bar.part_at(x, bar.height() // 2) is None
    )
    bar.event(QHelpEvent(_QEvent.ToolTip, off, bar.mapToGlobal(off)))
    assert shown == [help_text["Hue bar"]]
    dialog.deleteLater()


# ----------------------------------------------------------------------
# The Aim row
# ----------------------------------------------------------------------


@pytest.fixture(autouse=True)
def _aim_row_collapsed(monkeypatch):
    """The row's expanded state is a class attribute shared for the session,
    so one test expanding it would change later dialogs' size and open cost."""
    from daubed.ui.aim_row import AimRow

    monkeypatch.setattr(AimRow, "expanded", False)


def _hls(hue, lightness=0.5, saturation=0.8):
    import colorsys

    return [round(v * 255) for v in colorsys.hls_to_rgb(hue / 360.0, lightness, saturation)]


def _reds_and_blues():
    """Three reds either side of 0 deg and three blues near 240, opaque."""
    from daubed.core.document import Document
    from daubed.core.geometry import Size
    from daubed.core.layer import Layer, PixelKind

    colours = [_hls(350), _hls(0, 0.4), _hls(10, 0.6), _hls(230), _hls(240, 0.4), _hls(250, 0.6)]
    pixels = np.full((1, len(colours), 4), 255, dtype=np.uint8)
    pixels[0, :, :3] = colours
    return Document(
        size=Size(len(colours), 1), kind=PixelKind.RGBA8, layers=[Layer(pixels=pixels, name="L0")]
    )


def _expanded(document=None, section="master", **kwargs):
    from daubed.ui.aim_row import AimRow

    AimRow.expanded = True
    operation = kwargs.pop("operation", None) or HueSaturationOperation()
    dialog = HueSaturationDialog(operation, document, **kwargs)
    _show_section(dialog, section)
    return dialog


def _aim(dialog, **targets):
    row = dialog.aim_row
    for name, value in targets.items():
        # Ticked here: the targets start at the measured figures, so a value
        # equal to one would emit nothing and tick nothing.
        row.ticks[name].setChecked(True)
        row.spins[name].setValue(value)
    row.aim_button.click()


def test_aim_moves_only_the_showing_ranges_sliders_as_one_edit(qapp, preset_dir):
    # A preset holding Reds' hue, so moving it is what drops the row to Custom.
    preset_store.save("Turned", "hue_saturation", {"hue": 15, "reds_hue": 0}, preset_dir)
    specs = []
    dialog = _expanded(_reds_and_blues(), "reds", preview=specs.append)
    _choose_preset(dialog, "Turned")
    before = dialog.values()
    specs.clear()

    _aim(dialog, hue=40)

    after = dialog.values()
    moved = {name for name in after if after[name] != before[name]}
    assert moved and all(name.startswith("reds_") for name in moved)
    assert "reds_hue" in moved and isinstance(after["reds_hue"], int)
    assert after["hue"] == 15
    assert dialog.fields["hue"].value() == after["reds_hue"]
    assert len(specs) == 1
    assert dialog.preset_row.combo.currentText() == preset_row.CUSTOM
    figures = dialog.aim_row.figures.text().splitlines()
    assert figures[1].startswith("After Aim: hue ") and "saturation" not in figures[1]
    aimed = int(figures[1].split()[3])
    assert min(abs(aimed - 40), 360 - abs(aimed - 40)) <= 2
    dialog.deleteLater()


def test_a_later_edit_or_range_switch_remeasures_and_clears_the_aim(qapp):
    dialog = _expanded(_reds_and_blues(), "reds")
    row = dialog.aim_row
    on_reds = row.figures.text()
    _aim(dialog, hue=40)
    assert "After Aim:" in row.figures.text()
    dialog.fields["saturation"].setValue(-50)
    assert "After Aim:" not in row.figures.text()
    _show_section(dialog, "master")
    assert row.figures.text() != on_reds
    dialog.deleteLater()


def test_aim_is_greyed_until_a_figure_is_ticked_and_editing_one_ticks_it(qapp):
    from daubed.ui.aim_row import TICK_FIRST

    dialog = _expanded(_reds_and_blues())
    row = dialog.aim_row
    assert not any(tick.isChecked() for tick in row.ticks.values())
    assert not row.aim_button.isEnabled() and row.aim_button.toolTip() == TICK_FIRST
    assert row.use_current_button.isEnabled()
    row.spins["lightness"].setValue(30)
    assert row.ticks["lightness"].isChecked() and row.aim_button.isEnabled()
    dialog.deleteLater()


def test_use_current_fills_the_targets_without_ticking_them(qapp):
    from daubed.core import target_solve
    from daubed.ops.shift_to_target import samples_of

    document = _reds_and_blues()
    dialog = _expanded(document)
    row = dialog.aim_row
    # Taken over first: an untouched row already holds the measured figures.
    for name in ("saturation", "lightness"):
        row.spins[name].setValue(row.spins[name].value() + 7)
        row.ticks[name].setChecked(False)
    row.use_current_button.click()
    stats = target_solve.statistics(samples_of(document))
    assert row.spins["saturation"].value() == round(stats.saturation)
    assert row.spins["lightness"].value() == round(stats.lightness)
    assert not any(tick.isChecked() for tick in row.ticks.values())
    dialog.deleteLater()


def test_a_colour_fills_and_ticks_the_targets_and_a_transparent_one_is_refused(qapp):
    from daubed.ui.aim_row import TRANSPARENT_PICK

    dialog = _expanded(_reds_and_blues())
    row = dialog.aim_row
    row.take_colour((128, 128, 128, 255))
    assert not row.ticks["hue"].isChecked()
    assert row.ticks["saturation"].isChecked() and row.ticks["lightness"].isChecked()
    row.take_colour((0, 0, 255, 255))
    assert row.ticks["hue"].isChecked() and row.spins["hue"].value() == 240
    row.take_colour((0, 0, 0, 0))
    assert row.notes.text() == TRANSPARENT_PICK
    assert row.spins["hue"].value() == 240
    dialog.deleteLater()


def test_the_row_explains_why_there_is_nothing_to_aim(qapp):
    from daubed.ops.aim import EMPTY_RANGE
    from daubed.ui.aim_row import NO_DOCUMENT

    for document, section, reason in (
        (None, "master", NO_DOCUMENT),
        (_reds_and_blues(), "greens", EMPTY_RANGE),
    ):
        dialog = _expanded(document, section)
        row = dialog.aim_row
        row.spins["hue"].setValue(30)
        assert row.figures.text() == reason
        assert not row.aim_button.isEnabled() and row.aim_button.toolTip() == reason
        assert not row.use_current_button.isEnabled()
        dialog.deleteLater()


def test_collapsed_the_row_never_measures(qapp, monkeypatch):
    from daubed.ui import hue_saturation_dialog

    monkeypatch.setattr(
        hue_saturation_dialog, "samples_of", lambda _d: pytest.fail("measured while collapsed")
    )
    dialog = _open(_reds_and_blues(), section="reds")
    dialog.fields["hue"].setValue(10)
    assert not dialog.aim_row.body.isVisible()
    dialog.deleteLater()


def test_the_pick_button_says_why_it_cannot_pick(qapp, monkeypatch):
    from daubed.ui import modal_pick

    dialog = _expanded(_reds_and_blues())
    assert not dialog.aim_row.pick_button.isEnabled()
    assert dialog.aim_row.pick_button.toolTip() == "Picking needs the live image."
    dialog.deleteLater()

    picked = lambda _point: (0, 0, 255, 255)  # noqa: E731
    dialog = _expanded(_reds_and_blues(), pick=picked)
    assert dialog.aim_row.pick_button.toolTip() == "Picking needs X11 (xcb)."
    dialog.deleteLater()

    monkeypatch.setattr(modal_pick, "picking_supported", lambda: True)
    dialog = _expanded(_reds_and_blues(), pick=picked)
    assert dialog.aim_row.pick_button.isEnabled()
    dialog.deleteLater()


def test_a_cancelled_or_missed_pick_replaces_the_prompt(qapp, monkeypatch):
    from daubed.ui import modal_pick
    from daubed.ui.aim_row import PICK_PROMPT

    monkeypatch.setattr(modal_pick, "picking_supported", lambda: True)
    monkeypatch.setattr(modal_pick.ModalPickGrab, "start", lambda self: True)
    dialog = _expanded(
        _reds_and_blues(), pick=lambda point: None if point.x() < 0 else (0, 0, 255, 255)
    )
    row, picker = dialog.aim_row, dialog.aim_row._picker
    for point, said in ((None, modal_pick.PICK_CANCELLED), (QPoint(-1, 0), modal_pick.PICK_MISSED)):
        row.pick_button.click()
        assert row.notes.text() == PICK_PROMPT
        picker._sample(point)
        assert row.notes.text() == said
    picker._sample(QPoint(1, 1))
    assert row.spins["hue"].value() == 240
    dialog.deleteLater()


def test_aim_false_builds_no_row(qapp):
    dialog = HueSaturationDialog(HueSaturationOperation(), _reds_and_blues(), aim=False)
    assert dialog.aim_row is None
    dialog.fields["hue"].setValue(10)
    _show_section(dialog, "reds")
    dialog.deleteLater()


def _laid_out(dialog):
    dialog.adjustSize()
    dialog.layout().invalidate()
    dialog.layout().activate()
    return dialog


def test_the_expanded_row_keeps_the_dialog_within_the_width_cap(qapp, monkeypatch):
    from daubed.ui import aim_row

    for section in ("master", "reds"):
        dialog = _laid_out(_expanded(_reds_and_blues(), section))
        assert dialog.aim_row.body.isVisibleTo(dialog)
        assert dialog.sizeHint().width() <= 500
        dialog.deleteLater()
    # Control: the same measurement sees a row wider than the cap.
    wide = tuple((n, label * 4, *rest) for n, label, *rest in aim_row.FIGURES)
    monkeypatch.setattr(aim_row, "FIGURES", wide)
    dialog = _laid_out(_expanded(_reds_and_blues(), "reds"))
    assert dialog.sizeHint().width() > 500
    dialog.deleteLater()


def _needed_height(label, width: int) -> int:
    """What `label`'s text needs at `width`. Asked of a twin, since a label's
    own `heightForWidth` never answers below its fixed height."""
    from PyQt5.QtWidgets import QLabel

    twin = QLabel(label.text())
    twin.setWordWrap(True)
    twin.setFont(label.font())
    return twin.heightForWidth(width)


def test_the_measure_row_names_what_is_measured(qapp):
    from daubed.core.geometry import Rect
    from daubed.core.selection import Selection

    selected = _reds_and_blues()
    selected.selection = Selection.from_rect(Rect(0, 0, 3, 1))
    for document, section, name in (
        (indexed_doc(), "master", "the image's colours"),
        (_reds_and_blues(), "master", "the active layer"),
        (selected, "master", "the selection on the active layer"),
        (_reds_and_blues(), "reds", "the Reds in the active layer"),
        (indexed_doc(), "blues", "the Blues in the image's colours"),
    ):
        dialog = _expanded(document, section)
        label = dialog.aim_row.region_label
        assert not isinstance(dialog.aim_row._stats, str), (section, name)
        assert label.full_text() == f"of {name}", (section, name)
        assert label.toolTip() == label.full_text()
        dialog.deleteLater()


def test_the_region_name_elides_on_a_narrow_row(qapp):
    dialog = _expanded(_reds_and_blues(), "reds")
    dialog.show()
    label = dialog.aim_row.region_label
    QApplication.processEvents()
    assert label.shown_text() == label.text() == "of the Reds in the active layer"
    label.resize(40, label.height())
    assert label.shown_text().endswith("\u2026")
    assert label.text() == label.toolTip() == "of the Reds in the active layer"
    dialog.close()
    dialog.deleteLater()


# The window's side: who gets pick, and where the row is left out.


def test_the_live_document_gets_the_aim_rows_pick_and_a_stand_in_does_not(window):
    window._document = _reds_and_blues()
    live = window.operation_dialog(
        HueSaturationOperation(), window._document, None, preview=None
    )
    other = window.operation_dialog(HueSaturationOperation(), rgba_doc(), None, preview=None)
    assert live.aim_row._picker._pick == window._pick_document_colour
    assert other.aim_row is not None and other.aim_row._picker._pick is None
    live.deleteLater()
    other.deleteLater()


def test_effect_brush_settings_opens_hue_saturation_with_no_aim_row(window, monkeypatch):
    monkeypatch.setattr(QDialog, "exec_", lambda self: pytest.fail("opened a modal dialog"))
    window._adopt_document(_reds_and_blues(), None)
    window.select_tool("effect_brush")
    window.options_strip.set_option("effect", "hue_saturation")
    from daubed.tools.effect_brush import SETTINGS_COMMAND

    window._actions[SETTINGS_COMMAND].trigger()
    brush_window = window._effect_brush_window
    assert isinstance(brush_window, HueSaturationDialog)
    assert brush_window.aim_row is None
    brush_window.shut()
    # The menu run of the same operation keeps it.
    assert window.operation_dialog(
        window._operation("hue_saturation"), window._document, None, preview=None
    ).aim_row is not None
