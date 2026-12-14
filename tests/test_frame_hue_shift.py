"""Hue Shift per Frame: `daubed/ops/frame_hue_shift.py`."""

from __future__ import annotations

import numpy as np
import pytest

from daubed.core.document import Document
from daubed.core.frames import TOO_FEW_FRAMES_REASON
from daubed.core.geometry import Rect, Size
from daubed.core.history.snapshot import MultiSnapshotItem
from daubed.core.layer import Layer, PixelKind
from daubed.core.palette_ops import hsl_shift_rgb
from daubed.core.selection import Selection
from daubed.ops.frame_hue_shift import (
    FRAME_PALETTE_REASON,
    HueShiftPerFrameOperation,
    frame_step,
)
from daubed.ops.macro import Macro, MacroStep, replay
from tests.ops_fixtures import (
    adversarial_palette,
    assert_blended_through,
    half_feathered_selection,
)

W, H = 6, 4


def frames_rgba(count: int, hidden: tuple[int, ...] = ()) -> Document:
    """`count` RGBA layers of saturated random colour, partial alpha
    included, with the layers at `hidden` hidden."""
    rng = np.random.default_rng(21)
    layers = []
    for index in range(count):
        pixels = rng.integers(0, 256, size=(H, W, 4), dtype=np.uint8)
        layers.append(Layer(pixels=pixels, name=f"F{index}", visible=index not in hidden))
    return Document(size=Size(W, H), kind=PixelKind.RGBA8, layers=layers)


def frames_indexed(count: int) -> Document:
    rng = np.random.default_rng(5)
    palette = adversarial_palette()
    layers = [
        Layer(pixels=rng.integers(0, len(palette), size=(H, W), dtype=np.uint8), name=f"F{i}")
        for i in range(count)
    ]
    return Document(size=Size(W, H), kind=PixelKind.INDEX8, layers=layers, palette=palette)


def originals(doc: Document) -> list[np.ndarray]:
    return [layer.pixels.copy() for layer in doc.layers]


def expected_frame(original: np.ndarray, hue: float) -> np.ndarray:
    out = original.copy()
    out[:, :, :3] = hsl_shift_rgb(original[:, :, :3], hue=hue)
    return out


def run(doc: Document, **values) -> bool:
    return HueShiftPerFrameOperation().apply(doc, {"step": 30, "full_cycle": False, **values})


def test_each_frame_turns_by_its_position_times_the_step():
    doc = frames_rgba(4)
    before = originals(doc)
    assert run(doc, step=30) is True
    np.testing.assert_array_equal(doc.layers[0].pixels, before[0])
    for position in (1, 2, 3):
        np.testing.assert_array_equal(
            doc.layers[position].pixels, expected_frame(before[position], position * 30)
        )


def test_a_negative_step_turns_the_other_way():
    doc = frames_rgba(3)
    before = originals(doc)
    run(doc, step=-45)
    np.testing.assert_array_equal(doc.layers[2].pixels, expected_frame(before[2], -90))


def test_full_cycle_steps_by_360_over_the_frame_count_whatever_step_says():
    doc = frames_rgba(3)
    before = originals(doc)
    assert run(doc, step=7, full_cycle=True) is True
    np.testing.assert_array_equal(doc.layers[1].pixels, expected_frame(before[1], 120))
    np.testing.assert_array_equal(doc.layers[2].pixels, expected_frame(before[2], 240))


def test_the_full_cycle_step_counts_visible_frames_only():
    assert frame_step({"full_cycle": True, "step": 5}, 8) == 45.0
    assert frame_step({"full_cycle": False, "step": 5}, 8) == 5.0
    doc = frames_rgba(5, hidden=(1,))
    before = originals(doc)
    run(doc, full_cycle=True)
    # Four frames, so 90 degrees each; layer 4 is frame 3.
    np.testing.assert_array_equal(doc.layers[4].pixels, expected_frame(before[4], 270))


def test_hidden_layers_are_untouched_and_do_not_count_as_frames():
    doc = frames_rgba(4, hidden=(1,))
    before = originals(doc)
    run(doc, step=30)
    np.testing.assert_array_equal(doc.layers[0].pixels, before[0])
    np.testing.assert_array_equal(doc.layers[1].pixels, before[1])
    np.testing.assert_array_equal(doc.layers[2].pixels, expected_frame(before[2], 30))
    np.testing.assert_array_equal(doc.layers[3].pixels, expected_frame(before[3], 60))


def test_alpha_is_left_alone():
    doc = frames_rgba(3)
    before = originals(doc)
    run(doc, step=90)
    for layer, original in zip(doc.layers, before):
        np.testing.assert_array_equal(layer.pixels[:, :, 3], original[:, :, 3])


def test_a_selection_limits_every_frame_to_the_same_area():
    doc = frames_rgba(3)
    doc.selection = Selection.from_rect(Rect(1, 1, 3, 2))
    mask = doc.selection.to_mask(doc.size)
    before = originals(doc)
    run(doc, step=60)
    for position in (1, 2):
        want = before[position].copy()
        want[mask] = expected_frame(before[position], position * 60)[mask]
        np.testing.assert_array_equal(doc.layers[position].pixels, want)
        np.testing.assert_array_equal(doc.layers[position].pixels[~mask], before[position][~mask])


def test_a_feathered_selection_blends_every_frame_through_its_coverage():
    """At 50% coverage each frame lands at the midpoint of its shift, alpha is
    untouched and one undo restores every frame. Control: drop the coverage
    branch, so the gather gives the 128 half the full shift."""
    rng = np.random.default_rng(8)
    layers = []
    for index in range(3):
        pixels = rng.integers(0, 256, size=(12, 16, 4), dtype=np.uint8)
        pixels[:, :, 3] = 255
        layers.append(Layer(pixels=pixels, name=f"F{index}"))
    doc = Document(size=Size(16, 12), kind=PixelKind.RGBA8, layers=layers)
    before = originals(doc)
    selection = half_feathered_selection(Rect(3, 2, 10, 8))
    doc.selection = selection

    assert run(doc, step=120) is True
    np.testing.assert_array_equal(doc.layers[0].pixels, before[0])
    for position in (1, 2):
        full = expected_frame(before[position], position * 120)
        assert_blended_through(doc.layers[position].pixels, before[position], full, selection)
        np.testing.assert_array_equal(doc.layers[position].pixels[:, :, 3], 255)

    assert len(doc.history.undo_items()) == 1
    doc.history.undo(doc)
    for layer, original in zip(doc.layers, before):
        np.testing.assert_array_equal(layer.pixels, original)


def test_an_empty_selection_changes_nothing_and_records_nothing():
    doc = frames_rgba(3)
    doc.selection = Selection.from_rect(Rect(0, 0, 0, 0))
    assert run(doc, step=60) is False
    assert not doc.history.can_undo


def test_an_indexed_document_is_refused_with_the_palette_reason():
    doc = frames_indexed(3)
    availability = HueShiftPerFrameOperation().availability(doc)
    assert availability.enabled is False
    assert availability.reason == FRAME_PALETTE_REASON
    palette = doc.palette
    before = originals(doc)
    assert run(doc) is False
    assert doc.palette is palette
    for layer, original in zip(doc.layers, before):
        np.testing.assert_array_equal(layer.pixels, original)
    assert not doc.history.can_undo


def test_a_locked_frame_it_would_shift_refuses_by_name_and_changes_nothing():
    """The active layer is unlocked, so only a check over every frame the
    shift writes can see this. Revert: drop the `written_layers` override."""
    doc = frames_rgba(3)
    doc.layers[2].locked = True
    assert doc.active_layer is doc.layers[0]
    before = originals(doc)

    operation = HueShiftPerFrameOperation()
    availability = operation.can_run(doc, {"step": 30, "full_cycle": False})
    assert availability == type(availability)(False, "F2 is locked.")
    assert run(doc) is False
    for layer, original in zip(doc.layers, before):
        np.testing.assert_array_equal(layer.pixels, original)
    assert not doc.history.can_undo


def test_a_locked_hidden_layer_is_not_a_frame_so_does_not_refuse():
    doc = frames_rgba(4, hidden=(1,))
    doc.layers[1].locked = True
    assert HueShiftPerFrameOperation().can_run(doc).enabled is True
    assert run(doc) is True


def test_the_palette_reason_wins_over_a_locked_frame():
    doc = frames_indexed(3)
    doc.layers[2].locked = True
    availability = HueShiftPerFrameOperation().can_run(doc)
    assert availability.reason == FRAME_PALETTE_REASON


def test_fewer_than_two_frames_is_refused():
    doc = frames_rgba(2, hidden=(0,))
    availability = HueShiftPerFrameOperation().availability(doc)
    assert availability == type(availability)(False, TOO_FEW_FRAMES_REASON)
    assert run(doc) is False


def test_one_undo_restores_every_frame_and_redo_reapplies():
    doc = frames_rgba(4)
    before = originals(doc)
    run(doc, step=30)
    after = originals(doc)
    assert isinstance(doc.history.undo_items()[-1], MultiSnapshotItem)
    assert len(doc.history.undo_items()) == 1
    doc.history.undo(doc)
    for layer, original in zip(doc.layers, before):
        np.testing.assert_array_equal(layer.pixels, original)
    doc.history.redo(doc)
    for layer, done in zip(doc.layers, after):
        np.testing.assert_array_equal(layer.pixels, done)


def test_a_zero_step_changes_nothing_and_records_nothing():
    doc = frames_rgba(3)
    assert run(doc, step=0) is False
    assert not doc.history.can_undo


def test_only_the_frames_that_changed_are_in_the_undo_step():
    doc = frames_rgba(3)
    run(doc, step=30)
    item = doc.history.undo_items()[-1]
    assert {snapshot.layer_uid for snapshot in item.items} == {
        doc.layers[1].uid,
        doc.layers[2].uid,
    }


def test_full_cycle_keeps_the_stored_step_live_without_a_reason():
    operation = HueShiftPerFrameOperation()
    assert operation.option_state("step", frames_rgba(2)).enabled is True
    operation.set_option("full_cycle", True)
    operation.set_option("step", 75)
    state = operation.option_state("step", frames_rgba(2))
    assert (state.enabled, state.value, state.reason) == (True, 75, "")
    assert operation.option_state("full_cycle", frames_rgba(2)).enabled is True


def _dialog_fields(dialog):
    from daubed.ui.option_fields import OptionCheckBox, OptionSliderField

    step = dialog.findChild(OptionSliderField)
    full_cycle = dialog.findChild(OptionCheckBox)
    # The form's field is the row holding the slider and its reset button.
    label = dialog.layout().itemAt(0).layout().labelForField(step.parentWidget())
    return step, full_cycle, label


def test_ticking_full_cycle_in_the_dialog_keeps_the_step_and_label_live(qapp):
    from daubed.ui.operation_dialog import OperationDialog

    operation = HueShiftPerFrameOperation()
    dialog = OperationDialog(operation, frames_rgba(3))
    step, full_cycle, label = _dialog_fields(dialog)
    assert step.isEnabled() is True

    full_cycle.setChecked(True)
    assert step.isEnabled() is True
    from daubed.ui.dialog_help import option_tooltip

    step_tip = dialog._resettable["step"][0].tip
    assert step.toolTip() == option_tooltip(step_tip) and step.statusTip() == step_tip
    assert label.isEnabled() is True
    # Unsaved until accepted, so the operation itself is untouched.
    assert operation.option("full_cycle") is False

    full_cycle.setChecked(False)
    assert step.isEnabled() is True
    assert step.toolTip() == option_tooltip(step_tip)
    assert step.statusTip() == step_tip
    assert label.isEnabled() is True
    dialog.deleteLater()


def test_ticking_full_cycle_keeps_the_step_grooves_hue_gradient(qapp):
    from daubed.ui.gradient_bars import ramp_stops, slider_gradient_css
    from daubed.ui.operation_dialog import OperationDialog

    operation = HueShiftPerFrameOperation()
    schema = {option.name: option for option in operation.options_schema()}
    hue_ramp = slider_gradient_css(
        ramp_stops("hue-delta", schema["step"].minimum, schema["step"].maximum)
    )
    dialog = OperationDialog(operation, frames_rgba(3))
    step, full_cycle, _label = _dialog_fields(dialog)
    assert step.slider.styleSheet() == hue_ramp != ""

    full_cycle.setChecked(True)
    assert step.slider.styleSheet() == hue_ramp

    full_cycle.setChecked(False)
    assert step.slider.styleSheet() == hue_ramp
    dialog.deleteLater()


def test_a_stored_full_cycle_keeps_the_step_editable_on_its_stored_value(qapp):
    """Control: restore the Full cycle branch in `option_state`."""
    from daubed.ui.operation_dialog import OperationDialog

    operation = HueShiftPerFrameOperation()
    operation.set_option("step", 75)
    operation.set_option("full_cycle", True)
    dialog = OperationDialog(operation, frames_rgba(3))
    step, full_cycle, _label = _dialog_fields(dialog)
    assert step.isEnabled() is True
    assert step.value() == 75
    assert full_cycle.isChecked() is True
    assert dialog.reset_buttons["step"].isEnabled() is True
    step.setValue(-20)
    assert dialog.values() == {"step": -20, "full_cycle": True}
    dialog.deleteLater()


def test_restore_defaults_resets_a_step_with_full_cycle_on(qapp):
    from PyQt5.QtWidgets import QDialogButtonBox

    from daubed.ui.operation_dialog import OperationDialog

    operation = HueShiftPerFrameOperation()
    operation.set_option("step", 75)
    operation.set_option("full_cycle", True)
    dialog = OperationDialog(operation, frames_rgba(3))
    step, full_cycle, _label = _dialog_fields(dialog)

    dialog.findChild(QDialogButtonBox).button(QDialogButtonBox.RestoreDefaults).click()

    assert full_cycle.isChecked() is False
    assert step.isEnabled() is True
    assert step.value() == 30
    assert dialog.values() == {"step": 30, "full_cycle": False}
    dialog.deleteLater()


def test_a_macro_replays_it_exactly():
    by_hand = frames_rgba(4, hidden=(2,))
    run(by_hand, step=45)
    replayed = frames_rgba(4, hidden=(2,))
    macro = Macro("m", "M", (MacroStep("frame_hue_shift", {"step": 45, "full_cycle": False}),))
    outcome = replay(macro, replayed)
    assert (outcome.applied, outcome.refused_at) == (1, None)
    for mine, theirs in zip(replayed.layers, by_hand.layers):
        np.testing.assert_array_equal(mine.pixels, theirs.pixels)


def test_a_macro_refuses_it_on_an_indexed_document():
    macro = Macro("m", "M", (MacroStep("frame_hue_shift", {"step": 45, "full_cycle": False}),))
    outcome = replay(macro, frames_indexed(3))
    assert outcome.refused_at == 0
    assert FRAME_PALETTE_REASON in outcome.reason


@pytest.mark.parametrize(
    ("make", "enabled", "tip"),
    [
        (lambda: frames_indexed(3), False, FRAME_PALETTE_REASON),
        (lambda: frames_rgba(2, hidden=(1,)), False, TOO_FEW_FRAMES_REASON),
        (lambda: frames_rgba(2), True, HueShiftPerFrameOperation.status_tip),
    ],
    ids=["indexed", "one_frame", "truecolour"],
)
def test_the_menu_row_greys_with_the_reason(window, make, enabled, tip):
    window._document = make()
    window._update_document_actions()
    action = window._operation_actions["frame_hue_shift"]
    assert action.isEnabled() is enabled
    assert action.statusTip() == tip


def test_running_it_from_the_window_is_one_undo_step(window):
    doc = frames_rgba(3)
    window._adopt_document(doc, None, append=True)
    before = originals(doc)
    assert window._apply_operation("frame_hue_shift", {"step": 30, "full_cycle": False})
    assert window._actions["edit-undo"].isEnabled()
    window.undo()
    for layer, original in zip(doc.layers, before):
        np.testing.assert_array_equal(layer.pixels, original)
