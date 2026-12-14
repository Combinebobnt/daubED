"""Shift to Target: the operation, its memo and its re-aiming."""

from __future__ import annotations

import numpy as np
import pytest

from daubed.core import target_solve as ts
from daubed.core.document import Document
from daubed.core.geometry import Rect, Size
from daubed.core.layer import Layer, PixelKind
from daubed.core.palette import Palette
from daubed.core.preview import preview_for, previewed_window
from daubed.core.selection import Selection
from daubed.ops import shift_to_target as module
from daubed.ops.macro import Macro, MacroStep, replay
from daubed.ops.over_layers import apply_over_layers
from daubed.ops.palette_space import SELECTION_ON_INDEXED_REASON
from daubed.ops.shift_to_target import NOTHING_TO_MEASURE_REASON, ShiftToTargetOperation

HUE_TOLERANCE = ts.HUE_OFF_TARGET


def _sprite(seed, h=12, w=16, base=(150, 80, 40)):
    rng = np.random.default_rng(seed)
    pixels = np.zeros((h, w, 4), dtype=np.uint8)
    noise = rng.integers(-35, 36, (h, w, 3))
    pixels[..., :3] = np.clip(np.array(base) + noise, 0, 255)
    pixels[..., 3] = 255
    return pixels


def _doc(*layers_pixels) -> Document:
    first = layers_pixels[0]
    h, w = first.shape[:2]
    layers = [Layer(pixels=p.copy(), name=f"L{i}") for i, p in enumerate(layers_pixels)]
    return Document(size=Size(w, h), kind=PixelKind.RGBA8, layers=layers, active_index=0)


def _indexed_document():
    """Transparent index 5 rather than 0; two layers."""
    entries = np.array([
        [150, 60, 40, 255], [90, 40, 20, 255], [200, 120, 80, 255], [60, 50, 40, 255],
        [180, 90, 60, 255], [0, 0, 0, 0], [30, 20, 15, 255], [250, 128, 7, 255],
    ], dtype=np.uint8)
    layers = [
        Layer(pixels=np.array([[0, 2, 5], [3, 1, 5], [0, 0, 0]], dtype=np.uint8), name="Back"),
        Layer(pixels=np.array([[4, 5, 6], [2, 3, 0], [0, 0, 6]], dtype=np.uint8), name="Front"),
    ]
    return Document(size=Size(3, 3), kind=PixelKind.INDEX8, palette=Palette(entries),
                    layers=layers, active_index=1)


def _mean_hue(document) -> float:
    return ts.statistics(ts.gather(document)).hue


HUE_200 = {"match_hue": True, "hue": 200}


def test_defaults_change_nothing_and_record_nothing():
    op = ShiftToTargetOperation()
    doc = _doc(_sprite(1))
    before = doc.active_layer.pixels.copy()
    assert not op.apply(doc, dict(op.options))
    assert doc.history.undo_items() == [] or len(doc.history.undo_items()) == 0
    np.testing.assert_array_equal(doc.active_layer.pixels, before)


def test_indexed_moves_the_palette_keeps_indices_and_lands_the_used_hue():
    op = ShiftToTargetOperation()
    doc = _indexed_document()
    indices = [layer.pixels.copy() for layer in doc.layers]
    transparent = doc.palette.entries[5].copy()
    assert op.apply(doc, HUE_200)
    for layer, before in zip(doc.layers, indices):
        np.testing.assert_array_equal(layer.pixels, before)
    np.testing.assert_array_equal(doc.palette.entries[5], transparent)
    assert abs(ts._wrap(_mean_hue(doc) - 200)) <= HUE_TOLERANCE


def test_indexed_refuses_a_selection():
    op = ShiftToTargetOperation()
    doc = _indexed_document()
    doc.selection = Selection.from_rect(Rect(0, 0, 1, 1))
    refusal = op.can_run(doc, HUE_200)
    assert not refusal.enabled and refusal.reason == SELECTION_ON_INDEXED_REASON
    assert not op.apply(doc, HUE_200)


def test_nothing_visible_refuses_only_when_aiming():
    op = ShiftToTargetOperation()
    doc = _doc(np.zeros((4, 4, 4), dtype=np.uint8))
    assert op.can_run(doc, {}).enabled
    refusal = op.can_run(doc, HUE_200)
    assert not refusal.enabled and refusal.reason == NOTHING_TO_MEASURE_REASON


def test_a_selection_measures_and_changes_only_the_selected_pixels():
    op = ShiftToTargetOperation()
    pixels = _sprite(2)
    pixels[:, 8:, :3] = np.clip(pixels[:, 8:, :3].astype(int)[..., ::-1], 0, 255)
    doc = _doc(pixels)
    doc.selection = Selection.from_rect(Rect(0, 0, 8, 12))
    assert op.apply(doc, HUE_200)
    np.testing.assert_array_equal(doc.active_layer.pixels[:, 8:], pixels[:, 8:])
    assert not np.array_equal(doc.active_layer.pixels[:, :8], pixels[:, :8])
    assert abs(ts._wrap(_mean_hue(doc) - 200)) <= HUE_TOLERANCE


def test_preview_and_apply_give_the_same_bytes():
    op = ShiftToTargetOperation()
    values = {**HUE_200, "match_lightness": True, "lightness": 60, "strength": 70}
    doc = _doc(_sprite(3))
    shown = previewed_window(doc, preview_for(op, values, doc), doc.rect)
    assert op.apply(doc, values)
    np.testing.assert_array_equal(shown, doc.active_layer.pixels)


def test_one_macro_step_re_aims_each_document():
    macro = Macro("m", "M", (MacroStep("shift_to_target", dict(HUE_200)),))
    amounts = []
    for base in ((150, 80, 40), (40, 150, 60)):
        doc = _doc(_sprite(4, base=base))
        amounts.append(ShiftToTargetOperation().solution(HUE_200, doc).amounts["hue"])
        assert replay(macro, doc).applied
        assert abs(ts._wrap(_mean_hue(doc) - 200)) <= HUE_TOLERANCE
    assert amounts[0] != amounts[1]


def test_re_aims_after_the_layer_is_edited():
    op = ShiftToTargetOperation()
    doc = _doc(_sprite(5))
    assert op.apply(doc, HUE_200)
    layer = doc.active_layer
    layer.pixels[...] = _sprite(6, base=(40, 150, 60))
    layer.touch()
    assert op.apply(doc, HUE_200)
    assert abs(ts._wrap(_mean_hue(doc) - 200)) <= HUE_TOLERANCE


def test_a_run_over_two_layers_lands_each_on_the_target():
    op = ShiftToTargetOperation()
    doc = _doc(_sprite(7), _sprite(8, base=(40, 150, 60)))
    outcome = apply_over_layers(op, doc, [0, 1], HUE_200, describe=lambda n: f"S ({n})")
    assert outcome.changed == 2
    for index in (0, 1):
        doc.active_index = index
        assert abs(ts._wrap(_mean_hue(doc) - 200)) <= HUE_TOLERANCE


def test_strength_scales_the_amounts():
    op = ShiftToTargetOperation()
    doc = _doc(_sprite(9))
    full = op.applied_amounts(HUE_200, doc)
    half = op.applied_amounts({**HUE_200, "strength": 50}, doc)
    assert half["hue"] == pytest.approx(full["hue"] / 2)
    assert not op.apply(doc, {**HUE_200, "strength": 0})


def test_editing_a_target_ticks_its_box_and_an_unticked_target_is_ignored():
    op = ShiftToTargetOperation()
    for match, name in module.TARGETS:
        assert op.follow_edit({match: False, name: 10}, name)[match] is True
    assert op.follow_edit({"strength": 5}, "strength") == {"strength": 5}
    doc = _doc(_sprite(10))
    assert not op.apply(doc, {"match_hue": False, "hue": 200})


def test_the_memo_is_not_reused_after_an_edit_or_a_new_selection():
    doc = _doc(_sprite(11))
    first = module.samples_of(doc)
    assert module.samples_of(doc) is first
    doc.active_layer.touch()
    second = module.samples_of(doc)
    assert second is not first
    doc.selection = Selection.from_rect(Rect(0, 0, 4, 4))
    third = module.samples_of(doc)
    assert third is not second and len(third.weights) <= 16


def test_undo_restores_pixels_and_palette_exactly():
    op = ShiftToTargetOperation()
    doc = _doc(_sprite(12))
    before = doc.active_layer.pixels.copy()
    assert op.apply(doc, HUE_200)
    doc.history.undo(doc)
    np.testing.assert_array_equal(doc.active_layer.pixels, before)
    indexed = _indexed_document()
    palette = indexed.palette.entries.copy()
    assert op.apply(indexed, HUE_200)
    indexed.history.undo(indexed)
    np.testing.assert_array_equal(indexed.palette.entries, palette)


def test_notes_below_full_strength_keep_only_what_holds():
    op = ShiftToTargetOperation()
    pale = np.zeros((4, 4, 4), dtype=np.uint8)
    pale[..., :3] = (200, 190, 185)
    pale[..., 3] = 255
    doc = _doc(pale)
    values = {"match_saturation": True, "saturation": 90}
    (reached,) = op.notes(values, doc)
    assert reached.startswith("Saturation reached")
    assert op.notes({**values, "strength": 50}, doc) == ()
    grey = np.full((3, 3, 4), 120, dtype=np.uint8)
    grey[..., 3] = 255
    assert op.notes({**HUE_200, "strength": 50}, _doc(grey)) == (ts.NO_HUE_NOTE,)
    assert op.notes({**HUE_200, "strength": 0}, _doc(grey)) == ()


def test_a_run_that_changes_nothing_still_says_why(window):
    grey = np.full((3, 3, 4), 120, dtype=np.uint8)
    grey[..., 3] = 255
    doc = _doc(grey)
    window._adopt_document(doc, None)
    assert not window._apply_operation("shift_to_target", dict(HUE_200))
    assert window.status_message == ts.NO_HUE_NOTE


def test_run_report_carries_the_notes():
    op = ShiftToTargetOperation()
    grey = np.full((3, 3, 4), 120, dtype=np.uint8)
    grey[..., 3] = 255
    doc = _doc(grey)
    values = {**HUE_200, "match_lightness": True, "lightness": 70}
    assert op.run_report(doc, values) == ts.NO_HUE_NOTE
    assert op.run_report(doc, values, layers=[0, 1]) == ""
