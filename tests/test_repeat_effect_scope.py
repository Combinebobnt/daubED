"""Repeat and Reopen recompute availability and write scope on the target."""

from __future__ import annotations

import numpy as np
import pytest
from PyQt5.QtWidgets import QDialog

from daubed.core.document import Document
from daubed.core.geometry import Rect, Size
from daubed.core.history import commands
from daubed.core.layer import Layer, PixelKind
from daubed.core.options import ChoiceOption
from daubed.core.palette import Palette
from daubed.core.preview import LayersPreview, TransformPreview, previewed_palette
from daubed.core.selection import Selection
from daubed.ui.operation_dialog import OperationDialog
from tests.test_frame_jitter import frames_rgba
from tests.test_layer_multi_select_menu import ctrl_select

QUICK = "effects-repeat-last"
REOPEN = "effects-reopen-last"
SMART_FILL_VALUES = {"sample_from": "top_bottom", "patch_size": 3, "variation": 0}


def _pixels(doc):
    return np.stack([layer.pixels for layer in doc.layers])


def _assert_one_undo(window, doc, history, before, after, *, palettes=None):
    def check(pixels, entries):
        np.testing.assert_array_equal(_pixels(doc), pixels)
        if entries is not None:
            np.testing.assert_array_equal(doc.palette.entries, entries)

    old_palette, new_palette = palettes or (None, None)
    items = doc.history.undo_items()
    assert len(items) == len(history) + 1
    assert items[:-1] == history
    check(after, new_palette)
    window.undo()
    check(before, old_palette)
    window.redo()
    check(after, new_palette)


def _track_operation_dispatch(window, monkeypatch):
    # The apply path can refuse again. Unchanged pixels alone don't prove
    # that Repeat stopped at its own gate, before dispatching to apply.
    dispatched = []
    apply = window._apply_operation

    def track_apply(name, values, **kwargs):
        dispatched.append(name)
        return apply(name, values, **kwargs)

    monkeypatch.setattr(window, "_apply_operation", track_apply)
    return dispatched


def test_frame_jitter_refuses_the_saved_interval_but_reopens_to_edit_it(window, monkeypatch):
    window._adopt_document(frames_rgba(3), None, append=True)
    assert window._apply_operation("frame_jitter", {"dx": 1, "dy": 0, "every": 3})
    doc = frames_rgba(4)
    window._adopt_document(doc, None, append=True)
    quick, reopen = window._actions[QUICK], window._actions[REOPEN]
    assert quick.isEnabled() and reopen.isEnabled()

    window.layers_panel.select_layer(2)
    window.toggle_layer_lock()
    window.layers_panel.select_layer(0)
    before, history = _pixels(doc), doc.history.undo_items()
    window.start_macro_recording()

    dispatched = _track_operation_dispatch(window, monkeypatch)

    def edit_interval(dialog):
        spin = dialog._resettable["every"][1].spin
        assert spin.value() == 3
        spin.setValue(2)
        return QDialog.Accepted

    monkeypatch.setattr(OperationDialog, "exec_", edit_interval)
    window.repeat_last_effect()

    assert (quick.isEnabled(), dispatched) == (False, [])
    assert quick.statusTip() == window.status_message == "F2 is locked."
    assert reopen.isEnabled()
    np.testing.assert_array_equal(_pixels(doc), before)
    assert doc.history.undo_items() == history
    assert window.macro_recorder.steps == ()

    window.repeat_last_effect(reopen=True)

    expected = before.copy()
    for index in (1, 3):
        expected[index, :, 0] = 0
        expected[index, :, 1:] = before[index, :, :-1]
    _assert_one_undo(window, doc, history, before, expected)
    assert doc.layers[2].locked
    assert quick.isEnabled(), "Reopen's successful new interval now misses the lock"
    (step,) = window.macro_recorder.steps
    assert step.operation == "frame_jitter"
    assert step.values["every"] == 2


def _fill_document(hole, background):
    pixels = np.full((11, 11, 4), background, dtype=np.uint8)
    pixels[hole.slices()] = (211, 19, 37, 255)
    doc = Document(
        size=Size(11, 11), kind=PixelKind.RGBA8, layers=[Layer(pixels=pixels, name="Fill")],
    )
    doc.selection = Selection.from_rect(hole)
    return doc


@pytest.fixture
def saved_smart_fill(window):
    source = _fill_document(Rect(0, 4, 11, 3), (30, 40, 50, 255))
    window._adopt_document(source, None, append=True)
    assert window._apply_operation("smart_fill", SMART_FILL_VALUES)
    cached = window._operation("smart_fill")
    cached.set_option("sample_from", "sides")
    return cached


def test_smart_fill_repeats_top_bottom_even_when_cached_sides_refuses(window, saved_smart_fill):
    hole = Rect(0, 4, 11, 3)
    background = (60, 70, 80, 255)
    doc = _fill_document(hole, background)
    window._adopt_document(doc, None, append=True)
    quick = window._actions[QUICK]
    cached_gate = saved_smart_fill.can_run(doc, SMART_FILL_VALUES)
    assert not cached_gate.enabled and "Sides has nothing to copy" in cached_gate.reason

    assert quick.isEnabled()
    window.deselect()
    assert not quick.isEnabled()
    assert quick.statusTip() == "Select the area to fill first."
    window.undo()
    assert quick.isEnabled()

    before, history = _pixels(doc), doc.history.undo_items()
    window.repeat_last_effect()

    expected = np.full_like(before, background)
    _assert_one_undo(window, doc, history, before, expected)


def test_smart_fill_refuses_saved_top_bottom_even_when_cached_sides_can_run(
    window, saved_smart_fill, monkeypatch,
):
    # The transpose has room for side patches only. A cached gate would say yes.
    doc = _fill_document(Rect(4, 0, 3, 11), (60, 70, 80, 255))
    window._adopt_document(doc, None, append=True)
    assert saved_smart_fill.can_run(doc, SMART_FILL_VALUES).enabled
    before = _pixels(doc)
    window.start_macro_recording()
    dispatched = _track_operation_dispatch(window, monkeypatch)

    window.repeat_last_effect()

    quick = window._actions[QUICK]
    assert (quick.isEnabled(), dispatched) == (False, [])
    assert window.status_message.startswith("Sample from Top and bottom has nothing to copy:")
    assert quick.statusTip() == window.status_message
    np.testing.assert_array_equal(_pixels(doc), before)
    assert doc.history.undo_items() == ()
    assert window.macro_recorder.steps == ()
    assert saved_smart_fill.option("sample_from") == "sides"


def _indexed_layers(transparent=None, *, rotated_colours=False):
    entries = np.array([(30 * i, 7 * i, 200 - i, 255) for i in range(7)], dtype=np.uint8)
    if rotated_colours:
        entries = np.roll(entries, -2, axis=0)
    if transparent is not None:
        entries[transparent, 3] = 0
    pixels = np.array([[1, 2, 3], [0, 1, 2]], dtype=np.uint8)
    return Document(
        size=Size(3, 2), kind=PixelKind.INDEX8,
        layers=[Layer(pixels=np.roll(pixels, i, axis=1), name=f"L{i}") for i in range(3)],
        palette=Palette(
            entries=entries, trns_length=None if transparent is None else transparent + 1,
        ),
    )


def _select_outer_layers(window):
    window.layers_panel.select_layer(0)
    ctrl_select(window, 2)
    assert window.layers_panel.selected_indices() == [0, 2]
    assert window.document.active_index == 0


@pytest.fixture
def scope_effect(register_addon_operation):
    def schema(self):
        return (ChoiceOption(
            name="scope", label="Scope", choices=(("palette", "Palette"), ("pixels", "Pixels")),
            default="palette",
        ),)

    def is_palette(values):
        return values["scope"] == "palette"

    def increment_red(rgb):
        result = rgb.copy()
        result[:, 0] += 1
        return result

    def replace_index(pixels):
        return np.where(pixels == 1, np.uint8(3), pixels)

    def preview_window(self, values, doc):
        if is_palette(values):
            return None
        pixels = doc.active_layer.pixels
        return lambda rect: replace_index(pixels[rect.slices()])

    def apply(self, doc, values):
        if is_palette(values):
            # Non-idempotent: applying once per selected layer would add 2 instead of 1.
            entries = doc.palette.entries.copy()
            entries[:, :3] = increment_red(entries[:, :3])
            return commands.set_palette(doc, Palette(entries, trns_length=doc.palette.trns_length))
        return commands.replace_layer_pixels(
            doc, doc.active_index, replace_index(doc.active_layer.pixels), description=self.title,
        )

    return register_addon_operation(
        name="scope_switch", title="Scope Switch...", options_schema=schema, apply=apply,
        written_layers=lambda self, doc, values: () if is_palette(values) else (doc.active_layer,),
        preview_transform=lambda self, values, doc: increment_red if is_palette(values) else None,
        preview_window=preview_window,
    )


@pytest.mark.parametrize(
    "opening, edited, locked",
    [("palette", "pixels", False), ("pixels", "palette", False), ("palette", "pixels", True)],
    ids=["palette-to-pixels", "pixels-to-palette", "pixels-refused-on-lock"],
)
def test_reopen_preview_tracks_edited_write_scope(
    scope_effect, window, monkeypatch, opening, edited, locked,
):
    window._adopt_document(_indexed_layers(5), None, append=True)
    assert window._apply_operation(scope_effect.name, {"scope": opening})
    doc = _indexed_layers(5)
    doc.layers[2].locked = locked
    window._adopt_document(doc, None, append=True)
    _select_outer_layers(window)
    window.start_macro_recording()
    before = _pixels(doc)
    old_palette = doc.palette
    new_entries = old_palette.entries.copy()
    new_entries[:, 0] += 1
    changed = before.copy()
    for index in (0, 2):
        changed[index][before[index] == 1] = 3
    previewed = []

    def check_preview(scope):
        spec = window.canvas.preview
        if scope == "palette":
            assert isinstance(spec, TransformPreview)
            shown = previewed_palette(doc.palette, spec.transform, spec.alpha_transform)
            np.testing.assert_array_equal(shown.entries, new_entries)
        else:
            assert isinstance(spec, LayersPreview)
            assert [part.layer_uid for part in spec.parts] == [doc.layers[i].uid for i in (0, 2)]
            for index, part in zip((0, 2), spec.parts):
                np.testing.assert_array_equal(part.render(doc.rect), changed[index])
        previewed.append(scope)

    def change_scope(dialog):
        field = dialog._resettable["scope"][1]
        assert field.currentData() == opening
        check_preview(opening)
        field.setCurrentIndex(field.findData(edited))
        check_preview(edited)
        assert doc.palette == old_palette
        np.testing.assert_array_equal(_pixels(doc), before)
        assert doc.history.undo_items() == ()
        return QDialog.Accepted

    monkeypatch.setattr(OperationDialog, "exec_", change_scope)
    assert window._actions[REOPEN].isEnabled()
    window.repeat_last_effect(reopen=True)

    assert previewed == [opening, edited]
    assert window.canvas.preview is None
    if locked:
        assert window.status_message == "L2 is locked."
        assert doc.history.undo_items() == ()
        assert window.macro_recorder.steps == ()
        assert doc.palette == old_palette
        np.testing.assert_array_equal(_pixels(doc), before)
        return
    expected_entries = new_entries if edited == "palette" else old_palette.entries
    _assert_one_undo(
        window, doc, (), before, changed if edited == "pixels" else before,
        palettes=(old_palette.entries, expected_entries),
    )
    (step,) = window.macro_recorder.steps
    assert step.operation == scope_effect.name
    assert step.values["scope"] == edited


@pytest.mark.parametrize("transparent", [None, 5], ids=["palette-write", "index-write"])
def test_repeat_colour_key_uses_the_target_palette_and_layer_selection(window, transparent):
    # Source index 1's RGB lives at index 3 on the target. Repeat must use
    # index 1 anyway, not find a new index by matching the old colour.
    source = _indexed_layers(6, rotated_colours=True)
    window._adopt_document(source, None, append=True)
    assert window._apply_operation("colour_key", {"key_index": 1})
    doc = _indexed_layers(transparent)
    # A palette write is still allowed when a selected secondary layer is locked.
    doc.layers[2].locked = transparent is None
    window._adopt_document(doc, None, append=True)
    _select_outer_layers(window)
    before, old_palette = _pixels(doc), doc.palette
    expected, entries = before.copy(), old_palette.entries.copy()
    if transparent is None:
        entries[1, 3] = 0
    else:
        for index in (0, 2):
            expected[index][before[index] == 1] = transparent

    assert window._actions[QUICK].isEnabled()
    window.repeat_last_effect()

    _assert_one_undo(window, doc, (), before, expected, palettes=(old_palette.entries, entries))
