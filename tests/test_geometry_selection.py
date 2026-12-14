"""The Image menu's whole-image geometry over the strip's multi-selection."""

from __future__ import annotations

import numpy as np
import pytest

from daubed.core.document import Document
from daubed.core.geometry import Rect, Size
from daubed.core.layer import Layer, PixelKind
from daubed.core.palette import Palette
from daubed.core.selection import Selection
from daubed.ui.main_window import CROP_MISSES_IMAGE, NOTHING_TO_FLATTEN


def _rgba(w: int, h: int, shade: int = 0, layers: int = 1) -> Document:
    stack = []
    for n in range(layers):
        pixels = np.zeros((h, w, 4), dtype=np.uint8)
        pixels[:, :, 0] = (np.arange(w) * 30 + shade + n) % 256
        pixels[:, :, 1] = (np.arange(h)[:, None] * 20) % 256
        pixels[:, :, 3] = 255
        stack.append(Layer(pixels=pixels, name=f"L{n}"))
    return Document(size=Size(w, h), kind=PixelKind.RGBA8, layers=stack)


def _indexed_t5(w: int, h: int, *, transparent: bool = True) -> Document:
    """Indexed, transparent at 5 rather than 0, so a blank written as zeros
    shows; or, with `transparent=False`, with no transparent index at all."""
    entries = np.array([[i * 20, i * 10, 200, 255] for i in range(8)], dtype=np.uint8)
    if transparent:
        entries[5] = (0, 0, 0, 0)
    palette = Palette(entries=entries, trns_length=6)
    pixels = (np.arange(w * h, dtype=np.uint8).reshape(h, w) % 4).astype(np.uint8)
    return Document(
        size=Size(w, h), kind=PixelKind.INDEX8,
        layers=[Layer(pixels=pixels, name="L0")], palette=palette,
    )


def _open(window, *documents):
    """Adopt each document in order (the last ends up active); their entries."""
    entries = []
    for document in documents:
        window._adopt_document(document, None, append=True)
        entries.append(window._docset.active)
    return entries


def _select(window, *entries) -> None:
    """The first entry active, all of them selected."""
    window.activate_document(window._docset.index_of(entries[0]))
    window._on_strip_select_requested([entry.uid for entry in entries], "range")


def _state(entry):
    document = entry.document
    return (
        document.size,
        tuple(layer.pixels.tobytes() for layer in document.layers),
        len(document.history.undo_items()),
    )


def _labels(entry, since: int) -> list[str]:
    return [item.description for item in entry.document.history.undo_items()[since:]]


COMMANDS = [
    ("flip_horizontal", "Flip Horizontal"),
    ("flip_vertical", "Flip Vertical"),
    ("rotate_clockwise", "Rotate 90 Clockwise"),
    ("rotate_anticlockwise", "Rotate 90 Anticlockwise"),
    ("rotate_180", "Rotate 180"),
]


@pytest.mark.parametrize("method, label", COMMANDS)
def test_a_dialog_less_command_runs_once_on_each_selected_image(
    window, selection_run_prompt, method, label,
):
    a, b, c, outside = _open(window, _rgba(6, 4), _rgba(5, 3, 40), _rgba(4, 4, 80), _rgba(3, 2))
    _select(window, a, b, c)
    since = {e.uid: len(e.document.history.undo_items()) for e in (a, b, c)}
    untouched = _state(outside)
    selection_run_prompt.answer = "all"
    getattr(window, method)()
    assert selection_run_prompt.asked == [(label, 3)]
    for entry in (a, b, c):
        assert _labels(entry, since[entry.uid]) == [label]
    assert _state(outside) == untouched
    assert window._docset.active is a
    assert window.status_message == f"{label} ran on 3 images: 3 changed"
    assert len(window.last_macro_summary) == 3


def test_a_selection_of_one_is_never_asked_and_shows_no_summary(window, selection_run_prompt):
    a, b = _open(window, _rgba(6, 4), _rgba(6, 4, 9))
    other = _state(a)
    window.flip_horizontal()
    assert selection_run_prompt.asked == []
    assert _labels(b, 0) == ["Flip Horizontal"]
    assert _state(a) == other
    assert "ran on" not in window.status_message


@pytest.mark.parametrize("answer", [None, "one"])
def test_cancel_runs_nothing_and_this_image_only_runs_on_the_active_one(
    window, selection_run_prompt, answer,
):
    a, b, c = _open(window, _rgba(6, 4), _rgba(6, 4, 9), _rgba(6, 4, 19))
    _select(window, b, a, c)
    before = {e.uid: _state(e) for e in (a, b, c)}
    selection_run_prompt.answer = answer
    window.rotate_180()
    changed = {e.uid for e in (a, b, c) if _state(e) != before[e.uid]}
    assert changed == (set() if answer is None else {b.uid})
    assert window._docset.selection() == ([a, b, c] if answer is None else [b])


def test_auto_crop_names_the_all_transparent_refusal_and_crops_the_rest(
    window, selection_run_prompt,
):
    from daubed.core.geom_ops import NOTHING_TO_TRIM

    framed = _rgba(6, 6)
    framed.layers[0].pixels[:, :, 3] = 0
    framed.layers[0].pixels[2:4, 1:5, 3] = 255
    blank = _rgba(4, 4)
    blank.layers[0].pixels[:, :, 3] = 0
    tight = _rgba(3, 3)
    a, b, c = _open(window, framed, blank, tight)
    _select(window, a, b, c)
    blank_state = _state(b)
    selection_run_prompt.answer = "all"
    window.trim_to_content()
    assert a.document.size == Size(4, 2)
    assert _state(b) == blank_state
    assert _labels(c, 0) == []
    assert window.status_message.startswith("Auto-Crop ran on 3 images: 1 changed, 1 refused. ")
    assert window.status_message.endswith(NOTHING_TO_TRIM), "the refusal reaches the user"
    assert any(NOTHING_TO_TRIM in line for line in window.last_macro_summary)


def test_crop_uses_the_active_selection_clipped_to_each_image_and_refuses_a_miss(
    window, selection_run_prompt,
):
    """Named control: without the empty-intersection check the miss is
    handed to `cropped` and does not refuse."""
    big, small, tiny, indexed = _open(
        window, _rgba(10, 8), _rgba(5, 4, 30), _rgba(2, 2, 60), _indexed_t5(8, 8)
    )
    big.document.selection = Selection.from_rect(Rect(3, 2, 6, 5))
    _select(window, big, small, tiny, indexed)
    tiny_state = _state(tiny)
    selection_run_prompt.answer = "all"
    window.crop_to_selection()
    assert big.document.size == Size(6, 5)
    assert small.document.size == Size(2, 2)
    assert indexed.document.size == Size(5, 5)
    assert indexed.document.layers[0].pixels.dtype == np.uint8
    assert _state(tiny) == tiny_state
    assert _labels(small, 0) == ["Crop to Selection"]
    assert any(
        line.endswith(CROP_MISSES_IMAGE) for line in window.last_macro_summary
    ), window.last_macro_summary
    assert "3 changed, 1 refused. " in window.status_message


def test_offset_moves_every_image_by_the_same_delta(
    window, selection_run_prompt, monkeypatch,
):
    from PyQt5.QtWidgets import QDialog

    from daubed.ui.offset_dialog import OffsetDialog

    titles = []

    def accept(self):
        titles.append(self.windowTitle())
        return QDialog.Accepted

    monkeypatch.setattr(OffsetDialog, "exec_", accept)
    monkeypatch.setattr(OffsetDialog, "result_delta", lambda self: (2, 1))
    square, indexed, wraps = _open(window, _rgba(6, 4), _indexed_t5(5, 3), _rgba(2, 1))
    _select(window, square, indexed, wraps)
    expected = {
        e.uid: np.roll(e.document.layers[0].pixels, (1, 2), axis=(0, 1)) for e in (square, indexed)
    }
    wraps_state = _state(wraps)
    selection_run_prompt.answer = "all"
    window._offset_image_command()
    assert titles == ["Offset (3 selected images)"]
    for entry in (square, indexed):
        assert np.array_equal(entry.document.layers[0].pixels, expected[entry.uid])
    assert _state(wraps) == wraps_state, "(2, 1) wraps a 2x1 image onto itself"
    assert "1 ran, but changed nothing" not in window.status_message
    assert window.status_message == "Offset ran on 3 images: 2 changed"


def test_flatten_enables_on_a_layered_member_and_skips_one_layer_images(
    window, selection_run_prompt,
):
    """Named control: the active-only enable rule leaves it grey here."""
    flat, layered, outside = _open(
        window, _rgba(4, 4), _rgba(4, 4, 5, layers=3), _rgba(4, 4, 7, layers=2)
    )
    action = window._actions["image-flatten"]
    _select(window, flat)
    assert not action.isEnabled()
    _select(window, flat, layered)
    assert action.isEnabled()
    selection_run_prompt.answer = "all"
    window.flatten_image()
    assert len(layered.document.layers) == 1
    assert _labels(flat, 0) == []
    assert len(outside.document.layers) == 2
    assert window.status_message == "Flatten Image ran on 2 images: 1 changed"


def test_flatten_this_image_only_on_one_layer_says_so(window, selection_run_prompt):
    flat, layered = _open(window, _rgba(4, 4), _rgba(4, 4, 5, layers=2))
    _select(window, flat, layered)
    selection_run_prompt.answer = "one"
    window.flatten_image()
    assert window.status_message == NOTHING_TO_FLATTEN
    assert len(layered.document.layers) == 2


def test_each_image_undoes_its_own_item(window, selection_run_prompt):
    a, b = _open(window, _rgba(6, 4), _rgba(5, 3, 40))
    before = {e.uid: _state(e) for e in (a, b)}
    _select(window, a, b)
    selection_run_prompt.answer = "all"
    window.rotate_clockwise()
    assert b.document.size == Size(3, 5)
    window.activate_document(window._docset.index_of(b))
    window.undo()
    assert _state(b)[:2] == before[b.uid][:2]
    assert a.document.size == Size(4, 6)


def test_a_failure_after_the_push_rolls_that_image_back_and_names_it(
    window, selection_run_prompt, monkeypatch,
):
    from daubed.core.history import commands

    a, b, c = _open(window, _rgba(6, 4), _rgba(5, 3), _rgba(4, 4))
    _select(window, a, b, c)
    real = commands.apply_geometry

    def apply_then_fail(document, geometry, **kwargs):
        real(document, geometry, **kwargs)
        if document is b.document:
            raise RuntimeError("disk on fire")

    monkeypatch.setattr(commands, "apply_geometry", apply_then_fail)
    b_state = _state(b)
    selection_run_prompt.answer = "all"
    window.flip_vertical()
    assert _state(b)[:2] == b_state[:2]
    assert not b.document.history.can_redo
    assert _labels(c, 0) == ["Flip Vertical"]
    assert any("disk on fire" in line for line in window.last_macro_summary)


# ----------------------------------------------------------------------
# Resize, Canvas Size and the offset presets
# ----------------------------------------------------------------------


@pytest.fixture
def geometry_dialogs(monkeypatch):
    """Accept every Resize/Canvas Size dialog after `configure(dialog)`,
    keeping each dialog opened."""
    from PyQt5.QtWidgets import QDialog

    from daubed.ui.geometry_dialog import GeometryDialog

    class Opened(list):
        state = {"configure": lambda dialog: None}

    opened = Opened()
    state = opened.state

    def accept(self):
        opened.append(self)
        state["configure"](self)
        return QDialog.Accepted

    monkeypatch.setattr(GeometryDialog, "exec_", accept)
    return opened


def _percent(value: int):
    from daubed.ui.geometry_dialog import UNIT_PERCENT

    def configure(dialog):
        dialog.unit_combo.setCurrentText(UNIT_PERCENT)
        dialog.width_box.setValue(value)

    return configure


def test_resize_in_percent_scales_each_image_and_notes_the_mixed_sizes(
    window, selection_run_prompt, geometry_dialogs,
):
    big, small, odd = _open(window, _rgba(8, 8), _rgba(4, 4, 30), _rgba(6, 3, 60))
    _select(window, big, small, odd)
    geometry_dialogs.state["configure"] = _percent(200)
    selection_run_prompt.answer = "all"
    window._resize_image_command()
    [dialog] = geometry_dialogs
    assert dialog.windowTitle() == "Resize Image (3 selected images)"
    assert not dialog.size_note.isHidden()
    assert [e.document.size for e in (big, small, odd)] == [Size(16, 16), Size(8, 8), Size(12, 6)]
    assert _labels(small, 0) == ["Resize Image"]
    assert window.status_message == "Resize Image ran on 3 images: 3 changed"


def test_same_sized_images_get_no_size_note(window, selection_run_prompt, geometry_dialogs):
    a, b = _open(window, _rgba(4, 4), _rgba(4, 4, 30))
    _select(window, a, b)
    selection_run_prompt.answer = "all"
    window._canvas_size_command()
    [dialog] = geometry_dialogs
    assert dialog.size_note.isHidden()


def test_an_indexed_member_narrows_a_truecolour_dialog(
    window, selection_run_prompt, geometry_dialogs,
):
    """Named control: building from the active image's kind alone offers
    Lanczos and the Primary fill here."""
    from daubed.core.transform import Resample
    from daubed.ui.geometry_dialog import FillChoice

    truecolour, indexed = _open(window, _rgba(4, 4), _indexed_t5(4, 4))
    _select(window, truecolour, indexed)
    selection_run_prompt.answer = "all"
    window._resize_image_command()
    window._canvas_size_command()
    resize, canvas = geometry_dialogs

    def enabled(combo, data) -> bool:
        index = combo.findData(data)
        return combo.model().item(index).isEnabled()

    assert not enabled(resize.resample_combo, Resample.LANCZOS3)
    assert enabled(resize.resample_combo, Resample.NEAREST)
    assert not enabled(canvas.fill_combo, FillChoice.PRIMARY)


def test_a_resize_cancel_at_the_second_image_keeps_the_first(
    window, selection_run_prompt, geometry_dialogs, progress_dialog,
):
    from daubed.core.progress import Cancelled, RecordingProgress

    a, b, c = _open(window, _rgba(4, 4), _rgba(4, 4, 30), _rgba(4, 4, 60))
    _select(window, a, b, c)
    untouched = {e.uid: _state(e) for e in (b, c)}

    class CancelOnB(RecordingProgress):
        def report(self, done, total, note=""):
            super().report(done, total, note)
            if window._docset.active is b:
                raise Cancelled

    progress_dialog.progress = CancelOnB()
    geometry_dialogs.state["configure"] = _percent(200)
    selection_run_prompt.answer = "all"
    window._resize_image_command()
    assert a.document.size == Size(8, 8)
    assert {e.uid: _state(e) for e in (b, c)} == untouched
    assert window.status_message.endswith("1 changed, cancelled")
    assert window._docset.active is a


def test_canvas_size_names_a_member_with_no_transparent_index(
    window, selection_run_prompt, geometry_dialogs,
):
    a, opaque, t5 = _open(
        window, _rgba(4, 4), _indexed_t5(4, 4, transparent=False), _indexed_t5(4, 4)
    )
    _select(window, a, opaque, t5)
    opaque_state = _state(opaque)

    def bigger(dialog):
        dialog.maintain_aspect.setChecked(False)
        dialog.width_box.setValue(6)
        dialog.height_box.setValue(5)

    geometry_dialogs.state["configure"] = bigger
    selection_run_prompt.answer = "all"
    window._canvas_size_command()
    assert a.document.size == Size(6, 5)
    assert t5.document.size == Size(6, 5)
    assert (t5.document.layers[0].pixels == 5).sum() == 6 * 5 - 4 * 4
    assert _state(opaque) == opaque_state
    assert "2 changed, 1 refused. " in window.status_message


def test_an_offset_preset_over_the_selection_uses_each_images_own_size(
    window, selection_run_prompt,
):
    from daubed.core.geometry import Point
    from daubed.ui.offsets_dialog import PRESET_BOTTOM_CENTRE

    a, b, outside = _open(window, _rgba(8, 6), _rgba(5, 3, 30), _rgba(4, 4))
    _select(window, a, b)
    window.show_offsets_editor()
    dialog = window._offsets_dialog
    names = [dialog.presets.itemText(i) for i in range(dialog.presets.count())]
    selection_run_prompt.answer = "all"
    dialog._on_preset_picked(names.index(PRESET_BOTTOM_CENTRE))
    assert selection_run_prompt.asked == [(f"{PRESET_BOTTOM_CENTRE} offsets", 2)]
    assert a.document.offsets == Point(4, 6)
    assert b.document.offsets == Point(3, 3)
    assert outside.document.offsets is None
    assert _labels(b, 0) == ["Set Offsets"]
    assert dialog.presets.currentIndex() == 0
    selection_run_prompt.answer = "one"
    window._offsets_dialog._on_preset_picked(names.index("Top-left"))
    assert a.document.offsets == Point(0, 0)
    assert b.document.offsets == Point(3, 3)
    dialog.close()


def test_a_value_error_after_the_push_is_rolled_back_not_called_a_refusal(
    window, selection_run_prompt, monkeypatch,
):
    """A broken invariant from `apply_geometry`'s own validation is a fault:
    the pushed item must go, back to the image's existing history."""
    from daubed.core.history import commands

    a, b = _open(window, _rgba(6, 4), _rgba(5, 3))
    window.activate_document(window._docset.index_of(b))
    window.flip_horizontal()
    b_state = _state(b)
    _select(window, a, b)
    real = commands.apply_geometry

    def apply_then_invalid(document, geometry, **kwargs):
        real(document, geometry, **kwargs)
        if document is b.document:
            raise ValueError("layer size mismatch")

    monkeypatch.setattr(commands, "apply_geometry", apply_then_invalid)
    selection_run_prompt.answer = "all"
    window.flip_vertical()
    assert _state(b) == b_state
    assert _labels(b, 0) == ["Flip Horizontal"]
    assert any("failed: layer size mismatch" in line for line in window.last_macro_summary)


def test_a_geometry_key_during_a_running_operation_is_ignored(window, selection_run_prompt):
    a, b = _open(window, _rgba(6, 4), _rgba(5, 3))
    _select(window, a, b)
    selection_run_prompt.answer = "all"
    window._operation_running = True
    try:
        window.flip_horizontal()
        window.flatten_image()
    finally:
        window._operation_running = False
    assert selection_run_prompt.asked == []
    assert _labels(a, 0) == [] and _labels(b, 0) == []
