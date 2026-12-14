"""Displace by Map's dialog and menu transaction.

The pixels are pinned by `tests/test_displace.py`. This file is about the
dialog and the window: what the dialog holds before and after a map is
picked, when the row is offered, that an accept is one undo step Repeat Last
Effect ignores and never lands on a target that changed meanwhile, and that
the next opening offers the same map by what it was read from and reads it
as it is by then.

Controls, each run red against mutated source and then restored:

- The dialog accepting with no map: the nothing-chosen test.
- The fields rebuilt on every settle: the rebuild test.
- The per-choice refusals dropped, the field left enabled, and the shown
  value taken from the settings, not the shared Distort state: the indexed test.
- A failed and a cancelled load leaving the row, a failed load dropping the
  held map, an edit keeping the failure line: the failed-load test.
- The pending-edit gate, the layer gate and the menu's resettle removed: the
  greyed-row test, and the matching changed-target endings.
- Each clause of the changed-target check alone, and the re-check before the
  write: one changed-target ending apiece.
- A remembered key falling back to another row: the no-longer-offered test.
- The second opening keeping the first run's fields: the reopening test.
- An image row offered without what it reads: the rolled-map test.
- The remembered map held by a strong reference, and the dialog never
  deleted: the freed-after-a-run test.
"""

from __future__ import annotations

import gc
import weakref
from contextlib import nullcontext

import numpy as np
import pytest
from PyQt5.QtCore import QEvent
from PyQt5.QtWidgets import QDialog

from daubed.core.displace import CHANNELS_BRIGHTNESS, CHANNELS_RED_GREEN, FIT_TILE
from daubed.core.document import Document
from daubed.core.edges import EdgeBehaviour
from daubed.core.geometry import Rect, Size
from daubed.core.image_source import SourceChoice, SourceSnapshot
from daubed.core.layer import Layer, PixelKind
from daubed.core.palette import Palette
from daubed.core.preview import WindowPreview
from daubed.core.progress import Cancelled
from daubed.core.selection import Selection
from daubed.core.warp import NEAREST
from daubed.ops.displace import DESCRIPTION, Settings
from daubed.ops.distort import INDEXED_SAMPLING_REASON, NO_CLEAR_REASON
from daubed.ui import command_registry, displace_dialog, progress
from daubed.ui.displace_dialog import DisplaceDialog
from daubed.ui.main_window import (
    DISPLACE_CONTEXT_CHANGED,
    DISPLACE_NEEDS_IMAGE,
    DISPLACE_NEEDS_SOURCE,
    DISPLACE_NOT_RECORDED,
    FINISH_CANVAS_EDIT,
)
from daubed.ui.source_combo import PROMPT

ACTION = "effects-displace-by-map"
MAP_ROW = "Layer 1 of 2: Map"
#: Transparent index 5, never 0: a blank made of zeros would pass by accident.
CLEAR = 5


def _grey(level, h=8, w=8):
    pixels = np.full((h, w, 4), 255, dtype=np.uint8)
    pixels[..., :3] = level
    return pixels


def _noise(seed=3):
    return np.random.default_rng(seed).integers(0, 256, size=(8, 8, 4), dtype=np.uint8)


def _rgba_doc():
    return Document(size=Size(8, 8), kind=PixelKind.RGBA8, active_index=0,
                    layers=[Layer(pixels=_noise(), name="Target")])


def _indexed_doc(clear):
    entries = np.array([
        [10, 40, 90, 255], [200, 190, 60, 255], [90, 52, 11, 255], [240, 240, 230, 255],
        [3, 4, 5, 255], [200, 10, 10, 0 if clear else 255],
    ], dtype=np.uint8)
    pixels = np.random.default_rng(11).integers(0, CLEAR, size=(8, 8), dtype=np.uint8)
    return Document(size=Size(8, 8), kind=PixelKind.INDEX8, active_index=0,
                    palette=Palette(entries, trns_length=6),
                    layers=[Layer(pixels=pixels, name="Target")])


def _choice(label, level, key=None):
    """A flat grey map, read afresh on every pick as a real row's is."""
    return SourceChoice(label, lambda: SourceSnapshot(rgba=_grey(level)), key)


def _dialog(doc, sources, specs, **kwargs):
    return DisplaceDialog(doc, None, preview=specs.append, sources=sources, **kwargs)


def _set_choice(dialog, name, value):
    field = dialog.fields[name]
    row = field.findData(value)
    assert row >= 0
    field.setCurrentIndex(row)


def _target(window, level=192):
    """A noise layer, active, under a flat grey map layer."""
    doc = Document(size=Size(8, 8), kind=PixelKind.RGBA8, active_index=0, layers=[
        Layer(pixels=_noise(), name="Target"), Layer(pixels=_grey(level), name="Map"),
    ])
    window._adopt_document(doc, None, append=True)
    return doc


def _effects_menu(window):
    return next(a.menu() for a in window.menuBar().actions() if a.text() == "Effe&cts")


def _pick(dialog, label):
    row = dialog.source.findText(label)
    assert row >= 0
    dialog.source.setCurrentIndex(row)
    dialog.source.activated.emit(row)


def _columns(pixels, shift):
    return pixels[:, np.clip(np.arange(pixels.shape[1]) - shift, 0, pixels.shape[1] - 1)]


# The dialog.


def test_nothing_is_chosen_until_a_map_is_picked(qapp):
    haze = object()
    specs = []
    dialog = _dialog(_rgba_doc(), [_choice("Haze", 192, haze)], specs)
    assert dialog.source.currentText() == PROMPT
    assert not dialog._ok.isEnabled() and dialog.warp() is None and specs == [None]
    assert dialog.source_key() is None
    dialog.accept()
    assert dialog.result() != QDialog.Accepted
    _pick(dialog, "Haze")
    assert dialog._ok.isEnabled() and dialog.source_key() is haze
    assert isinstance(specs[-1], WindowPreview) and dialog.warp().mapper is not None
    dialog.deleteLater()


def test_the_fields_are_rebuilt_only_for_a_new_map_or_a_new_reading(qapp, monkeypatch):
    built = []
    real = displace_dialog.map_fields

    def counted(snapshot, channels):
        built.append(channels)
        return real(snapshot, channels)

    monkeypatch.setattr(displace_dialog, "map_fields", counted)
    specs = []
    dialog = _dialog(_rgba_doc(), [_choice("Haze", 192), _choice("Chill", 64)], specs)
    assert not built
    _pick(dialog, "Haze")
    assert built == [CHANNELS_BRIGHTNESS]
    first, request = specs[-1], dialog.warp()
    dialog.fields["horizontal"].setValue(3)
    dialog.fields["vertical"].setValue(-2)
    _set_choice(dialog, "fit", FIT_TILE)
    _set_choice(dialog, "edge", "wrap")
    dialog.preview_box.setChecked(False)
    dialog.preview_box.setChecked(True)
    assert built == [CHANNELS_BRIGHTNESS], "an amount never reads the map again"
    # The preview follows the settings all the same.
    assert specs[-1] is not first and dialog.warp() is not request
    assert dialog.warp().edge is EdgeBehaviour.WRAP

    _set_choice(dialog, "channels", CHANNELS_RED_GREEN)
    assert built == [CHANNELS_BRIGHTNESS, CHANNELS_RED_GREEN]
    _pick(dialog, "Chill")
    assert built == [CHANNELS_BRIGHTNESS, CHANNELS_RED_GREEN, CHANNELS_RED_GREEN]
    dialog.deleteLater()


@pytest.mark.parametrize("clear", [True, False])
def test_an_indexed_image_greys_sampling_and_needs_a_clear_entry_for_transparent(qapp, clear):
    dialog = _dialog(_indexed_doc(clear), [_choice("Haze", 192)], [],
                     settings=Settings(edge="transparent", sampling="bilinear"))
    sampling, edge = dialog.fields["sampling"], dialog.fields["edge"]
    assert not sampling.isEnabled() and sampling.statusTip() == INDEXED_SAMPLING_REASON
    assert sampling.currentData() == NEAREST
    transparent = edge.model().item(edge.findData("transparent"))
    assert edge.isEnabled() and transparent.isEnabled() is clear
    _pick(dialog, "Haze")
    warp = dialog.warp()
    assert warp.sampling == NEAREST
    if clear:
        assert edge.currentData() == "transparent"
        assert warp.edge is EdgeBehaviour.TRANSPARENT and warp.clear_index == CLEAR
    else:
        assert transparent.toolTip() == NO_CLEAR_REASON
        assert edge.currentData() == "clamp" and warp.edge is EdgeBehaviour.CLAMP
    dialog.deleteLater()


def test_a_truecolour_image_offers_every_sampling_and_edge(qapp):
    dialog = _dialog(_rgba_doc(), [_choice("Haze", 192)], [],
                     settings=Settings(edge="transparent", sampling="bilinear"))
    sampling, edge = dialog.fields["sampling"], dialog.fields["edge"]
    assert sampling.isEnabled() and sampling.currentData() == "bilinear"
    assert edge.model().item(edge.findData("transparent")).isEnabled()
    _pick(dialog, "Haze")
    assert dialog.warp().sampling == "bilinear" and dialog.warp().edge is EdgeBehaviour.TRANSPARENT
    dialog.deleteLater()


def test_a_failed_or_cancelled_load_keeps_the_earlier_map(qapp, monkeypatch):
    def broken():
        raise OSError("gone")

    haze = object()
    specs = []
    sources = [_choice("Haze", 192, haze), SourceChoice("Broken", broken), _choice("Chill", 64)]
    dialog = _dialog(_rgba_doc(), sources, specs)
    # With nothing held yet, a failed load goes back to the prompt.
    _pick(dialog, "Broken")
    assert dialog.source.currentText() == PROMPT and "gone" in dialog.refusal.text()
    assert not dialog._ok.isEnabled() and dialog.warp() is None

    _pick(dialog, "Haze")
    assert not dialog.refusal.isVisibleTo(dialog)
    held, shown = dialog.warp(), specs[-1]
    _pick(dialog, "Broken")
    assert dialog.source.currentText() == "Haze"
    assert dialog.refusal.isVisibleTo(dialog) and "gone" in dialog.refusal.text()
    with monkeypatch.context() as patch:
        class Cancel:
            def report(self, *args):
                raise Cancelled
        patch.setattr(progress, "open_progress", lambda *a: nullcontext(Cancel()))
        _pick(dialog, "Chill")
    assert dialog.source.currentText() == "Haze" and dialog.source_key() is haze
    assert dialog.warp() is held and specs[-1] is shown and dialog._ok.isEnabled()
    # The next change settles the line again: the kept map still applies.
    _pick(dialog, "Broken")
    dialog.fields["horizontal"].setValue(5)
    assert dialog._ok.isEnabled() and not dialog.refusal.isVisibleTo(dialog)
    dialog.deleteLater()


# The window.


def test_the_command_ships_unbound_in_the_effects_section():
    assert command_registry.by_id()[ACTION].label == "Displace by Map..."
    assert command_registry.default_for(ACTION) == ("", "")
    assert command_registry.section_of(ACTION) == "Effects"


def test_the_action_greys_with_reasons_and_refuses_direct_calls(window, monkeypatch):
    action = window._actions[ACTION]
    monkeypatch.setattr(DisplaceDialog, "exec_", lambda d: pytest.fail("opened"))
    window._update_operation_actions()
    assert not action.isEnabled() and action.statusTip() == DISPLACE_NEEDS_IMAGE
    window.displace_by_map()

    doc = _target(window)
    window._update_operation_actions()
    assert action.isEnabled()
    window.start_macro_recording()
    assert not action.isEnabled() and action.statusTip() == DISPLACE_NOT_RECORDED
    window.displace_by_map()
    assert not window.macro_recorder.steps and not doc.history.undo_items()
    window.macro_recorder.stop()
    window._update_macro_actions()
    assert action.isEnabled()

    # One layer and no other image: nothing to read a map from.
    del doc.layers[1]
    window._update_operation_actions()
    assert not action.isEnabled() and action.statusTip() == DISPLACE_NEEDS_SOURCE
    window.displace_by_map()
    assert window.status_message == DISPLACE_NEEDS_SOURCE


def test_a_pending_canvas_edit_or_a_refusing_layer_greys_the_row(window, monkeypatch):
    action = window._actions[ACTION]
    monkeypatch.setattr(DisplaceDialog, "exec_", lambda d: pytest.fail("opened"))
    doc = _target(window)
    window._update_operation_actions()
    assert action.isEnabled()

    with monkeypatch.context() as patch:
        patch.setattr(type(window.canvas), "tool_has_uncommitted_change", True)
        window._update_operation_actions()
        assert not action.isEnabled() and action.statusTip() == FINISH_CANVAS_EDIT
        window.displace_by_map()
        assert window.status_message == FINISH_CANVAS_EDIT
    window._update_operation_actions()
    assert action.isEnabled()

    doc.active_layer.locked = True
    window._update_document_actions()
    assert not action.isEnabled() and "locked" in action.statusTip()
    window.displace_by_map()
    assert "locked" in window.status_message
    doc.active_layer.locked = False
    doc.active_layer.visible = False
    window._update_document_actions()
    assert not action.isEnabled() and action.statusTip()
    # Whatever left the row stale, opening the menu settles it again.
    action.setEnabled(True)
    _effects_menu(window).aboutToShow.emit()
    assert not action.isEnabled() and action.statusTip()
    assert not doc.history.undo_items()


@pytest.mark.parametrize(
    "ending", ["layer", "image", "selection", "pixels", "pending", "before_write"],
)
def test_an_accept_into_a_changed_target_never_writes(window, monkeypatch, ending):
    doc = _target(window)
    # A layer a misdirected write would visibly change, as the flat map would not.
    doc.layers.append(Layer(pixels=_noise(4), name="Other"))
    before = [layer.pixels.copy() for layer in doc.layers]
    refreshed = []
    monkeypatch.setattr(window, "_after_history_change", lambda *a: refreshed.append(a))

    def exec_(dialog):
        dialog.fields["horizontal"].setValue(4)
        _pick(dialog, "Layer 2 of 3: Map")
        dialog.accept()
        if ending == "layer":
            doc.active_index = 2
        elif ending == "image":
            _target(window)
        elif ending == "selection":
            doc.selection = Selection.from_rect(Rect(0, 0, 8, 4))
        elif ending == "pixels":
            # An edit that puts back the same bytes still moved the layer on.
            doc.active_layer.touch()
        elif ending == "pending":
            monkeypatch.setattr(type(window.canvas), "tool_has_uncommitted_change", True)
        return dialog.result()

    if ending == "before_write":
        class Invalidate:
            def report(self, done, total, note=""):
                if note == "Preparing edit":
                    doc.active_layer.locked = True

        monkeypatch.setattr(progress, "open_progress", lambda *a: nullcontext(Invalidate()))
    monkeypatch.setattr(DisplaceDialog, "exec_", exec_)
    window.displace_by_map()
    assert window.canvas.preview is None and not refreshed
    assert not doc.history.undo_items()
    for layer, pixels in zip(doc.layers, before):
        np.testing.assert_array_equal(layer.pixels, pixels)
    if ending in ("layer", "image", "selection", "pixels"):
        assert window.status_message == DISPLACE_CONTEXT_CHANGED
    elif ending == "pending":
        assert window.status_message == FINISH_CANVAS_EDIT
    else:
        assert "locked" in window.status_message


def test_rejecting_with_a_live_preview_clears_it_and_remembers_nothing(window, monkeypatch):
    doc = _target(window)

    def exec_(dialog):
        assert not dialog._ok.isEnabled() and window.canvas.preview is None
        _pick(dialog, MAP_ROW)
        assert isinstance(window.canvas.preview, WindowPreview) and window.canvas.preview.pointwise
        return QDialog.Rejected

    monkeypatch.setattr(DisplaceDialog, "exec_", exec_)
    window.displace_by_map()
    assert window.canvas.preview is None and not doc.history.undo_items()
    assert window._displace_settings is None and window._displace_source is None


def test_accept_is_one_undo_step_and_reopening_reads_the_same_map_as_it_is_now(
    window, monkeypatch,
):
    doc = _target(window)
    before = doc.active_layer.pixels.copy()
    window._last_effect = ("invert", {})
    seen = {}

    def exec_(dialog):
        seen["opened_on"] = dialog.source.currentText()
        dialog.fields["horizontal"].setValue(4)
        dialog.fields["vertical"].setValue(0)
        _pick(dialog, MAP_ROW)
        spec = window.canvas.preview
        dialog.preview_box.setChecked(False)
        assert window.canvas.preview is None
        dialog.preview_box.setChecked(True)
        assert window.canvas.preview is spec, "one spec per map and settings"
        dialog.accept()
        return dialog.result()

    monkeypatch.setattr(DisplaceDialog, "exec_", exec_)
    window.displace_by_map()
    assert seen["opened_on"] == PROMPT and window.canvas.preview is None
    np.testing.assert_array_equal(doc.active_layer.pixels, _columns(before, 2))
    assert [item.description for item in doc.history.undo_items()] == [DESCRIPTION]
    assert window._last_effect == ("invert", {})
    window.undo()
    np.testing.assert_array_equal(doc.active_layer.pixels, before)

    # The map darkens and a layer added under it renumbers its row: the next
    # opening still finds it, by what it is, and reads what it holds now.
    doc.layers[1].pixels[..., :3] = 64
    doc.layers.insert(1, Layer(pixels=_grey(128), name="Spare"))

    def reopened(dialog):
        seen["settings"] = dialog.settings()
        seen["reopened_on"] = dialog.source.currentText()
        assert dialog._ok.isEnabled()
        dialog.accept()
        return dialog.result()

    monkeypatch.setattr(DisplaceDialog, "exec_", reopened)
    window.displace_by_map()
    assert seen["settings"] == Settings(horizontal=4, vertical=0)
    assert seen["reopened_on"] == "Layer 1 of 3: Map"
    np.testing.assert_array_equal(doc.active_layer.pixels, _columns(before, -2))


def test_a_remembered_map_no_longer_offered_opens_on_the_prompt(window, monkeypatch):
    doc = _target(window)
    doc.layers.append(Layer(pixels=_grey(64), name="Spare"))
    map_layer = doc.layers[1]

    def accept(dialog):
        dialog.fields["horizontal"].setValue(4)
        _pick(dialog, "Layer 2 of 3: Map")
        dialog.accept()
        return dialog.result()

    monkeypatch.setattr(DisplaceDialog, "exec_", accept)
    window.displace_by_map()
    assert window._displace_source() is map_layer
    seen = []

    def reopened(dialog):
        seen.append((dialog.source.currentText(), dialog._ok.isEnabled(), dialog.settings(),
                     window.canvas.preview))
        return QDialog.Rejected

    monkeypatch.setattr(DisplaceDialog, "exec_", reopened)
    # The layer is gone from the stack, though this test still holds it.
    del doc.layers[1]
    window.displace_by_map()
    assert seen == [(PROMPT, False, Settings(horizontal=4), None)]


def _image_map(window, pixels):
    """Another open image holding the map, opened before the target."""
    other = Document(size=Size(8, 8), kind=PixelKind.RGBA8, active_index=0,
                     layers=[Layer(pixels=pixels, name="Map")])
    window._adopt_document(other, None, append=True)
    return other


def _row_of(window, document):
    return next(i for i, entry in enumerate(window._docset) if entry.document is document)


def test_a_map_in_another_image_rolled_between_runs_is_read_as_rolled(window, monkeypatch):
    from daubed.ui.offset_dialog import OffsetDialog

    halves = _grey(192)
    halves[:, 4:, :3] = 64
    other = _image_map(window, halves)
    doc = _rgba_doc()
    window._adopt_document(doc, None, append=True)
    before = doc.active_layer.pixels.copy()
    light_left = np.array([2, 2, 2, 2, -2, -2, -2, -2])
    seen = []

    def accept(dialog):
        seen.append((dialog.source_key(), dialog._ok.isEnabled()))
        if dialog.source_key() is None:
            dialog.fields["horizontal"].setValue(4)
            dialog.fields["vertical"].setValue(0)
            _pick(dialog, window._docset.display_name(window._docset[_row_of(window, other)]))
        dialog.accept()
        return dialog.result()

    monkeypatch.setattr(DisplaceDialog, "exec_", accept)
    window.displace_by_map()
    np.testing.assert_array_equal(doc.active_layer.pixels, _columns(before, light_left))
    window.undo()

    # Image > Offset replaces the map image's layers and keeps the image, so
    # the image is what the next opening finds.
    window.activate_document(_row_of(window, other))
    monkeypatch.setattr(OffsetDialog, "exec_", lambda dialog: QDialog.Accepted)
    monkeypatch.setattr(OffsetDialog, "result_delta", lambda dialog: (4, 0))
    window._offset_image_command()
    window.activate_document(_row_of(window, doc))
    assert window._document is doc
    window.displace_by_map()
    assert seen == [(None, False), (other, True)]
    np.testing.assert_array_equal(doc.active_layer.pixels, _columns(before, -light_left))


def test_a_finished_run_frees_its_dialog_and_does_not_keep_a_closed_map_image(
    window, qapp, monkeypatch, progress_dialog,
):
    other = _image_map(window, _grey(192))
    doc = _rgba_doc()
    window._adopt_document(doc, None, append=True)
    held = {}

    def accept(dialog):
        dialog.fields["horizontal"].setValue(4)
        _pick(dialog, window._docset.display_name(window._docset[_row_of(window, other)]))
        held.update(dialog=weakref.ref(dialog), snapshot=weakref.ref(dialog._snapshot))
        dialog.accept()
        return dialog.result()

    monkeypatch.setattr(DisplaceDialog, "exec_", accept)
    window.displace_by_map()
    assert window._displace_source() is other
    window.close_document(_row_of(window, other))
    held["image"] = weakref.ref(other)
    other = None
    # The suite's stand-in progress window remembers its parent, the dialog.
    progress_dialog.opened.clear()
    # Measured: a deferred-delete flush alone deletes the dialog and leaves
    # its connected lambdas holding it, and one round of all posted events
    # does too. Three rounds release them, as a running event loop does.
    for _ in range(3):
        qapp.sendPostedEvents()
        qapp.sendPostedEvents(None, QEvent.DeferredDelete)
    gc.collect()
    assert {name for name, ref in held.items() if ref() is not None} == set()
    assert window._displace_source() is None

