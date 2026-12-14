"""An Adjustments or Effects item run from the window over the layers
selected in the Layers panel.

The runner's own tests cover the undo shape, the rollback and the preview;
these cover the window's half: one dialog titled with the selection, one undo
step, the menu greying by every member, the refusal before the dialog, the
strip's prompt when images and layers are both selected, recording once, the
status message, and the progress dialog every multi run opens.
"""

from __future__ import annotations

import numpy as np
import pytest
from PyQt5.QtWidgets import QDialog

from daubed.core.document import Document
from daubed.core.geometry import Size
from daubed.core.layer import Layer, PixelKind, layer_refusal
from daubed.core.progress import CancelAfter
from daubed.ui.operation_dialog import OperationDialog
from tests.test_layer_multi_select_menu import ctrl_select

#: Scattered members with the active layer in the middle of them and a
#: non-member on each side, model indices bottom-first.
MEMBERS = (0, 2, 3)
ACTIVE = 2


def _rgba_layers(count: int = 5, *, size: Size = Size(6, 6), uniform: bool = False) -> Document:
    """`count` truecolour layers of distinct random opaque pixels (or one flat
    colour each, on which a blur changes nothing)."""
    rng = np.random.default_rng(311)
    layers = []
    for n in range(count):
        pixels = np.empty((size.h, size.w, 4), dtype=np.uint8)
        if uniform:
            pixels[:, :, :3] = 40 * n + 20
        else:
            pixels[:, :, :3] = rng.integers(0, 256, size=(size.h, size.w, 3), dtype=np.uint8)
        pixels[:, :, 3] = 255
        layers.append(Layer(pixels=pixels, name=f"L{n}"))
    doc = Document(size=size, kind=PixelKind.RGBA8, layers=layers)
    doc.validate()
    return doc


def _indexed_layers(count: int = 3) -> Document:
    entries = np.zeros((6, 4), dtype=np.uint8)
    entries[:, :3] = np.arange(6).reshape(-1, 1) * 20
    entries[:, 3] = 255
    from daubed.core.palette import Palette

    rng = np.random.default_rng(3110)
    layers = [
        Layer(pixels=rng.integers(1, 6, size=(4, 4), dtype=np.uint8), name=f"L{n}")
        for n in range(count)
    ]
    doc = Document(
        size=Size(4, 4),
        kind=PixelKind.INDEX8,
        layers=layers,
        palette=Palette(entries=entries, trns_length=0),
    )
    doc.validate()
    return doc


def _select_layers(window, active: int = ACTIVE, members=MEMBERS) -> None:
    window.layers_panel.select_layer(active)
    ctrl_select(window, *(index for index in members if index != active))
    assert window.layers_panel.selected_indices() == sorted(members)
    assert window.document.active_index == active


def _open(window, doc: Document, *, append: bool = False, **selection) -> Document:
    window._adopt_document(doc, None, append=append)
    _select_layers(window, **selection)
    return doc


def _snapshot(doc: Document) -> list[bytes]:
    return [layer.pixels.tobytes() for layer in doc.layers]


def _changed(doc: Document, before: list[bytes]) -> set[int]:
    return {index for index, pixels in enumerate(_snapshot(doc)) if pixels != before[index]}


@pytest.fixture
def accepted_dialogs(monkeypatch):
    """Accept every generated operation dialog with its own values,
    remembering its title; `.layers` holds the selected layers each was
    handed for its preview."""

    class _Titles(list):
        layers: list

    titles = _Titles()
    titles.layers = []

    def accept(self):
        titles.append(self.windowTitle())
        titles.layers.append(self._layers)
        return QDialog.Accepted

    monkeypatch.setattr(OperationDialog, "exec_", accept)
    return titles


# ----------------------------------------------------------------------
# One dialog, one undo step, every member
# ----------------------------------------------------------------------


def test_blur_from_the_menu_runs_on_every_selected_layer_as_one_undo_step(
    window, accepted_dialogs, progress_dialog
):
    doc = _open(window, _rgba_layers())
    before = _snapshot(doc)
    uids = [doc.layers[index].uid for index in MEMBERS]

    window._operation_actions["blur"].trigger()

    assert accepted_dialogs == ["Blur (3 selected layers)"]
    assert accepted_dialogs.layers == [list(MEMBERS)], "the preview must cover every member"
    assert _changed(doc, before) == set(MEMBERS)
    (item,) = doc.history.undo_items()
    assert item.description == "Blur (3 layers)"
    assert doc.active_index == ACTIVE
    assert [doc.layers[i].uid for i in window.layers_panel.selected_indices()] == uids
    assert window.status_message == "Blur applied to 3 layers."

    window.undo()
    assert _snapshot(doc) == before
    assert doc.active_index == ACTIVE


def test_a_write_chosen_in_the_dialog_reaches_every_layer_whatever_was_stored(
    window, monkeypatch, progress_dialog
):
    """Remove Background's stored Output is a Select one after such a run,
    which writes no layer; choosing Erase in the dialog must still cover
    every selected layer, so the members are kept past the stored values."""
    from daubed.core.history import commands

    doc = _open(window, _rgba_layers())
    assert window._apply_operation("remove_background", {"output": "select_background"})
    commands.set_selection(doc, None)
    window._after_selection_change()
    handed = []

    def accept(self):
        output = self._resettable["output"][1]
        output.setCurrentIndex(output.findData("erase"))
        handed.append(self._layers)
        return QDialog.Accepted

    monkeypatch.setattr(OperationDialog, "exec_", accept)
    before = _snapshot(doc)

    window._operation_actions["remove_background"].trigger()

    assert handed == [list(MEMBERS)]
    assert _changed(doc, before) == set(MEMBERS)
    assert doc.history.undo_items()[-1].description == "Remove Background (3 layers)"


def test_invert_has_no_dialog_and_inverts_every_selected_truecolour_layer(
    window, monkeypatch
):
    def _boom(self):
        raise AssertionError("a zero-parameter operation must not open a dialog")

    monkeypatch.setattr(OperationDialog, "exec_", _boom)
    doc = _open(window, _rgba_layers())
    originals = [layer.pixels.copy() for layer in doc.layers]

    window.run_operation("invert")

    for index, layer in enumerate(doc.layers):
        if index in MEMBERS:
            np.testing.assert_array_equal(layer.pixels[..., :3], 255 - originals[index][..., :3])
        else:
            np.testing.assert_array_equal(layer.pixels, originals[index])
    assert len(doc.history.undo_items()) == 1


def test_a_selection_of_one_runs_exactly_as_before(window, accepted_dialogs, progress_dialog):
    """Title, history item and label as a single run leaves them, and no
    progress dialog for a short operation."""
    doc = _rgba_layers()
    window._adopt_document(doc, None)
    window.layers_panel.select_layer(ACTIVE)
    assert window.layers_panel.selected_indices() == [ACTIVE]
    before = _snapshot(doc)
    window._show_status_message("", 0)

    window.run_operation("blur")

    assert accepted_dialogs == ["Blur..."]
    assert accepted_dialogs.layers == [None]
    assert _changed(doc, before) == {ACTIVE}
    (item,) = doc.history.undo_items()
    assert item.description == "Gaussian Blur"
    assert progress_dialog.opened == []
    assert window.status_message == ""


def test_a_run_that_changes_no_member_says_so(window, accepted_dialogs, progress_dialog):
    doc = _open(window, _rgba_layers(uniform=True))
    before = _snapshot(doc)

    window.run_operation("blur")

    assert _snapshot(doc) == before
    assert doc.history.undo_items() == ()
    assert window.status_message == "Blur changed nothing on the 3 selected layers."


def test_recording_a_macro_during_a_multi_run_notes_one_step(
    window, accepted_dialogs, progress_dialog
):
    _open(window, _rgba_layers())
    window.start_macro_recording()

    window.run_operation("blur")

    (step,) = window.macro_recorder.steps
    assert step.operation == "blur"
    assert step.values == dict(window._operation("blur").options)


# ----------------------------------------------------------------------
# The progress dialog, and a cancel between members
# ----------------------------------------------------------------------


def test_a_multi_run_of_a_short_operation_opens_the_progress_dialog(
    window, accepted_dialogs, progress_dialog
):
    """A single-layer Blur opens none; over three layers it reports one step
    per member, which is where its Cancel takes effect."""
    doc = _rgba_layers()
    window._adopt_document(doc, None)
    window.layers_panel.select_layer(ACTIVE)
    window.run_operation("blur")
    assert progress_dialog.opened == []

    _select_layers(window)
    window.run_operation("blur")
    operation = window._operation("blur")
    assert progress_dialog.opened == [(window, operation.title)]
    assert [call[:2] for call in progress_dialog.progress.calls] == [(0, 3), (1, 3), (2, 3)]


def test_a_cancel_between_members_leaves_every_layer_as_it_was(
    window, accepted_dialogs, progress_dialog, monkeypatch
):
    """Cancelled before the second member, so the first was written and
    rolled back. The window still refreshes: that member was touched and
    undone, though the undo and redo stacks end as they began (both empty)."""
    doc = _open(window, _rgba_layers())
    before = _snapshot(doc)
    progress_dialog.progress = CancelAfter(2)
    refreshes = []
    monkeypatch.setattr(window, "_after_history_change", lambda *a: refreshes.append(a))

    window.run_operation("blur")

    assert progress_dialog.progress.calls, "the run never reported"
    assert _snapshot(doc) == before
    assert doc.history.undo_items() == ()
    assert doc.history.redo_items() == ()
    assert doc.active_index == ACTIVE
    assert window.macro_recorder.steps == ()
    assert len(refreshes) == 1


def test_a_cancel_after_a_member_ran_shows_the_redo_list_gone(
    window, accepted_dialogs, progress_dialog
):
    """An undone edit sat in redo; the first member's push cleared it, and
    the rollback cannot bring it back, so the window must not offer Redo."""
    doc = _open(window, _rgba_layers())
    window.run_operation("invert")
    window.undo()
    assert doc.history.can_redo
    progress_dialog.progress = CancelAfter(2)

    window.run_operation("blur")

    assert not doc.history.can_redo
    assert not window._actions["edit-redo"].isEnabled()


# ----------------------------------------------------------------------
# A refusing member: greyed, and refused whole
# ----------------------------------------------------------------------


def test_a_locked_member_greys_the_item_and_a_direct_call_refuses_it(
    window, accepted_dialogs, progress_dialog
):
    doc = _rgba_layers()
    doc.layers[3].locked = True
    _open(window, doc)
    reason = layer_refusal(doc.layers[3])
    assert reason

    action = window._operation_actions["blur"]
    assert not action.isEnabled()
    assert action.statusTip() == reason

    before = _snapshot(doc)
    window._show_status_message("", 0)
    window.run_operation("blur")
    assert window.status_message == reason
    assert accepted_dialogs == [], "a run that will refuse must not ask for values"
    assert _snapshot(doc) == before
    assert doc.history.undo_items() == ()
    assert progress_dialog.opened == []


def test_ctrl_clicking_a_locked_layer_into_the_selection_regreys_the_menu(window):
    doc = _rgba_layers()
    doc.layers[4].locked = True
    _open(window, doc)
    action = window._operation_actions["blur"]
    assert action.isEnabled()

    ctrl_select(window, 4)

    assert not action.isEnabled()
    assert action.statusTip() == layer_refusal(doc.layers[4])
    ctrl_select(window, 4)
    assert action.isEnabled()
    assert action.statusTip() == window._operation("blur").status_tip


def test_a_palette_edit_is_not_greyed_by_a_locked_member(window):
    """Invert on an indexed image writes the shared palette, not the layers,
    so a locked member is no reason to refuse it."""
    doc = _indexed_layers()
    doc.layers[0].locked = True
    _open(window, doc, active=1, members=(0, 1, 2))
    assert window._operation_actions["invert"].isEnabled()


def test_an_operation_that_can_open_without_writing_is_not_greyed_by_a_locked_member(window):
    """Remove Background's Select outputs write no layer, so its row stays
    open over a locked member, where its writing neighbour greys."""
    doc = _rgba_layers()
    doc.layers[3].locked = True
    _open(window, doc)
    assert window._operation_actions["remove_background"].isEnabled()
    assert not window._operation_actions["colour_key"].isEnabled()
    before = _snapshot(doc)
    assert not window._apply_operation_over_layers(
        "remove_background", {"output": "erase"}, list(MEMBERS)
    )
    assert window.status_message == layer_refusal(doc.layers[3])
    assert _snapshot(doc) == before


# ----------------------------------------------------------------------
# Several images in the strip as well
# ----------------------------------------------------------------------


def _strip_with_layers(window, layered: Document):
    """Two single-layer images and `layered`, all selected in the strip with
    `layered` active, then its layers selected in the panel."""
    others = []
    for shade in (10, 90):
        other = _rgba_layers(1)
        other.layers[0].pixels[..., 0] = shade
        window._adopt_document(other, None, append=True)
        others.append(window._docset.active)
    window._adopt_document(layered, None, append=True)
    active = window._docset.active
    window._on_strip_select_requested([active.uid] + [e.uid for e in others], "range")
    assert len(window._docset.selection()) == 3
    return active, others


def test_the_strip_prompt_names_the_layers_this_image_only_would_use(
    window, selection_run_prompt, accepted_dialogs
):
    layered = _rgba_layers()
    _strip_with_layers(window, layered)
    _select_layers(window)
    selection_run_prompt.answer = None

    window.run_operation("blur")

    assert selection_run_prompt.asked == [("Blur", 3)]
    assert selection_run_prompt.keywords == [{"layers": 3}]
    assert accepted_dialogs == []


def test_this_image_only_runs_over_the_selected_layers(
    window, selection_run_prompt, accepted_dialogs, progress_dialog
):
    layered = _rgba_layers()
    _active, others = _strip_with_layers(window, layered)
    _select_layers(window)
    before = _snapshot(layered)
    others_before = [_snapshot(entry.document) for entry in others]
    selection_run_prompt.answer = "one"

    window.run_operation("blur")

    assert accepted_dialogs == ["Blur (3 selected layers)"]
    assert _changed(layered, before) == set(MEMBERS)
    (item,) = layered.history.undo_items()
    assert item.description == "Blur (3 layers)"
    assert [_snapshot(entry.document) for entry in others] == others_before


def test_apply_to_every_image_uses_each_ones_active_layer(
    window, selection_run_prompt, accepted_dialogs, progress_dialog
):
    layered = _rgba_layers()
    _active, others = _strip_with_layers(window, layered)
    _select_layers(window)
    before = _snapshot(layered)
    others_before = [_snapshot(entry.document) for entry in others]
    selection_run_prompt.answer = "all"

    window.run_operation("blur")

    assert accepted_dialogs == ["Blur (3 selected images)"]
    assert _changed(layered, before) == {ACTIVE}
    for entry, pixels in zip(others, others_before):
        assert _changed(entry.document, pixels) == {0}


def test_a_palette_edits_strip_prompt_names_no_layers(window, selection_run_prompt):
    """Invert on an indexed image runs once whatever the layer selection, so
    the second line would promise something that does not happen."""
    layered = _indexed_layers()
    _strip_with_layers(window, layered)
    _select_layers(window, active=1, members=(0, 1, 2))
    selection_run_prompt.answer = None

    window.run_operation("invert")

    assert selection_run_prompt.asked == [("Invert Colours", 3)]
    assert selection_run_prompt.keywords == [{}]
