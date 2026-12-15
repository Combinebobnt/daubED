"""The Layers menu over a multi-layer selection in the Layers panel.

The panel's own tests cover the clicks and its buttons; these cover the
window's half: each Layers menu row the panel also offers acts on every
selected layer as one undo step, the menu greys by the panel's rules (Merge
Down while several are selected, Delete with every layer selected, the moves
by whether any member can go that way), a flip, turn or offset refuses whole
when any member is locked or hidden, the menu's Duplicate leaves the same
selection as the button, and the status bar counts a multi-selection.
"""

from __future__ import annotations

import numpy as np
import pytest

from daubed.core.document import Document
from daubed.core.geometry import Size
from daubed.core.layer import Layer, PixelKind, layer_refusal
from daubed.ui.layers_panel import (
    DELETE_ALL_TIP,
    DELETE_MANY_TIP,
    DELETE_TIP,
    MERGE_ONE_ONLY_TIP,
    MERGE_TIP,
    SELECT_TOGGLE,
)
from daubed.ui.main_window import (
    LAYER_GEOMETRY_TIPS,
    LAYERS_SELECTED_MESSAGE,
)
from tests.test_geometry_menu import _accept_offset, _indexed_document
from tests.test_layer_geometry_menu import NO_DIALOG_COMMANDS

LAYER_GEOMETRY_IDS = tuple(LAYER_GEOMETRY_TIPS)

#: The selection most tests use: scattered, with the active layer inside it
#: and a non-member on each side of the block, model indices bottom-first.
MEMBERS = (0, 2, 3)
ACTIVE = 2


def _five_layer_document(size: Size = Size(6, 6)) -> Document:
    """Five layers of distinct, asymmetric indices, so a flip that missed a
    member or reached a non-member shows in its pixels."""
    doc = _indexed_document(size=size)
    rng = np.random.default_rng(300)
    doc.layers[0].pixels[:] = rng.integers(1, 6, size=(size.h, size.w), dtype=np.uint8)
    for n in range(1, 5):
        pixels = rng.integers(1, 6, size=(size.h, size.w), dtype=np.uint8)
        doc.layers.append(Layer(pixels=pixels, name=f"L{n}"))
    doc.active_index = 0
    doc.validate()
    return doc


def ctrl_select(window, *indices: int) -> None:
    """Toggle these model layers into the selection through the panel's own
    input seam, as a Ctrl+click on each row does."""
    panel = window.layers_panel
    for index in indices:
        panel.list.selectRequested.emit(panel.document.layers[index].uid, SELECT_TOGGLE)


def _open(window, doc: Document, active: int = ACTIVE, members=MEMBERS) -> Document:
    window._adopt_document(doc, None)
    window.layers_panel.select_layer(active)
    ctrl_select(window, *(index for index in members if index != active))
    assert window.layers_panel.selected_indices() == sorted(members)
    assert doc.active_index == active
    return doc


def _uids(doc: Document) -> list[int]:
    return [layer.uid for layer in doc.layers]


def _selected_uids(window) -> list[int]:
    doc = window.document
    return [doc.layers[index].uid for index in window.layers_panel.selected_indices()]


# ----------------------------------------------------------------------
# Each row acts on every selected layer, as one undo step
# ----------------------------------------------------------------------

#: Bottom-first original indices after each move of `MEMBERS`, worked out by
#: hand: a raise walks down from the top member, which has room, so all three
#: rise; a lower finds the bottom member pinned and moves the other two.
REORDERS = {
    "layer-raise": [1, 0, 4, 2, 3],
    "layer-lower": [0, 2, 3, 1, 4],
    "layer-move-top": [1, 4, 0, 2, 3],
    "layer-move-bottom": [0, 2, 3, 1, 4],
}


@pytest.mark.parametrize("command_id", sorted(REORDERS))
def test_each_move_row_moves_the_selection_as_one_undo_step(window, command_id):
    doc = _open(window, _five_layer_document())
    uids = _uids(doc)
    active_uid = doc.active_layer.uid
    selected = _selected_uids(window)

    window._actions[command_id].trigger()

    assert _uids(doc) == [uids[index] for index in REORDERS[command_id]]
    assert len(doc.history.undo_items()) == 1
    assert doc.active_layer.uid == active_uid
    assert sorted(_selected_uids(window)) == sorted(selected)

    window._actions["edit-undo"].trigger()
    assert _uids(doc) == uids


@pytest.mark.parametrize(
    "command_id, field, description",
    [
        ("layer-visibility", "visible", "Layer Visibility"),
        ("layer-lock", "locked", "Lock Layers"),
    ],
)
def test_each_toggle_row_sets_every_member_as_one_undo_step(
    window, command_id, field, description
):
    doc = _open(window, _five_layer_document())
    before = [getattr(layer, field) for layer in doc.layers]
    flipped = not getattr(doc.active_layer, field)

    window._actions[command_id].trigger()

    for index, layer in enumerate(doc.layers):
        expected = flipped if index in MEMBERS else before[index]
        assert getattr(layer, field) is expected, index
    assert len(doc.history.undo_items()) == 1
    assert doc.history.undo_description == description
    assert window.layers_panel.selected_indices() == list(MEMBERS)

    window._actions["edit-undo"].trigger()
    assert [getattr(layer, field) for layer in doc.layers] == before


def test_the_lock_row_unlocks_every_member_under_its_own_label(window):
    doc = _open(window, _five_layer_document())
    window._actions["layer-lock"].trigger()
    window._actions["layer-lock"].trigger()

    assert [layer.locked for layer in doc.layers] == [False] * 5
    assert len(doc.history.undo_items()) == 2
    assert doc.history.undo_description == "Unlock Layers"


def test_a_toggle_over_a_mixed_selection_follows_the_active_layer(window):
    """Every member takes the opposite of the active layer's state, so a
    hidden member stays hidden rather than flipping back on."""
    doc = _five_layer_document()
    doc.layers[0].visible = False
    _open(window, doc)
    assert doc.active_layer.visible is True

    window._actions["layer-visibility"].trigger()

    assert [doc.layers[index].visible for index in MEMBERS] == [False, False, False]
    assert len(doc.history.undo_items()) == 1
    window._actions["layer-visibility"].trigger()
    assert [doc.layers[index].visible for index in MEMBERS] == [True, True, True]


def test_the_delete_row_removes_every_member_as_one_undo_step(window):
    doc = _open(window, _five_layer_document())
    layers = list(doc.layers)

    window._actions["layer-delete"].trigger()

    assert doc.layers == [layers[1], layers[4]]
    assert len(doc.history.undo_items()) == 1
    assert len(window.layers_panel.selected_indices()) == 1

    window._actions["edit-undo"].trigger()
    assert all(a is b for a, b in zip(doc.layers, layers, strict=True))


def test_the_duplicate_row_copies_every_member_as_one_undo_step(window):
    doc = _open(window, _five_layer_document())
    layers = list(doc.layers)

    window._actions["layer-duplicate"].trigger()

    assert len(doc.layers) == 8
    # Each copy directly above its own source.
    assert [doc.layers[i] for i in (0, 2, 3, 5, 7)] == layers
    for copy_at, source in ((1, 0), (4, 2), (6, 3)):
        assert doc.layers[copy_at].uid != layers[source].uid
        np.testing.assert_array_equal(doc.layers[copy_at].pixels, layers[source].pixels)
    assert len(doc.history.undo_items()) == 1

    window._actions["edit-undo"].trigger()
    assert doc.layers == layers


@pytest.mark.parametrize("command_id", sorted(NO_DIALOG_COMMANDS))
def test_each_geometry_row_transforms_every_member_and_no_other(window, command_id):
    _, description, expected = NO_DIALOG_COMMANDS[command_id]
    doc = _open(window, _five_layer_document())
    before = [layer.pixels.copy() for layer in doc.layers]

    window._actions[command_id].trigger()

    for index, layer in enumerate(doc.layers):
        want = expected(before[index]) if index in MEMBERS else before[index]
        assert not np.array_equal(expected(before[index]), before[index]), index
        np.testing.assert_array_equal(layer.pixels, want, err_msg=str(index))
    assert len(doc.history.undo_items()) == 1
    assert doc.history.undo_description == description
    assert window.layers_panel.selected_indices() == list(MEMBERS)

    window._actions["edit-undo"].trigger()
    for layer, pixels in zip(doc.layers, before):
        np.testing.assert_array_equal(layer.pixels, pixels)


def test_the_offset_row_rolls_every_member_by_the_one_delta(window, monkeypatch):
    doc = _open(window, _five_layer_document(Size(8, 6)))
    before = [layer.pixels.copy() for layer in doc.layers]
    _accept_offset(monkeypatch, 3, 2)

    window._actions["layer-offset"].trigger()

    for index, layer in enumerate(doc.layers):
        want = (
            np.roll(before[index], (2, 3), axis=(0, 1)) if index in MEMBERS else before[index]
        )
        np.testing.assert_array_equal(layer.pixels, want, err_msg=str(index))
    assert len(doc.history.undo_items()) == 1
    assert doc.history.undo_description == "Offset Layer"


def test_add_layer_from_the_menu_collapses_the_selection(window):
    """The new layer goes above the active one and is selected alone."""
    doc = _open(window, _five_layer_document())

    window._actions["layer-add"].trigger()

    assert len(doc.layers) == 6
    assert doc.active_index == ACTIVE + 1
    assert window.layers_panel.selected_indices() == [ACTIVE + 1]


# ----------------------------------------------------------------------
# Geometry refuses whole when any member would refuse
# ----------------------------------------------------------------------


@pytest.mark.parametrize("how", ["locked", "hidden"])
def test_one_refusing_member_refuses_the_whole_command(window, monkeypatch, how):
    """Through a member that is not the active layer: all six grey with
    that layer's `layer_refusal` sentence, and each forced call names it,
    changes no pixel, records nothing and leaves a live tool alone.

    Control: let the transform skip the refusing member; the other members
    then move and an undo item lands, red."""
    doc = _five_layer_document()
    refusing = doc.layers[3]
    if how == "locked":
        refusing.locked = True
    else:
        refusing.visible = False
    _open(window, doc)
    assert doc.active_index != 3
    reason = layer_refusal(refusing)
    assert reason

    for command_id in LAYER_GEOMETRY_IDS:
        action = window._actions[command_id]
        assert not action.isEnabled(), command_id
        assert action.statusTip() == reason, command_id

    before = [layer.pixels.copy() for layer in doc.layers]
    _accept_offset(monkeypatch, 1, 1)
    commits = []
    window.canvas.commit_tool = lambda: commits.append("commit")
    for command_id, (handler_name, _, _) in sorted(NO_DIALOG_COMMANDS.items()):
        window._show_status_message("", 0)
        assert getattr(window, handler_name)() is False, command_id
        assert window.status_message == reason, command_id
    window._show_status_message("", 0)
    assert window._offset_layer_command() is False
    assert window.status_message == reason
    for layer, pixels in zip(doc.layers, before):
        np.testing.assert_array_equal(layer.pixels, pixels)
    assert doc.history.undo_items() == ()
    assert commits == []


def test_the_refusal_names_the_topmost_refusing_member(window):
    """Display order, top-first, as the panel lists them."""
    doc = _five_layer_document()
    doc.layers[0].locked = True
    doc.layers[3].visible = False
    _open(window, doc)

    assert window._actions["layer-flip-h"].statusTip() == layer_refusal(doc.layers[3])


def test_a_refusing_non_member_does_not_refuse(window):
    doc = _five_layer_document()
    doc.layers[1].locked = True
    doc.layers[4].visible = False
    _open(window, doc)

    for command_id in LAYER_GEOMETRY_IDS:
        assert window._actions[command_id].isEnabled(), command_id
    assert window.flip_layer_horizontal() is True


# ----------------------------------------------------------------------
# Gating follows the selection
# ----------------------------------------------------------------------


def test_merge_down_greys_with_its_reason_while_several_are_selected(window):
    """Greyed by the Ctrl+click alone: the selection signal re-greys the menu,
    since picking rows edits nothing. A forced call says why and records
    nothing.

    Controls: drop `not multi` from the item's enabled state, or the
    window's `layer_selection_changed` connection; either stays live, red."""
    doc = _five_layer_document()
    window._adopt_document(doc, None)
    window.layers_panel.select_layer(ACTIVE)
    merge = window._actions["layer-merge"]
    assert merge.isEnabled()
    assert merge.statusTip() == MERGE_TIP

    ctrl_select(window, 3)
    assert not merge.isEnabled()
    assert merge.statusTip() == MERGE_ONE_ONLY_TIP

    count = len(doc.layers)
    window._show_status_message("", 0)
    window.merge_layer_down()
    assert len(doc.layers) == count
    assert doc.history.undo_items() == ()
    assert window.status_message == MERGE_ONE_ONLY_TIP

    ctrl_select(window, 3)
    assert merge.isEnabled()
    assert merge.statusTip() == MERGE_TIP


def test_delete_greys_with_its_reason_when_every_layer_is_selected(window):
    doc = _open(window, _five_layer_document(), members=(0, 1, 2, 3, 4))
    delete = window._actions["layer-delete"]
    assert not delete.isEnabled()
    assert delete.statusTip() == DELETE_ALL_TIP

    window.delete_layer()
    assert len(doc.layers) == 5
    assert doc.history.undo_items() == ()

    ctrl_select(window, 4)
    assert delete.isEnabled()
    assert delete.statusTip() == DELETE_MANY_TIP.format(count=4)


def test_a_lone_layer_greys_delete_with_its_own_reason(window):
    """The last layer is the old case, with its own reason rather than
    Every Selected's: there is nothing to deselect."""
    window._adopt_document(_indexed_document(), None)
    delete = window._actions["layer-delete"]
    assert not delete.isEnabled()
    assert delete.statusTip() == "An image needs at least one layer."

    window._actions["layer-add"].trigger()
    assert delete.isEnabled()
    assert delete.statusTip() == DELETE_TIP


#: (active, members, live moves): which of Raise, Lower, Top and Bottom stay
#: live. The first two are a block at each end, which the old
#: active-layer-only rule also got right; the last two are where it did not.
MOVE_GATING = [
    (4, (3, 4), {"layer-lower", "layer-move-bottom"}),
    (0, (0, 1), {"layer-raise", "layer-move-top"}),
    (4, (1, 4), {"layer-raise", "layer-lower", "layer-move-top", "layer-move-bottom"}),
    (3, (3, 4), {"layer-lower", "layer-move-bottom"}),
]
MOVE_IDS = ("layer-raise", "layer-lower", "layer-move-top", "layer-move-bottom")


@pytest.mark.parametrize("active, members, live", MOVE_GATING)
def test_the_moves_grey_when_no_member_can_go_that_way(window, active, members, live):
    _open(window, _five_layer_document(), active=active, members=members)
    for command_id in MOVE_IDS:
        assert window._actions[command_id].isEnabled() is (command_id in live), command_id


# ----------------------------------------------------------------------
# One path with the panel, and the status bar
# ----------------------------------------------------------------------


def test_menu_duplicate_leaves_the_copies_selected_like_the_button(window):
    """The menu row and the panel button run the same panel method, so
    both leave the copies selected, the active layer's copy active.

    Control: duplicate from the menu without the panel method; the
    selection collapses to the active copy, red."""
    doc = _open(window, _five_layer_document())
    window._actions["layer-duplicate"].trigger()
    menu_selection = window.layers_panel.selected_indices()
    menu_active = doc.active_index
    assert menu_selection == [1, 4, 6]
    assert menu_active == 4

    window._actions["edit-undo"].trigger()
    assert len(doc.layers) == 5
    window.layers_panel.select_layer(ACTIVE)
    ctrl_select(window, *(index for index in MEMBERS if index != ACTIVE))
    window.layers_panel.duplicate_button.click()
    assert window.layers_panel.selected_indices() == menu_selection
    assert doc.active_index == menu_active


def test_the_status_bar_counts_a_multi_selection_and_not_a_lone_one(window):
    doc = _five_layer_document()
    window._adopt_document(doc, None)
    window._show_status_message("", 0)

    window.layers_panel.select_layer(ACTIVE)
    assert window.status_message == ""

    ctrl_select(window, 0)
    assert window.status_message == LAYERS_SELECTED_MESSAGE.format(count=2)
    ctrl_select(window, 4)
    assert window.status_message == LAYERS_SELECTED_MESSAGE.format(count=3)

    ctrl_select(window, 0)
    window._show_status_message("", 0)
    ctrl_select(window, 4)
    assert window.layers_panel.selected_indices() == [ACTIVE]
    assert window.status_message == ""


# ----------------------------------------------------------------------
# Merge Selected Layers
# ----------------------------------------------------------------------

#: Each layer's own region (x0, y0, x1, y1) and index: no two overlap, so a
#: scattered selection over this stack merges. Layer 1 sits between members.
SPARSE_REGIONS = ((0, 0, 2, 2), (3, 0, 5, 2), (2, 3, 4, 5), (4, 4, 6, 6), (0, 4, 2, 6))


def _sparse_five_layer_document(*, overlapping_between: bool = False) -> Document:
    doc = _indexed_document(size=Size(6, 6), fill=0)
    doc.layers[0].name = "L0"
    for n in range(1, 5):
        doc.layers.append(Layer(pixels=np.zeros((6, 6), np.uint8), name=f"L{n}"))
    for n, (x0, y0, x1, y1) in enumerate(SPARSE_REGIONS):
        doc.layers[n].pixels[y0:y1, x0:x1] = n + 1
    if overlapping_between:
        doc.layers[1].pixels[0:2, 0:2] = 5
    doc.active_index = 0
    doc.validate()
    return doc


def _record_information(monkeypatch):
    shown = []
    monkeypatch.setattr(
        "PyQt5.QtWidgets.QMessageBox.information",
        lambda parent, title, text, *a, **k: shown.append(text),
    )
    return shown


def _assert_merged(window, doc, before_layers, picture) -> None:
    from daubed.core.document import save_flatten

    assert len(doc.history.undo_items()) == 1
    assert doc.history.undo_description == "Merge Layers"
    np.testing.assert_array_equal(save_flatten(doc), picture)
    # Into layer 3's place, with layer 1 now beneath it; L0's name kept.
    assert doc.layers[0] is before_layers[1]
    assert doc.layers[2] is before_layers[4]
    assert doc.layers[1].name == "L0"
    assert doc.active_index == 1
    assert window.layers_panel.selected_indices() == [1]


@pytest.mark.parametrize("route", ["menu", "button"])
def test_merge_selected_merges_a_scattered_selection_in_one_step(window, route):
    """Menu row and panel button leave the same layers and the same selection,
    the merged row alone."""
    from daubed.core.document import save_flatten

    doc = _open(window, _sparse_five_layer_document())
    before_layers, picture = list(doc.layers), save_flatten(doc).copy()
    if route == "menu":
        window._actions["layer-merge-selected"].trigger()
    else:
        window.layers_panel.merge_button.click()
    _assert_merged(window, doc, before_layers, picture)
    window.undo()
    assert all(a is b for a, b in zip(doc.layers, before_layers, strict=True))


def test_the_canvas_after_the_button_route_shows_the_merged_stack(window, qapp):
    """Truecolour, with a half-opacity member, so the display goes through the
    float32 compositor. The slot's `document_changed` emit is pinned by the
    panel's own test: here the selection signal also relabels Undo."""
    from tests.display_oracle import assert_display_matches
    from tests.test_canvas_widget import render_to_image

    size = Size(6, 6)

    def patch(rect, rgba):
        pixels = np.zeros((size.h, size.w, 4), dtype=np.uint8)
        x0, y0, x1, y1 = rect
        pixels[y0:y1, x0:x1] = rgba
        return pixels

    doc = Document(
        size=size,
        kind=PixelKind.RGBA8,
        layers=[
            Layer(pixels=patch((0, 0, 3, 3), (200, 30, 30, 255)), name="a"),
            Layer(pixels=patch((3, 3, 6, 6), (30, 200, 30, 255)), name="between"),
            Layer(pixels=patch((0, 3, 3, 6), (30, 30, 200, 160)), name="b",
                  opacity=0.5),
        ],
    )
    _open(window, doc, active=0, members=(0, 2))
    window.show()
    qapp.processEvents()
    render_to_image(window.canvas)
    window.layers_panel.merge_button.click()
    assert len(doc.layers) == 2
    render_to_image(window.canvas)
    assert_display_matches(window.canvas._item._compositor._buffer.array, doc)
    assert "Merge Layers" in window._actions["edit-undo"].text()


@pytest.mark.parametrize("route", ["menu", "button"])
def test_a_refused_merge_selected_shows_why_and_records_nothing(
    window, monkeypatch, route
):
    from daubed.core import layer_merge

    doc = _open(window, _sparse_five_layer_document(overlapping_between=True))
    before_layers = list(doc.layers)
    shown = _record_information(monkeypatch)
    if route == "menu":
        window._actions["layer-merge-selected"].trigger()
    else:
        window.layers_panel.merge_button.click()
    assert shown == [
        layer_merge.OVERLAP_REFUSAL.format(between="L1", member="L0", top="L3")
    ]
    assert all(a is b for a, b in zip(doc.layers, before_layers, strict=True))
    assert doc.history.undo_items() == ()
    assert window.layers_panel.selected_indices() == list(MEMBERS)


def test_a_forced_merge_selected_with_one_layer_does_nothing(window, monkeypatch):
    doc = _sparse_five_layer_document()
    window._adopt_document(doc, None)
    window.layers_panel.select_layer(2)
    shown = _record_information(monkeypatch)
    assert window.layers_panel.merge_selected() is False
    window.merge_selected_layers()
    assert shown == []
    assert len(doc.layers) == 5 and doc.history.undo_items() == ()


def test_merge_selected_greys_with_one_layer_and_counts_in_its_tip(window):
    """The selection signal regates it, since picking rows edits nothing.
    Revert: gate it on `has_document` alone; it stays live with one, red."""
    from daubed.ui.layers_panel import MERGE_MANY_TIP, MERGE_SELECTED_ONE_TIP

    window._adopt_document(_sparse_five_layer_document(), None)
    window.layers_panel.select_layer(ACTIVE)
    merge = window._actions["layer-merge-selected"]
    assert not merge.isEnabled()
    assert merge.statusTip() == MERGE_SELECTED_ONE_TIP

    ctrl_select(window, 3)
    assert merge.isEnabled()
    assert merge.statusTip() == MERGE_MANY_TIP.format(count=2)
    assert not window._actions["layer-merge"].isEnabled()
    ctrl_select(window, 0)
    assert merge.statusTip() == MERGE_MANY_TIP.format(count=3)

    ctrl_select(window, 0, 3)
    assert not merge.isEnabled()
