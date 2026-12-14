"""The Layers panel's selection model: which layers a bulk command acts on.

The invariant everything else leans on is that the active layer is always a
member, decided when the selection is read rather than kept up by every caller.
Undo, a reorder and a deleted member are the three ways a stored selection and
the document drift apart, so each has its own test here.
"""

from __future__ import annotations

import itertools

import numpy as np

from daubed.core.document import Document, save_flatten
from daubed.core.geometry import Size
from daubed.core.history import commands
from daubed.core.layer import Layer, PixelKind
from daubed.core.layer_selection import LayerSelection
from daubed.core.palette import Palette

SIZE = Size(4, 3)
#: Deliberately not 0: a blank layer filled with index 0 instead of the
#: transparent one paints over everything and still validates.
TRANSPARENT = 5


def make_doc(layers: int = 5) -> Document:
    entries = np.full((8, 4), 255, dtype=np.uint8)
    entries[:, 0] = np.arange(8) * 30
    entries[TRANSPARENT, 3] = 0
    palette = Palette(entries=entries, trns_length=8)
    rng = np.random.default_rng(7)
    stack = [
        Layer(
            pixels=rng.integers(0, 8, size=(SIZE.h, SIZE.w), dtype=np.uint8),
            name=f"L{i}",
        )
        for i in range(layers)
    ]
    return Document(size=SIZE, kind=PixelKind.INDEX8, layers=stack, palette=palette)


def uid(doc: Document, index: int) -> int:
    return doc.layers[index].uid


def test_a_fresh_selection_is_the_active_layer_alone():
    doc = make_doc()
    doc.active_index = 2
    selection = LayerSelection()
    assert selection.member_indices(doc) == [2]
    assert not selection.is_multi(doc)


def test_prune_keeps_a_live_group_but_not_its_anchor_as_a_leaf():
    doc = make_doc()
    commands.group_layers(doc, [("layer", uid(doc, i)) for i in (1, 2)])
    group = doc.layer_groups[0].uid
    selection = LayerSelection()
    selection.toggle(doc, uid(doc, 0))
    selection.prune(doc)
    assert selection.member_nodes(doc) == [("group", group), ("layer", uid(doc, 0))]
    assert selection.member_indices(doc) == [0]


def test_toggle_adds_and_removes_without_moving_the_active_layer():
    doc = make_doc()
    doc.active_index = 2
    selection = LayerSelection()
    selection.toggle(doc, uid(doc, 4))
    selection.toggle(doc, uid(doc, 0))
    assert selection.member_indices(doc) == [0, 2, 4]
    assert selection.member_uids(doc) == [uid(doc, i) for i in (4, 2, 0)]
    selection.toggle(doc, uid(doc, 4))
    assert selection.member_indices(doc) == [0, 2]
    assert doc.active_index == 2


def test_toggling_the_active_layer_does_nothing():
    doc = make_doc()
    doc.active_index = 1
    selection = LayerSelection()
    selection.toggle(doc, uid(doc, 3))
    selection.toggle(doc, uid(doc, 1))
    assert selection.member_indices(doc) == [1, 3]


def test_toggling_a_uid_not_in_the_document_is_ignored():
    doc = make_doc()
    stranger = make_doc(1).layers[0].uid
    selection = LayerSelection()
    selection.toggle(doc, stranger)
    assert selection.member_indices(doc) == [doc.active_index]


def test_a_range_runs_from_the_active_layer_in_either_direction():
    doc = make_doc()
    doc.active_index = 2
    selection = LayerSelection()
    selection.select_range(doc, uid(doc, 4), add=False)
    assert selection.member_indices(doc) == [2, 3, 4]
    selection.select_range(doc, uid(doc, 0), add=False)
    assert selection.member_indices(doc) == [0, 1, 2]


def test_a_plain_range_replaces_other_extras_and_an_added_one_keeps_them():
    doc = make_doc(6)
    doc.active_index = 2
    selection = LayerSelection()
    selection.toggle(doc, uid(doc, 5))
    selection.select_range(doc, uid(doc, 0), add=False)
    assert selection.member_indices(doc) == [0, 1, 2]
    selection.toggle(doc, uid(doc, 5))
    selection.select_range(doc, uid(doc, 3), add=True)
    assert selection.member_indices(doc) == [0, 1, 2, 3, 5]


def test_select_only_clears_to_that_layer_even_when_another_is_active():
    """The panel calls it around the activation, so it must not keep the old
    active layer as a second member."""
    doc = make_doc()
    doc.active_index = 1
    selection = LayerSelection()
    selection.toggle(doc, uid(doc, 3))
    selection.select_only(uid(doc, 3))
    doc.active_index = 3
    assert selection.member_indices(doc) == [3]


def test_select_uids_replaces_the_selection_and_still_needs_the_active_layer():
    doc = make_doc()
    doc.active_index = 0
    selection = LayerSelection()
    selection.select_uids([uid(doc, 2), uid(doc, 3)])
    assert selection.member_indices(doc) == [0]
    doc.active_index = 3
    assert selection.member_indices(doc) == [2, 3]


def test_a_pruned_layer_is_not_reselected_when_an_undo_brings_it_back():
    doc = make_doc()
    doc.active_index = 0
    selection = LayerSelection()
    for index in (1, 2):
        selection.toggle(doc, uid(doc, index))
    commands.remove_layer(doc, 2)
    selection.prune(doc)
    assert selection.member_indices(doc) == [0, 1]

    doc.history.undo(doc)

    assert selection.member_indices(doc) == [0, 1]


def test_clear_leaves_the_active_layer_alone():
    doc = make_doc()
    doc.active_index = 0
    selection = LayerSelection()
    selection.toggle(doc, uid(doc, 3))
    selection.clear()
    assert selection.member_indices(doc) == [0]


def test_members_follow_the_decision_table_for_every_stored_set():
    """Every stored subset of a four-layer stack, every active layer: the
    active layer is a member, and the stored set counts only when it holds the
    active layer and something else."""
    doc = make_doc(4)
    uids = [layer.uid for layer in doc.layers]
    for size in range(5):
        for stored in itertools.combinations(range(4), size):
            for active in range(4):
                doc.active_index = active
                selection = LayerSelection()
                selection.select_uids(uids[i] for i in stored)
                members = selection.member_indices(doc)
                expected = (
                    list(stored) if active in stored and len(stored) > 1 else [active]
                )
                assert members == expected, (stored, active)
                assert selection.is_multi(doc) == (len(expected) > 1)


def test_an_undo_that_moves_the_active_layer_off_the_selection_still_includes_it():
    """The active layer is a member whatever route activated it, undo included.
    Duplicate makes the copy active; the user then selects
    the copy and two others. Undoing the duplicate removes the copy and makes
    the source active again, which was never selected."""
    doc = make_doc()
    doc.active_index = 3
    commands.duplicate_layer(doc, 3)
    selection = LayerSelection()
    selection.toggle(doc, uid(doc, 0))
    selection.toggle(doc, uid(doc, 1))
    assert selection.member_indices(doc) == [0, 1, 4]

    doc.history.undo(doc)

    assert doc.active_index == 3
    assert selection.member_indices(doc) == [3]


def test_an_activation_outside_the_selection_keeps_the_extras_for_later():
    doc = make_doc()
    doc.active_index = 1
    selection = LayerSelection()
    selection.toggle(doc, uid(doc, 2))
    doc.active_index = 4
    assert selection.member_indices(doc) == [4]
    doc.active_index = 2
    assert selection.member_indices(doc) == [1, 2]


def test_a_reorder_keeps_the_same_layers_selected():
    doc = make_doc()
    doc.active_index = 1
    selection = LayerSelection()
    selection.toggle(doc, uid(doc, 3))
    chosen = selection.member_uids(doc)

    commands.move_layers(doc, selection.member_indices(doc), "top")

    assert selection.member_uids(doc) == chosen
    assert selection.member_indices(doc) == [3, 4]
    doc.history.undo(doc)
    assert selection.member_uids(doc) == chosen
    assert selection.member_indices(doc) == [1, 3]


def test_removing_a_member_leaves_the_rest_selected():
    doc = make_doc()
    doc.active_index = 2
    selection = LayerSelection()
    selection.toggle(doc, uid(doc, 0))
    selection.toggle(doc, uid(doc, 4))
    survivor = uid(doc, 4)

    commands.remove_layer(doc, 0)

    assert doc.active_index == 1
    assert selection.member_indices(doc) == [1, 3]
    assert selection.member_uids(doc)[0] == survivor


def test_removing_the_only_other_member_leaves_the_active_layer_alone():
    doc = make_doc()
    doc.active_index = 2
    selection = LayerSelection()
    selection.toggle(doc, uid(doc, 4))
    commands.remove_layer(doc, 4)
    assert selection.member_indices(doc) == [2]


def test_add_layer_collapses_and_an_undo_does_not_bring_the_old_selection_back():
    """The panel's Add: insert a blank layer above the active one, then
    collapse to it. The palette's transparent index is not 0, so a blank layer
    filled with 0 would change the composite here."""
    doc = make_doc()
    doc.active_index = 2
    selection = LayerSelection()
    selection.toggle(doc, uid(doc, 0))
    selection.toggle(doc, uid(doc, 4))
    assert selection.is_multi(doc)
    composite = save_flatten(doc)

    at = commands.add_layer(doc, doc.blank_layer())
    selection.select_only(doc.layers[at].uid)

    assert at == 3
    assert selection.member_indices(doc) == [3]
    assert np.all(doc.layers[at].pixels == TRANSPARENT)
    np.testing.assert_array_equal(save_flatten(doc), composite)

    doc.history.undo(doc)
    assert doc.active_index == 2
    assert selection.member_indices(doc) == [2]
