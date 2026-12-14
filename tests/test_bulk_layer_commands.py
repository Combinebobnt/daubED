"""The bulk forms of the layer commands: several selected layers, one undo step.

Three contracts carry the weight here. **One undo step, exact both ways, with
the same `Layer` objects**: every other history item finds its layer by uid, so
an undo that put back equal-looking copies would strand them. **One index is
the single command**, item for item, so a user who never selects two layers
records exactly what they always have. **A no-op records nothing**, the rule
the single commands keep, since an undo step that appears to do nothing reads
as a broken Undo.
"""

from __future__ import annotations

import itertools

import numpy as np
import pytest

from daubed.core.document import Document
from daubed.core.geometry import Size
from daubed.core.history import commands
from daubed.core.history.group import GroupItem
from daubed.core.history.item import StructuralDamage
from daubed.core.history.parametric import LayerTransformItem, ParametricItem
from daubed.core.history.structural import StructuralItem
from daubed.core.layer import Layer, PixelKind
from daubed.core.layer_transform import LayerTransform, TransformKind

#: Not square, so a quarter turn refuses.
SIZE = Size(6, 4)
FLIP_H = LayerTransform(TransformKind.FLIP_H)


def make_doc(layers: int = 5) -> Document:
    rng = np.random.default_rng(11)
    stack = [
        Layer(
            pixels=rng.integers(0, 256, size=(SIZE.h, SIZE.w, 4), dtype=np.uint8),
            name=f"L{i}",
        )
        for i in range(layers)
    ]
    return Document(size=SIZE, kind=PixelKind.RGBA8, layers=stack)


def state(doc: Document):
    """Everything an undo has to restore, with the layer objects themselves."""
    return (
        list(doc.layers),
        [layer.pixels.copy() for layer in doc.layers],
        [
            (layer.visible, layer.locked, layer.opacity, layer.blend_mode, layer.name)
            for layer in doc.layers
        ],
        doc.active_index,
    )


def assert_state(doc: Document, expected) -> None:
    layers, pixels, fields, active = expected
    assert len(doc.layers) == len(layers)
    assert all(now is then for now, then in zip(doc.layers, layers))
    for layer, before in zip(doc.layers, pixels):
        np.testing.assert_array_equal(layer.pixels, before)
    assert [
        (layer.visible, layer.locked, layer.opacity, layer.blend_mode, layer.name)
        for layer in doc.layers
    ] == fields
    assert doc.active_index == active


def depth(doc: Document) -> int:
    return len(doc.history.undo_items())


# ----------------------------------------------------------------------
# One step, exact both ways, at several indices
# ----------------------------------------------------------------------

#: name -> (bulk command over `indices`, the single command it delegates to at
#: index 2 of a five-layer stack)
COMMANDS = {
    "visible": (
        lambda doc, at: commands.set_layers_field(
            doc, at, "visible", False, description="Hide Layer"
        ),
        lambda doc: commands.set_layer_field(
            doc, 2, "visible", False, description="Hide Layer"
        ),
    ),
    "opacity": (
        lambda doc, at: commands.set_layers_field(doc, at, "opacity", 0.25),
        lambda doc: commands.set_layer_field(doc, 2, "opacity", 0.25),
    ),
    "remove": (
        lambda doc, at: commands.remove_layers(doc, at),
        lambda doc: commands.remove_layer(doc, 2),
    ),
    "duplicate": (
        lambda doc, at: commands.duplicate_layers(doc, at),
        lambda doc: commands.duplicate_layer(doc, 2),
    ),
    "raise": (
        lambda doc, at: commands.move_layers(doc, at, 1),
        lambda doc: commands.move_layer(doc, 2, 3),
    ),
    "lower": (
        lambda doc, at: commands.move_layers(doc, at, -1),
        lambda doc: commands.move_layer(doc, 2, 1),
    ),
    "top": (
        lambda doc, at: commands.move_layers(doc, at, "top"),
        lambda doc: commands.move_layer(doc, 2, 4),
    ),
    "bottom": (
        lambda doc, at: commands.move_layers(doc, at, "bottom"),
        lambda doc: commands.move_layer(doc, 2, 0),
    ),
    "flip": (
        lambda doc, at: commands.transform_layers(
            doc, at, FLIP_H, description="Flip Layer Horizontal"
        ),
        lambda doc: commands.transform_layer(
            doc, 2, FLIP_H, description="Flip Layer Horizontal"
        ),
    ),
}


@pytest.mark.parametrize("name", sorted(COMMANDS))
def test_a_bulk_command_is_one_undo_step_that_undoes_and_redoes_exactly(name):
    doc = make_doc()
    doc.active_index = 3
    bulk, _ = COMMANDS[name]
    before = state(doc)
    steps = depth(doc)

    bulk(doc, [1, 3])

    assert depth(doc) == steps + 1
    after = state(doc)
    assert after[0] != before[0] or any(
        not np.array_equal(a, b) for a, b in zip(after[1], before[1])
    ) or after[2] != before[2], "the command changed nothing"
    doc.history.undo(doc)
    assert_state(doc, before)
    doc.validate()
    doc.history.redo(doc)
    assert_state(doc, after)
    doc.validate()


def _shape(item, names: dict[int, str]):
    """An item as layer names and indices, so items recorded on two different
    documents (whose uids differ) can be compared."""
    damage = item.damage
    if isinstance(damage, StructuralDamage):
        damage = (
            [layer.name for layer in damage.arrived],
            [layer.name for layer in damage.left],
        )
    elif isinstance(damage, tuple):
        damage = (names[damage[0]], damage[1])
    elif damage is not None:
        damage = (type(damage).__name__, names[damage.uid])
    common = (type(item).__name__, item.description, damage)
    if isinstance(item, StructuralItem):
        return common + (
            [(index, layer.name) for index, layer in item.removed],
            [(index, layer.name) for index, layer in item.inserted],
            item.active_before,
            item.active_after,
        )
    if isinstance(item, ParametricItem):
        return common + (item.field, item.old, item.new, names[item.layer_uid])
    if isinstance(item, LayerTransformItem):
        return common + (item.transform, item.bounds, names[item.layer_uid])
    return common


@pytest.mark.parametrize("name", sorted(COMMANDS))
def test_one_index_records_exactly_what_the_single_command_records(name):
    bulk, single = COMMANDS[name]
    shapes = []
    for run in (lambda doc: bulk(doc, [2]), single):
        doc = make_doc()
        doc.active_index = 2
        run(doc)
        names = {layer.uid: layer.name for layer in doc.layers}
        assert depth(doc) == 1
        item = doc.history.undo_items()[-1]
        names.update(
            (layer.uid, layer.name)
            for layer in getattr(item.damage, "left", ())
        )
        shapes.append(_shape(item, names))
    assert shapes[0] == shapes[1]


def test_one_index_keeps_the_single_commands_merge_rule():
    """A one-layer field edit merges only into an item for that same layer, as
    `set_layer_field` does; the several-layer union would take in any layer."""
    doc = make_doc()
    commands.set_layer_field(doc, 0, "opacity", 0.5)
    other = doc.history.undo_items()[-1]

    commands.set_layers_field(doc, [1], "opacity", 0.5, merge_into=other)

    assert depth(doc) == 2


@pytest.mark.parametrize("bad", [[1, 9], [-1, 2]])
def test_an_out_of_range_index_changes_and_records_nothing(bad):
    doc = make_doc()
    before = state(doc)
    for name, (bulk, _) in COMMANDS.items():
        with pytest.raises(IndexError):
            bulk(doc, bad)
        assert_state(doc, before)
        assert depth(doc) == 0, name


# ----------------------------------------------------------------------
# Fields
# ----------------------------------------------------------------------


def test_a_field_already_held_is_skipped_and_the_rest_are_one_group():
    doc = make_doc()
    commands.set_layer_field(doc, 2, "visible", False)
    steps = depth(doc)

    assert commands.set_layers_field(doc, [0, 2, 4], "visible", False)

    assert depth(doc) == steps + 1
    item = doc.history.undo_items()[-1]
    assert isinstance(item, GroupItem)
    assert [child.layer_uid for child in item.items] == [
        doc.layers[0].uid,
        doc.layers[4].uid,
    ]
    assert not any(layer.visible for layer in doc.layers[0:5:2])


def test_one_changed_layer_of_several_records_a_bare_field_item():
    doc = make_doc()
    commands.set_layer_field(doc, 1, "locked", True)
    assert commands.set_layers_field(doc, [1, 3], "locked", True)
    item = doc.history.undo_items()[-1]
    assert isinstance(item, ParametricItem)
    assert item.layer_uid == doc.layers[3].uid


def test_a_field_every_member_already_holds_records_nothing():
    doc = make_doc()
    revision = doc.revision
    assert not commands.set_layers_field(doc, [0, 1, 4], "visible", True)
    assert depth(doc) == 0
    assert doc.revision == revision


def test_an_invalid_value_changes_no_member():
    doc = make_doc()
    with pytest.raises(ValueError):
        commands.set_layers_field(doc, [0, 3], "opacity", 2.0)
    assert [layer.opacity for layer in doc.layers] == [1.0] * 5
    assert depth(doc) == 0


def _drag(doc: Document, indices, values):
    """Ticks of one slider drag, each merging into the item the last left."""
    gesture = None
    for value in values:
        if commands.set_layers_field(
            doc,
            indices,
            "opacity",
            value,
            description="Layer Opacity",
            merge_into=gesture,
        ):
            gesture = doc.history.undo_items()[-1]
    return gesture


def test_a_drag_with_one_member_already_at_the_first_ticks_value_is_one_step():
    """The first tick changes only the member not already there, so the gesture
    item names one layer; the next tick changes both and still merges."""
    doc = make_doc()
    commands.set_layer_field(doc, 2, "opacity", 0.99)
    steps = depth(doc)

    _drag(doc, [1, 2], [0.99, 0.98, 0.5])

    assert depth(doc) == steps + 1
    assert [doc.layers[i].opacity for i in (1, 2)] == [0.5, 0.5]
    doc.history.undo(doc)
    assert [doc.layers[i].opacity for i in (1, 2)] == [1.0, 0.99]
    doc.history.redo(doc)
    assert [doc.layers[i].opacity for i in (1, 2)] == [0.5, 0.5]


def test_each_member_undoes_to_its_own_value_from_before_the_drag():
    doc = make_doc()
    for index, value in ((0, 0.2), (1, 0.4), (3, 0.6)):
        commands.set_layer_field(doc, index, "opacity", value)
    steps = depth(doc)

    _drag(doc, [0, 1, 3], [0.3, 0.35, 0.8, 0.9])

    assert depth(doc) == steps + 1
    doc.history.undo(doc)
    assert [doc.layers[i].opacity for i in (0, 1, 3)] == [0.2, 0.4, 0.6]


def test_a_drag_does_not_merge_into_an_item_that_is_no_longer_on_top():
    doc = make_doc()
    gesture = _drag(doc, [0, 1], [0.5])
    commands.set_layer_field(doc, 4, "name", "between")
    steps = depth(doc)

    commands.set_layers_field(doc, [0, 1], "opacity", 0.4, merge_into=gesture)

    assert depth(doc) == steps + 1
    doc.history.undo(doc)
    assert [doc.layers[i].opacity for i in (0, 1)] == [0.5, 0.5]


def test_a_group_gesture_narrowed_to_one_layer_still_merges_as_a_group():
    """The several-layer path never hands a group to the single command, whose
    merge reads one layer's uid."""
    doc = make_doc()
    gesture = _drag(doc, [0, 1], [0.5])
    steps = depth(doc)

    commands.set_layers_field(doc, [0], "opacity", 0.3, merge_into=gesture)

    assert depth(doc) == steps
    doc.history.undo(doc)
    assert [doc.layers[i].opacity for i in (0, 1)] == [1.0, 1.0]


# ----------------------------------------------------------------------
# Delete and duplicate
# ----------------------------------------------------------------------


@pytest.mark.parametrize("indices", [range(5), [4, 0, 1, 2, 3, 0]])
def test_delete_refuses_to_remove_every_layer(indices):
    doc = make_doc()
    before = state(doc)
    with pytest.raises(ValueError):
        commands.remove_layers(doc, indices)
    assert_state(doc, before)
    assert depth(doc) == 0


@pytest.mark.parametrize(
    "indices, active, survivor",
    [
        ([1, 3], 3, "L2"),  # the survivor now at the lowest removed index
        ([3, 4], 4, "L2"),  # clamped to the top
        ([0, 1], 0, "L2"),
        ([0, 2], 4, "L4"),  # an active layer not removed stays active
    ],
)
def test_delete_leaves_the_expected_layer_active(indices, active, survivor):
    doc = make_doc()
    doc.active_index = active
    removed = commands.remove_layers(doc, indices)
    assert [layer.name for layer in removed] == [f"L{i}" for i in indices]
    assert doc.active_layer.name == survivor
    doc.history.undo(doc)
    assert doc.active_index == active


def test_duplicate_puts_each_copy_directly_above_its_source():
    doc = make_doc()
    doc.active_index = 2
    sources = [doc.layers[i] for i in (0, 2, 3)]

    uids = commands.duplicate_layers(doc, [3, 0, 2])

    assert [layer.name for layer in doc.layers] == [
        "L0", "L0 copy", "L1", "L2", "L2 copy", "L3", "L3 copy", "L4",
    ]
    copies = [doc.layers[i] for i in (1, 4, 6)]
    assert [copy.uid for copy in copies] == uids
    for source, copy in zip(sources, copies):
        assert copy is not source and copy.uid != source.uid
        np.testing.assert_array_equal(copy.pixels, source.pixels)
    assert doc.active_layer is copies[1]


def test_a_redone_duplicate_brings_back_the_same_copies():
    doc = make_doc()
    uids = commands.duplicate_layers(doc, [1, 2])
    copies = [doc.layers[doc.layer_index_by_uid(uid)] for uid in uids]
    doc.history.undo(doc)
    assert all(doc.layer_index_by_uid(uid) is None for uid in uids)
    doc.history.redo(doc)
    assert [doc.layers[doc.layer_index_by_uid(uid)] for uid in uids] == copies
    assert all(
        doc.layers[doc.layer_index_by_uid(copy.uid)] is copy for copy in copies
    )


# ----------------------------------------------------------------------
# Reorder
# ----------------------------------------------------------------------


def test_raising_a_block_at_the_top_records_nothing():
    doc = make_doc()
    doc.active_index = 4
    before = state(doc)
    assert not commands.move_layers(doc, [3, 4], 1)
    assert not commands.move_layers(doc, [3, 4], "top")
    assert_state(doc, before)
    assert depth(doc) == 0


def test_lowering_a_block_at_the_bottom_records_nothing():
    doc = make_doc()
    doc.active_index = 0
    assert not commands.move_layers(doc, [0, 1, 2], -1)
    assert not commands.move_layers(doc, [0, 1, 2], "bottom")
    assert depth(doc) == 0


def test_an_unknown_direction_is_refused():
    doc = make_doc()
    with pytest.raises(ValueError):
        commands.move_layers(doc, [1, 2], 2)
    assert depth(doc) == 0


def _reference_order(count: int, members: set[int], to) -> list[int]:
    """Adjacent swaps: a member trades places with a non-member beside it on
    the side it moves toward. A run of members touching the end has no such
    neighbour, so it stays."""
    order = list(range(count))
    if to in ("top", "bottom"):
        return sorted(order, key=lambda i: (i in members) == (to == "top"))
    positions = range(count - 2, -1, -1) if to == 1 else range(1, count)
    for pos in positions:
        ahead = pos + to
        if order[pos] in members and order[ahead] not in members:
            order[pos], order[ahead] = order[ahead], order[pos]
    return order


def test_every_move_of_every_selection_in_a_five_layer_stack():
    """Every selection of two or more layers, every active member, every
    direction: the order matches the swap reference, a move that changes
    nothing records nothing, and undo and redo are exact."""
    count = 5
    for size in range(2, count + 1):
        for members in itertools.combinations(range(count), size):
            for active, to in itertools.product(members, commands.MOVE_DIRECTIONS):
                case = (members, active, to)
                doc = make_doc(count)
                doc.active_index = active
                layers = list(doc.layers)
                expected = _reference_order(count, set(members), to)

                moved = commands.move_layers(doc, members, to)

                assert [doc.layers.index(layer) for layer in layers] == [
                    expected.index(i) for i in range(count)
                ], case
                assert moved == (expected != list(range(count))), case
                assert depth(doc) == int(moved), case
                assert doc.active_layer is layers[active], case
                if not moved:
                    continue
                after = list(doc.layers)
                damage = doc.history.undo_items()[-1].damage
                assert set(map(id, damage.arrived)) == set(map(id, damage.left)), case
                doc.history.undo(doc)
                assert all(a is b for a, b in zip(doc.layers, layers)), case
                assert doc.active_index == active, case
                doc.history.redo(doc)
                assert all(a is b for a, b in zip(doc.layers, after)), case


def test_moved_layer_order_is_a_query_that_changes_nothing():
    doc = make_doc()
    assert commands.moved_layer_order(5, [3, 4], 1) == [0, 1, 2, 3, 4]
    assert commands.moved_layer_order(5, [1, 3], 1) == [0, 2, 1, 4, 3]
    assert depth(doc) == 0


# ----------------------------------------------------------------------
# Flip, turn, wrap
# ----------------------------------------------------------------------


def test_a_bulk_flip_is_one_group_of_layer_transforms_on_the_members_only():
    doc = make_doc()
    before = [layer.pixels.copy() for layer in doc.layers]
    assert commands.transform_layers(doc, [0, 4], FLIP_H, description="Flip")
    item = doc.history.undo_items()[-1]
    assert isinstance(item, GroupItem)
    assert all(isinstance(child, LayerTransformItem) for child in item.items)
    for index, layer in enumerate(doc.layers):
        expected = np.flip(before[index], axis=1) if index in (0, 4) else before[index]
        np.testing.assert_array_equal(layer.pixels, expected)


def test_a_bulk_quarter_turn_of_a_non_square_canvas_changes_and_records_nothing():
    doc = make_doc()
    before = state(doc)
    with pytest.raises(ValueError):
        commands.transform_layers(
            doc, [1, 2, 3], LayerTransform(TransformKind.ROTATE_CW), description="Turn"
        )
    assert_state(doc, before)
    assert depth(doc) == 0


def test_a_bulk_roll_by_whole_canvases_records_nothing():
    doc = make_doc()
    before = state(doc)
    roll = LayerTransform(TransformKind.ROLL, dx=SIZE.w, dy=-SIZE.h)
    assert not commands.transform_layers(doc, [1, 2], roll, description="Offset")
    assert_state(doc, before)
    assert depth(doc) == 0
