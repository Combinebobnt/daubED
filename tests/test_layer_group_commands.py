"""Group commands tested at the document and history boundary."""

from dataclasses import replace

import numpy as np
import pytest

from daubed.core import convert
from daubed.core.document import Document, save_flatten
from daubed.core.geometry import Size
from daubed.core.history import HistoryError, ParametricItem, StructuralItem, TreeItem, commands
from daubed.core.layer import BlendMode, Layer, PixelKind, next_uid
from daubed.core.layer_tree import MAX_GROUP_DEPTH, LayerGroup, active_group
from daubed.core.palette import Palette


def layer(name, parent=None, *, rgba=(61, 130, 214, 255), **kwargs):
    return Layer(np.array([[rgba]], dtype=np.uint8), name=name, group_uid=parent, **kwargs)


def group(name, parent=None, **kwargs):
    return LayerGroup(next_uid(), name, parent, **kwargs)


def document(layers, *groups, active=0, selected=None, collapsed=()):
    doc = Document(
        Size(1, 1),
        PixelKind.RGBA8,
        layers,
        active_index=active,
        layer_groups=groups,
        active_group=selected,
        collapsed_groups=frozenset(collapsed),
    )
    doc.validate()
    return doc


def nodes(*items):
    return [("group" if isinstance(obj, LayerGroup) else "layer", obj.uid) for obj in items]


def snapshot(doc):
    return (tuple(doc.layers), tuple(each.group_uid for each in doc.layers), doc.layer_groups,
            doc.active_index, doc.active_group, doc.kind, doc.palette,
            tuple(each.pixels.tobytes() for each in doc.layers))


def assert_snapshot(doc, expected):
    doc.validate()
    assert snapshot(doc) == expected  # Layer equality is identity.
    assert doc.layer_groups is expected[2]


def roundtrip(doc, before, tier=TreeItem, count=1):
    after = snapshot(doc)
    assert_snapshot(doc, after)
    assert len(doc.history.undo_items()) == count
    item = doc.history.undo(doc)
    assert isinstance(item, tier)
    assert_snapshot(doc, before)
    assert doc.history.redo(doc) is item
    assert_snapshot(doc, after)
    return item


def test_grouping_adjacent_siblings_preserves_the_saved_pixels():
    backdrop = layer("Backdrop", rgba=(210, 32, 115, 255))
    a = layer("Tint", rgba=(48, 235, 120, 101), blend_mode=BlendMode.MULTIPLY)
    b = layer("Glaze", rgba=(206, 90, 45, 77))
    doc = document([backdrop, a, b])
    pixels = save_flatten(doc).tobytes()
    before = snapshot(doc)
    assert commands.group_layers(doc, nodes(b, a), name="Inks") is None
    assert save_flatten(doc).tobytes() == pixels
    g = active_group(doc)
    assert (g.name, g.opacity, g.blend_mode, doc.active_layer) == ("Inks", 1, None, b)
    assert [each.group_uid for each in doc.layers] == [None, g.uid, g.uid]
    assert a.revision == b.revision == 0
    item = roundtrip(doc, before)
    assert item.nbytes == 0 and item.damage is None


def test_grouping_scattered_layers_uses_topmost_slot_and_returns_notice():
    a, b, c = [layer(name) for name in "ABC"]
    doc = document([a, b, c])
    before = snapshot(doc)
    assert commands.group_layers(doc, nodes(c, a, a)) == (
        "The selected layers were gathered together to make the layer group."
    )
    assert doc.layers == [b, a, c]
    assert [each.group_uid for each in doc.layers] == [None, doc.active_group, doc.active_group]
    roundtrip(doc, before)


def test_grouping_across_parents_normalises_descendants_and_uses_topmost_parent():
    outer, old = group("Outer"), group("Old")
    child = group("Child", outer.uid)
    a, b, c, d = layer("A", old.uid), layer("B", child.uid), layer("C", outer.uid), layer("D")
    doc = document([a, b, c, d], outer, old, child)
    before = snapshot(doc)
    assert commands.group_layers(doc, nodes(c, b, a, child)) is not None
    created = active_group(doc)
    assert created.parent == outer.uid
    assert doc.layers == [a, b, c, d]
    assert doc.layer_groups == (outer, replace(child, parent=created.uid), created)
    assert [each.group_uid for each in doc.layers] == [created.uid, child.uid, created.uid, None]
    roundtrip(doc, before)


def test_ungroup_promotes_immediate_children_and_warns_about_group_effects():
    outer = group("Outer")
    faded = group("Fade", outer.uid, opacity=0.5, visible=False)
    inner = group("Inner", faded.uid)
    a, b = layer("A", inner.uid), layer("B", faded.uid)
    doc = document([a, b], outer, faded, inner, active=1, selected=faded.uid, collapsed=[faded.uid])
    before = snapshot(doc)
    pixels = save_flatten(doc).tobytes()
    assert (
        commands.ungroup(doc, faded.uid)
        == "The layer group's opacity and blend mode no longer apply."
    )
    assert save_flatten(doc).tobytes() != pixels
    assert doc.layer_groups == (outer, replace(inner, parent=outer.uid))
    assert (a.group_uid, b.group_uid, doc.active_group) == (inner.uid, outer.uid, None)
    roundtrip(doc, before)
    assert doc.collapsed_groups == {faded.uid}


@pytest.mark.parametrize("command", ["node", "layer"])
def test_deleting_last_member_prunes_empty_ancestors_in_one_step(command):
    outer = group("Outer")
    inner = group("Inner", outer.uid)
    a, b = layer("A"), layer("B", inner.uid)
    doc = document([a, b], outer, inner, active=1, selected=inner.uid)
    before = snapshot(doc)
    if command == "node":
        assert commands.remove_nodes(doc, nodes(b)) == [b]
    else:
        assert commands.remove_layer(doc, 1) is b
    assert doc.layer_groups == () and doc.layers == [a] and doc.active_group is None
    assert roundtrip(doc, before).nbytes == b.pixels.nbytes


def test_delete_group_takes_its_full_run_and_preserves_other_active_group():
    removed, survivor = group("Old"), group("Keep")
    child = group("Child", removed.uid)
    a, b, c = layer("A", removed.uid), layer("B", child.uid), layer("C", survivor.uid)
    doc = document([a, b, c], removed, child, survivor, active=2, selected=survivor.uid)
    before = snapshot(doc)
    assert commands.remove_nodes(doc, nodes(b, removed, child)) == [a, b]
    assert doc.layers == [c] and doc.active_group == survivor.uid and doc.active_index == 0
    assert roundtrip(doc, before).nbytes == a.pixels.nbytes + b.pixels.nbytes


def test_cannot_remove_every_layer_even_via_group():
    g = group("All")
    doc = document([layer("A", g.uid)], g, selected=g.uid)
    before = snapshot(doc)
    with pytest.raises(ValueError, match="every layer"):
        commands.remove_nodes(doc, nodes(g))
    assert_snapshot(doc, before)
    assert doc.revision == 0 and not doc.history.can_undo


def test_removing_a_nonlast_member_keeps_the_same_group_tuple():
    g = group("G")
    a, b = layer("A", g.uid), layer("B", g.uid)
    doc = document([a, b], g)
    before = snapshot(doc)
    assert commands.remove_layer(doc, 0) is a
    assert doc.layers == [b] and doc.layer_groups is before[2]
    roundtrip(doc, before, StructuralItem)


@pytest.mark.parametrize("insertion", ["single", "batch"])
def test_reinserting_a_removed_layer_does_not_rewrite_its_earlier_membership(insertion):
    g = group("Hidden", visible=False)
    anchor = layer("Anchor", rgba=(0, 0, 0, 0))
    a, b = layer("A", g.uid, rgba=(221, 9, 30, 255)), layer("B", g.uid)
    doc = document([anchor, a, b], g)
    before = snapshot(doc)
    hidden = save_flatten(doc).tobytes()

    assert commands.remove_layer(doc, 1) is a
    removed = snapshot(doc)
    if insertion == "single":
        assert commands.add_layer(doc, a, 0) == 0
        assert doc.layers[0] is a
    else:
        commands.add_layers(doc, [a])
        assert doc.layers[1] is a
    inserted = snapshot(doc)
    visible = save_flatten(doc).tobytes()
    assert a.group_uid is None and visible != hidden
    doc.validate()
    assert all(isinstance(item, StructuralItem) for item in doc.history.undo_items())

    doc.history.undo(doc)
    assert_snapshot(doc, removed)
    doc.history.undo(doc)
    assert save_flatten(doc).tobytes() == hidden
    assert_snapshot(doc, before)

    doc.history.redo(doc)
    assert_snapshot(doc, removed)
    doc.history.redo(doc)
    assert_snapshot(doc, inserted)
    assert save_flatten(doc).tobytes() == visible


@pytest.mark.parametrize("direction, start, expected, enters", [
    (1, "A", "ABCD", True), (-1, "D", "ABCD", True),
    (1, "C", "ABCD", False), (-1, "B", "ABCD", False),
    (1, "B", "ACBD", True), (-1, "C", "ACBD", True),
])
def test_raise_lower_step_in_out_and_within_expanded_group(direction, start, expected, enters):
    g = group("G")
    layers = {n: layer(n, g.uid if n in "BC" else None) for n in "ABCD"}
    doc = document(list(layers.values()), g, active="ABCD".index(start))
    before = snapshot(doc)
    assert commands.move_nodes(doc, nodes(layers[start]), direction)
    assert doc.layers == [layers[n] for n in expected]
    assert layers[start].group_uid == (g.uid if enters else None)
    assert doc.active_layer is layers[start]
    roundtrip(doc, before)


@pytest.mark.parametrize("direction, start, expected", [(1, "A", "BCAD"), (-1, "D", "ADBC")])
def test_raise_lower_jump_over_collapsed_run(direction, start, expected):
    g = group("G")
    layers = {n: layer(n, g.uid if n in "BC" else None) for n in "ABCD"}
    doc = document(list(layers.values()), g, active="ABCD".index(start), collapsed=[g.uid])
    before = snapshot(doc)
    assert commands.move_nodes(doc, nodes(layers[start]), direction)
    assert doc.layers == [layers[n] for n in expected]
    assert layers[start].group_uid is None and doc.collapsed_groups == {g.uid}
    roundtrip(doc, before)


def test_mixed_selection_moves_whole_group_and_enters_sibling_without_splitting():
    outer, target = group("Moving"), group("Destination")
    inner = group("Nested", outer.uid)
    a, b, c, d, e = (
        layer("A"),
        layer("B", outer.uid),
        layer("C", inner.uid),
        layer("D", target.uid),
        layer("E", target.uid),
    )
    doc = document([a, b, c, d, e], outer, inner, target, active=2, selected=outer.uid)
    before = snapshot(doc)
    assert commands.move_nodes(doc, nodes(c, outer, a), 1)
    assert doc.layers == [a, b, c, d, e]
    assert doc.layer_groups == (replace(outer, parent=target.uid), inner, target)
    assert (a.group_uid, b.group_uid, c.group_uid) == (target.uid, outer.uid, inner.uid)
    assert doc.active_group == outer.uid and doc.active_layer is c
    roundtrip(doc, before)


@pytest.mark.parametrize("direction, expected", [("top", "CDBA"), ("bottom", "ADBC")])
def test_move_to_edge_keeps_members_and_group_inside_own_parent(direction, expected):
    g = group("G")
    layers = {n: layer(n, g.uid if n in "BCD" else None) for n in "ABCD"}
    doc = document(list(layers.values()), g)
    before = snapshot(doc)
    # This also moves an inner member independently of the root layer.
    moving = "B" if direction == "top" else "D"
    assert commands.move_nodes(doc, nodes(layers["A"], layers[moving]), direction)
    assert doc.layers == [layers[n] for n in expected]
    assert layers["A"].group_uid is None and layers[moving].group_uid == g.uid
    roundtrip(doc, before)


def test_legacy_move_steps_then_jumps_to_a_slot_without_splitting_the_run():
    g = group("G")
    a, b, c, d = layer("A"), layer("B", g.uid), layer("C", g.uid), layer("D")
    doc = document([a, b, c, d], g)
    before = snapshot(doc)
    assert commands.move_layer(doc, 0, 2)
    assert doc.layers == [b, c, a, d] and a.group_uid == g.uid
    roundtrip(doc, before)
    assert commands.move_layer(doc, 2, 3)
    assert doc.layers == [b, c, a, d] and a.group_uid is None
    assert doc.history.undo(doc) is not None
    assert a.group_uid == g.uid


def test_duplicate_group_has_fresh_uids_and_pixels_for_whole_subtree():
    g = group("G", visible=False, opacity=0.4, blend_mode=BlendMode.SCREEN)
    h = group("H", g.uid, locked=True)
    a, b, c = layer("A", g.uid), layer("B", h.uid), layer("C")
    doc = document([a, b, c], g, h, active=1, selected=g.uid)
    before = snapshot(doc)
    copied_nodes = commands.duplicate_nodes(doc, nodes(a, g, h))
    new_g, new_h = doc.layer_groups[2:]
    new_a, new_b = doc.layers[2:4]
    assert copied_nodes == nodes(new_g)
    assert new_g == replace(g, uid=new_g.uid, name="G copy")
    assert new_h == replace(h, uid=new_h.uid, name="H copy", parent=new_g.uid)
    assert len({obj.uid for obj in (*doc.layers, *doc.layer_groups)}) == 9
    assert (new_a.group_uid, new_b.group_uid) == (new_g.uid, new_h.uid)
    assert doc.active_group == new_g.uid and doc.active_layer is new_b
    for original, copied in [(a, new_a), (b, new_b)]:
        assert not np.shares_memory(original.pixels, copied.pixels)
        np.testing.assert_array_equal(original.pixels, copied.pixels)
    assert roundtrip(doc, before).nbytes == new_a.pixels.nbytes + new_b.pixels.nbytes


def test_empty_selections_and_stationary_moves_record_nothing():
    g = group("G")
    a, b = layer("A", g.uid), layer("B", g.uid)
    doc = document([a, b], g, active=1)
    before = snapshot(doc)
    assert commands.group_layers(doc, []) is None
    assert commands.remove_nodes(doc, []) == []
    assert commands.duplicate_nodes(doc, []) == []
    assert not commands.move_nodes(doc, nodes(a, b), "top")
    assert not commands.move_nodes(doc, nodes(g, b), 1)
    assert not commands.move_layer(doc, 1, 1)
    commands.add_layers(doc, [])
    assert_snapshot(doc, before)
    assert doc.revision == 0 and doc.history.is_clean and not doc.history.can_undo


def _depth_limited_move():
    """A full-depth chain with a group "Next" beside its last link: moving
    the last link up steps it into Next, one level too deep."""
    chain = [group("Root")]
    for i in range(1, MAX_GROUP_DEPTH):
        chain.append(group(str(i), chain[-1].uid))
    deep = layer("Deep", chain[-1].uid)
    next_group = group("Next", chain[-2].uid)
    near = layer("Near", next_group.uid)
    doc = document([deep, near], *chain, next_group, active=0, selected=chain[-1].uid)
    return doc, chain[-1]


def test_a_move_refused_only_by_depth_would_otherwise_move():
    doc, last = _depth_limited_move()
    assert commands.nodes_would_move(doc, nodes(last), 1)
    assert not commands.can_move_nodes(doc, nodes(last), 1)


@pytest.mark.parametrize("operation", ["group", "move"])
def test_depth_overflow_does_not_land_any_part_of_the_edit(operation):
    chain = [group("Root")]
    for i in range(1, MAX_GROUP_DEPTH):
        chain.append(group(str(i), chain[-1].uid))
    deep = layer("Deep", chain[-1].uid)
    if operation == "group":
        spare = layer("Spare")
        doc = document([spare, deep], *chain, active=1)
        def act():
            return commands.group_layers(doc, nodes(spare, deep))
    else:
        next_group = group("Next", chain[-2].uid)
        near = layer("Near", next_group.uid)
        spare = layer("Spare", chain[-2].uid)
        doc = document([deep, near, spare], *chain, next_group, active=0)
        def act():
            return commands.move_nodes(doc, nodes(chain[-1], spare), 1)
    before = snapshot(doc)
    with pytest.raises(ValueError, match=f"exceeds depth {MAX_GROUP_DEPTH}"):
        act()
    assert_snapshot(doc, before)
    assert doc.revision == 0 and doc.history.is_clean and not doc.history.can_undo


@pytest.mark.parametrize("change", ["order", "identity", "membership", "groups"])
def test_tree_item_refuses_divergence_before_any_write(change):
    g = group("G")
    a, b, c = layer("A", g.uid), layer("B", g.uid), layer("C")
    doc = document([a, b, c], g)
    commands.move_nodes(doc, nodes(a), 1)
    item = doc.history.undo_items()[-1]
    if change == "order":
        doc.layers[0], doc.layers[1] = doc.layers[1], doc.layers[0]
    elif change == "identity":
        doc.layers[0] = b.clone_content()
    elif change == "membership":
        a.set_group(None)
    else:
        doc.layer_groups = (replace(g),)
    diverged = snapshot(doc)
    with pytest.raises(HistoryError, match="diverged"):
        item.apply(doc, forward=False)
    assert snapshot(doc) == diverged and doc.layer_groups is diverged[2]
    assert doc.revision == 1


@pytest.mark.parametrize("field, value, description", [
    ("name", "New", "Rename Layer Group"),
    ("visible", False, "Hide Layer Group"),
    ("locked", True, "Lock Layer Group"),
    ("opacity", 0.6, "Layer Group Opacity"),
    ("blend_mode", BlendMode.NORMAL, "Layer Group Blend Mode"),
])
def test_group_fields_are_parametric_and_identical_values_noop(field, value, description):
    g = group("G")
    doc = document([layer("A", g.uid)], g)
    before = snapshot(doc)
    assert commands.set_group_field(doc, g.uid, field, value)
    assert not commands.set_group_field(doc, g.uid, field, value)
    assert doc.revision == 1 and getattr(doc.layer_groups[0], field) == value
    item = roundtrip(doc, before, ParametricItem)
    assert (item.description, item.damage, item.nbytes) == (description, None, 0)


@pytest.mark.parametrize("gesture", ["same", "other-group", "other-field"])
def test_group_drag_merge_key_distinguishes_both_group_and_field(gesture):
    g, h = group("G"), group("H")
    doc = document([layer("A", g.uid), layer("B", h.uid)], g, h)
    before = snapshot(doc)
    assert commands.set_group_field(doc, g.uid, "opacity", 0.75)
    middle = snapshot(doc)
    first = doc.history.undo_items()[-1]
    args = {"same": (g.uid, "opacity", 0.4), "other-group": (h.uid, "opacity", 0.4),
            "other-field": (g.uid, "blend_mode", BlendMode.NORMAL)}[gesture]
    assert commands.set_group_field(doc, *args, merge_into=first)
    if gesture == "same":
        roundtrip(doc, before, ParametricItem)
    else:
        roundtrip(doc, middle, ParametricItem, count=2)
        doc.history.undo(doc)
        doc.history.undo(doc)
        assert_snapshot(doc, before)


def test_a_save_mid_group_drag_preserves_the_clean_undo_boundary():
    g = group("G")
    doc = document([layer("A", g.uid)], g)
    commands.set_group_field(doc, g.uid, "opacity", 0.5)
    doc.history.mark_clean()
    saved = snapshot(doc)
    first = doc.history.undo_items()[-1]
    commands.set_group_field(doc, g.uid, "opacity", 1.0, merge_into=first)
    assert not doc.history.is_clean and len(doc.history.undo_items()) == 2
    doc.history.undo(doc)
    assert doc.history.is_clean
    assert_snapshot(doc, saved)


def test_group_opacity_drag_cannot_continue_after_undo():
    g = group("G")
    doc = document([layer("A", g.uid)], g)
    history = doc.history
    commands.set_group_field(doc, g.uid, "opacity", 0.5)
    drag = history.undo_items()[-1]
    faded = snapshot(doc)
    commands.set_group_field(doc, g.uid, "name", "Saved name")
    history.mark_clean()
    history.undo(doc)
    assert history.can_redo and not history.is_clean
    assert_snapshot(doc, faded)

    assert commands.set_group_field(doc, g.uid, "opacity", 1, merge_into=drag)
    assert not history.can_redo
    assert len(history.undo_items()) == 2 and history.undo_items()[0] is drag
    assert history.permanently_dirty and not history.is_clean
    unfaded = snapshot(doc)
    history.undo(doc)
    assert_snapshot(doc, faded)
    assert not history.is_clean
    history.redo(doc)
    assert_snapshot(doc, unfaded)
    assert not history.is_clean


def test_opacity_returning_to_start_still_allows_undo_of_group_creation():
    a = layer("A")
    doc = document([a])
    before = snapshot(doc)
    commands.group_layers(doc, nodes(a))
    uid = doc.active_group
    original = doc.layer_groups
    commands.set_group_field(doc, uid, "opacity", 0.5)
    drag = doc.history.undo_items()[-1]
    commands.set_group_field(doc, uid, "opacity", 1, merge_into=drag)
    assert doc.layer_groups is original
    roundtrip(doc, before)


def palette():
    return Palette(np.array([[40, 80, 120, 255], [0, 0, 0, 0]], dtype=np.uint8), trns_length=2)


@pytest.mark.parametrize(
    "op", ["add", "add-explicit", "add-many", "put", "put-above", "put-below", "duplicate"]
)
def test_indexed_insertions_inside_group_are_structural_and_use_anchor(op):
    g = group("G")
    a, b = [Layer(np.array([[0]], dtype=np.uint8), n, group_uid=g.uid) for n in "AB"]
    doc = Document(Size(1, 1), PixelKind.INDEX8, [a, b], palette=palette(), layer_groups=(g,))
    before = snapshot(doc)
    blank = doc.blank_layer("New")
    if op == "add":
        commands.add_layer(doc, blank)
    elif op == "add-explicit":
        commands.add_layer(doc, blank, 1)
    elif op == "add-many":
        commands.add_layers(doc, [blank, doc.blank_layer("Also New")])
    elif op == "duplicate":
        commands.duplicate_layer(doc, 0)
    else:
        kwargs = {"put": {}, "put-above": {"above": "A"}, "put-below": {"below": "B"}}[op]
        assert commands.put_layer(doc, blank.name, blank.pixels, **kwargs) == "added"
    doc.validate()
    new = doc.layers[1:-1]
    assert len(new) == (2 if op == "add-many" else 1)
    assert all(each.group_uid == g.uid for each in new)
    assert all(each.pixels.item() == (0 if op == "duplicate" else 1) for each in new)
    assert save_flatten(doc).item() == 0
    roundtrip(doc, before, StructuralItem)


def test_add_above_active_group_inserts_at_top_without_joining_its_nested_group():
    g = group("G")
    h = group("H", g.uid)
    a, b, c = layer("A", g.uid), layer("B", h.uid), layer("C")
    doc = document([a, b, c], g, h, active=1, selected=g.uid)
    new = doc.blank_layer()
    assert commands.add_layer(doc, new) == 2
    assert doc.layers == [a, b, new, c] and new.group_uid == g.uid and doc.active_group is None
    doc.validate()
    doc.history.undo(doc)
    assert doc.layers == [a, b, c] and doc.active_group is None
    doc.history.redo(doc)
    assert doc.layers == [a, b, new, c] and doc.active_group is None
    doc.validate()


def test_put_below_a_group_bottom_uses_the_layer_above_the_slot_as_anchor():
    g = group("G")
    a, b = layer("A"), layer("B", g.uid)
    doc = document([a, b], g)
    before = snapshot(doc)
    assert commands.put_layer(doc, "New", doc.blank_layer().pixels, below="B") == "added"
    assert doc.layers[1].group_uid == g.uid and doc.active_layer is a
    roundtrip(doc, before, StructuralItem)


@pytest.mark.parametrize("field, value", [("opacity", 0.5), ("blend_mode", BlendMode.NORMAL)])
def test_indexed_group_field_refusal_does_not_touch_the_document(field, value):
    g = group("G")
    a = Layer(np.array([[0]], dtype=np.uint8), "A", group_uid=g.uid)
    doc = Document(Size(1, 1), PixelKind.INDEX8, [a], palette=palette(), layer_groups=(g,))
    before = snapshot(doc)
    with pytest.raises(ValueError, match="must be Pass Through at opacity 1"):
        commands.set_group_field(doc, g.uid, field, value)
    assert_snapshot(doc, before)
    assert doc.revision == 0 and not doc.history.can_undo


def test_bad_batch_insert_does_not_change_the_document_or_incoming_layers():
    g = group("G")
    doc = document([layer("A", g.uid)], g)
    a = doc.blank_layer()
    b = Layer(np.zeros((2, 2, 4), dtype=np.uint8))
    before = snapshot(doc)
    with pytest.raises(ValueError, match="document is 1x1"):
        commands.add_layers(doc, [a, b])
    assert a.group_uid is b.group_uid is None
    assert_snapshot(doc, before)
    assert doc.revision == 0 and not doc.history.can_undo


@pytest.mark.parametrize("field, value", [("opacity", 0.5), ("blend_mode", BlendMode.NORMAL)])
@pytest.mark.parametrize("strategy", list(convert.MatchStrategy))
def test_conversion_refuses_nonplain_group_by_name_without_swapping(field, value, strategy):
    g = group("Glow", visible=False, **{field: value})
    doc = document([layer("A", g.uid, rgba=(40, 80, 120, 255))], g)
    before = snapshot(doc)
    with pytest.raises(convert.GroupBlendRefused) as caught:
        commands.convert_to_indexed(doc, palette(), strategy=strategy)
    assert str(caught.value) == (
        'Layer group "Glow" has its own opacity or blend mode, which an indexed image cannot '
        'keep.'
    )
    assert_snapshot(doc, before)
    assert doc.revision == 0 and not doc.history.can_undo


def test_conversion_keeps_plain_group_memberships_in_both_kinds():
    g = group("G", visible=False, locked=True)
    doc = document([layer("A", g.uid, rgba=(40, 80, 120, 255))], g)
    before = snapshot(doc)
    assert commands.convert_to_indexed(doc, palette()) == ()
    assert (doc.kind, doc.layers[0].group_uid, doc.layers[0].pixels.item()) == (
        PixelKind.INDEX8,
        g.uid,
        0,
    )
    roundtrip(doc, before, StructuralItem)
    indexed = snapshot(doc)
    commands.convert_to_rgba(doc)
    assert doc.layers[0].group_uid == g.uid
    roundtrip(doc, indexed, StructuralItem, count=2)


@pytest.mark.parametrize("singleton", [False, True])
def test_flatten_bakes_group_picture_and_replays_the_tree(singleton):
    g = group("Fade", opacity=0.5)
    a, b = layer("A", g.uid), layer("B", g.uid, rgba=(115, 34, 22, 125))
    layers = [a] if singleton else [a, b]
    doc = document(layers, g, active=len(layers) - 1, selected=g.uid)
    before = snapshot(doc)
    pixels = save_flatten(doc).tobytes()
    result = commands.flatten_image(doc)
    assert doc.layers == [result] and doc.layer_groups == () and result.group_uid is None
    assert result.pixels.tobytes() == pixels and doc.active_group is None
    assert roundtrip(doc, before).nbytes == sum(each.pixels.nbytes for each in before[0])
