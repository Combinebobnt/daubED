"""The undo tiers, the recorded commands, and the capped stack.

Two things this file is deliberately built around:

**Uid resolution, not index resolution.** An index-based implementation passes
every test that does not reorder the stack between recording an item and
undoing it, which is most of them, and none of the obvious ones. So the
reorder-in-between case is tested for every tier that resolves a target, and
the positive control at the end shows that reverting to indices makes it fail.

**Coverage as an assertion rather than a spot check.** `Document`'s mutating
methods are discovered from its source and each one is required to have a
recorded command that round-trips it. That is what stops a seventh mutator
being added later and quietly shipping unreversible next to Save.
"""

from __future__ import annotations

import dataclasses
import inspect
import re

import numpy as np
import pytest

from daubed.core import document as document_module
from daubed.core import geom_ops, palette_sort
from daubed.core.color_profile import ColorProfile
from daubed.core.document import Document, SourceInfo, save_flatten
from daubed.core.geometry import Point, Rect, Size
from daubed.core.history import commands
from daubed.core.history.group import GroupItem
from daubed.core.history.item import (
    FieldDamage,
    HistoryError,
    HistoryItem,
    StructuralDamage,
)
from daubed.core.history.parametric import LayerTransformItem, ParametricItem
from daubed.core.history.pixel_diff import PixelDiffItem
from daubed.core.history.scratch import (
    CLONE_THRESHOLD_BYTES,
    CloneScratch,
    TileScratch,
    open_scratch,
)
from daubed.core.history.snapshot import MultiSnapshotItem, SnapshotItem
from daubed.core.history.stack import MAX_BYTES, MAX_ITEMS, HistoryStack
from daubed.core.history.structural import DocumentScalars, StructuralItem
from daubed.core.layer import BlendMode, FrameInfo, Layer, PixelKind
from daubed.core.layer_transform import LayerTransform, TransformKind
from daubed.core.palette import Palette
from daubed.core.selection import Selection, pack_mask

SIZE = Size(6, 4)


def make_palette(n: int = 8) -> Palette:
    rng = np.random.default_rng(1234)
    entries = rng.integers(0, 256, size=(n, 4), dtype=np.uint8)
    entries[:, 3] = 255
    entries[0, 3] = 0
    return Palette(entries=entries, trns_length=n)


def make_indexed_doc(layers: int = 2) -> Document:
    palette = make_palette()
    rng = np.random.default_rng(9)
    stack = [
        Layer(
            pixels=rng.integers(0, len(palette), size=(SIZE.h, SIZE.w), dtype=np.uint8),
            name=f"L{i}",
        )
        for i in range(layers)
    ]
    return Document(size=SIZE, kind=PixelKind.INDEX8, layers=stack, palette=palette)


def make_rgba_doc(layers: int = 2) -> Document:
    rng = np.random.default_rng(3)
    stack = [
        Layer(
            pixels=rng.integers(0, 256, size=(SIZE.h, SIZE.w, 4), dtype=np.uint8),
            name=f"L{i}",
        )
        for i in range(layers)
    ]
    return Document(size=SIZE, kind=PixelKind.RGBA8, layers=stack)


def snapshot_of(doc: Document):
    """Everything a round trip has to restore, in a comparable form."""
    return (
        [(layer.uid, layer.pixels.copy()) for layer in doc.layers],
        doc.active_index,
        doc.kind,
        doc.palette,
        doc.save_bit_depth,
    )


def assert_same_document(doc: Document, before) -> None:
    layers, active, kind, palette, depth = before
    assert [layer.uid for layer in doc.layers] == [uid for uid, _ in layers]
    for layer, (_, pixels) in zip(doc.layers, layers):
        np.testing.assert_array_equal(layer.pixels, pixels)
    assert doc.active_index == active
    assert doc.kind is kind
    assert doc.palette == palette
    assert doc.save_bit_depth == depth


# ----------------------------------------------------------------------
# Every mutating Document method, discovered rather than listed
# ----------------------------------------------------------------------

#: Methods that mutate the document but are not user edits, with the reason.
#: Anything else discovered below must have a recorded command.
NOT_USER_EDITS = {
    # Runs inside save(), promoting the bit depth to fit content the user
    # already created. Undoing it would write a file that cannot hold the
    # document, so it is a consequence of an edit rather than one itself.
    "sync_save_bit_depth",
}


def _discover_mutators() -> set[str]:
    """Public Document methods whose body calls `self.touch()`.

    Discovered from the source rather than listed, so a seventh mutator added
    later fails this file instead of shipping unreversible.
    """
    source = inspect.getsource(document_module.Document)
    found = set()
    for match in re.finditer(r"\n    def (\w+)\(", source):
        name = match.group(1)
        body = source[match.end() :]
        end = re.search(r"\n    def ", body)
        if end:
            body = body[: end.start()]
        if "self.touch()" in body and not name.startswith("_"):
            found.add(name)
    return found


#: name -> (does the edit and records it, description it should carry)
RECORDED = {
    "add_layer": (
        lambda doc: commands.add_layer(doc, doc.blank_layer(), 1),
        "Add Layer",
    ),
    "remove_layer": (lambda doc: commands.remove_layer(doc, 0), "Delete Layer"),
    "move_layer": (lambda doc: commands.move_layer(doc, 0, 1), "Reorder Layer"),
    "duplicate_layer": (
        lambda doc: commands.duplicate_layer(doc, 0),
        "Duplicate Layer",
    ),
    "merge_down": (lambda doc: commands.merge_down(doc, 1), "Merge Layer Down"),
    "flatten": (commands.flatten_image, "Flatten Image"),
    "set_layer_field": (
        lambda doc: commands.set_layer_field(doc, 0, "name", "renamed"),
        "Change name",
    ),
    "set_document_field": (
        lambda doc: commands.set_palette(
            doc, doc.palette.with_entry(1, (9, 9, 9, 255))
        ),
        "Recolour Palette",
    ),
    "transform_layer": (
        lambda doc: commands.transform_layer(
            doc, 0, LayerTransform(TransformKind.FLIP_H),
            description="Flip Layer Horizontal",
        ),
        "Flip Layer Horizontal",
    ),
}


def test_every_mutating_document_method_has_a_recorded_command():
    """The coverage assertion. Add, Duplicate and Delete first shipped under
    a "nothing reaches disk" safety net that Save removes, so this is the check
    that the net was actually replaced rather than merely removed."""
    discovered = _discover_mutators()
    assert discovered, "discovery found nothing: the regex has gone stale"
    assert discovered - NOT_USER_EDITS == set(RECORDED), (
        f"discovered {sorted(discovered)}, exempt {sorted(NOT_USER_EDITS)}, "
        f"recorded {sorted(RECORDED)}"
    )


@pytest.mark.parametrize("name", sorted(RECORDED))
def test_each_recorded_command_round_trips(name):
    """Undo restores byte-identical pixels and the same layer objects; redo
    puts the edit back. Both directions, because an item that implements them
    separately has two chances to disagree."""
    doc = make_indexed_doc(layers=3)
    edit, description = RECORDED[name]

    before = snapshot_of(doc)
    edit(doc)
    after = snapshot_of(doc)
    assert doc.history.can_undo, f"{name} recorded nothing"
    assert doc.history.undo_description == description

    doc.history.undo(doc)
    assert_same_document(doc, before)
    doc.validate()

    doc.history.redo(doc)
    assert_same_document(doc, after)
    doc.validate()


# ----------------------------------------------------------------------
# ParametricItem
# ----------------------------------------------------------------------


def test_a_parametric_item_stores_nothing():
    doc = make_rgba_doc()
    commands.set_layer_field(doc, 0, "opacity", 0.25)
    assert doc.history.undo_items()[0].nbytes == 0


def test_a_parametric_item_charges_for_a_value_that_carries_pixels():
    """The tier's "zero-storage" name describes the values it has held so far,
    not a guarantee. A raster selection mask is 3.1 MB on a 5000x5000 document,
    and an item reporting a flat zero would sit in the stack's 512 MiB budget
    rent-free, so the budget would stop meaning anything exactly when it
    started to matter."""
    doc = make_rgba_doc()
    mask = np.zeros((SIZE.h, SIZE.w), dtype=bool)
    mask[0, 0] = True
    commands.set_selection(doc, Selection(bounds=doc.rect, packed=pack_mask(mask)))
    # A row of six cells packs into one byte, so the charge is the row count.
    assert doc.history.undo_items()[0].nbytes == SIZE.h


def test_a_rectangular_selection_is_genuinely_free():
    """The other half of the same claim, and the reason the model stores a
    rectangle as a rectangle rather than rasterising it."""
    doc = make_rgba_doc()
    commands.set_selection(doc, Selection.all_of(doc.size))
    assert doc.history.undo_items()[0].nbytes == 0


# ----------------------------------------------------------------------
# LayerTransformItem: one layer flipped, turned or wrapped
# ----------------------------------------------------------------------

FLIP_H = LayerTransform(TransformKind.FLIP_H)


def test_a_layer_transform_item_stores_nothing_and_keeps_the_layer_object():
    """The point of the tier over a replacement layer: the same `Layer`, so
    its uid, its panel row and every older item for it keep resolving."""
    doc = make_rgba_doc()
    layer = doc.layers[1]
    commands.transform_layer(
        doc, 1, LayerTransform(TransformKind.FLIP_V), description="Flip Layer Vertical"
    )
    (item,) = doc.history.undo_items()
    assert isinstance(item, LayerTransformItem)
    assert item.nbytes == 0
    assert item.layer_uid == layer.uid
    assert doc.layers[1] is layer
    doc.history.undo(doc)
    assert doc.layers[1] is layer
    doc.history.redo(doc)
    assert doc.layers[1] is layer


def test_a_layer_transform_leaves_everything_but_its_layer_alone():
    """The size, sprite offset and selection are the image's, and stay put;
    so does every other layer, and which one is active."""
    doc = make_indexed_doc(layers=3)
    selection = Selection.from_rect(Rect(1, 1, 2, 2))
    doc.selection = selection
    doc.offsets = Point(3, 4)
    doc.active_index = 1
    before = [layer.pixels.copy() for layer in doc.layers]

    commands.transform_layer(
        doc, 1, LayerTransform(TransformKind.ROTATE_180), description="Rotate Layer 180"
    )
    for direction in ("forward", "undone", "redone"):
        expected_target = before[1] if direction == "undone" else np.rot90(before[1], 2)
        np.testing.assert_array_equal(doc.layers[1].pixels, expected_target)
        np.testing.assert_array_equal(doc.layers[0].pixels, before[0])
        np.testing.assert_array_equal(doc.layers[2].pixels, before[2])
        assert doc.selection == selection, direction
        assert doc.offsets == Point(3, 4), direction
        assert doc.size == SIZE, direction
        assert doc.active_index == 1, direction
        doc.validate()
        if direction == "forward":
            doc.history.undo(doc)
        elif direction == "undone":
            doc.history.redo(doc)


def test_a_layer_transform_claims_its_whole_layer_as_damage():
    doc = make_rgba_doc()
    commands.transform_layer(doc, 0, FLIP_H, description="Flip Layer Horizontal")
    (item,) = doc.history.undo_items()
    assert item.damage == (doc.layers[0].uid, Rect.from_size(SIZE))


def test_a_layer_transform_touches_its_layer_and_the_document():
    """The compositor, the layer thumbnails and Frame View all key on the
    layer's revision, so an edit that skipped the layer's touch would leave
    every one of them showing the unflipped layer."""
    doc = make_rgba_doc()
    layer, other = doc.layers
    revisions = (layer.revision, other.revision, doc.revision)
    commands.transform_layer(doc, 0, FLIP_H, description="Flip Layer Horizontal")
    assert layer.revision > revisions[0]
    assert other.revision == revisions[1]
    assert doc.revision > revisions[2]


def test_a_layer_transform_resolves_its_layer_after_a_reorder():
    doc = make_rgba_doc(layers=3)
    before = {layer.uid: layer.pixels.copy() for layer in doc.layers}
    commands.transform_layer(doc, 0, LayerTransform.roll(2, 1), description="Offset Layer")
    doc.move_layer(0, 2)

    doc.history.undo(doc)
    # Index 0 now holds a layer the roll never touched, so an index-based
    # undo would roll that one backwards instead.
    for layer in doc.layers:
        np.testing.assert_array_equal(layer.pixels, before[layer.uid])


def test_a_layer_transform_whose_layer_is_gone_raises():
    doc = make_rgba_doc(layers=2)
    commands.transform_layer(doc, 0, FLIP_H, description="Flip Layer Horizontal")
    doc.remove_layer(0)
    with pytest.raises(HistoryError, match="no layer with uid"):
        doc.history.undo(doc)


def test_a_snapshot_edit_then_a_flip_then_two_undos_restores_the_original():
    """LIFO is what keeps the older pixel record valid: by the time the
    snapshot replays, the flip has been undone and the layer is back in the
    orientation the snapshot recorded."""
    doc = make_indexed_doc(layers=1)
    layer = doc.layers[0]
    original = layer.pixels.copy()
    clone = layer.clone_content()
    layer.pixels[0, 0] = (int(original[0, 0]) + 1) % 8
    layer.touch()
    commands.record_snapshot(doc, clone, 0, description="Pencil")
    painted = layer.pixels.copy()
    commands.transform_layer(doc, 0, FLIP_H, description="Flip Layer Horizontal")

    doc.history.undo(doc)
    np.testing.assert_array_equal(layer.pixels, painted)
    doc.history.undo(doc)
    np.testing.assert_array_equal(layer.pixels, original)
    doc.history.redo(doc)
    doc.history.redo(doc)
    np.testing.assert_array_equal(layer.pixels, np.flip(painted, axis=1))


def test_a_roll_by_a_whole_canvas_records_nothing():
    doc = make_rgba_doc()
    before = doc.layers[0].pixels.copy()
    revision = doc.revision
    assert commands.transform_layer(
        doc, 0, LayerTransform.roll(SIZE.w, -SIZE.h), description="Offset Layer"
    ) is False
    assert not doc.history.can_undo
    assert doc.revision == revision
    np.testing.assert_array_equal(doc.layers[0].pixels, before)


def test_a_quarter_turn_of_a_non_square_layer_changes_and_records_nothing():
    doc = make_rgba_doc()
    before = doc.layers[0].pixels.copy()
    with pytest.raises(ValueError, match="square"):
        commands.transform_layer(
            doc, 0, LayerTransform(TransformKind.ROTATE_CW),
            description="Rotate Layer 90 Clockwise",
        )
    assert not doc.history.can_undo
    np.testing.assert_array_equal(doc.layers[0].pixels, before)


# ----------------------------------------------------------------------
# Selection, which reaches the document only through set_selection
# ----------------------------------------------------------------------


def test_a_new_document_has_no_selection():
    """None rather than everything: the two are different states, and the
    paint tools take a different path for each."""
    assert make_indexed_doc().selection is None


def test_setting_a_selection_round_trips_through_undo_and_redo():
    doc = make_indexed_doc()
    selection = Selection.from_rect(Rect(1, 1, 2, 2))

    assert commands.set_selection(doc, selection) is True
    assert doc.selection == selection

    doc.history.undo(doc)
    assert doc.selection is None

    doc.history.redo(doc)
    assert doc.selection == selection


def test_deselecting_is_recorded_and_reversible():
    doc = make_indexed_doc()
    commands.set_selection(doc, Selection.from_rect(Rect(1, 1, 2, 2)))
    assert commands.set_selection(doc, None, description="Deselect") is True

    assert doc.selection is None
    assert doc.history.undo_description == "Deselect"
    doc.history.undo(doc)
    assert doc.selection == Selection.from_rect(Rect(1, 1, 2, 2))


def test_selecting_the_same_region_twice_is_not_recorded():
    """Needs Selection's explicit __eq__ to be doing real work: with identity
    comparison this would push an undo step that does nothing when taken."""
    doc = make_indexed_doc()
    commands.set_selection(doc, Selection.from_rect(Rect(1, 1, 2, 2)))
    depth = len(doc.history.undo_items())

    assert commands.set_selection(doc, Selection.from_rect(Rect(1, 1, 2, 2))) is False
    assert len(doc.history.undo_items()) == depth


def test_deselecting_when_nothing_is_selected_is_not_recorded():
    doc = make_indexed_doc()
    assert commands.set_selection(doc, None) is False
    assert not doc.history.can_undo


def test_a_selection_escaping_the_document_fails_validation():
    """Every tool clamps, so this is a programming error, but one that would
    otherwise surface as an out-of-range index deep inside a paint loop."""
    doc = make_indexed_doc()
    doc.selection = Selection.from_rect(Rect(0, 0, SIZE.w + 1, SIZE.h))
    with pytest.raises(ValueError, match="escape the document"):
        doc.validate()


def test_a_selection_covering_exactly_the_document_validates():
    doc = make_indexed_doc()
    doc.selection = Selection.all_of(doc.size)
    doc.validate()


def _hard_and_feathered_over_the_document() -> tuple[Selection, Selection]:
    """Same bounds, same 50% shape, different coverage."""
    mask = np.ones((SIZE.h, SIZE.w), dtype=bool)
    mask[1:3, 2:4] = False
    coverage = np.where(mask, 220, 50).astype(np.uint8)
    hard = Selection.from_mask(Rect.from_size(SIZE), mask)
    feathered = Selection.from_coverage(Rect.from_size(SIZE), coverage)
    assert hard.bounds == feathered.bounds
    assert np.array_equal(hard.packed, feathered.packed)
    return hard, feathered


def test_a_feather_only_change_is_recorded_as_one_step():
    """A selection whose 50% shape did not move still changed, and without
    the coverage in `__eq__` it would reach neither the undo stack nor the
    canvas."""
    doc = make_rgba_doc()
    hard, feathered = _hard_and_feathered_over_the_document()
    commands.set_selection(doc, hard)
    depth = len(doc.history.undo_items())

    assert commands.set_selection(doc, feathered, description="Feather Selection") is True
    assert len(doc.history.undo_items()) == depth + 1
    assert doc.selection.coverage is not None

    doc.history.undo(doc)
    assert doc.selection.coverage is None
    assert doc.selection == hard


def test_a_feathered_selection_on_an_indexed_document_fails_validation():
    """Convert to Indexed is the only road there, and it must threshold."""
    doc = make_indexed_doc()
    _, feathered = _hard_and_feathered_over_the_document()
    commands.set_selection(doc, feathered)
    with pytest.raises(ValueError, match="feathered selection"):
        doc.validate()


def test_a_feathered_selection_on_a_truecolour_document_validates():
    doc = make_rgba_doc()
    _, feathered = _hard_and_feathered_over_the_document()
    commands.set_selection(doc, feathered)
    doc.validate()


def test_a_no_op_field_edit_is_not_recorded():
    """`Layer.set_field` returns False on a no-op for exactly this reason: an
    undo step that visibly does nothing is worse than no step."""
    doc = make_rgba_doc()
    assert commands.set_layer_field(doc, 0, "name", doc.layers[0].name) is False
    assert not doc.history.can_undo


def test_a_parametric_item_resolves_its_layer_after_a_reorder():
    doc = make_rgba_doc(layers=3)
    target_uid = doc.layers[0].uid
    commands.set_layer_field(doc, 0, "opacity", 0.25)
    doc.move_layer(0, 2)

    doc.history.undo(doc)
    restored = doc.layers[doc.layer_index_by_uid(target_uid)]
    assert restored.opacity == 1.0


def test_a_parametric_item_whose_layer_is_gone_raises():
    doc = make_rgba_doc(layers=2)
    commands.set_layer_field(doc, 0, "opacity", 0.25)
    doc.remove_layer(0)
    with pytest.raises(HistoryError, match="no layer with uid"):
        doc.history.undo(doc)


def test_a_palette_recolour_undoes_to_the_same_palette_object():
    """Not merely an equal palette. `Palette` is frozen, so the old reference
    is a complete record of the old state, and the point of the tier is that
    nothing had to be copied to get it."""
    doc = make_indexed_doc()
    original = doc.palette
    commands.set_palette(doc, doc.palette.with_entry(2, (1, 2, 3, 255)))
    assert doc.palette is not original

    doc.history.undo(doc)
    assert doc.palette is original


def test_a_palette_recolour_changes_every_pixel_using_that_index():
    """The answer to "how do I put new colours in a paletted image": the
    indices are untouched and no conversion happens."""
    doc = make_indexed_doc(layers=1)
    doc.layers[0].pixels[:] = 2
    indices_before = doc.layers[0].pixels.copy()

    commands.set_palette(doc, doc.palette.with_entry(2, (255, 0, 255, 255)))
    np.testing.assert_array_equal(doc.layers[0].pixels, indices_before)
    np.testing.assert_array_equal(doc.palette.entries[2], [255, 0, 255, 255])
    assert doc.kind is PixelKind.INDEX8


def test_a_parametric_item_refuses_a_document_field_it_does_not_own():
    doc = make_indexed_doc()
    item = ParametricItem(field="save_bit_depth", old=8, new=4)
    with pytest.raises(KeyError):
        item.apply(doc, forward=True)


def _ramp_palette(n: int, transparent: int) -> Palette:
    """`n` distinct entries with only `transparent` see-through. Not index 0:
    a fixture that is right only because 0 is transparent hides a whole bug."""
    entries = np.zeros((n, 4), dtype=np.uint8)
    entries[:, 0] = np.arange(n)
    entries[:, 1] = 255 - np.arange(n)
    entries[:, 3] = 255
    entries[transparent, 3] = 0
    return Palette(entries=entries, trns_length=transparent + 1)


def _document_at_depth(entries: int, depth: int) -> Document:
    """An indexed document saved at `depth`, its transparent entry the last
    one, which the background uses, so the largest index in use is too."""
    transparent = entries - 1
    pixels = np.full((SIZE.h, SIZE.w), transparent, dtype=np.uint8)
    pixels[0, : entries] = np.arange(entries)[: SIZE.w]
    doc = Document(
        size=SIZE,
        kind=PixelKind.INDEX8,
        layers=[Layer(pixels=pixels, name="L0")],
        palette=_ramp_palette(entries, transparent),
        save_bit_depth=depth,
    )
    doc.validate()
    return doc


#: (entries, depth) the document starts at, then a length that needs more bits.
GROWTHS = [((2, 1), 3, 2), ((4, 2), 5, 4), ((16, 4), 32, 8), ((16, 4), 256, 8)]


@pytest.mark.parametrize(("start", "grown", "promoted"), GROWTHS)
def test_a_longer_palette_promotes_the_save_depth_in_the_same_undo_step(
    start, grown, promoted
):
    """Attaching a palette too long for the save depth used to leave the depth
    alone until the next save: the document failed `validate()` in between,
    and the save's own promotion was unrecorded, so an undo put the short
    palette back on a file that stayed widened."""
    entries, depth = start
    doc = _document_at_depth(entries, depth)
    original = doc.palette
    longer = _ramp_palette(grown, entries - 1)

    assert commands.set_palette(doc, longer, description="Load Palette") is True
    assert doc.palette is longer
    assert doc.save_bit_depth == promoted
    doc.validate()
    assert len(doc.history.undo_items()) == 1
    assert doc.history.undo_description == "Load Palette"

    doc.history.undo(doc)
    assert doc.palette is original
    assert doc.save_bit_depth == depth
    doc.validate()

    doc.history.redo(doc)
    assert doc.palette is longer
    assert doc.save_bit_depth == promoted
    doc.validate()


def test_a_same_length_recolour_stays_a_parametric_item_and_keeps_the_depth():
    doc = _document_at_depth(16, 4)
    commands.set_palette(doc, doc.palette.with_entry(3, (1, 2, 3, 255)))
    assert isinstance(doc.history.undo_items()[-1], ParametricItem)
    assert doc.save_bit_depth == 4


def test_a_longer_palette_that_still_fits_the_depth_stays_parametric():
    """10 entries growing to 16 is still 4-bit: nothing to promote."""
    doc = _document_at_depth(10, 4)
    commands.set_palette(doc, _ramp_palette(16, 9))
    assert isinstance(doc.history.undo_items()[-1], ParametricItem)
    assert doc.save_bit_depth == 4


def test_import_layers_after_a_longer_palette_does_not_raise():
    """`add_layers` validates after recording, so a depth left stale by the
    palette used to raise there with the import already pushed."""
    doc = _document_at_depth(16, 4)
    commands.set_palette(doc, _ramp_palette(32, 15), description="Load Palette")
    commands.add_layers(doc, [doc.blank_layer()])
    assert len(doc.layers) == 2
    assert doc.history.undo_description == "Import Layers"


# ----------------------------------------------------------------------
# StructuralItem
# ----------------------------------------------------------------------


def test_delete_and_undo_restores_the_same_layer_object():
    """Not an equal layer. Every other item in the stack resolves by uid, so a
    reconstructed layer would leave them all unresolvable."""
    doc = make_indexed_doc(layers=2)
    doomed = doc.layers[0]
    commands.remove_layer(doc, 0)
    doc.history.undo(doc)
    assert doc.layers[0] is doomed


def test_merge_down_and_undo_restores_both_originals():
    doc = make_indexed_doc(layers=2)
    lower, upper = doc.layers[0], doc.layers[1]
    merged = commands.merge_down(doc, 1)
    assert doc.layers == [merged]

    doc.history.undo(doc)
    assert doc.layers[0] is lower
    assert doc.layers[1] is upper
    doc.validate()


def test_structural_damage_follows_the_direction_the_item_last_went():
    """Undo of Add Layer is a removal and redo an insertion: a direction-less
    claim would tell the compositor the wrong list change."""
    doc = make_indexed_doc(layers=2)
    blank = doc.blank_layer()
    commands.add_layer(doc, blank)
    item = doc.history.undo_items()[-1]
    assert item.damage == StructuralDamage(arrived=(blank,), left=())

    doc.history.undo(doc)
    assert item.damage == StructuralDamage(arrived=(), left=(blank,))
    doc.history.redo(doc)
    assert item.damage == StructuralDamage(arrived=(blank,), left=())


def test_a_move_names_its_layer_on_both_sides():
    doc = make_indexed_doc(layers=3)
    moved = doc.layers[0]
    commands.move_layer(doc, 0, 2)
    damage = doc.history.undo_items()[-1].damage
    assert damage == StructuralDamage(arrived=(moved,), left=(moved,))


def test_a_structural_item_with_scalars_claims_no_damage():
    """A conversion or a geometry edit moves the palette, kind or size too,
    which no list of layers describes."""
    doc = make_indexed_doc(layers=1)
    layer = doc.layers[0]
    scalars = DocumentScalars.of(doc)
    item = StructuralItem(
        removed=((0, layer),),
        inserted=((0, layer),),
        scalars_before=scalars,
        scalars_after=scalars,
    )
    assert item.damage is None


# ----------------------------------------------------------------------
# Flatten Image
# ----------------------------------------------------------------------

#: Deliberately not 0: every other indexed fixture puts it there, where a
#: zero-filled base is accidentally correct.
FLATTEN_TRANSPARENT = 5


def _flatten_indexed_doc() -> Document:
    """Four indexed layers with a hidden one mid-stack. Index 0 is an opaque
    colour here, and the upper layers use both it and the transparent index."""
    entries = make_palette(8).entries.copy()
    entries[:, 3] = 255
    entries[FLATTEN_TRANSPARENT, 3] = 0
    palette = Palette(entries=entries, trns_length=8)
    rng = np.random.default_rng(55)
    choices = [
        [1, 2, 3, 4, 6, 7],
        [0, 3, FLATTEN_TRANSPARENT, FLATTEN_TRANSPARENT],
        [6, 7],
        [0, 2, FLATTEN_TRANSPARENT, FLATTEN_TRANSPARENT, FLATTEN_TRANSPARENT],
    ]
    stack = [
        Layer(
            pixels=rng.choice(pick, size=(SIZE.h, SIZE.w)).astype(np.uint8),
            name=f"L{i}",
        )
        for i, pick in enumerate(choices)
    ]
    stack[2].visible = False
    return Document(size=SIZE, kind=PixelKind.INDEX8, layers=stack, palette=palette)


def _flatten_rgba_doc() -> Document:
    """Partial alpha, varied opacity, blend modes and a hidden layer: the
    stack where one pass and repeated Merge Down round differently."""
    doc = make_rgba_doc(layers=4)
    settings = [
        (1.0, BlendMode.NORMAL, True),
        (0.6, BlendMode.MULTIPLY, True),
        (0.8, BlendMode.OVERLAY, False),
        (0.35, BlendMode.SCREEN, True),
    ]
    for layer, (opacity, mode, visible) in zip(doc.layers, settings):
        layer.opacity = opacity
        layer.blend_mode = mode
        layer.visible = visible
    return doc


def _merge_down_repeatedly(doc: Document) -> np.ndarray:
    while len(doc.layers) > 1:
        doc.merge_down(1)
    return doc.layers[0].pixels


def test_flatten_equals_repeated_merge_down_on_an_indexed_stack():
    """Indexed compositing is topmost-opaque-wins with no rounding, so the two
    must agree exactly, hidden layer and off-zero transparent index included."""
    doc = _flatten_indexed_doc()
    expected = _merge_down_repeatedly(_flatten_indexed_doc())

    merged = commands.flatten_image(doc)
    np.testing.assert_array_equal(merged.pixels, expected)
    doc.validate()


def test_flatten_equals_the_one_pass_composite_on_a_truecolour_stack():
    """What was on screen, exactly: the same function display and save use."""
    doc = _flatten_rgba_doc()
    on_screen = save_flatten(doc).copy()

    merged = commands.flatten_image(doc)
    np.testing.assert_array_equal(merged.pixels, on_screen)
    doc.validate()


def test_the_truecolour_flatten_fixture_tells_the_two_definitions_apart():
    """Without this, the test above would pass for an implementation that
    repeated Merge Down, which rounds each pair to 8 bits."""
    one_pass = save_flatten(_flatten_rgba_doc())
    repeated = _merge_down_repeatedly(_flatten_rgba_doc())
    assert not np.array_equal(one_pass, repeated)


def test_flatten_leaves_one_plain_layer_named_and_locked_like_the_bottom():
    doc = _flatten_rgba_doc()
    doc.layers[0].name = "Background"
    doc.layers[0].locked = True
    doc.active_index = 3

    merged = commands.flatten_image(doc)
    assert doc.layers == [merged]
    assert doc.active_index == 0
    assert merged.name == "Background"
    assert merged.locked is True
    assert merged.visible is True
    assert merged.opacity == 1.0
    assert merged.blend_mode is BlendMode.NORMAL


def _stack_state(doc: Document):
    return [
        (
            layer.uid,
            layer.name,
            layer.visible,
            layer.locked,
            layer.opacity,
            layer.blend_mode,
            layer.pixels.copy(),
        )
        for layer in doc.layers
    ]


def _assert_same_stack(doc: Document, before) -> None:
    after = _stack_state(doc)
    assert len(after) == len(before)
    for now, then in zip(after, before):
        assert now[:6] == then[:6]
        np.testing.assert_array_equal(now[6], then[6])


@pytest.mark.parametrize("make", [_flatten_indexed_doc, _flatten_rgba_doc])
def test_undoing_a_flatten_restores_the_exact_stack(make):
    doc = make()
    doc.active_index = 2
    before = _stack_state(doc)

    commands.flatten_image(doc)
    assert doc.history.undo_description == "Flatten Image"
    doc.history.undo(doc)
    _assert_same_stack(doc, before)
    assert doc.active_index == 2

    doc.history.redo(doc)
    assert len(doc.layers) == 1
    doc.history.undo(doc)
    _assert_same_stack(doc, before)


def test_flattening_a_single_layer_document_is_refused_and_records_nothing():
    doc = make_rgba_doc(layers=1)
    with pytest.raises(ValueError, match="nothing to flatten"):
        commands.flatten_image(doc)
    assert not doc.history.can_undo
    assert len(doc.layers) == 1


def test_a_structural_item_that_describes_no_edit_is_refused():
    with pytest.raises(ValueError, match="describes no edit"):
        StructuralItem()


def test_a_structural_item_with_only_one_side_of_the_scalars_is_refused():
    """With no layer moving, a missing side would make one direction a no-op:
    an item with no `scalars_before` would undo to nothing at all."""
    scalars = DocumentScalars.of(make_indexed_doc())
    with pytest.raises(ValueError, match="describes no edit"):
        StructuralItem(scalars_after=scalars)
    with pytest.raises(ValueError, match="describes no edit"):
        StructuralItem(scalars_before=scalars)


def test_a_scalars_only_structural_item_applies_and_undoes():
    """No layer leaves or arrives: only the document scalars move, and the
    same layer objects stay put in both directions."""
    doc = make_indexed_doc(layers=2)
    doc.save_bit_depth = 4
    doc.validate()
    layers_before = list(doc.layers)
    before = DocumentScalars.of(doc)
    longer = make_palette(20)
    item = StructuralItem(
        scalars_before=before,
        scalars_after=dataclasses.replace(before, palette=longer, save_bit_depth=8),
        description="Load Palette",
    )

    item.apply(doc, forward=True)
    assert doc.palette is longer
    assert doc.save_bit_depth == 8
    assert all(a is b for a, b in zip(doc.layers, layers_before, strict=True))

    item.apply(doc, forward=False)
    assert doc.palette is before.palette
    assert doc.save_bit_depth == 4
    assert all(a is b for a, b in zip(doc.layers, layers_before, strict=True))
    # Only the held palette is charged: there are no pixels on either side.
    assert item.nbytes == longer.nbytes


def test_a_structural_item_refuses_to_remove_a_layer_it_did_not_record():
    """The divergence guard. Applying against a document the item was not
    recorded from must raise rather than delete whatever happens to be at that
    index."""
    doc = make_indexed_doc(layers=2)
    item = StructuralItem(removed=((0, Layer(pixels=np.zeros((4, 6), np.uint8))),))
    with pytest.raises(HistoryError, match="not the one this item recorded"):
        item.apply(doc, forward=True)


def test_a_structural_item_costs_only_the_buffers_it_holds():
    doc = make_indexed_doc(layers=2)
    commands.remove_layer(doc, 0)
    item = doc.history.undo_items()[0]
    assert item.nbytes == SIZE.w * SIZE.h


def test_a_structural_item_reports_the_same_cost_in_both_directions():
    """Exactly one side is detached at a time (the removed layers before an
    undo, the inserted ones after it), so the figure is the larger of the two
    and does not depend on which way the item currently points. A cost summed
    over `removed` alone reports zero for an Add, whose inserted layer is the
    one the item will be holding as soon as it is undone."""
    doc = make_indexed_doc(layers=2)
    commands.add_layer(doc, doc.blank_layer(), 1)
    item = doc.history.undo_items()[0]
    assert item.nbytes == SIZE.w * SIZE.h

    doc.history.undo(doc)
    assert item.nbytes == SIZE.w * SIZE.h


def test_a_structural_item_charges_the_scalars_riding_with_it():
    """The correction the other two tiers already carry, one tier further on.

    **One number rules out both wrong implementations.** Charging nothing for
    the scalars reports the rgba side's 96 bytes; charging them as a flat sum
    on top of the pixel maximum reports 1,120. Only pairing each set of
    scalars with the side it was recorded from gives the figure below.

    A 256-entry palette is what makes the term visible at all: the default
    fixture's 8 entries are 32 bytes against pixel buffers that dwarf them, so
    a test built on it would pass with the scalars uncharged.
    """
    palette = make_palette(256)
    item = StructuralItem(
        removed=((0, Layer(pixels=np.zeros((SIZE.h, SIZE.w, 4), np.uint8))),),
        inserted=((0, Layer(pixels=np.zeros((SIZE.h, SIZE.w), np.uint8))),),
        scalars_before=DocumentScalars(
            kind=PixelKind.RGBA8,
            palette=None,
            save_bit_depth=8,
            size=SIZE,
            offsets=None,
            selection=None,
            source_ancillary=None,
        palette_order_since_load=None,
        indices_renumbered_since_load=False,
            resolution=None,
            color_profile=None,
        ),
        scalars_after=DocumentScalars(
            kind=PixelKind.INDEX8,
            palette=palette,
            save_bit_depth=8,
            size=SIZE,
            offsets=None,
            selection=None,
            source_ancillary=None,
        palette_order_since_load=None,
        indices_renumbered_since_load=False,
            resolution=None,
            color_profile=None,
        ),
    )
    assert palette.nbytes == 256 * 4
    # The indexed side is the smaller of the two by pixels and still wins,
    # which is the point: the palette rides with it.
    assert item.nbytes == SIZE.w * SIZE.h + palette.nbytes


def test_scalars_that_carry_no_buffer_are_free():
    """The positive control for the one above: without it, "the scalars are
    charged" could be true of a term that is never anything but zero. Kind and
    bit depth answer nothing, so a truecolour set costs nothing at all."""
    scalars = DocumentScalars(
        kind=PixelKind.RGBA8,
        palette=None,
        save_bit_depth=8,
        size=SIZE,
        offsets=None,
        selection=None,
        source_ancillary=None,
        palette_order_since_load=None,
        indices_renumbered_since_load=False,
        resolution=None,
        color_profile=None,
    )
    assert scalars.nbytes == 0
    assert (
        DocumentScalars(
            kind=PixelKind.INDEX8,
            palette=make_palette(16),
            save_bit_depth=4,
            size=SIZE,
            offsets=None,
            selection=None,
            source_ancillary=None,
        palette_order_since_load=None,
        indices_renumbered_since_load=False,
            resolution=None,
            color_profile=None,
        ).nbytes
        == 16 * 4
    )


def test_scalars_charge_a_selections_packed_mask():
    """`Selection` joined the tuple later; this is the check its
    `nbytes` accounting rests on, not an assumption. A bare rectangle
    selection is free (it carries no mask), and a genuinely rasterised one
    charges exactly its packed byte count, the same figure `Selection.nbytes`
    itself reports."""
    rect_only = DocumentScalars(
        kind=PixelKind.INDEX8,
        palette=None,
        save_bit_depth=8,
        size=SIZE,
        offsets=None,
        selection=Selection(bounds=Rect(0, 0, SIZE.w, SIZE.h)),
        source_ancillary=None,
        palette_order_since_load=None,
        indices_renumbered_since_load=False,
        resolution=None,
        color_profile=None,
    )
    assert rect_only.nbytes == 0

    mask = np.ones((SIZE.h, SIZE.w), dtype=bool)
    mask[0, 0] = False
    packed = pack_mask(mask)
    masked = DocumentScalars(
        kind=PixelKind.INDEX8,
        palette=None,
        save_bit_depth=8,
        size=SIZE,
        offsets=None,
        selection=Selection(bounds=Rect(0, 0, SIZE.w, SIZE.h), packed=packed),
        source_ancillary=None,
        palette_order_since_load=None,
        indices_renumbered_since_load=False,
        resolution=None,
        color_profile=None,
    )
    assert masked.selection.nbytes == packed.nbytes
    assert masked.nbytes == packed.nbytes


def test_replace_all_layers_swaps_kind_palette_and_depth_together():
    """A conversion in structural form. Undo must restore all three scalars and
    every buffer, or `validate()` fails on the way back."""
    doc = make_indexed_doc(layers=2)
    doc.save_bit_depth = 4
    before = snapshot_of(doc)

    rgba_layers = [
        Layer(pixels=doc.palette.lut_straight[layer.pixels], name=layer.name)
        for layer in doc.layers
    ]
    commands.replace_all_layers(
        doc,
        rgba_layers,
        dataclasses.replace(
            DocumentScalars.of(doc),
            kind=PixelKind.RGBA8,
            palette=None,
            save_bit_depth=8,
        ),
        description="Convert to Truecolour",
    )
    assert doc.kind is PixelKind.RGBA8
    assert doc.palette is None
    doc.validate()

    doc.history.undo(doc)
    assert_same_document(doc, before)
    doc.validate()


def test_replace_all_layers_rejects_a_mismatched_count():
    doc = make_indexed_doc(layers=2)
    with pytest.raises(ValueError, match="replacements for"):
        commands.replace_all_layers(
            doc, [doc.layers[0]], DocumentScalars.of(doc)
        )


# ----------------------------------------------------------------------
# reorder_palette
# ----------------------------------------------------------------------


def test_reorder_palette_moves_the_undo_depth_by_exactly_one():
    """One item, not a palette edit plus a snapshot per layer. Split in two,
    one Ctrl+Z would leave a document whose pixels name colours its palette no
    longer holds."""
    doc = make_indexed_doc(layers=3)
    order = palette_sort.sort_order(doc.palette, "hue")
    depth_before = len(doc.history.undo_items())

    warnings = commands.reorder_palette(doc, order)

    assert warnings
    assert len(doc.history.undo_items()) == depth_before + 1
    assert doc.history.undo_description == "Sort Palette"
    doc.validate()


def test_reorder_palette_undoes_and_redoes_the_palette_and_every_index_at_once():
    doc = make_indexed_doc(layers=3)
    before = snapshot_of(doc)

    commands.reorder_palette(doc, palette_sort.sort_order(doc.palette, "hue"))
    after = snapshot_of(doc)
    assert doc.palette != before[3]
    assert any(
        not np.array_equal(pixels, layer.pixels)
        for (_, pixels), layer in zip(before[0], doc.layers)
    )

    doc.history.undo(doc)
    assert_same_document(doc, before)
    doc.validate()

    doc.history.redo(doc)
    assert_same_document(doc, after)
    doc.validate()


def test_reorder_palette_carries_a_composed_order_that_undo_restores():
    """The save path's hint for remapping bKGD/hIST. It is a `DocumentScalars`
    field so that undo restores it by construction: a hint left describing two
    reorders after one of them was undone would have the next save remap
    against a palette the document no longer holds."""
    doc = make_indexed_doc()
    assert doc.palette_order_since_load is None

    first = palette_sort.sort_order(doc.palette, "hue")
    commands.reorder_palette(doc, first)
    assert doc.palette_order_since_load == tuple(int(i) for i in first)

    second = palette_sort.sort_order(doc.palette, "luminance")
    commands.reorder_palette(doc, second)
    composed = doc.palette_order_since_load
    assert composed == tuple(int(first[i]) for i in second)

    doc.history.undo(doc)
    assert doc.palette_order_since_load == tuple(int(i) for i in first)
    doc.history.redo(doc)
    assert doc.palette_order_since_load == composed


def test_reorder_palette_records_nothing_for_an_identity_order():
    doc = make_indexed_doc()
    palette_before = doc.palette

    assert commands.reorder_palette(doc, np.arange(len(doc.palette))) == ()

    assert not doc.history.can_undo
    assert doc.palette is palette_before


# ----------------------------------------------------------------------
# remap_palette
# ----------------------------------------------------------------------


def _remap_target(doc: Document) -> Palette:
    """`doc`'s palette reversed and nudged, so every entry moves somewhere."""
    rgb = doc.palette.entries[::-1, :3].astype(np.int16)
    entries = np.full((len(rgb), 4), 255, dtype=np.uint8)
    entries[:, :3] = np.clip(rgb + 1, 0, 255)
    return Palette(entries=entries)


def test_remap_palette_records_one_item_that_undoes_and_redoes_everything():
    from daubed.core import palette_remap

    doc = make_indexed_doc(layers=3)
    before = snapshot_of(doc)
    depth_before = len(doc.history.undo_items())
    prepared = palette_remap.remap(doc, _remap_target(doc))

    warnings = commands.remap_palette(doc, prepared)

    assert warnings == prepared.warnings
    assert len(doc.history.undo_items()) == depth_before + 1
    assert doc.history.undo_description == "Remap Palette"
    after = snapshot_of(doc)
    assert doc.palette != before[3]
    doc.validate()

    doc.history.undo(doc)
    assert_same_document(doc, before)
    doc.history.redo(doc)
    assert_same_document(doc, after)


def test_remap_palette_refuses_a_no_op_rather_than_recording_it():
    """`palette_remap.remap` answers `None` for "nothing to do", and a caller
    that passed it through would otherwise record nothing silently."""
    doc = make_indexed_doc()
    with pytest.raises(ValueError, match="nothing to record"):
        commands.remap_palette(doc, None)
    assert not doc.history.can_undo


# ----------------------------------------------------------------------
# DocumentScalars: size, offsets, selection, source_ancillary
# ----------------------------------------------------------------------


def test_document_scalars_of_and_apply_to_round_trip_the_new_fields():
    """`.of()` reads the four geometry-era fields off the document, and
    `.apply_to()` writes them back onto a different one. `source_ancillary`
    is the *tuple* off `source.ancillary`, not a stored `SourceInfo`
    reference, so this also checks it survives independently of the object
    it was read from."""
    doc = make_indexed_doc(layers=1)
    doc.offsets = Point(2, 1)
    doc.selection = Selection.from_rect(Rect(1, 1, 3, 2))
    doc.source = SourceInfo(
        color_type=3, bit_depth=8, ancillary=(("pHYs", b"phys"), ("tEXt", b"hi"))
    )
    scalars = DocumentScalars.of(doc)
    assert scalars.size == doc.size
    assert scalars.offsets == doc.offsets
    assert scalars.selection == doc.selection
    assert scalars.source_ancillary == doc.source.ancillary

    other = make_indexed_doc(layers=1)
    other.source = SourceInfo(color_type=3, bit_depth=8)
    scalars.apply_to(other)
    assert other.size == doc.size
    assert other.offsets == doc.offsets
    assert other.selection == doc.selection
    assert other.source.ancillary == doc.source.ancillary


def test_document_scalars_of_reads_none_ancillary_from_a_sourceless_document():
    """`blank_document` and the BMP codec both leave `source=None`; `.of()`
    must not raise reaching for `.ancillary` on it."""
    doc = make_indexed_doc(layers=1)
    assert doc.source is None
    assert DocumentScalars.of(doc).source_ancillary is None


def test_document_scalars_carry_the_colour_profile_both_ways():
    """The profile is the typed view over the colour chunks in
    `source_ancillary`, so a structural item has to restore the two together:
    an undo that put the chunks back without the field would leave the save
    path writing whatever the field says."""
    profile = ColorProfile(gamma=55555)
    doc = make_indexed_doc(layers=1)
    doc.color_profile = profile
    scalars = DocumentScalars.of(doc)
    assert scalars.color_profile is profile
    doc.color_profile = None
    scalars.apply_to(doc)
    assert doc.color_profile is profile


def test_scalars_charge_a_colour_profiles_bytes():
    """An ICC profile can run to megabytes, and an undo record holding one
    charges it like any other buffer it holds."""
    icc = bytes(5000)
    scalars = dataclasses.replace(
        DocumentScalars.of(make_indexed_doc(layers=1)),
        palette=None,
        color_profile=ColorProfile(icc=icc),
    )
    assert scalars.nbytes == len(icc)


def test_document_scalars_apply_to_leaves_a_sourceless_document_untouched():
    """The other half of the same rule: even a `source_ancillary` that is
    *not* None must not be written onto a document with no `source` to carry
    it. Nothing to assert changed; the check is that this does not raise."""
    scalars = DocumentScalars(
        kind=PixelKind.INDEX8,
        palette=None,
        save_bit_depth=8,
        size=SIZE,
        offsets=None,
        selection=None,
        source_ancillary=(("pHYs", b"phys"),),
        palette_order_since_load=None,
        indices_renumbered_since_load=False,
        resolution=None,
        color_profile=None,
    )
    doc = make_indexed_doc(layers=1)
    assert doc.source is None
    scalars.apply_to(doc)
    assert doc.source is None


# ----------------------------------------------------------------------
# apply_geometry
# ----------------------------------------------------------------------


def test_apply_geometry_swaps_size_offsets_selection_and_layers_as_one_step():
    """What a crop is, structurally: everything geometry touches moves in
    one undo item, not several the user would have to press through."""
    doc = make_indexed_doc(layers=2)
    doc.offsets = Point(2, 1)
    crop_rect = Rect(1, 1, 3, 2)
    doc.selection = Selection.from_rect(crop_rect)
    doc.validate()
    steps_before = len(doc.history.undo_items())

    geometry = geom_ops.cropped(doc, crop_rect)
    commands.apply_geometry(doc, geometry, description="Crop to Selection")

    assert doc.size == crop_rect.size
    assert doc.offsets == geometry.offsets
    assert doc.selection == geometry.selection
    assert len(doc.layers) == 2
    assert all(layer.size == crop_rect.size for layer in doc.layers)
    doc.validate()
    assert len(doc.history.undo_items()) == steps_before + 1


def test_apply_geometry_with_no_invalidates_keeps_ancillary_intact():
    """A crop only changes extent, not density, so the physical-size claim a
    `pHYs` chunk makes is still true afterward and nothing should drop it."""
    doc = make_indexed_doc(layers=1)
    doc.source = SourceInfo(
        color_type=3, bit_depth=8, ancillary=(("pHYs", b"phys"),)
    )
    crop_rect = Rect(1, 1, 3, 2)

    commands.apply_geometry(
        doc, geom_ops.cropped(doc, crop_rect), description="Crop to Selection"
    )
    assert doc.source.ancillary == (("pHYs", b"phys"),)


def test_apply_geometry_drops_phys_on_a_resize_when_asked():
    """A rescale changes how many pixels represent the image, so the
    physical-size claim `pHYs` makes no longer holds. The caller (the future
    Resize Image handler) says so through `invalidates`; undo brings the
    chunk back, since it is part of the same scalars bundle as everything
    else the step moved."""
    doc = make_indexed_doc(layers=1)
    doc.source = SourceInfo(
        color_type=3, bit_depth=8, ancillary=(("pHYs", b"phys"), ("tEXt", b"hi"))
    )

    geometry = geom_ops.scaled(doc, Size(SIZE.w * 2, SIZE.h * 2))
    commands.apply_geometry(
        doc, geometry, description="Resize Image", invalidates=("resize",)
    )
    assert doc.source.ancillary == (("tEXt", b"hi"),)

    doc.history.undo(doc)
    assert doc.source.ancillary == (("pHYs", b"phys"), ("tEXt", b"hi"))


def test_undo_after_crop_restores_size_selection_and_offsets():
    """The undo-round-trip control (plan control 6, amended form): crop then
    undo must bring back the size, the selection *and* the offsets, with
    `validate()` passing throughout.

    Size is asserted before calling `validate()` again, deliberately: the
    discriminating revert (`apply_to` skipping the `document.size` write)
    also makes a post-undo `validate()` raise on its own, since the restored
    layers are the original size against a document size that did not
    restore. That would still go red, but for the wrong assertion to point
    at, so the size check is checked directly and first.
    """
    doc = make_indexed_doc(layers=1)
    doc.offsets = Point(2, 1)
    crop_rect = Rect(1, 1, 3, 2)
    doc.selection = Selection.from_rect(crop_rect)
    doc.validate()
    original_size = doc.size
    original_offsets = doc.offsets
    original_selection = doc.selection

    commands.apply_geometry(
        doc, geom_ops.cropped(doc, crop_rect), description="Crop to Selection"
    )
    doc.validate()
    assert doc.size == crop_rect.size

    doc.history.undo(doc)
    assert doc.size == original_size
    assert doc.offsets == original_offsets
    assert doc.selection == original_selection
    doc.validate()


# ----------------------------------------------------------------------
# SnapshotItem
# ----------------------------------------------------------------------


def test_a_snapshot_round_trips_pixels_byte_for_byte():
    doc = make_indexed_doc(layers=1)
    before_pixels = doc.layers[0].pixels.copy()
    clone = doc.layers[0].clone_content()

    doc.layers[0].pixels[1, 1] = 7
    doc.layers[0].touch()
    after_pixels = doc.layers[0].pixels.copy()
    commands.record_snapshot(doc, clone, 0, description="Pencil")

    doc.history.undo(doc)
    np.testing.assert_array_equal(doc.layers[0].pixels, before_pixels)
    doc.history.redo(doc)
    np.testing.assert_array_equal(doc.layers[0].pixels, after_pixels)


def test_undoing_a_snapshot_bumps_the_layer_revision():
    """It must not restore the stored revision. The compositor's staleness
    fingerprint is `(uid, revision)`, so an undone layer that reads as
    unchanged leaves the pre-undo pixels on screen."""
    doc = make_indexed_doc(layers=1)
    clone = doc.layers[0].clone_content()
    doc.layers[0].pixels[0, 0] = 3
    doc.layers[0].touch()
    commands.record_snapshot(doc, clone, 0, description="Pencil")

    revision = doc.layers[0].revision
    doc.history.undo(doc)
    assert doc.layers[0].revision > revision


def test_a_snapshot_does_not_alias_the_stored_buffer():
    """Restoring must copy. Handing the stored array to the layer would let the
    next stroke paint into this item's record of the past."""
    doc = make_indexed_doc(layers=1)
    clone = doc.layers[0].clone_content()
    doc.layers[0].pixels[0, 0] = 3
    doc.layers[0].touch()
    commands.record_snapshot(doc, clone, 0, description="Pencil")

    doc.history.undo(doc)
    doc.layers[0].pixels[:] = 5
    doc.history.redo(doc)
    assert doc.layers[0].pixels[0, 0] == 3


def test_a_snapshot_resolves_its_layer_after_a_reorder():
    doc = make_indexed_doc(layers=3)
    uid = doc.layers[0].uid
    clone = doc.layers[0].clone_content()
    doc.layers[0].pixels[0, 0] = 3
    doc.layers[0].touch()
    commands.record_snapshot(doc, clone, 0, description="Pencil")

    doc.move_layer(0, 2)
    doc.history.undo(doc)
    restored = doc.layers[doc.layer_index_by_uid(uid)]
    np.testing.assert_array_equal(restored.pixels, clone.pixels)


def test_a_snapshot_reports_both_buffers_to_the_budget():
    doc = make_rgba_doc(layers=1)
    clone = doc.layers[0].clone_content()
    doc.layers[0].pixels[0, 0] = (1, 2, 3, 4)
    doc.layers[0].touch()
    commands.record_snapshot(doc, clone, 0, description="Pencil")
    assert doc.history.undo_items()[0].nbytes == SIZE.w * SIZE.h * 4 * 2


# ----------------------------------------------------------------------
# A snapshot carrying document scalars: one gesture, one undo press
# ----------------------------------------------------------------------


def test_pixels_and_a_selection_move_together_in_one_item():
    """**Two items would be two undo presses for one gesture**, and the second
    would appear to do nothing when taken: the defect `move_layer` already
    declines to create by refusing to record a no-op."""
    doc = make_indexed_doc(layers=1)
    commands.set_selection(doc, Selection.from_rect(Rect(0, 0, 2, 2)))
    clone = doc.layers[0].clone_content()
    doc.layers[0].pixels[0, 0] = 1
    doc.layers[0].touch()
    steps = len(doc.history.undo_items())

    commands.record_snapshot_and_selection(
        doc, clone, 0, Selection.from_rect(Rect(3, 3, 2, 2)), description="Move"
    )

    assert len(doc.history.undo_items()) == steps + 1
    assert doc.selection == Selection.from_rect(Rect(3, 3, 2, 2))

    doc.history.undo(doc)

    assert doc.layers[0].pixels[0, 0] == clone.pixels[0, 0]
    assert doc.selection == Selection.from_rect(Rect(0, 0, 2, 2))


def test_a_snapshot_can_carry_the_selection_going_to_none():
    """Which is what a Cut records, and why the command takes the selection as
    an argument rather than behind a "not given" sentinel."""
    doc = make_indexed_doc(layers=1)
    commands.set_selection(doc, Selection.from_rect(Rect(0, 0, 2, 2)))
    clone = doc.layers[0].clone_content()

    commands.record_snapshot_and_selection(doc, clone, 0, None, description="Cut")

    assert doc.selection is None
    doc.history.undo(doc)
    assert doc.selection == Selection.from_rect(Rect(0, 0, 2, 2))


def test_a_snapshots_scalars_are_charged_to_the_budget():
    """**The correction `ParametricItem.nbytes` already carries, one tier
    over.** A rectangle is free, but a raster mask is 3.1 MB on a 5000x5000
    document and this item holds two of them. An item reporting only its
    pixels would sit in the 512 MiB budget rent-free.
    """
    doc = make_indexed_doc(layers=1)
    mask = np.ones((SIZE.h, SIZE.w), dtype=bool)
    commands.set_selection(doc, Selection(bounds=doc.rect, packed=pack_mask(mask)))
    clone = doc.layers[0].clone_content()
    pixels_only = SIZE.w * SIZE.h * 2

    commands.record_snapshot_and_selection(
        doc,
        clone,
        0,
        Selection(bounds=doc.rect, packed=pack_mask(mask)),
        description="Move",
    )

    item = doc.history.undo_items()[-1]
    # One packed byte per row, for each of the two selections it holds.
    assert item.nbytes == pixels_only + SIZE.h * 2


def test_a_snapshot_refuses_a_scalar_the_document_cannot_set():
    """**Refused at record time, because `apply` cannot fail safely.** It
    restores the pixels and only then walks the scalars, and the stack has by
    then popped the item off one side without pushing it onto the other, so
    a rejected name leaves the layer rewritten, the scalar untouched, and
    neither an undo nor a redo available to get back. Measured, not feared.
    """
    doc = make_indexed_doc(layers=1)
    clone = doc.layers[0].clone_content()
    with pytest.raises(ValueError, match="not a settable document field"):
        SnapshotItem(
            layer_uid=doc.layers[0].uid,
            before=clone,
            after=clone,
            scalars=(("bogus", 1, 2),),
        )
    assert not doc.history.can_undo, "and nothing reached the stack"


def test_a_plain_snapshot_still_reports_only_its_pixels():
    """The positive control for the one above: without it, "the scalars are
    charged" could be true of a term that is always zero."""
    doc = make_indexed_doc(layers=1)
    clone = doc.layers[0].clone_content()
    commands.record_snapshot(doc, clone, 0, description="Pencil")
    assert doc.history.undo_items()[-1].nbytes == SIZE.w * SIZE.h * 2


# ----------------------------------------------------------------------
# MultiSnapshotItem: one edit across several layers, one undo press
# ----------------------------------------------------------------------


def _paint_every_layer(doc: Document, value: int):
    """Overwrite every layer and hand back the `(index, before)` pairs."""
    befores = [(i, layer.clone_content()) for i, layer in enumerate(doc.layers)]
    for layer in doc.layers:
        layer.pixels[:] = value
        layer.touch()
    return befores


def test_one_undo_press_restores_every_layer_of_a_multi_layer_edit():
    """The reason the item exists: an edit across N frames is one step. Recorded
    as a snapshot per layer, one press would restore only the last layer."""
    doc = make_indexed_doc(layers=3)
    originals = [layer.pixels.copy() for layer in doc.layers]
    steps = len(doc.history.undo_items())

    commands.record_snapshots(doc, _paint_every_layer(doc, 7), description="Jitter")

    assert len(doc.history.undo_items()) == steps + 1
    assert doc.history.undo_description == "Jitter"
    doc.history.undo(doc)
    for layer, original in zip(doc.layers, originals):
        np.testing.assert_array_equal(layer.pixels, original)
    assert not doc.history.can_undo


def test_redo_reapplies_every_layer_of_a_multi_layer_edit():
    doc = make_indexed_doc(layers=3)
    commands.record_snapshots(doc, _paint_every_layer(doc, 7), description="Jitter")

    doc.history.undo(doc)
    doc.history.redo(doc)
    for layer in doc.layers:
        assert (layer.pixels == 7).all()


def test_a_multi_layer_edit_keeps_every_layer_object_and_uid():
    """Why this is not `replace_all_layers`: the layers stay the same objects,
    so everything keyed on a layer's uid still finds it."""
    doc = make_indexed_doc(layers=3)
    objects = list(doc.layers)
    commands.record_snapshots(doc, _paint_every_layer(doc, 7), description="Jitter")
    doc.history.undo(doc)
    assert all(now is then for now, then in zip(doc.layers, objects))


def test_a_multi_layer_edit_restores_a_subset_and_leaves_the_rest_alone():
    doc = make_indexed_doc(layers=3)
    befores =[(0, doc.layers[0].clone_content()), (2, doc.layers[2].clone_content())]
    originals = {i: doc.layers[i].pixels.copy() for i, _ in befores}
    for i, _ in befores:
        doc.layers[i].pixels[:] = 7
        doc.layers[i].touch()

    commands.record_snapshots(doc, befores, description="Hue")
    doc.layers[1].pixels[:] = 3
    doc.history.undo(doc)

    for i, original in originals.items():
        np.testing.assert_array_equal(doc.layers[i].pixels, original)
    assert (doc.layers[1].pixels == 3).all()


def test_a_multi_layer_edit_resolves_its_layers_after_a_reorder():
    doc = make_indexed_doc(layers=3)
    originals = {layer.uid: layer.pixels.copy() for layer in doc.layers}
    commands.record_snapshots(doc, _paint_every_layer(doc, 7), description="Jitter")

    doc.move_layer(0, 2)
    doc.history.undo(doc)
    for layer in doc.layers:
        np.testing.assert_array_equal(layer.pixels, originals[layer.uid])


def test_a_multi_layer_edit_charges_every_layers_snapshot():
    doc = make_indexed_doc(layers=3)
    commands.record_snapshots(doc, _paint_every_layer(doc, 7), description="Jitter")
    assert doc.history.undo_items()[-1].nbytes == 3 * SIZE.w * SIZE.h * 2


def test_a_multi_layer_edit_of_no_layers_is_refused():
    doc = make_indexed_doc(layers=2)
    with pytest.raises(ValueError, match="at least one layer"):
        commands.record_snapshots(doc, [], description="Jitter")
    assert not doc.history.can_undo


def test_a_multi_layer_edit_naming_one_layer_twice_is_refused():
    """Each snapshot restores its whole layer, so the second would silently
    overwrite whatever the first put back."""
    doc = make_indexed_doc(layers=2)
    clone = doc.layers[0].clone_content()
    with pytest.raises(ValueError, match="each layer once"):
        commands.record_snapshots(doc, [(0, clone), (0, clone)], description="Jitter")
    assert not doc.history.can_undo


def test_a_multi_layer_edit_refuses_a_before_from_another_layer():
    doc = make_indexed_doc(layers=2)
    with pytest.raises(ValueError, match="that index holds uid"):
        commands.record_snapshots(
            doc, [(0, doc.layers[1].clone_content())], description="Jitter"
        )
    assert not doc.history.can_undo


def test_a_multi_layer_edit_whose_layer_is_gone_changes_nothing():
    """Every layer is resolved before any is rewritten, so a missing one leaves
    the others as they were rather than half-restored. The bottom layer goes
    because undo reaches it last, after the other two would already be back."""
    doc = make_indexed_doc(layers=3)
    commands.record_snapshots(doc, _paint_every_layer(doc, 7), description="Jitter")
    item = doc.history.undo_items()[-1]
    doc.remove_layer(0)

    with pytest.raises(HistoryError, match="no layer with uid"):
        item.apply(doc, forward=False)
    for layer in doc.layers:
        assert (layer.pixels == 7).all()


def test_a_multi_snapshot_item_refuses_no_snapshots_when_built_directly():
    with pytest.raises(ValueError, match="at least one layer"):
        MultiSnapshotItem(items=())


# ----------------------------------------------------------------------
# GroupItem and group_since: items already pushed, folded into one undo press
# ----------------------------------------------------------------------


class _Stub(HistoryItem):
    """An item that applies nothing, with a fixed cost and damage claim."""

    def __init__(self, nbytes: int = 0, damage=None) -> None:
        self._nbytes = nbytes
        self._damage = damage

    def apply(self, document, *, forward: bool) -> None:
        pass

    @property
    def nbytes(self) -> int:
        return self._nbytes

    @property
    def damage(self):
        return self._damage


def _stack_of(*items: HistoryItem, max_items: int = MAX_ITEMS) -> HistoryStack:
    stack = HistoryStack(max_items=max_items)
    for item in items:
        stack.push(item)
    return stack


# Control: reverted by applying the children oldest-first on undo too; this
# goes red, since undoing the add first leaves the paint no layer to restore.
def test_a_group_undoes_and_redoes_non_commuting_children_in_order():
    doc = make_indexed_doc(layers=2)
    before = snapshot_of(doc)
    added = Layer(pixels=np.zeros((SIZE.h, SIZE.w), dtype=np.uint8), name="New")
    commands.add_layer(doc, added)
    index = doc.layer_index_by_uid(added.uid)
    clone = doc.layers[index].clone_content()
    doc.layers[index].pixels[:] = 5
    doc.layers[index].touch()
    commands.record_snapshot(doc, clone, index, description="Paint")
    after = snapshot_of(doc)

    group = doc.history.group_since(None, "Both")

    assert doc.history.undo_items() == (group,)
    assert doc.history.undo_description == "Both"
    doc.history.undo(doc)
    assert_same_document(doc, before)
    doc.history.redo(doc)
    assert_same_document(doc, after)


def test_an_empty_group_is_refused():
    with pytest.raises(ValueError, match="at least one item"):
        GroupItem(items=())


def test_a_group_costs_the_sum_of_its_children():
    assert GroupItem((_Stub(3), _Stub(40))).nbytes == 43


def test_a_group_of_one_passes_its_childs_damage_through_and_more_claim_none():
    claim = (7, Rect(1, 1, 2, 2))
    assert GroupItem((_Stub(damage=claim),)).damage == claim
    assert GroupItem((_Stub(damage=claim), _Stub(damage=claim))).damage is None


def test_group_since_folds_only_what_sits_above_the_mark():
    a, b, c = _Stub(), _Stub(), _Stub()
    stack = _stack_of(a, b, c)

    group = stack.group_since(a, "G")

    assert stack.undo_items() == (a, group)
    assert group.items == (b, c)
    assert group.description == "G"


def test_group_since_no_mark_folds_the_whole_undo_list():
    a, b = _Stub(), _Stub()
    stack = _stack_of(a, b)
    group = stack.group_since(None, "G")
    assert stack.undo_items() == (group,)
    assert group.items == (a, b)


# Control: reverted so a mark missing from the stack folds nothing rather than
# everything; this goes red.
def test_group_since_an_evicted_mark_folds_everything_left():
    """On a full stack every push evicts the oldest item, so the mark itself
    can be gone by the time the fold runs."""
    a, b, c, d = _Stub(), _Stub(), _Stub(), _Stub()
    stack = _stack_of(a, b, max_items=2)
    stack.push(c)
    stack.push(d)
    assert b not in stack.undo_items()

    group = stack.group_since(b, "G")

    assert stack.undo_items() == (group,)
    assert group.items == (c, d)


def test_group_since_with_nothing_above_the_mark_leaves_the_stack_alone():
    a, b = _Stub(), _Stub()
    stack = _stack_of(a, b)
    assert stack.group_since(b, "G") is None
    assert stack.undo_items() == (a, b)


def test_a_clean_state_at_the_mark_is_reached_by_undoing_the_group():
    doc = make_indexed_doc()
    a = _Stub()
    doc.history.push(a)
    doc.history.mark_clean()
    doc.history.push(_Stub())
    doc.history.push(_Stub())

    doc.history.group_since(a, "G")

    assert not doc.history.is_clean
    doc.history.undo(doc)
    assert doc.history.is_clean


def test_a_clean_pointer_on_the_last_folded_item_moves_to_the_group():
    doc = make_indexed_doc()
    doc.history.push(_Stub())
    doc.history.push(_Stub())
    doc.history.mark_clean()

    doc.history.group_since(None, "G")

    assert doc.history.is_clean
    doc.history.undo(doc)
    assert not doc.history.is_clean
    doc.history.redo(doc)
    assert doc.history.is_clean


def test_a_clean_pointer_inside_the_folded_run_goes_permanently_dirty():
    """That state sat between two folded items, where no undo can stop now."""
    stack = _stack_of(_Stub())
    stack.mark_clean()
    stack.push(_Stub())

    stack.group_since(None, "G")

    assert stack.permanently_dirty
    assert not stack.is_clean


# ----------------------------------------------------------------------
# replace_top and drop_top: one continuous gesture recorded as one step
# ----------------------------------------------------------------------


def test_replace_top_swaps_only_the_top_item():
    first, second, replacement = _Stub(), _Stub(), _Stub()
    stack = _stack_of(first, second)
    assert stack.replace_top(replacement) is True
    assert stack.undo_items() == (first, replacement)


def test_drop_top_discards_the_top_and_leaves_redo_alone():
    first, second, undone = _Stub(), _Stub(), _Stub()
    stack = _stack_of(first, second, undone)
    stack.undo(make_indexed_doc())
    assert stack.drop_top() is True
    assert stack.undo_items() == (first,)
    assert stack.redo_items() == (undone,)


def test_replace_and_drop_refuse_an_empty_undo_list():
    stack = HistoryStack()
    assert stack.replace_top(_Stub()) is False
    assert stack.drop_top() is False
    assert stack.undo_items() == ()


def test_replace_and_drop_refuse_the_item_a_save_recorded():
    """A save landing mid-gesture names the top item as what the file holds;
    rewriting or dropping it would make `is_clean` lie."""
    saved = _Stub()
    stack = _stack_of(_Stub(), saved)
    stack.mark_clean()
    assert stack.replace_top(_Stub()) is False
    assert stack.drop_top() is False
    assert stack.undo_items()[-1] is saved
    assert stack.is_clean


def test_dropping_the_only_item_of_a_stack_clean_when_empty_is_clean_again():
    stack = HistoryStack()
    stack.mark_clean()
    stack.push(_Stub())
    assert not stack.is_clean
    assert stack.drop_top() is True
    assert stack.is_clean


def test_a_group_on_top_is_replaced_and_dropped_as_one_unit():
    base = _Stub()
    stack = _stack_of(base, _Stub(), _Stub())
    group = stack.group_since(base, "Macro")
    replacement = _Stub()
    assert stack.replace_top(replacement) is True
    assert stack.undo_items() == (base, replacement)

    stack = _stack_of(base, _Stub(), _Stub())
    stack.group_since(base, "Macro")
    assert stack.drop_top() is True
    assert stack.undo_items() == (base,)
    assert group.items  # untouched: the group was dropped whole, not unpacked


def test_a_saved_group_on_top_refuses_both():
    stack = _stack_of(_Stub(), _Stub())
    group = stack.group_since(None, "Macro")
    stack.mark_clean()
    assert stack.replace_top(_Stub()) is False
    assert stack.drop_top() is False
    assert stack.undo_items() == (group,)


def _drag_opacity(doc, values, gesture=None, index=0):
    """Record each value as one tick of a slider drag, merging as the Layers
    panel does, and return the item the drag last recorded."""
    for value in values:
        if commands.set_layer_field(
            doc, index, "opacity", value, description="Layer Opacity",
            merge_into=gesture,
        ):
            gesture = doc.history.undo_items()[-1]
    return gesture


def test_a_merged_drag_records_one_item_that_undoes_to_the_start():
    doc = make_rgba_doc(layers=1)
    commands.set_layer_field(doc, 0, "name", "Base")
    before = len(doc.history.undo_items())
    item = _drag_opacity(doc, [n / 100 for n in range(99, 79, -1)])

    assert len(doc.history.undo_items()) == before + 1
    assert (item.old, item.new) == (1.0, 0.8)
    doc.history.undo(doc)
    assert doc.layers[0].opacity == 1.0
    doc.history.redo(doc)
    assert doc.layers[0].opacity == 0.8


def test_a_merge_into_an_item_no_longer_on_top_pushes_instead():
    doc = make_rgba_doc(layers=1)
    item = _drag_opacity(doc, [0.5])
    commands.set_layer_field(doc, 0, "name", "Other")
    _drag_opacity(doc, [0.4], gesture=item)
    assert [i.field for i in doc.history.undo_items()] == ["opacity", "name", "opacity"]


def test_a_merge_into_another_field_or_layer_pushes_instead():
    doc = make_rgba_doc(layers=2)
    item = _drag_opacity(doc, [0.5], index=0)
    _drag_opacity(doc, [0.5], gesture=item, index=1)
    assert len(doc.history.undo_items()) == 2
    top = doc.history.undo_items()[-1]
    assert commands.set_layer_field(
        doc, 1, "visible", False, merge_into=top
    ) is True
    assert len(doc.history.undo_items()) == 3


@pytest.mark.parametrize(
    "name, value",
    [("opacity", 0.5), ("blend_mode", BlendMode.MULTIPLY), ("visible", False)],
)
def test_a_display_field_item_claims_field_damage_on_its_layer(name, value):
    doc = make_rgba_doc(layers=2)
    commands.set_layer_field(doc, 1, name, value)
    item = doc.history.undo_items()[-1]
    assert item.damage == FieldDamage(doc.layers[1].uid)
    assert GroupItem((item,)).damage == FieldDamage(doc.layers[1].uid)


# Control: reverted by dropping the `FieldsDamage` branch from `GroupItem.damage`;
# the three-layer group then claims None, red.
def test_a_group_of_display_fields_on_distinct_layers_claims_each_layer():
    """What a bulk visibility toggle or an Opacity tick over several layers
    records. A layer named twice, or any child claiming something else,
    claims nothing: each layer's acknowledgement is one field step."""
    from daubed.core.history import FieldsDamage

    doc = make_rgba_doc(layers=3)
    assert commands.set_layers_field(doc, [0, 1, 2], "visible", False)
    group = doc.history.undo_items()[-1]
    assert isinstance(group, GroupItem)
    assert group.damage == FieldsDamage(tuple(layer.uid for layer in doc.layers))

    twice = GroupItem((group.items[0], group.items[0], group.items[1]))
    assert twice.damage is None
    commands.set_layer_field(doc, 0, "name", "Renamed")
    mixed = GroupItem((group.items[1], doc.history.undo_items()[-1]))
    assert mixed.damage is None


@pytest.mark.parametrize(
    "name, value", [("name", "Other"), ("locked", True), ("frame", FrameInfo(90))]
)
def test_other_layer_fields_claim_no_damage(name, value):
    doc = make_rgba_doc(layers=1)
    commands.set_layer_field(doc, 0, name, value)
    assert doc.history.undo_items()[-1].damage is None


def test_a_save_mid_drag_is_not_rewritten_and_is_clean_stays_truthful():
    doc = make_rgba_doc(layers=1)
    gesture = _drag_opacity(doc, [0.9, 0.8])
    doc.history.mark_clean()
    gesture = _drag_opacity(doc, [0.7, 0.6], gesture=gesture)

    items = doc.history.undo_items()
    assert [(i.old, i.new) for i in items] == [(1.0, 0.8), (0.8, 0.6)]
    assert not doc.history.is_clean
    doc.history.undo(doc)
    assert doc.layers[0].opacity == 0.8
    assert doc.history.is_clean


# ----------------------------------------------------------------------
# set_selection(merge_into=): a re-tuned Wand click stays one step
# ----------------------------------------------------------------------


def _box(x: int, w: int = 2) -> Selection:
    """A fresh selection object each call, so equal-by-value is not identity."""
    return Selection.from_rect(Rect(x, 0, w, 2))


def test_a_selection_merge_replaces_the_top_and_keeps_its_old():
    doc = make_rgba_doc(layers=1)
    commands.set_selection(doc, _box(0))
    commands.set_selection(doc, _box(3))
    click = doc.history.undo_items()[-1]

    assert commands.set_selection(doc, _box(3, w=3), merge_into=click) is True
    items = doc.history.undo_items()
    assert len(items) == 2
    assert (items[-1].old, items[-1].new) == (_box(0), _box(3, w=3))
    doc.history.undo(doc)
    assert doc.selection == _box(0)


# Control: dropping the identity check replaced the rename instead; red.
def test_a_selection_merge_into_an_item_no_longer_on_top_pushes_instead():
    doc = make_rgba_doc(layers=1)
    commands.set_selection(doc, _box(0))
    click = doc.history.undo_items()[-1]
    commands.set_layer_field(doc, 0, "name", "Other")

    commands.set_selection(doc, _box(3), merge_into=click)
    assert [i.field for i in doc.history.undo_items()] == [
        "selection", "name", "selection"
    ]


def test_a_selection_merge_back_to_its_old_drops_the_item_and_is_clean_again():
    """Saved after the first select, then a click whose re-tune lands back
    on the saved selection: no step that does nothing, and the title is clean."""
    doc = make_rgba_doc(layers=1)
    commands.set_selection(doc, _box(0))
    doc.history.mark_clean()
    commands.set_selection(doc, _box(3))
    click = doc.history.undo_items()[-1]
    assert not doc.history.is_clean

    assert commands.set_selection(doc, _box(0), merge_into=click) is True
    assert len(doc.history.undo_items()) == 1
    assert doc.selection == _box(0)
    assert doc.history.is_clean


@pytest.mark.parametrize("retuned", [_box(3, w=3), None], ids=["replace", "drop"])
def test_a_selection_merge_refused_by_the_clean_pointer_pushes(retuned):
    """Saved straight after the click: the re-tune is a step of its own, so
    one undo gets back to what was saved and a second to before the click."""
    doc = make_rgba_doc(layers=1)
    commands.set_selection(doc, _box(3))
    click = doc.history.undo_items()[-1]
    doc.history.mark_clean()

    assert commands.set_selection(doc, retuned, merge_into=click) is True
    assert len(doc.history.undo_items()) == 2
    assert not doc.history.is_clean
    doc.history.undo(doc)
    assert doc.selection == _box(3)
    assert doc.history.is_clean
    doc.history.undo(doc)
    assert doc.selection is None


# ----------------------------------------------------------------------
# record_pixel_diff(merge_into=) and drop_item: a re-tuned Fill stays one step
# ----------------------------------------------------------------------


def test_can_replace_top_is_the_rule_replace_and_drop_share():
    stack = HistoryStack()
    assert stack.can_replace_top is False
    stack.push(_Stub())
    assert stack.can_replace_top is True
    stack.mark_clean()
    assert stack.can_replace_top is False
    stack.push(_Stub())
    assert stack.can_replace_top is True


def _paint_box(doc, rect: Rect, *, merge_into=None) -> PixelDiffItem:
    """Invert `rect` of layer 0 and record it as a fill records, its pre-edit
    values as `stored`; the item that ends up on top."""
    window = doc.layers[0].pixels[rect.slices()]
    stored = window.reshape(-1, 4).copy()
    window[...] = 255 - window
    commands.record_pixel_diff(
        doc, rect, None, stored, 0, description="Fill", merge_into=merge_into
    )
    return doc.history.undo_items()[-1]


def test_a_pixel_diff_merge_replaces_the_top_and_one_undo_restores_the_base():
    doc = make_rgba_doc(layers=1)
    commands.set_layer_field(doc, 0, "name", "Base")
    before = doc.layers[0].pixels.copy()
    item = _paint_box(doc, Rect(0, 0, 2, 2))

    doc.layers[0].pixels[...] = before  # the re-tune restores, then rewrites wider
    merged = _paint_box(doc, Rect(0, 0, 3, 2), merge_into=item)
    assert merged is not item
    assert len(doc.history.undo_items()) == 2
    doc.history.undo(doc)
    np.testing.assert_array_equal(doc.layers[0].pixels, before)


@pytest.mark.parametrize("refusal", ["not on top", "saved"])
def test_a_refused_pixel_diff_merge_raises_and_leaves_the_stack_alone(refusal):
    """A silent push would undo to the base the diff was measured against,
    not to the state below it, so the caller decides first and this refuses."""
    doc = make_rgba_doc(layers=1)
    item = _paint_box(doc, Rect(0, 0, 2, 2))
    if refusal == "saved":
        doc.history.mark_clean()
    else:
        commands.set_layer_field(doc, 0, "name", "Other")
    items = doc.history.undo_items()

    with pytest.raises(HistoryError):
        _paint_box(doc, Rect(0, 0, 3, 2), merge_into=item)
    assert doc.history.undo_items() == items
    assert doc.history.is_clean is (refusal == "saved")


def test_drop_item_drops_only_the_top_item():
    doc = make_rgba_doc(layers=1)
    item = _paint_box(doc, Rect(0, 0, 2, 2))
    commands.set_layer_field(doc, 0, "name", "Other")
    items = doc.history.undo_items()

    assert commands.drop_item(doc, item) is False
    assert doc.history.undo_items() == items
    assert commands.drop_item(doc, items[-1]) is True
    assert doc.history.undo_items() == (item,)


def _swap_doc(kind: str) -> Document:
    """16 wide, so a packed row can hold a whole 0xFF byte (a run mask's)."""
    size = Size(16, 4)
    rng = np.random.default_rng(31)
    shape = (size.h, size.w) if kind == "index8" else (size.h, size.w, 4)
    layer = Layer(pixels=rng.integers(0, 200, size=shape, dtype=np.uint8), name="L0")
    if kind == "index8":
        return Document(size=size, kind=PixelKind.INDEX8, layers=[layer], palette=make_palette())
    return Document(size=size, kind=PixelKind.RGBA8, layers=[layer])


#: The masks reaching each swap: None and runs take `_swap_bool`, a
#: checkerboard (every packed byte partial) takes `_swap_index`.
SWAP_MASKS = {
    "whole": None,
    "runs": np.array([[True] * 8 + [False] * 8] * 3),
    "checker": (np.indices((3, 16)).sum(axis=0) % 2).astype(bool),
}


# Control: making `_swap_bool` write the gathered pixels back into `stored`
# turns the whole and runs cases red; the same in `_swap_index`, checker.
@pytest.mark.parametrize("mask_name", sorted(SWAP_MASKS))
@pytest.mark.parametrize("kind", ["index8", "rgba8"])
def test_applying_a_pixel_diff_never_writes_into_the_stored_array_it_was_given(
    kind, mask_name
):
    """A re-tuned Fill shares its pre-fill values with its history item's
    `stored` rather than copying them, so `apply` must only ever reassign it."""
    from daubed.core.history.pixel_diff import _fragmented

    doc = _swap_doc(kind)
    mask = SWAP_MASKS[mask_name]
    bounds = Rect(0, 1, 16, 3)
    window = doc.layers[0].pixels[bounds.slices()]
    current = window.reshape((-1,) + window.shape[2:]) if mask is None else window[mask]
    stored = (current + 7).astype(np.uint8)  # differs from the layer everywhere
    pinned = stored.copy()
    packed = None if mask is None else pack_mask(mask)
    if packed is not None:
        assert _fragmented(packed) is (mask_name == "checker")

    item = PixelDiffItem(layer_uid=doc.layers[0].uid, bounds=bounds, packed=packed, stored=stored)
    item.apply(doc, forward=False)
    item.apply(doc, forward=True)
    item.apply(doc, forward=False)
    np.testing.assert_array_equal(stored, pinned)


# ----------------------------------------------------------------------
# Frame delay, a recorded layer scalar
# ----------------------------------------------------------------------


def test_a_frame_delay_edit_records_undoes_and_redoes():
    doc = make_indexed_doc(layers=2)
    assert commands.set_layer_field(doc, 1, "frame", FrameInfo(delay_ms=250)) is True
    assert doc.layers[1].frame == FrameInfo(delay_ms=250)

    doc.history.undo(doc)
    assert doc.layers[1].frame is None
    doc.history.redo(doc)
    assert doc.layers[1].frame == FrameInfo(delay_ms=250)


def test_setting_the_same_frame_delay_records_nothing():
    doc = make_indexed_doc(layers=1)
    commands.set_layer_field(doc, 0, "frame", FrameInfo(delay_ms=250))
    steps = len(doc.history.undo_items())
    assert commands.set_layer_field(doc, 0, "frame", FrameInfo(delay_ms=250)) is False
    assert len(doc.history.undo_items()) == steps


def test_a_frame_delay_edit_is_a_zero_storage_item():
    doc = make_indexed_doc(layers=1)
    commands.set_layer_field(doc, 0, "frame", FrameInfo(delay_ms=250))
    assert doc.history.undo_items()[-1].nbytes == 0


def test_a_delay_edit_and_a_later_stroke_undo_one_press_each():
    """Undoing the stroke keeps the delay, and the next press takes the delay
    back: each edit is its own item, whichever order they were made in."""
    doc = make_indexed_doc(layers=1)
    commands.set_layer_field(doc, 0, "frame", FrameInfo(delay_ms=250))
    clone = doc.layers[0].clone_content()
    doc.layers[0].pixels[0, 0] = 3
    doc.layers[0].touch()
    commands.record_snapshot(doc, clone, 0, description="Pencil")

    doc.history.undo(doc)
    np.testing.assert_array_equal(doc.layers[0].pixels, clone.pixels)
    assert doc.layers[0].frame == FrameInfo(delay_ms=250)
    doc.history.undo(doc)
    assert doc.layers[0].frame is None


# ----------------------------------------------------------------------
# Sprite offsets, which reach the document only through set_offsets
# ----------------------------------------------------------------------


def test_setting_the_offsets_records_a_reversible_step():
    doc = make_indexed_doc(layers=1)
    assert commands.set_offsets(doc, Point(-3, 12)) is True
    assert doc.offsets == Point(-3, 12)

    doc.history.undo(doc)
    assert doc.offsets is None, "a file that carried no offset carries none again"

    doc.history.redo(doc)
    assert doc.offsets == Point(-3, 12)


def test_setting_the_offsets_to_what_they_already_are_records_nothing():
    doc = make_indexed_doc(layers=1)
    commands.set_offsets(doc, Point(2, 2))
    steps = len(doc.history.undo_items())
    assert commands.set_offsets(doc, Point(2, 2)) is False
    assert len(doc.history.undo_items()) == steps


def test_an_offset_is_a_zero_storage_item():
    doc = make_indexed_doc(layers=1)
    commands.set_offsets(doc, Point(4, 4))
    assert doc.history.undo_items()[-1].nbytes == 0


# ----------------------------------------------------------------------
# Loop count, which reaches the document only through set_loop_count
# ----------------------------------------------------------------------


def test_setting_the_loop_count_records_a_reversible_step():
    doc = make_indexed_doc(layers=2)
    assert commands.set_loop_count(doc, 3) is True
    assert doc.loop_count == 3
    assert doc.history.undo_description == "Loop Count"

    doc.history.undo(doc)
    assert doc.loop_count is None, "a count never stated is unstated again, not 0"

    doc.history.redo(doc)
    assert doc.loop_count == 3


def test_setting_the_loop_count_to_what_it_already_is_records_nothing():
    doc = make_indexed_doc(layers=2)
    commands.set_loop_count(doc, 0)
    steps = len(doc.history.undo_items())
    assert commands.set_loop_count(doc, 0) is False
    assert len(doc.history.undo_items()) == steps


@pytest.mark.parametrize("count", [-1, 0x10000])
def test_a_loop_count_no_animated_format_can_hold_is_refused(count):
    doc = make_indexed_doc(layers=2)
    with pytest.raises(ValueError, match="outside 0 to 65535"):
        commands.set_loop_count(doc, count)
    assert doc.loop_count is None
    assert not doc.history.can_undo


def test_the_largest_loop_count_is_accepted():
    doc = make_indexed_doc(layers=2)
    assert commands.set_loop_count(doc, 0xFFFF) is True


def test_a_snapshot_of_the_wrong_shape_raises_rather_than_broadcasting():
    doc = make_indexed_doc(layers=1)
    stored = Layer(pixels=np.zeros((2, 2), np.uint8), uid=doc.layers[0].uid)
    item = SnapshotItem(layer_uid=doc.layers[0].uid, before=stored, after=stored)
    with pytest.raises(HistoryError, match="stored"):
        item.apply(doc, forward=False)


# ----------------------------------------------------------------------
# PixelDiffItem
# ----------------------------------------------------------------------


def _apply_pixel_diff(doc, index, bounds, mask, new_values, *, description="Edit"):
    """Write `new_values` into `bounds` (all of it, or only where `mask` is
    True) and push the `PixelDiffItem` recording it.

    There is no `commands.record_pixel_diff` yet, so this does by hand what
    such a helper would: read the pre-edit values, write the new ones, and
    build the item from what was read.
    """
    layer = doc.layers[index]
    window = layer.pixels[bounds.slices()]
    if mask is None:
        before = window.copy().reshape(new_values.shape)
        window[...] = new_values.reshape(window.shape)
        packed = None
    else:
        before = window[mask].copy()
        window[mask] = new_values
        packed = pack_mask(mask)
    layer.touch()
    item = PixelDiffItem(
        layer_uid=layer.uid,
        bounds=bounds,
        packed=packed,
        stored=before,
        description=description,
    )
    doc.history.push(item)
    return item


def test_a_pixel_diff_round_trips_pixels_byte_for_byte():
    doc = make_indexed_doc(layers=1)
    bounds = Rect(1, 1, 3, 2)
    before_pixels = doc.layers[0].pixels.copy()
    new_values = np.full(bounds.area, 9, dtype=np.uint8)
    _apply_pixel_diff(doc, 0, bounds, None, new_values, description="Pencil")
    after_pixels = doc.layers[0].pixels.copy()

    doc.history.undo(doc)
    np.testing.assert_array_equal(doc.layers[0].pixels, before_pixels)
    doc.history.redo(doc)
    np.testing.assert_array_equal(doc.layers[0].pixels, after_pixels)


def test_a_pixel_diff_round_trips_a_packed_mask_subset():
    """Only the masked cells move; everything else in `bounds` is untouched
    by either direction."""
    doc = make_indexed_doc(layers=1)
    bounds = Rect(0, 0, 4, 3)
    mask = np.zeros((bounds.h, bounds.w), dtype=bool)
    mask[0, :2] = True
    mask[2, 3] = True
    before_pixels = doc.layers[0].pixels.copy()
    new_values = np.full(int(mask.sum()), 6, dtype=np.uint8)
    _apply_pixel_diff(doc, 0, bounds, mask, new_values, description="Wand fill")
    after_pixels = doc.layers[0].pixels.copy()

    doc.history.undo(doc)
    np.testing.assert_array_equal(doc.layers[0].pixels, before_pixels)
    doc.history.redo(doc)
    np.testing.assert_array_equal(doc.layers[0].pixels, after_pixels)


def test_a_pixel_diff_round_trips_on_an_rgba_layer():
    doc = make_rgba_doc(layers=1)
    bounds = Rect(1, 0, 2, 2)
    before_pixels = doc.layers[0].pixels.copy()
    new_values = np.tile(np.array([1, 2, 3, 4], dtype=np.uint8), (bounds.area, 1))
    _apply_pixel_diff(doc, 0, bounds, None, new_values, description="Pencil")
    after_pixels = doc.layers[0].pixels.copy()

    doc.history.undo(doc)
    np.testing.assert_array_equal(doc.layers[0].pixels, before_pixels)
    doc.history.redo(doc)
    np.testing.assert_array_equal(doc.layers[0].pixels, after_pixels)


def test_a_pixel_diff_resolves_its_layer_after_a_reorder():
    doc = make_indexed_doc(layers=3)
    uid = doc.layers[0].uid
    bounds = Rect(0, 0, 2, 2)
    before_pixels = doc.layers[0].pixels[bounds.slices()].copy().reshape(-1)
    new_values = np.full(bounds.area, 9, dtype=np.uint8)
    _apply_pixel_diff(doc, 0, bounds, None, new_values)

    doc.move_layer(0, 2)
    doc.history.undo(doc)
    restored = doc.layers[doc.layer_index_by_uid(uid)]
    np.testing.assert_array_equal(
        restored.pixels[bounds.slices()].reshape(-1), before_pixels
    )


def test_a_pixel_diffs_metadata_is_left_untouched_across_undo_and_redo():
    """The one deliberate divergence from `SnapshotItem`: this tier restores
    pixels only. Whatever the layer's name, visibility and lock happen to be
    at undo time must still be that at redo time, not reverted to some
    earlier state the diff never recorded."""
    doc = make_indexed_doc(layers=1)
    bounds = Rect(0, 0, 2, 2)
    new_values = np.full(bounds.area, 5, dtype=np.uint8)
    _apply_pixel_diff(doc, 0, bounds, None, new_values, description="Pencil")

    layer = doc.layers[0]
    layer.name = "Renamed"
    layer.visible = False
    layer.locked = True

    doc.history.undo(doc)
    assert layer.name == "Renamed"
    assert layer.visible is False
    assert layer.locked is True

    doc.history.redo(doc)
    assert layer.name == "Renamed"
    assert layer.visible is False
    assert layer.locked is True


def test_a_pixel_diff_bumps_its_layers_revision_but_not_the_documents():
    """The layer's bump is what moves the compositor's fingerprint. A
    document bump on top would be one no acknowledgement can predict, so every
    undo of a stroke would recomposite the whole canvas; the forward stroke it
    reverses never bumped the document either."""
    doc = make_indexed_doc(layers=2)
    bounds = Rect(1, 1, 3, 2)
    item = _apply_pixel_diff(doc, 1, bounds, None, np.full(bounds.area, 9, np.uint8))
    layer = doc.layers[1]
    assert item.damage == (layer.uid, bounds)

    for step in (doc.history.undo, doc.history.redo, doc.history.undo):
        doc_revision, layer_revision = doc.revision, layer.revision
        step(doc)
        assert layer.revision > layer_revision
        assert doc.revision == doc_revision
        assert item.damage == (layer.uid, bounds)


def test_only_the_pixel_diff_tier_claims_pixel_damage():
    """Every other tier answers "unknown", which is the whole-canvas redraw,
    except the structural tier, which describes a list change rather than
    pixels and leaves the invisibility question to its caller."""
    doc = make_indexed_doc(layers=2)
    before = doc.layers[0].clone_content()
    doc.layers[0].pixels[0, 0] = 5
    doc.layers[0].touch()
    commands.record_snapshot(doc, before, 0, description="Pencil")
    assert commands.move_layer(doc, 0, 1)
    assert commands.set_palette(doc, doc.palette.with_entry(1, (1, 2, 3, 255)))

    items = doc.history.undo_items()
    assert [type(item) for item in items] == [
        SnapshotItem,
        StructuralItem,
        ParametricItem,
    ]
    assert items[0].damage is None
    assert isinstance(items[1].damage, StructuralDamage)
    assert items[2].damage is None


def test_a_pixel_diff_of_the_wrong_shape_raises_rather_than_writing():
    doc = make_indexed_doc(layers=1)
    bounds = Rect(0, 0, 2, 2)
    item = PixelDiffItem(
        layer_uid=doc.layers[0].uid,
        bounds=bounds,
        packed=None,
        stored=np.zeros(3, dtype=np.uint8),
    )
    with pytest.raises(HistoryError, match="stored"):
        item.apply(doc, forward=False)


def test_a_pixel_diff_outside_the_layer_raises():
    doc = make_indexed_doc(layers=1)
    bounds = Rect(SIZE.w - 1, SIZE.h - 1, 3, 3)
    item = PixelDiffItem(
        layer_uid=doc.layers[0].uid,
        bounds=bounds,
        packed=None,
        stored=np.zeros(bounds.area, dtype=np.uint8),
    )
    with pytest.raises(HistoryError, match="bounds"):
        item.apply(doc, forward=False)


def test_a_pixel_diff_refuses_two_applies_in_the_same_direction():
    """The direction latch. Unreachable through the stack, which always
    alternates undo and redo, but a future bug that called apply() twice
    the same way must raise rather than quietly corrupt `stored`."""
    doc = make_indexed_doc(layers=1)
    layer = doc.layers[0]
    bounds = Rect(0, 0, 2, 2)
    before = layer.pixels[bounds.slices()].copy().reshape(-1)
    layer.pixels[bounds.slices()] = 9
    layer.touch()
    item = PixelDiffItem(layer_uid=layer.uid, bounds=bounds, packed=None, stored=before)

    item.apply(doc, forward=False)
    with pytest.raises(HistoryError, match="direction"):
        item.apply(doc, forward=False)


def test_a_pixel_diff_without_a_mask_costs_only_its_stored_buffer():
    doc = make_indexed_doc(layers=1)
    bounds = Rect(0, 0, 3, 2)
    new_values = np.full(bounds.area, 1, dtype=np.uint8)
    item = _apply_pixel_diff(doc, 0, bounds, None, new_values)
    assert item.nbytes == bounds.area


def test_a_pixel_diff_with_a_mask_also_costs_the_packed_bytes():
    doc = make_indexed_doc(layers=1)
    bounds = Rect(0, 0, 4, 2)
    mask = np.zeros((bounds.h, bounds.w), dtype=bool)
    mask[0, :] = True
    new_values = np.full(int(mask.sum()), 3, dtype=np.uint8)
    item = _apply_pixel_diff(doc, 0, bounds, mask, new_values, description="Fill")
    # 4 stored bytes (the masked row) plus 1 packed byte per row, 2 rows.
    assert item.nbytes == 4 + 2


# ----------------------------------------------------------------------
# record_pixel_edit: choosing PixelDiffItem vs SnapshotItem
# ----------------------------------------------------------------------


def make_large_rgba_doc(w: int = 2048, h: int = 2048) -> Document:
    """A single-layer RGBA document comfortably above `CLONE_THRESHOLD_BYTES`,
    so `open_scratch()` returns a `TileScratch`."""
    rng = np.random.default_rng(11)
    layer = Layer(pixels=rng.integers(0, 256, size=(h, w, 4), dtype=np.uint8))
    assert layer.pixels.nbytes >= CLONE_THRESHOLD_BYTES
    return Document(size=Size(w, h), kind=PixelKind.RGBA8, layers=[layer])


def test_prefers_diff_tier_true_when_diff_much_smaller():
    assert commands._prefers_diff_tier(1000, 10) is True


def test_prefers_diff_tier_false_when_diff_much_larger():
    assert commands._prefers_diff_tier(1000, 2000) is False


def test_prefers_diff_tier_exact_tie_prefers_snapshot():
    """The gate is strict `<`: equal costs are not a diff win."""
    assert commands._prefers_diff_tier(1000, 1000) is False


def test_prefers_diff_tier_one_byte_under_the_tie_prefers_diff():
    assert commands._prefers_diff_tier(1000, 999) is True


def test_prefers_diff_tier_one_byte_over_the_tie_prefers_snapshot():
    assert commands._prefers_diff_tier(1000, 1001) is False


def test_a_small_tile_scratch_edit_records_a_pixel_diff():
    doc = make_large_rgba_doc()
    layer = doc.layers[0]
    scratch = open_scratch(layer)
    assert isinstance(scratch, TileScratch)

    rect = Rect(10, 10, 20, 20)
    scratch.note(rect)
    window = layer.pixels[rect.slices()]
    window[:] = (window.astype(np.int16) + 1) % 256
    layer.touch()

    commands.record_pixel_edit(doc, scratch, 0, description="Pencil")
    assert isinstance(doc.history.undo_items()[-1], PixelDiffItem)


def test_a_near_whole_layer_tile_scratch_edit_falls_back_to_a_snapshot():
    """The reconstruction path: `before` is rebuilt from a fresh
    `clone_content()` plus `scratch.restore()`, not from the live layer the
    scratch was opened against, so this also checks that the reconstruction
    is byte-correct rather than merely present."""
    doc = make_large_rgba_doc()
    layer = doc.layers[0]
    original_pixels = layer.pixels.copy()
    scratch = open_scratch(layer)
    assert isinstance(scratch, TileScratch)

    whole = Rect(0, 0, layer.size.w, layer.size.h)
    scratch.note(whole)
    layer.pixels[:] = (layer.pixels.astype(np.int16) + 1) % 256
    layer.touch()
    after_pixels = layer.pixels.copy()

    commands.record_pixel_edit(doc, scratch, 0, description="Wash")

    item = doc.history.undo_items()[-1]
    assert isinstance(item, SnapshotItem)
    np.testing.assert_array_equal(item.before.pixels, original_pixels)
    np.testing.assert_array_equal(item.after.pixels, after_pixels)

    doc.history.undo(doc)
    np.testing.assert_array_equal(doc.layers[0].pixels, original_pixels)
    doc.history.redo(doc)
    np.testing.assert_array_equal(doc.layers[0].pixels, after_pixels)


def test_a_clone_scratch_edit_always_records_a_snapshot():
    """Below the size gate, unconditionally a snapshot: `CloneScratch.note()`
    is a no-op, so the edit below bypasses it entirely and the whole layer,
    captured at `open_scratch()` time, is still the correct "before"."""
    doc = make_indexed_doc(layers=1)
    layer = doc.layers[0]
    before_pixels = layer.pixels.copy()
    scratch = open_scratch(layer)
    assert isinstance(scratch, CloneScratch)

    layer.pixels[0, 0] = (int(layer.pixels[0, 0]) + 1) % len(doc.palette)
    layer.touch()
    after_pixels = layer.pixels.copy()

    commands.record_pixel_edit(doc, scratch, 0, description="Pencil")

    item = doc.history.undo_items()[-1]
    assert isinstance(item, SnapshotItem)
    np.testing.assert_array_equal(item.before.pixels, before_pixels)
    np.testing.assert_array_equal(item.after.pixels, after_pixels)


def test_a_tile_scratch_with_nothing_actually_changed_records_nothing():
    doc = make_large_rgba_doc()
    layer = doc.layers[0]
    scratch = open_scratch(layer)
    assert isinstance(scratch, TileScratch)
    scratch.note(Rect(5, 5, 10, 10))

    steps = len(doc.history.undo_items())
    commands.record_pixel_edit(doc, scratch, 0, description="No-op")
    assert len(doc.history.undo_items()) == steps


# ----------------------------------------------------------------------
# HistoryStack: the cap, and the clean pointer
# ----------------------------------------------------------------------


def _parametric(n: int) -> ParametricItem:
    return ParametricItem(field="name", old=f"a{n}", new=f"b{n}", layer_uid=1)


class _Weighty(ParametricItem):
    """A parametric item that lies about its size, to drive the byte budget
    without allocating half a gigabyte."""

    @property
    def nbytes(self) -> int:
        return 100


def test_pushing_clears_the_redo_list():
    doc = make_rgba_doc()
    commands.set_layer_field(doc, 0, "opacity", 0.5)
    doc.history.undo(doc)
    assert doc.history.can_redo
    commands.set_layer_field(doc, 0, "name", "other")
    assert not doc.history.can_redo


def test_discard_redo_empties_redo_and_leaves_undo_and_the_document_alone():
    doc = make_rgba_doc()
    commands.set_layer_field(doc, 0, "opacity", 0.5)
    commands.set_layer_field(doc, 0, "name", "other")
    kept = doc.history.undo_items()[0]
    doc.history.undo(doc)
    assert doc.history.can_redo

    doc.history.discard_redo()

    assert doc.history.redo_items() == ()
    assert doc.history.undo_items() == (kept,)
    assert doc.layers[0].opacity == 0.5
    assert doc.layers[0].name != "other"


def test_discard_redo_holding_the_clean_state_is_permanently_dirty():
    """The same rule `push` applies: a clean state in the discarded redo list
    can never be reached again."""
    doc = make_rgba_doc()
    commands.set_layer_field(doc, 0, "opacity", 0.5)
    doc.history.mark_clean()
    doc.history.undo(doc)

    doc.history.discard_redo()

    assert doc.history.permanently_dirty
    assert not doc.history.is_clean


def test_discard_redo_keeps_a_clean_state_on_the_undo_list_clean():
    doc = make_rgba_doc()
    commands.set_layer_field(doc, 0, "opacity", 0.5)
    doc.history.mark_clean()
    commands.set_layer_field(doc, 0, "name", "other")
    doc.history.undo(doc)

    doc.history.discard_redo()

    assert doc.history.is_clean
    assert not doc.history.permanently_dirty


def test_the_item_cap_evicts_oldest_first():
    stack = HistoryStack(max_items=3)
    items = [_parametric(i) for i in range(5)]
    for item in items:
        stack.push(item)
    assert stack.undo_items() == tuple(items[2:])


def test_the_byte_budget_evicts_oldest_first():
    stack = HistoryStack(max_bytes=250)
    items = [_Weighty(field="name", old="a", new="b", layer_uid=1) for _ in range(4)]
    for item in items:
        stack.push(item)
    assert stack.undo_items() == tuple(items[2:])
    assert stack.nbytes <= 250


def test_the_newest_item_is_never_evicted_even_alone_over_budget():
    """A single 5000x5000 snapshot is 100 MB and one stroke can exceed any
    budget. Refusing to record it would be worse than exceeding the cap."""
    stack = HistoryStack(max_bytes=1)
    only = _Weighty(field="name", old="a", new="b", layer_uid=1)
    stack.push(only)
    assert stack.undo_items() == (only,)
    assert stack.can_undo


class _DiffSized(ParametricItem):
    """Reports a diff-tier stroke's typical cost, to pin the item cap against
    the byte budget without allocating real pixels."""

    @property
    def nbytes(self) -> int:
        return 11 * 1024


def test_the_item_cap_binds_before_the_byte_budget_at_diff_tier_sizes():
    """At real defaults, filling the item cap with diff-tier strokes lands
    nowhere near the byte budget: the item count is what actually bounds
    depth once an ordinary edit is a diff rather than a whole-layer snapshot."""
    stack = HistoryStack()
    for i in range(MAX_ITEMS + 5):
        stack.push(_DiffSized(field="name", old=f"a{i}", new=f"b{i}", layer_uid=1))
    assert len(stack.undo_items()) == MAX_ITEMS
    assert stack.nbytes < MAX_BYTES // 10


def test_a_fresh_stack_is_clean():
    assert HistoryStack().is_clean


def test_an_edit_makes_a_stack_dirty_and_undoing_it_clean_again():
    doc = make_rgba_doc()
    assert doc.history.is_clean
    commands.set_layer_field(doc, 0, "opacity", 0.5)
    assert not doc.history.is_clean
    doc.history.undo(doc)
    assert doc.history.is_clean


def test_mark_clean_pins_the_current_top_not_a_revision():
    """`Document.revision` moves during a save all by itself, so a counter
    baseline is wrong the moment it is taken."""
    doc = make_rgba_doc()
    commands.set_layer_field(doc, 0, "opacity", 0.5)
    doc.history.mark_clean()
    assert doc.history.is_clean

    doc.revision += 99  # what sync_save_bit_depth does during a save
    assert doc.history.is_clean

    commands.set_layer_field(doc, 0, "name", "edited")
    assert not doc.history.is_clean
    doc.history.undo(doc)
    assert doc.history.is_clean


def test_eviction_past_the_clean_pointer_is_permanently_dirty():
    stack = HistoryStack(max_items=3)
    stack.push(_parametric(0))
    stack.mark_clean()
    for i in range(1, 5):
        stack.push(_parametric(i))
    assert stack.permanently_dirty
    assert not stack.is_clean


def test_eviction_that_does_not_reach_the_clean_pointer_is_not_permanent():
    stack = HistoryStack(max_items=3)
    for i in range(4):  # evicts item 0
        stack.push(_parametric(i))
    stack.mark_clean()
    stack.push(_parametric(9))  # evicts item 1, well short of the pointer
    assert not stack.permanently_dirty
    assert not stack.is_clean  # dirty, but the way back still exists


def test_evicted_survives_a_save_and_only_clear_resets_it():
    stack = HistoryStack(max_items=2)
    for i in range(2):
        stack.push(_parametric(i))
    assert not stack.evicted
    stack.push(_parametric(2))
    stack.mark_clean()
    assert stack.evicted and not stack.permanently_dirty
    stack.clear()
    assert not stack.evicted


def test_eviction_while_clean_at_the_empty_stack_is_permanently_dirty():
    """A document saved before any edit is clean only at zero items, so losing
    the oldest one loses the only route back."""
    stack = HistoryStack(max_items=2)
    stack.mark_clean()
    for i in range(3):
        stack.push(_parametric(i))
    assert stack.permanently_dirty


def test_a_new_edit_that_discards_the_clean_pointer_from_redo_is_permanent():
    """Save, undo, then draw. The clean state is sitting in the redo list that
    the new edit is about to clear, a routine sequence, not an exotic one."""
    doc = make_rgba_doc()
    commands.set_layer_field(doc, 0, "opacity", 0.5)
    doc.history.mark_clean()
    doc.history.undo(doc)
    assert not doc.history.is_clean

    commands.set_layer_field(doc, 0, "name", "drawn on")
    assert doc.history.permanently_dirty
    doc.history.undo(doc)
    assert not doc.history.is_clean


def test_undo_and_redo_on_an_empty_stack_are_no_ops():
    doc = make_rgba_doc()
    assert doc.history.undo(doc) is None
    assert doc.history.redo(doc) is None


def test_the_menu_labels_name_the_operation():
    doc = make_indexed_doc(layers=2)
    commands.duplicate_layer(doc, 0)
    assert doc.history.undo_description == "Duplicate Layer"
    assert doc.history.redo_description is None
    doc.history.undo(doc)
    assert doc.history.undo_description is None
    assert doc.history.redo_description == "Duplicate Layer"


def test_a_blend_mode_change_round_trips_through_the_parametric_tier():
    doc = make_rgba_doc()
    commands.set_layer_field(doc, 1, "blend_mode", BlendMode.MULTIPLY)
    doc.history.undo(doc)
    assert doc.layers[1].blend_mode is BlendMode.NORMAL
    doc.history.redo(doc)
    assert doc.layers[1].blend_mode is BlendMode.MULTIPLY
