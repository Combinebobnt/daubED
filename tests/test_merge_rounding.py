"""The merge rounding check: which modes it gates, which cells it measures,
the refusals it gives and the verdict it caches."""

from __future__ import annotations

import numpy as np
import pytest

from daubed.core import document as document_module
from daubed.core import layer_merge, merge_rounding
from daubed.core.blend import blend_separable
from daubed.core.document import MERGE_DOWN_ROUNDING_REFUSAL, Document
from daubed.core.flatten import flatten_rgba
from daubed.core.history import commands
from daubed.core.layer import BlendMode, blend_mode_label, next_uid
from daubed.core.layer_tree import LayerGroup
from daubed.render.buffers import pack_premultiplied
from tests.test_merge_selected_layers import (
    assert_merges,
    assert_refusal_matters,
    index_patch,
    indexed_doc,
    naive_merge,
    palette,
    picture,
    premultiplied_channels,
    rgba_doc,
    rgba_patch,
)

DODGE, BURN = BlendMode.COLOR_DODGE, BlendMode.COLOR_BURN


def test_the_gate_holds_exactly_the_modes_steeper_than_one():
    """A mode amplifies when B has slope above 1 in the backdrop (the block
    under a layer) or the source (the block inside an isolated group)."""
    grid = np.arange(256, dtype=np.float64) / 255.0
    cb, cs = np.meshgrid(grid, grid, indexing="ij")
    steep = set()
    for mode in BlendMode:
        b = blend_separable(mode, cb, cs)
        slopes = (np.abs(np.diff(b, axis=0)).max(), np.abs(np.diff(b, axis=1)).max())
        if max(slopes) * 255.0 > 1.0 + 1e-9:
            steep.add(mode)
    assert steep == merge_rounding.AMPLIFYING_MODES


def test_the_check_premultiplies_exactly_as_the_display_packs():
    """Otherwise it could accept a move the display sees as one step wider,
    over every (channel, alpha) pair."""
    values = np.arange(256, dtype=np.uint8)
    rgba = np.empty((256, 256, 4), dtype=np.uint8)
    rgba[:, :, :3] = values[None, :, None]
    rgba[:, :, 3] = values[:, None]
    # ARGB32 lies in memory as B, G, R, A on the little-endian hosts Qt targets.
    bgra = merge_rounding.premultiplied(rgba)[:, :, [2, 1, 0, 3]]
    np.testing.assert_array_equal(bgra, premultiplied_channels(pack_premultiplied(rgba)))


# ----------------------------------------------------------------------
# Refusals, each with a naive merge that really moves past the tolerance
# ----------------------------------------------------------------------


def steep_stack(mode: BlendMode) -> Document:
    """Two overlapping partial-alpha members and an opaque layer in `mode`
    above them, coloured where its gain is steep: Dodge near white over a dark
    block, Burn near black over a light one."""
    if mode is DODGE:
        low, high, top = (11, 4, 5, 187), (2, 1, 4, 117), (250, 250, 250, 255)
    else:
        low, high, top = (253, 251, 254, 181), (255, 244, 245, 167), (5, 15, 25, 255)
    return rgba_doc([
        rgba_patch((0, 0, 4, 4), low, name="low"),
        rgba_patch((2, 2, 6, 6), high, name="high"),
        rgba_patch((0, 0, 8, 8), top, name="steep", blend_mode=mode),
    ])


def overlay_stack() -> Document:
    """Black under white at 1% stores red 2.55 as 3; three white Overlay
    layers double the dark backdrop three times, 20 against 24."""
    overlays = [
        rgba_patch((0, 0, 8, 8), (255, 255, 255, 255), name=f"overlay {i}",
                   blend_mode=BlendMode.OVERLAY)
        for i in range(3)
    ]
    return rgba_doc([
        rgba_patch((0, 0, 8, 8), (0, 0, 0, 255), name="black"),
        rgba_patch((0, 0, 8, 8), (255, 255, 255, 255), name="white", opacity=0.01),
        *overlays,
    ])


def group_above_stack() -> Document:
    """The Dodge case with the steep colour inside an isolated Dodge group."""
    group = LayerGroup(uid=next_uid(), name="dodge group", blend_mode=DODGE)
    doc = steep_stack(DODGE)
    doc.layers[2].blend_mode = BlendMode.NORMAL
    doc.layers[2].group_uid = group.uid
    doc.layer_groups = (group,)
    doc.validate()
    return doc


def group_containing_stack() -> Document:
    """Light members at partial opacity inside a Dodge group over a dark
    backdrop: the merged block is Dodge's source, steep near white."""
    group = LayerGroup(uid=next_uid(), name="dodge group", blend_mode=DODGE)
    doc = rgba_doc([
        rgba_patch((0, 0, 8, 8), (5, 5, 5, 255), name="backdrop"),
        rgba_patch((0, 0, 4, 4), (227, 227, 227, 255), name="low", opacity=0.76,
                   group_uid=group.uid),
        rgba_patch((2, 2, 6, 6), (250, 250, 250, 255), name="high", opacity=0.81,
                   group_uid=group.uid),
    ])
    doc.layer_groups = (group,)
    doc.validate()
    return doc


def moved_by_naive_merge(doc: Document, indices) -> int:
    before = premultiplied_channels(picture(doc))
    naive_merge(doc, indices)
    return int(np.abs(premultiplied_channels(picture(doc)) - before).max())


REFUSING = {
    "dodge": (lambda: steep_stack(DODGE), [0, 1], "steep", DODGE),
    "burn": (lambda: steep_stack(BURN), [0, 1], "steep", BURN),
    "overlay-x3": (overlay_stack, [0, 1], "overlay 2", BlendMode.OVERLAY),
    "group-above": (group_above_stack, [0, 1], "dodge group", DODGE),
    "group-containing": (group_containing_stack, [1, 2], "dodge group", DODGE),
}


@pytest.mark.parametrize("case", list(REFUSING))
def test_a_magnifying_mode_refuses_naming_the_topmost_amplifier(case):
    make, indices, name, mode = REFUSING[case]
    expected = layer_merge.ROUNDING_REFUSAL.format(name=name, mode=blend_mode_label(mode))
    assert_refusal_matters(make(), indices, expected)
    assert moved_by_naive_merge(make(), indices) > merge_rounding.ROUNDING_TOLERANCE


@pytest.mark.parametrize("case", list(REFUSING))
def test_merge_down_refuses_the_same_pair_and_changes_nothing(case):
    make, indices, name, mode = REFUSING[case]
    doc = make()
    upper = indices[1]
    doc.active_index = upper
    layers, before = list(doc.layers), picture(doc)
    expected = MERGE_DOWN_ROUNDING_REFUSAL.format(
        index=upper, name=name, mode=blend_mode_label(mode)
    )
    assert doc.merge_down_refusal(upper) == expected
    with pytest.raises(layer_merge.MergeRefused) as raised:
        commands.merge_down(doc, upper)
    assert str(raised.value) == expected
    assert all(a is b for a, b in zip(doc.layers, layers, strict=True))
    assert not doc.history.undo_items()
    np.testing.assert_array_equal(picture(doc), before)


# ----------------------------------------------------------------------
# What the check composites
# ----------------------------------------------------------------------


@pytest.fixture
def flattens(monkeypatch):
    """Counts the check's own composites; the merge's are not counted."""
    calls = []

    def counting(*args, **kwargs):
        calls.append(args)
        return flatten_rgba(*args, **kwargs)

    monkeypatch.setattr(merge_rounding, "flatten_rgba", counting)
    return calls


def opaque_block(opacity: float = 1.0) -> Document:
    return rgba_doc([
        rgba_patch((0, 0, 4, 4), (11, 4, 5, 255), name="low"),
        rgba_patch((2, 2, 6, 6), (2, 1, 4, 255), name="high", opacity=opacity),
        rgba_patch((0, 0, 8, 8), (250, 250, 250, 255), name="dodge", blend_mode=DODGE),
    ])


def test_an_exact_block_under_a_dodge_layer_merges_without_compositing(flattens):
    """Opaque, Normal and at full opacity, the members composite to exact
    8-bit values, so there is no rounding for the Dodge layer to magnify."""
    assert_merges(opaque_block(), [0, 1])
    assert flattens == []


def test_the_same_block_below_full_opacity_is_measured(flattens):
    """And refuses: 1% of the dark block under near-white Dodge is enough."""
    assert layer_merge.merge_refusal(opaque_block(0.99), [0, 1]) is not None
    assert flattens


def test_a_hidden_opaque_member_on_top_does_not_prune():
    """The block stores what the visible member beneath shows, rounded."""
    doc = steep_stack(DODGE)
    doc.layers.insert(2, rgba_patch((0, 0, 8, 8), (9, 9, 9, 255), name="hidden",
                                    visible=False))
    expected = layer_merge.ROUNDING_REFUSAL.format(name="steep", mode=blend_mode_label(DODGE))
    assert layer_merge.merge_refusal(doc, [0, 1, 2]) == expected


def test_a_dodge_layer_that_misses_the_block_merges_without_compositing(flattens):
    doc = steep_stack(DODGE)
    doc.layers[2].pixels[:] = 0
    doc.layers[2].pixels[7, 7] = (250, 250, 250, 255)
    assert_merges(doc, [0, 1])
    assert flattens == []


def test_an_indexed_merge_never_reaches_the_rounding_check(monkeypatch):
    def unreachable(*args, **kwargs):
        raise AssertionError("an indexed merge is exact")

    monkeypatch.setattr(layer_merge, "rounding_culprit", unreachable)
    monkeypatch.setattr(document_module, "rounding_culprit", unreachable)
    doc = indexed_doc(
        [index_patch((0, 0, 4, 4), 2, 0, name="low"),
         index_patch((2, 2, 6, 6), 3, 0, name="high"),
         index_patch((0, 0, 8, 8), 4, 0, name="above")],
        palette(),
    )
    assert doc.merge_down_refusal(1) is None
    assert_merges(doc, [0, 1])


# ----------------------------------------------------------------------
# The cached verdict
# ----------------------------------------------------------------------


@pytest.fixture
def measures(monkeypatch):
    calls = []
    real = merge_rounding._measure

    def counting(*args):
        calls.append(args)
        return real(*args)

    monkeypatch.setattr(merge_rounding, "_measure", counting)
    return calls


def test_a_query_then_its_command_measure_once(measures):
    doc = steep_stack(DODGE)
    doc.layers[1].pixels[:] = 0
    doc.layers[1].touch()
    assert layer_merge.merge_refusal(doc, [0, 1]) is None
    commands.merge_layers(doc, [0, 1])
    assert len(measures) == 1


def test_a_touched_member_between_query_and_command_is_measured_again(measures):
    """The landed-tool shape: the query sees an empty upper member, then its
    pixels arrive, and the command must refuse on what is there now."""
    doc = steep_stack(DODGE)
    painted = doc.layers[1].pixels.copy()
    doc.layers[1].pixels[:] = 0
    doc.layers[1].touch()
    assert layer_merge.merge_refusal(doc, [0, 1]) is None
    doc.layers[1].pixels[:] = painted
    doc.layers[1].touch()
    with pytest.raises(layer_merge.MergeRefused):
        commands.merge_layers(doc, [0, 1])
    assert len(measures) == 2
