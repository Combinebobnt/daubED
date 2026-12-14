"""Merge Selected Layers: structural refusals and the effect of 8-bit rounding.

Accepted indexed merges preserve the picture exactly. The truecolour sweeps
characterize specific samples, not a universal error bound. Each structural
refusal has a fixture where a naive merge, the same edit with the check skipped,
really does change the picture. The checks are conservative: a refused random
case may well have merged harmlessly.
"""

from __future__ import annotations

import numpy as np
import pytest

from daubed.core import layer_merge, merge_rounding
from daubed.core.document import Document, save_flatten
from daubed.core.geometry import Size
from daubed.core.history import commands
from daubed.core.history.structural import StructuralItem
from daubed.core.layer import BlendMode, FrameInfo, Layer, PixelKind, blend_mode_label, next_uid
from daubed.core.layer_tree import LayerGroup
from daubed.core.palette import Palette
from daubed.render.buffers import pack_premultiplied

SIZE = Size(8, 8)

def palette(*, transparent=(0,), n=16) -> Palette:
    rng = np.random.default_rng(3)
    entries = np.empty((n, 4), dtype=np.uint8)
    entries[:, :3] = rng.integers(0, 256, size=(n, 3))
    entries[:, 3] = 255
    for index in transparent:
        entries[index] = (0, 0, 0, 0)
    return Palette(entries)


def indexed_doc(layers, pal: Palette) -> Document:
    return Document(size=SIZE, kind=PixelKind.INDEX8, layers=layers, palette=pal)


def rgba_doc(layers) -> Document:
    return Document(size=SIZE, kind=PixelKind.RGBA8, layers=layers)


def rgba_patch(rect, rgba=(200, 40, 40, 255), **fields) -> Layer:
    """A truecolour layer opaque on `rect` = (x0, y0, x1, y1), clear elsewhere."""
    pixels = np.zeros((SIZE.h, SIZE.w, 4), dtype=np.uint8)
    x0, y0, x1, y1 = rect
    pixels[y0:y1, x0:x1] = rgba
    return Layer(pixels=pixels, **fields)


def index_patch(rect, index, background, **fields) -> Layer:
    pixels = np.full((SIZE.h, SIZE.w), background, dtype=np.uint8)
    x0, y0, x1, y1 = rect
    pixels[y0:y1, x0:x1] = index
    return Layer(pixels=pixels, **fields)


def picture(doc: Document) -> np.ndarray:
    flat = save_flatten(doc)
    return flat if doc.kind is PixelKind.INDEX8 else pack_premultiplied(flat)


def premultiplied_channels(packed: np.ndarray) -> np.ndarray:
    return packed.view(np.uint8).reshape(packed.shape + (4,)).astype(np.int16)


def naive_merge(doc: Document, indices) -> None:
    """The same edit `merge_layers` records, with the refusal skipped."""
    chosen = sorted(indices)
    slot = layer_merge.merged_slot(chosen)
    StructuralItem(
        removed=tuple((i, doc.layers[i]) for i in chosen),
        inserted=((slot, layer_merge.merged_layer(doc, chosen)),),
        active_before=doc.active_index,
        active_after=slot,
        description="naive",
    ).apply(doc, forward=True)


def assert_refusal_matters(doc: Document, indices, expected: str) -> None:
    """The rule refuses with `expected`, the command changes nothing, and a
    naive merge would have changed the picture."""
    assert layer_merge.merge_refusal(doc, indices) == expected
    layers, before = list(doc.layers), picture(doc)
    with pytest.raises(layer_merge.MergeRefused, match="^"):
        commands.merge_layers(doc, indices)
    assert all(a is b for a, b in zip(doc.layers, layers, strict=True))
    assert not doc.history.undo_items()
    naive_merge(doc, indices)
    assert not np.array_equal(picture(doc), before)


def assert_merges(doc: Document, indices) -> Layer:
    before = picture(doc)
    assert layer_merge.merge_refusal(doc, indices) is None
    merged = commands.merge_layers(doc, indices)
    np.testing.assert_array_equal(picture(doc), before)
    return merged


# ----------------------------------------------------------------------
# Seeded coverage of the structural rules and measured rounding
# ----------------------------------------------------------------------

def _random_stack(rng, kind):
    count = int(rng.integers(3, 7))
    pal = palette(transparent=(0, 7)) if kind is PixelKind.INDEX8 else None
    layers = []
    for i in range(count):
        coverage = rng.random((SIZE.h, SIZE.w)) < rng.uniform(0.05, 0.5)
        # Sparse coverage is a block more often than noise, so gaps can merge.
        if rng.random() < 0.6:
            coverage[:] = False
            x0, y0 = rng.integers(0, SIZE.w - 1, size=2)
            w, h = rng.integers(1, 4, size=2)
            coverage[y0 : y0 + h, x0 : x0 + w] = True
        if kind is PixelKind.INDEX8:
            pixels = np.where(
                coverage,
                rng.integers(1, len(pal), size=(SIZE.h, SIZE.w)),
                rng.choice([0, 7], size=(SIZE.h, SIZE.w)),
            ).astype(np.uint8)
            layer = Layer(pixels=pixels, name=f"L{i}", visible=rng.random() > 0.2)
        else:
            pixels = rng.integers(0, 256, size=(SIZE.h, SIZE.w, 4), dtype=np.uint8)
            pixels[:, :, 3] = np.where(
                coverage, rng.choice([255, rng.integers(1, 256)]), 0
            )
            modes = list(BlendMode)
            layer = Layer(
                pixels=pixels,
                name=f"L{i}",
                visible=rng.random() > 0.2,
                opacity=float(rng.choice([1.0, 0.0, rng.uniform(0.1, 1.0)])),
                blend_mode=(
                    BlendMode.NORMAL
                    if rng.random() < 0.6
                    else modes[int(rng.integers(len(modes)))]
                ),
            )
        layers.append(layer)
    size = int(rng.integers(2, count + 1))
    members = sorted(rng.choice(count, size=size, replace=False).tolist())
    if kind is not PixelKind.INDEX8:
        doc = rgba_doc(layers)
    else:
        doc = indexed_doc(layers, pal)
    return doc, members


@pytest.mark.parametrize(
    "kind,seed,normal_suffix,budget",
    [
        pytest.param(PixelKind.INDEX8, 310, False, 0, id="indexed-exact"),
        pytest.param(
            PixelKind.RGBA8, 310, False, merge_rounding.ROUNDING_TOLERANCE, id="mixed-modes-310"
        ),
        pytest.param(PixelKind.RGBA8, 1, True, 2, id="normal-suffix-1"),
        pytest.param(PixelKind.RGBA8, 8, True, 2, id="normal-suffix-8"),
    ],
)
def test_seeded_merges_stay_within_the_sampled_picture_budget(
    kind, seed, normal_suffix, budget
):
    rng = np.random.default_rng(seed)
    accepted = refused = rounding = 0
    failures = []
    for case in range(600):
        doc, members = _random_stack(rng, kind)
        if normal_suffix:
            for layer in doc.layers[members[-1] + 1 :]:
                layer.blend_mode = BlendMode.NORMAL
        if (reason := layer_merge.merge_refusal(doc, members)) is not None:
            refused += 1
            # Reported, not asserted: random stacks almost never reach one.
            rounding += "magnifies the small rounding" in reason
            continue
        accepted += 1
        before = picture(doc)
        commands.merge_layers(doc, members)
        after = picture(doc)
        if kind is PixelKind.INDEX8:
            if not np.array_equal(after, before):
                failures.append(
                    f"seed {seed}, case {case}, members {members}: indices changed"
                )
        else:
            diff = np.abs(premultiplied_channels(after) - premultiplied_channels(before))
            delta = int(diff.max())
            if delta > budget:
                failures.append(
                    f"seed {seed}, case {case}, members {members}: "
                    f"packed channel delta {delta} > {budget}"
                )
    counts = f"accepted {accepted}, refused {refused} ({rounding} for rounding)"
    assert not failures, "\n".join([*failures, counts])
    # Both outcomes must be well represented, or the sweep tests nothing.
    assert accepted > 100 and refused > 100, counts


def _random_rect(rng):
    x0, y0 = (int(v) for v in rng.integers(0, 4, size=2))
    x1, y1 = (int(v) for v in rng.integers(5, 9, size=2))
    return x0, y0, x1, y1


def _fractional_member(rng, name, steep_low: bool, **fields) -> Layer:
    """Partial alpha, or opaque below full opacity, coloured toward the end
    of the range the amplifier is steep over."""
    low, high = (0, 60) if steep_low else (195, 256)
    rgba = (*(int(v) for v in rng.integers(low, high, size=3)), 255)
    if rng.random() < 0.5:
        rgba = (*rgba[:3], int(rng.integers(1, 255)))
    else:
        fields["opacity"] = float(rng.uniform(0.05, 0.99))
    return rgba_patch(_random_rect(rng), rgba, name=name, **fields)


def _forced_stack(rng):
    """A fractional block of 2-3 members, sometimes topped by a hidden opaque
    member or split by a between layer that meets only members above it, and
    one overlapping opaque amplifier as a layer above, a group above, or a
    group containing the block."""
    # One Overlay, Soft Light or Hard Light layer measured no move past the
    # tolerance, so those test the accepting direction; Dodge and Burn both.
    modes = sorted(merge_rounding.AMPLIFYING_MODES, key=lambda m: m.value)
    weights = [0.35 if m in (BlendMode.COLOR_DODGE, BlendMode.COLOR_BURN) else 0.1 for m in modes]
    mode = modes[int(rng.choice(len(modes), p=weights))]
    role = ("layer above", "group above", "group containing")[int(rng.integers(3))]
    containing = role == "group containing"
    # Dodge is steep over a dark backdrop under a light source, Burn the
    # mirror. The block is the backdrop above it, the source inside a group.
    if mode is BlendMode.COLOR_DODGE:
        dark_block = not containing
    elif mode is BlendMode.COLOR_BURN:
        dark_block = containing
    else:
        dark_block = bool(rng.random() < 0.5)
    if mode in (BlendMode.COLOR_DODGE, BlendMode.COLOR_BURN):
        # Their gain is 1 / (distance from the edge), so stay near it.
        dark_other, reach = not dark_block, 26
    else:
        dark_other, reach = bool(rng.random() < 0.5), 61
    other = int(rng.integers(0, reach)) if dark_other else int(rng.integers(256 - reach, 256))
    group = LayerGroup(uid=next_uid(), name="amplifier", blend_mode=mode)
    inside = {"group_uid": group.uid} if containing else {}
    members = [
        _fractional_member(rng, f"m{i}", dark_block, **inside)
        for i in range(int(rng.integers(2, 4)))
    ]
    if rng.random() < 0.3:
        # Members sit at the bottom of their context, so any mode is structural-safe.
        members[0].blend_mode = list(BlendMode)[int(rng.integers(len(BlendMode)))]
    if rng.random() < 0.2:
        members.append(rgba_patch((0, 0, 8, 8), (9, 9, 9, 255), name="hidden",
                                  visible=False, **inside))
    stack = list(members)
    if rng.random() < 0.35:
        # A between layer beside the bottom member puts the merged layer's slot
        # above the bottom member's index. Members are then Normal, or refuse.
        members[0].blend_mode = BlendMode.NORMAL
        between = rgba_patch(_random_rect(rng), (*(int(v) for v in rng.integers(0, 256, 3)), 255),
                             name="between", opacity=float(rng.uniform(0.2, 1.0)), **inside)
        between.pixels[members[0].pixels[:, :, 3] > 0] = 0
        stack.insert(1, between)
    if containing:
        layers = [rgba_patch((0, 0, 8, 8), (other,) * 3 + (255,), name="backdrop"), *stack]
        groups = (group,)
    else:
        amplifier = rgba_patch(_random_rect(rng), (other,) * 3 + (255,), name="amplifier")
        if role == "layer above":
            amplifier.blend_mode = mode
            groups = ()
        else:
            amplifier.group_uid = group.uid
            groups = (group,)
        layers = [*stack, amplifier]
    doc = rgba_doc(layers)
    doc.layer_groups = groups
    doc.validate()
    return doc, [doc.layers.index(member) for member in members]


@pytest.mark.parametrize("seed", [1, 349])
def test_forced_amplifier_merges_refuse_exactly_when_the_picture_moves(seed):
    """Both directions, against the whole picture: an accepted merge moves no
    packed channel past the tolerance, and a refused one would have."""
    rng = np.random.default_rng(seed)
    tolerance = merge_rounding.ROUNDING_TOLERANCE
    accepted = refused = 0
    failures = []
    for case in range(300):
        doc, members = _forced_stack(rng)
        reason = layer_merge.merge_refusal(doc, members)
        if len(members) == 2 and members[1] == members[0] + 1:
            down = doc.merge_down_refusal(members[1])
            if (down is None) != (reason is None):
                failures.append(f"case {case}: Merge Down {down!r} against {reason!r}")
        if reason is not None and "magnifies the small rounding" not in reason:
            failures.append(f"case {case}: structural refusal {reason!r}")
            continue
        before = premultiplied_channels(picture(doc))
        naive_merge(doc, members)
        moved = int(np.abs(premultiplied_channels(picture(doc)) - before).max())
        if reason is None:
            accepted += 1
            if moved > tolerance:
                failures.append(f"case {case}: accepted, moved {moved}")
        else:
            refused += 1
            if moved <= tolerance:
                failures.append(f"case {case}: refused, moved only {moved}")
    counts = f"seed {seed}: accepted {accepted}, refused {refused}"
    assert not failures, "\n".join([*failures, counts])
    assert accepted >= 30 and refused >= 30, counts


# ----------------------------------------------------------------------
# Refusals that provably matter
# ----------------------------------------------------------------------


def test_an_overlapping_between_layer_refuses_naming_the_topmost_and_its_member():
    doc = rgba_doc(
        [
            rgba_patch((0, 0, 3, 3), name="low arm"),
            rgba_patch((5, 5, 8, 8), name="high arm"),
            rgba_patch((0, 0, 2, 2), (0, 200, 0, 255), name="first between"),
            rgba_patch((5, 5, 7, 7), (0, 0, 200, 255), name="head"),
            rgba_patch((3, 3, 5, 5), name="top"),
        ]
    )
    # "head" overlaps only "high arm"; "first between" overlaps only "low arm".
    expected = layer_merge.OVERLAP_REFUSAL.format(
        between="head", member="high arm", top="top"
    )
    assert_refusal_matters(doc, [0, 1, 4], expected)


def test_an_overlap_names_the_highest_member_that_meets_it_not_merely_one_below():
    doc = rgba_doc(
        [
            rgba_patch((0, 0, 4, 4), name="meets"),
            rgba_patch((6, 6, 8, 8), name="misses"),
            rgba_patch((1, 1, 3, 3), (0, 200, 0, 255), name="between"),
            rgba_patch((6, 0, 8, 2), name="top"),
        ]
    )
    expected = layer_merge.OVERLAP_REFUSAL.format(
        between="between", member="meets", top="top"
    )
    assert_refusal_matters(doc, [0, 1, 3], expected)


def test_a_screen_member_in_a_block_above_the_bottom_refuses():
    doc = rgba_doc(
        [
            rgba_patch((0, 0, 8, 8), (40, 80, 120, 255), name="backdrop"),
            rgba_patch((0, 0, 4, 4), (200, 200, 200, 255), name="base"),
            rgba_patch((2, 2, 6, 6), (100, 30, 30, 255), name="glow",
                       blend_mode=BlendMode.SCREEN),
        ]
    )
    expected = layer_merge.BLEND_REFUSAL.format(
        name="glow", mode=blend_mode_label(BlendMode.SCREEN)
    )
    assert_refusal_matters(doc, [1, 2], expected)


def test_members_shown_at_zero_opacity_refuse_as_empty_too():
    doc = rgba_doc(
        [rgba_patch((0, 0, 2, 2), opacity=0.0), rgba_patch((3, 3, 5, 5), opacity=0.0)]
    )
    assert layer_merge.merge_refusal(doc, [0, 1]) == layer_merge.EMPTY_REFUSAL


def test_every_member_hidden_on_a_palette_with_no_transparent_index_refuses():
    pal = palette(transparent=())
    doc = indexed_doc(
        [
            index_patch((0, 0, 8, 8), 3, 3, name="below"),
            index_patch((0, 0, 2, 2), 4, 5, name="a", visible=False),
            index_patch((0, 0, 2, 2), 6, 8, name="b", visible=False),
        ],
        pal,
    )
    assert_refusal_matters(doc, [1, 2], layer_merge.EMPTY_REFUSAL)


def test_blend_outranks_overlap_when_both_apply():
    doc = rgba_doc(
        [
            rgba_patch((0, 0, 4, 4), name="low"),
            rgba_patch((0, 0, 4, 4), (0, 200, 0, 255), name="between"),
            rgba_patch((0, 0, 4, 4), name="screen", blend_mode=BlendMode.SCREEN),
        ]
    )
    reason = layer_merge.merge_refusal(doc, [0, 2])
    assert reason == layer_merge.BLEND_REFUSAL.format(
        name="screen", mode=blend_mode_label(BlendMode.SCREEN)
    )


# ----------------------------------------------------------------------
# Merges that must go through
# ----------------------------------------------------------------------


def test_arms_merge_around_a_head_they_never_touch():
    doc = rgba_doc(
        [
            rgba_patch((0, 2, 2, 4), name="left arm"),
            rgba_patch((3, 0, 5, 3), (0, 200, 0, 255), name="head"),
            rgba_patch((6, 2, 8, 4), name="right arm"),
        ]
    )
    head = doc.layers[1]
    merged = assert_merges(doc, [0, 2])
    assert doc.layers == [head, merged]


def test_a_screen_member_in_a_block_from_the_bottom_merges():
    doc = rgba_doc(
        [
            rgba_patch((0, 0, 8, 8), (40, 80, 120, 255), name="base"),
            rgba_patch((2, 2, 6, 6), (100, 30, 30, 255), name="glow",
                       blend_mode=BlendMode.SCREEN),
            rgba_patch((0, 0, 3, 3), name="above"),
        ]
    )
    assert_merges(doc, [0, 1])


def test_a_screen_between_layer_that_overlaps_nothing_merges():
    doc = rgba_doc(
        [
            rgba_patch((0, 0, 8, 8), (40, 80, 120, 255), name="backdrop"),
            rgba_patch((0, 0, 2, 2), name="a"),
            rgba_patch((4, 4, 8, 8), (100, 30, 30, 255), name="screen",
                       blend_mode=BlendMode.SCREEN),
            rgba_patch((0, 6, 2, 8), name="b"),
        ]
    )
    assert_merges(doc, [1, 3])


def test_a_hidden_screen_member_outside_a_bottom_block_does_not_refuse():
    doc = rgba_doc(
        [
            rgba_patch((0, 0, 8, 8), (40, 80, 120, 255), name="backdrop"),
            rgba_patch((0, 0, 3, 3), name="shown"),
            rgba_patch((2, 2, 6, 6), name="hidden screen", visible=False,
                       blend_mode=BlendMode.SCREEN),
        ]
    )
    assert_merges(doc, [1, 2])


def test_an_indexed_merge_with_the_transparent_index_at_five():
    pal = palette(transparent=(5,))
    doc = indexed_doc(
        [
            index_patch((0, 0, 3, 3), 2, 5, name="left"),
            index_patch((4, 4, 6, 6), 9, 5, name="between"),
            index_patch((5, 0, 8, 3), 3, 5, name="right"),
            index_patch((0, 5, 3, 8), 4, 5, name="above"),
        ],
        pal,
    )
    merged = assert_merges(doc, [0, 2])
    # Cells neither member covers stay transparent index 5, never index 0.
    assert merged.pixels[7, 7] == 5


def test_a_between_layer_painted_only_in_a_second_transparent_index_overlaps_nothing():
    pal = palette(transparent=(0, 7))
    doc = indexed_doc(
        [
            index_patch((0, 0, 4, 4), 2, 0, name="low"),
            index_patch((0, 0, 4, 4), 7, 0, name="clear between"),
            index_patch((4, 4, 8, 8), 3, 0, name="high"),
        ],
        pal,
    )
    assert_merges(doc, [0, 2])


# ----------------------------------------------------------------------
# Structure
# ----------------------------------------------------------------------


def test_one_undo_step_restoring_the_same_layer_objects_and_redoing_the_same_merge():
    doc = rgba_doc(
        [
            rgba_patch((0, 0, 2, 2), name="bottom", locked=True,
                       frame=FrameInfo(delay_ms=80)),
            rgba_patch((3, 3, 5, 5), name="between"),
            rgba_patch((6, 6, 8, 8), name="middle", frame=FrameInfo(delay_ms=50)),
            rgba_patch((0, 6, 2, 8), name="top"),
            rgba_patch((6, 0, 8, 2), name="above"),
        ]
    )
    doc.active_index = 4
    original = list(doc.layers)
    merged = commands.merge_layers(doc, [3, 0, 2])
    assert len(doc.history.undo_items()) == 1
    assert doc.history.undo_items()[-1].description == "Merge Layers"
    slot = layer_merge.merged_slot([0, 2, 3])
    assert slot == 1
    assert doc.layers == [original[1], merged, original[4]]
    assert doc.active_index == slot
    assert (merged.name, merged.locked, merged.visible) == ("bottom", True, True)
    assert merged.opacity == 1.0 and merged.blend_mode is BlendMode.NORMAL
    assert merged.frame is None

    doc.history.undo(doc)
    assert all(a is b for a, b in zip(doc.layers, original, strict=True))
    assert doc.active_index == 4
    doc.history.redo(doc)
    assert doc.layers[1] is merged


def test_an_adjacent_pair_matches_merge_down():
    def make():
        return rgba_doc(
            [
                rgba_patch((0, 0, 8, 8), (40, 80, 120, 255), name="base"),
                rgba_patch((0, 0, 4, 4), (20, 200, 20, 128), name="lower",
                           locked=True, opacity=0.6),
                rgba_patch((2, 2, 6, 6), (200, 20, 20, 90), name="upper"),
                rgba_patch((6, 6, 8, 8), name="above"),
            ]
        )

    by_set, by_down = make(), make()
    by_set.active_index = by_down.active_index = 2
    a = commands.merge_layers(by_set, [1, 2])
    b = commands.merge_down(by_down, 2)
    np.testing.assert_array_equal(a.pixels, b.pixels)
    assert (a.name, a.locked) == (b.name, b.locked)
    assert by_set.layers.index(a) == by_down.layers.index(b)
    assert by_set.active_index == by_down.active_index


@pytest.mark.parametrize("merge_down", [False, True], ids=["selected", "down"])
def test_fractional_normal_merge_can_move_packed_red_by_two_steps(merge_down):
    doc = rgba_doc(
        [
            rgba_patch((0, 0, 1, 1), (133, 179, 71, 200), opacity=0.727),
            rgba_patch((1, 0, 2, 1), (6, 13, 19, 255)),
            rgba_patch((0, 0, 1, 1), (245, 25, 166, 255), opacity=0.767),
        ]
    )
    doc.active_index = 2
    before = np.zeros((SIZE.h, SIZE.w), dtype=np.uint32)
    before[0, :2] = [0xE5CD2B89, 0xFF060D13]  # Packed ARGB32.
    np.testing.assert_array_equal(picture(doc), before)

    if merge_down:
        merged = commands.merge_down(doc, 2)
    else:
        merged = commands.merge_layers(doc, [1, 2])
    assert len(doc.history.undo_items()) == 1
    np.testing.assert_array_equal(merged.pixels[0, 0], [245, 25, 166, 196])
    after = before.copy()
    # Rounding member alpha from 195.585 to 196 crosses both final red and
    # final alpha's half-steps. Premultiplying then moves red from 205 to 207.
    after[0, 0] = 0xE6CF2B89
    np.testing.assert_array_equal(picture(doc), after)

    doc.history.undo(doc)
    np.testing.assert_array_equal(picture(doc), before)
    doc.history.redo(doc)
    np.testing.assert_array_equal(picture(doc), after)


def test_fewer_than_two_layers_is_a_caller_bug_not_a_refusal():
    doc = rgba_doc([rgba_patch((0, 0, 2, 2)), rgba_patch((3, 3, 5, 5))])
    for indices in ([], [1], [1, 1]):
        with pytest.raises(ValueError) as raised:
            layer_merge.merge_refusal(doc, indices)
        assert not isinstance(raised.value, layer_merge.MergeRefused)
    with pytest.raises(IndexError):
        layer_merge.merge_refusal(doc, [0, 5])
