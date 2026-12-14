"""The Smudge: drag to carry the colours under the dab along the stroke.

**The hollow-test guard this file is built around**: the truecolour fixture is
an opaque pattern that differs from itself at every horizontal offset used
below, so a smudge that moved nothing, or moved the wrong way, cannot match an
expected result by coincidence.
"""

from __future__ import annotations

import numpy as np
import pytest

from daubed.core.document import Document
from daubed.core.geometry import Rect, Size, Symmetry
from daubed.core.history.scratch import CLONE_THRESHOLD_BYTES, TileScratch
from daubed.core.layer import Layer, PixelKind
from daubed.core.palette import Palette
from daubed.core.selection import Selection
from daubed.core.stamp import TIP_SQUARE, dab_mask
from daubed.tools.base import ToolContext
from daubed.tools.smudge import SmudgeTool
from daubed.tools.stroke import MAX_SIZE, MAX_SPACING

SIZE = Size(32, 24)

RED = (255, 0, 0, 255)
BLUE = (0, 0, 255, 255)
#: Fully transparent, with green hidden under the zero alpha.
HIDDEN_GREEN = (0, 255, 0, 0)


def pattern_rgba(w: int, h: int) -> np.ndarray:
    yy, xx = np.mgrid[0:h, 0:w]
    base = (16 + (xx * 7 + yy * 13) % 240).astype(np.uint8)
    pixels = np.empty((h, w, 4), dtype=np.uint8)
    pixels[..., 0] = base
    pixels[..., 1] = 255 - base
    pixels[..., 2] = (base.astype(np.int32) * 3 % 256).astype(np.uint8)
    pixels[..., 3] = 255
    return pixels


def make_rgba_doc(pixels: np.ndarray | None = None, size: Size = SIZE) -> Document:
    # A copy, so a test keeps the array it passed in as its record of before.
    pixels = pattern_rgba(size.w, size.h) if pixels is None else pixels.copy()
    size = Size(pixels.shape[1], pixels.shape[0])
    return Document(
        size=size, kind=PixelKind.RGBA8, layers=[Layer(pixels=pixels, name="L0")]
    )


class Recorder:
    def __init__(self) -> None:
        self.calls: list[tuple[Rect, Layer | None]] = []

    def __call__(self, rect, layer=None) -> None:
        self.calls.append((rect, layer))


def context_for(doc: Document) -> tuple[ToolContext, Recorder]:
    recorder = Recorder()
    ctx = ToolContext(document=doc, invalidate=recorder, palette_index=7)
    return ctx, recorder


def smudge(**options) -> SmudgeTool:
    tool = SmudgeTool()
    for name, value in options.items():
        tool.set_option(name, value)
    return tool


def stroke(tool, ctx, points) -> None:
    """Press at the first point, move through the rest, release at the last."""
    tool.on_press(ctx, *points[0])
    for point in points[1:]:
        tool.on_move(ctx, *point)
    tool.on_release(ctx, *points[-1])


def horizontal(x0: int, x1: int, y: int) -> list[tuple[int, int]]:
    step = 1 if x1 >= x0 else -1
    return [(x, y) for x in range(x0, x1 + step, step)]


def expected_push(original, dabs, side):
    """Strength 100 at hardness 100 with a Square tip: every dab lays the
    press patch down unchanged, the later dab winning. Written from that
    description alone, without the tool's mixing arithmetic."""
    out = original.copy()
    half = side // 2
    px, py = dabs[0]
    patch = original[py - half : py - half + side, px - half : px - half + side].copy()
    for x, y in dabs:
        out[y - half : y - half + side, x - half : x - half + side] = patch
    return out


def test_the_fixture_differs_from_itself_at_every_offset_used():
    pixels = pattern_rgba(SIZE.w, SIZE.h)
    for shift in range(1, 12):
        assert not np.array_equal(pixels[:, shift:], pixels[:, :-shift])


# ----------------------------------------------------------------------
# Schema
# ----------------------------------------------------------------------


def test_the_schema_is_size_tip_hardness_strength_and_spacing_in_strip_order():
    schema = SmudgeTool().options_schema()
    assert [option.name for option in schema] == [
        "size",
        "tip",
        "hardness",
        "strength",
        "spacing",
    ]
    by_name = {option.name: option for option in schema}
    assert (by_name["size"].minimum, by_name["size"].maximum) == (1, MAX_SIZE)
    assert by_name["size"].default == 7
    assert by_name["hardness"].default == 50
    assert by_name["strength"].default == 50
    assert (by_name["strength"].minimum, by_name["strength"].maximum) == (0, 100)
    assert by_name["strength"].slider and by_name["hardness"].slider
    assert by_name["strength"].tip
    assert (by_name["spacing"].minimum, by_name["spacing"].maximum) == (1, MAX_SPACING)
    assert all(option.is_built for option in schema)


def test_the_class_declares_what_the_registry_and_canvas_read():
    assert SmudgeTool.name == "smudge"
    assert SmudgeTool.title == "Smudge"
    assert SmudgeTool.history_description == "Smudge"
    assert SmudgeTool.wants_secondary_drag is False


@pytest.mark.parametrize("size", [1, 2])
def test_hardness_stays_live_showing_its_stored_value_under_three_pixels(size):
    tool = smudge(size=size, hardness=30)
    state = tool.option_state("hardness")
    assert (state.enabled, state.value, state.reason) == (True, 30, "")


def test_hardness_is_live_from_three_pixels():
    tool = smudge(size=3, hardness=30)
    state = tool.option_state("hardness")
    assert state.enabled and state.value == 30


# ----------------------------------------------------------------------
# The mix
# ----------------------------------------------------------------------


def test_strength_zero_leaves_every_byte_alone():
    doc = make_rgba_doc()
    before = doc.layers[0].pixels.copy()
    ctx, _ = context_for(doc)
    stroke(smudge(strength=0), ctx, horizontal(4, 24, 12))

    np.testing.assert_array_equal(doc.layers[0].pixels, before)
    assert not doc.history.can_undo


# Control: a pick-up that drops the strength (`B = P` every dab) carries
# nothing, so the dragged patch never moves: red.
def test_full_strength_and_hardness_with_a_square_tip_drags_the_press_patch():
    doc = make_rgba_doc()
    original = doc.layers[0].pixels.copy()
    ctx, _ = context_for(doc)
    points = horizontal(8, 16, 12)
    stroke(smudge(size=5, tip=TIP_SQUARE, hardness=100, strength=100), ctx, points)

    expected = expected_push(original, points, 5)
    assert not np.array_equal(expected, original)
    np.testing.assert_array_equal(doc.layers[0].pixels, expected)
    # The last dab's box is the press patch, shifted by the drag's length.
    np.testing.assert_array_equal(
        doc.layers[0].pixels[10:15, 14:19], original[10:15, 6:11]
    )


def half_red_half_hidden_green() -> np.ndarray:
    pixels = np.empty((SIZE.h, SIZE.w, 4), dtype=np.uint8)
    pixels[:, : SIZE.w // 2] = RED
    pixels[:, SIZE.w // 2 :] = HIDDEN_GREEN
    return pixels


# Control: a straight-alpha lerp mixes the hidden green into the deposit: red.
def test_red_smeared_onto_transparency_shows_no_hidden_green():
    doc = make_rgba_doc(half_red_half_hidden_green())
    ctx, _ = context_for(doc)
    stroke(smudge(size=7, hardness=50, strength=70), ctx, horizontal(12, 26, 12))

    pixels = doc.layers[0].pixels
    right = pixels[:, SIZE.w // 2 :]
    shown = right[..., 3] > 0
    assert shown.any(), "the smear reached the transparent half"
    assert (right[..., 3][shown] < 255).any(), "with partial alpha somewhere"
    np.testing.assert_array_equal(right[shown][:, :3], np.tile(RED[:3], (shown.sum(), 1)))


def test_transparent_pixels_left_transparent_keep_their_hidden_rgb():
    """Dragged across nothing but transparency, every pixel stays alpha 0,
    and each keeps the colour hidden under it rather than being rewritten
    through a premultiplied round trip that would zero it."""
    pixels = pattern_rgba(SIZE.w, SIZE.h)
    pixels[..., 3] = 0
    doc = make_rgba_doc(pixels)
    before = pixels.copy()
    ctx, _ = context_for(doc)
    stroke(smudge(size=7, hardness=40, strength=60), ctx, horizontal(4, 26, 12))

    np.testing.assert_array_equal(doc.layers[0].pixels, before)


def test_pixels_the_kernel_does_not_reach_are_byte_identical():
    """A Round dab's box corners lie outside its tip, where the kernel is 0.
    Over a half-transparent image with hidden colours, any rewrite there would
    show as lost hidden RGB."""
    pixels = pattern_rgba(SIZE.w, SIZE.h)
    pixels[:, SIZE.w // 2 :, 3] = 0
    doc = make_rgba_doc(pixels)
    before = pixels.copy()
    ctx, _ = context_for(doc)
    points = horizontal(8, 24, 12)
    stroke(smudge(size=9, hardness=30, strength=80), ctx, points)

    reached = np.zeros((SIZE.h, SIZE.w), dtype=bool)
    mask = dab_mask(9, "round")
    for x, y in points:
        reached[y - 4 : y + 5, x - 4 : x + 5] |= mask
    after = doc.layers[0].pixels
    assert not np.array_equal(after[reached], before[reached])
    np.testing.assert_array_equal(after[~reached], before[~reached])


# Control: a "result alpha 0 keeps the original bytes" rule leaves the opaque
# pixels the transparency was dragged onto at alpha 255: red.
def test_transparency_is_carried_like_any_colour():
    pixels = pattern_rgba(SIZE.w, SIZE.h)
    pixels[:, :10, 3] = 0
    doc = make_rgba_doc(pixels)
    ctx, _ = context_for(doc)
    points = horizontal(4, 12, 12)
    stroke(smudge(size=3, tip=TIP_SQUARE, hardness=100, strength=100), ctx, points)

    after = doc.layers[0].pixels
    # The last dab's box, 11..13, was opaque and now holds the press patch.
    assert (pixels[11:14, 11:14, 3] == 255).all()
    assert (after[11:14, 11:14, 3] == 0).all()


# Control: dropping the validity mask (an empty buffer mixed in as transparent
# black) thins the alpha of what the drag lays down: red.
def test_a_drag_in_from_off_the_canvas_writes_no_transparent_black():
    doc = make_rgba_doc()
    ctx, _ = context_for(doc)
    points = horizontal(-3, 10, 12)
    stroke(smudge(size=7, tip=TIP_SQUARE, hardness=100, strength=60), ctx, points)

    after = doc.layers[0].pixels
    assert not np.array_equal(after, pattern_rgba(SIZE.w, SIZE.h)), "it smeared"
    assert (after[..., 3] == 255).all()


def test_one_jump_equals_the_same_path_in_single_pixel_moves():
    jumped = make_rgba_doc()
    stepped = make_rgba_doc()
    options = dict(size=7, hardness=50, strength=70)
    ctx, _ = context_for(jumped)
    tool = smudge(**options)
    tool.on_press(ctx, 4, 12)
    tool.on_move(ctx, 22, 12)
    tool.on_release(ctx, 22, 12)
    ctx, _ = context_for(stepped)
    stroke(smudge(**options), ctx, horizontal(4, 22, 12))

    assert not np.array_equal(jumped.layers[0].pixels, pattern_rgba(SIZE.w, SIZE.h))
    np.testing.assert_array_equal(jumped.layers[0].pixels, stepped.layers[0].pixels)


# ----------------------------------------------------------------------
# Indexed: the dither-smear
# ----------------------------------------------------------------------
#
# The transparent index sits at 5, never 0: a fixture with it at 0 makes a
# zero-filled buffer accidentally correct.

TRANSPARENT_INDEX = 5


def make_palette() -> Palette:
    entries = np.zeros((256, 4), dtype=np.uint8)
    for i in range(256):
        entries[i] = (i, 255 - i, (i * 5) % 256, 255)
    entries[TRANSPARENT_INDEX, 3] = 0
    return Palette(entries=entries, trns_length=256)


def pattern_indexed(w: int, h: int) -> np.ndarray:
    yy, xx = np.mgrid[0:h, 0:w]
    return (16 + (xx * 7 + yy * 13) % 240).astype(np.uint8)


def make_indexed_doc(pixels: np.ndarray | None = None) -> Document:
    pixels = pattern_indexed(SIZE.w, SIZE.h) if pixels is None else pixels.copy()
    return Document(
        size=SIZE,
        kind=PixelKind.INDEX8,
        layers=[Layer(pixels=pixels, name="L0")],
        palette=make_palette(),
    )


def three_bands(x_index: int, y_index: int, z_index: int) -> np.ndarray:
    """X up to column 11, a band of Y over 12..15, Z from 16 on."""
    pixels = np.full((SIZE.h, SIZE.w), z_index, dtype=np.uint8)
    pixels[:, :12] = x_index
    pixels[:, 12:16] = y_index
    return pixels


def test_the_indexed_fixture_keeps_the_transparent_index_off_zero_and_the_pattern():
    assert TRANSPARENT_INDEX != 0
    pixels = pattern_indexed(SIZE.w, SIZE.h)
    assert not np.isin(pixels, (0, TRANSPARENT_INDEX)).any()
    for shift in range(1, 12):
        assert not np.array_equal(pixels[:, shift:], pixels[:, :-shift])


def test_an_indexed_smear_writes_only_indices_the_stroke_started_with():
    doc = make_indexed_doc(three_bands(40, TRANSPARENT_INDEX, 90))
    before = doc.layers[0].pixels.copy()
    ctx, _ = context_for(doc)
    stroke(smudge(size=9, hardness=40, strength=60), ctx, horizontal(4, 28, 12))

    after = doc.layers[0].pixels
    assert not np.array_equal(after, before)
    assert set(np.unique(after)) <= set(np.unique(before))


def test_an_indexed_smear_at_strength_zero_leaves_every_index_alone():
    doc = make_indexed_doc()
    before = doc.layers[0].pixels.copy()
    ctx, _ = context_for(doc)
    stroke(smudge(strength=0), ctx, horizontal(4, 24, 12))

    np.testing.assert_array_equal(doc.layers[0].pixels, before)
    assert not doc.history.can_undo


def test_an_indexed_push_at_full_strength_and_hardness_is_the_truecolour_drag():
    doc = make_indexed_doc()
    original = doc.layers[0].pixels.copy()
    ctx, _ = context_for(doc)
    points = horizontal(8, 16, 12)
    stroke(smudge(size=5, tip=TIP_SQUARE, hardness=100, strength=100), ctx, points)

    expected = expected_push(original, points, 5)
    assert not np.array_equal(expected, original)
    np.testing.assert_array_equal(doc.layers[0].pixels, expected)


def test_the_transparent_index_is_carried_like_any_other():
    pixels = pattern_indexed(SIZE.w, SIZE.h)
    pixels[:, :10] = TRANSPARENT_INDEX
    doc = make_indexed_doc(pixels)
    ctx, _ = context_for(doc)
    stroke(
        smudge(size=3, tip=TIP_SQUARE, hardness=100, strength=100),
        ctx,
        horizontal(4, 12, 12),
    )

    assert (pixels[11:14, 11:14] != TRANSPARENT_INDEX).all()
    assert (doc.layers[0].pixels[11:14, 11:14] == TRANSPARENT_INDEX).all()


# Control: a buffer that never picks up (the pick-up stipple never on) carries
# only X, so no Y reaches Z, and the "only input indices" test above cannot
# tell the difference: red.
def test_an_indexed_smear_picks_up_what_it_crosses():
    x_index, y_index, z_index = 40, 60, 90
    doc = make_indexed_doc(three_bands(x_index, y_index, z_index))
    ctx, _ = context_for(doc)
    stroke(
        smudge(size=7, tip=TIP_SQUARE, hardness=100, strength=50),
        ctx,
        horizontal(6, 28, 12),
    )

    into_z = doc.layers[0].pixels[:, 16:]
    assert (into_z == y_index).any()


@pytest.mark.parametrize("finish", ["undo", "cancel"])
def test_an_indexed_smear_is_undone_or_cancelled_exactly(finish):
    doc = make_indexed_doc()
    before = doc.layers[0].pixels.copy()
    ctx, _ = context_for(doc)
    tool = smudge(strength=70)
    tool.on_press(ctx, 6, 12)
    tool.on_move(ctx, 22, 12)
    assert not np.array_equal(doc.layers[0].pixels, before)
    if finish == "undo":
        tool.on_release(ctx, 22, 12)
        assert len(doc.history.undo_items()) == 1
        doc.history.undo(doc)
    else:
        tool.on_cancel(ctx)
        assert not doc.history.can_undo

    np.testing.assert_array_equal(doc.layers[0].pixels, before)


# ----------------------------------------------------------------------
# The selection
# ----------------------------------------------------------------------


def red_left_blue_right() -> np.ndarray:
    pixels = np.empty((SIZE.h, SIZE.w, 4), dtype=np.uint8)
    pixels[:, : SIZE.w // 2] = RED
    pixels[:, SIZE.w // 2 :] = BLUE
    return pixels


SELECTED_RIGHT = Rect(SIZE.w // 2, 0, SIZE.w - SIZE.w // 2, SIZE.h)


def test_a_hard_selection_carries_colour_in_from_outside_and_changes_nothing_outside():
    doc = make_rgba_doc(red_left_blue_right())
    doc.selection = Selection.from_rect(SELECTED_RIGHT)
    before = doc.layers[0].pixels.copy()
    ctx, _ = context_for(doc)
    stroke(smudge(size=7, hardness=80, strength=80), ctx, horizontal(6, 24, 12))

    after = doc.layers[0].pixels
    np.testing.assert_array_equal(after[:, : SIZE.w // 2], before[:, : SIZE.w // 2])
    assert (after[:, SIZE.w // 2 :, 0] > 0).any(), "red was carried into the selection"


def test_a_feathered_selection_scales_the_deposit():
    def smeared(selection):
        doc = make_rgba_doc(red_left_blue_right())
        doc.selection = selection
        ctx, _ = context_for(doc)
        stroke(smudge(size=7, hardness=80, strength=80), ctx, horizontal(6, 24, 12))
        return doc.layers[0].pixels[:, SIZE.w // 2 :, 0].astype(np.int32)

    coverage = np.full((SELECTED_RIGHT.h, SELECTED_RIGHT.w), 100, dtype=np.uint8)
    hard = smeared(Selection.from_rect(SELECTED_RIGHT))
    soft = smeared(Selection.from_coverage(SELECTED_RIGHT, coverage))
    assert soft.sum() > 0, "a partly selected pixel still takes some"
    assert soft.sum() < hard.sum()


# ----------------------------------------------------------------------
# History, cancel and refusal
# ----------------------------------------------------------------------


def test_a_whole_stroke_is_one_history_item_and_undo_restores_it():
    doc = make_rgba_doc()
    before = doc.layers[0].pixels.copy()
    ctx, _ = context_for(doc)
    stroke(smudge(strength=80), ctx, horizontal(6, 22, 12))
    after = doc.layers[0].pixels.copy()
    assert not np.array_equal(before, after)

    assert len(doc.history.undo_items()) == 1
    assert doc.history.undo_description == "Smudge"
    doc.history.undo(doc)
    np.testing.assert_array_equal(doc.layers[0].pixels, before)
    doc.history.redo(doc)
    np.testing.assert_array_equal(doc.layers[0].pixels, after)


def test_cancelling_a_stroke_puts_the_pixels_back_and_records_nothing():
    doc = make_rgba_doc()
    before = doc.layers[0].pixels.copy()
    ctx, _ = context_for(doc)
    tool = smudge(strength=80)
    tool.on_press(ctx, 6, 12)
    tool.on_move(ctx, 20, 12)
    assert not np.array_equal(doc.layers[0].pixels, before)
    tool.on_cancel(ctx)

    np.testing.assert_array_equal(doc.layers[0].pixels, before)
    assert not doc.history.can_undo


def test_each_segment_invalidates_rects_naming_the_layer():
    doc = make_rgba_doc()
    ctx, recorder = context_for(doc)
    tool = smudge(size=3, strength=80)
    tool.on_press(ctx, 8, 9)
    assert recorder.calls == [], "the first dab writes nothing"
    tool.on_move(ctx, 9, 9)
    assert recorder.calls == [(Rect(8, 8, 3, 3), doc.layers[0])]
    tool.on_release(ctx, 9, 9)


def test_a_large_layer_undoes_exactly():
    """1024x1024 RGBA is exactly the size a tile scratch opens at, so the
    stroke's original pixels live in per-tile copies noted dab by dab."""
    size = Size(1024, 1024)
    doc = make_rgba_doc(pattern_rgba(size.w, size.h))
    assert doc.layers[0].pixels.nbytes == CLONE_THRESHOLD_BYTES
    original = doc.layers[0].pixels.copy()
    ctx, _ = context_for(doc)
    tool = smudge(size=9, strength=80)
    points = horizontal(500, 540, 510)
    tool.on_press(ctx, *points[0])
    assert isinstance(tool._scratch, TileScratch)
    for point in points[1:]:
        tool.on_move(ctx, *point)
    tool.on_release(ctx, *points[-1])
    assert not np.array_equal(doc.layers[0].pixels, original)

    doc.history.undo(doc)
    np.testing.assert_array_equal(doc.layers[0].pixels, original)


def test_a_locked_layer_refuses_and_says_so():
    doc = make_rgba_doc()
    layer = doc.layers[0]
    layer.set_locked(True)
    before = layer.pixels.copy()
    ctx, recorder = context_for(doc)
    messages = []
    ctx.show_status = messages.append
    stroke(smudge(strength=80), ctx, horizontal(6, 20, 12))

    np.testing.assert_array_equal(layer.pixels, before)
    assert not doc.history.can_undo
    assert recorder.calls == []
    assert messages == [f"{layer.name} is locked."]


# ----------------------------------------------------------------------
# Mirror and tiling
# ----------------------------------------------------------------------


# Control: one buffer shared by every copy lays the original's pick-up down
# at the mirror image too: red.
def test_a_mirrored_stroke_away_from_the_axis_keeps_a_symmetric_image_symmetric():
    half = pattern_rgba(SIZE.w // 2, SIZE.h)
    pixels = np.concatenate([half, half[:, ::-1]], axis=1)
    doc = make_rgba_doc(pixels)
    ctx, _ = context_for(doc)
    ctx.symmetry = Symmetry(horizontal=True)
    # Size 5 stays more than a dab's width clear of the axis at x = 16.
    stroke(smudge(size=5, hardness=50, strength=70), ctx, [(3, 6), (6, 9), (8, 14)])

    after = doc.layers[0].pixels
    assert not np.array_equal(after, pixels)
    np.testing.assert_array_equal(after, after[:, ::-1])


# Control: keeping a buffer alive across the points its copy missed lets the
# re-entering dab lay down what it carried off the canvas: red.
def test_a_dab_that_leaves_the_canvas_starts_a_fresh_buffer_on_its_way_back():
    """One stroke out past the left edge and back equals the same path split
    into two strokes at the point where the dab is wholly off the canvas,
    since the second stroke's first dab is fresh by construction."""
    options = dict(size=5, tip=TIP_SQUARE, hardness=100, strength=100)
    out = horizontal(10, -6, 12)
    back = horizontal(-6, 10, 12)

    whole = make_rgba_doc()
    ctx, _ = context_for(whole)
    stroke(smudge(**options), ctx, out + back[1:])

    split = make_rgba_doc()
    ctx, _ = context_for(split)
    stroke(smudge(**options), ctx, out)
    stroke(smudge(**options), ctx, back)

    np.testing.assert_array_equal(whole.layers[0].pixels, split.layers[0].pixels)


def test_a_dab_straddling_a_glued_seam_smears_both_halves():
    doc = make_rgba_doc()
    before = doc.layers[0].pixels.copy()
    ctx, _ = context_for(doc)
    ctx.symmetry = Symmetry(tile_horizontal=True)
    w = SIZE.w
    stroke(smudge(size=7, hardness=80, strength=80), ctx, horizontal(w - 4, w - 1, 12))

    changed = (doc.layers[0].pixels != before).any(axis=2)
    assert changed[:, w - 4 :].any(), "the half inside the right edge"
    assert changed[:, :3].any(), "the half wrapped onto the left edge"


def test_each_copy_of_a_run_smears_its_own_neighbourhood_and_no_more():
    """A run of 2 at interval 12: the copy 12 to the right pushes its own
    press patch along exactly as the dab does, from a buffer of its own, and
    the copy at 24 the unlimited lattice adds smears nothing."""
    doc = make_rgba_doc()
    before = doc.layers[0].pixels.copy()
    ctx, _ = context_for(doc)
    ctx.symmetry = Symmetry(tile_horizontal=True, interval_horizontal=12, count_horizontal=2)
    dabs = horizontal(4, 8, 12)
    stroke(smudge(size=5, tip=TIP_SQUARE, hardness=100, strength=100), ctx, dabs)

    expected = expected_push(before, dabs, 5)
    expected = expected_push(expected, [(x + 12, y) for x, y in dabs], 5)
    np.testing.assert_array_equal(doc.layers[0].pixels, expected)
