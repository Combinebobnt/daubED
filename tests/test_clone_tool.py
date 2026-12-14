"""The Clone Stamp: copy from a Ctrl+clicked source, at a fixed offset.

**The hollow-test guard this file is built around**: the fixture is a pattern
rather than a flat background, and it differs from itself at every offset used
below, so a stamp that copied nothing, or copied from the wrong place, cannot
match the expected copy by coincidence. No pixel holds 0 or the transparent
index, which sits away from 0, so a blank or uninitialised read shows up too.

Not part of `test_tools.py`'s stroke tests: those press with no source step and
paint a value onto a flat background, which is a no-op for a copy. The generic
stroke behaviours (cancel, refusal, one undo item) are covered here directly.
"""

from __future__ import annotations

import dataclasses
import math

import numpy as np
import pytest
from membrane_reference import anchored_flood, reference_membrane
from stroke_fixtures import TIERS, apply_tier

from daubed.core.document import Document
from daubed.core.geometry import (
    MAX_SYMMETRY_COPIES,
    SUBPIXEL,
    PatternLattice,
    Point,
    Rect,
    Size,
    Symmetry,
)
from daubed.core.history.scratch import CLONE_THRESHOLD_BYTES, TileScratch
from daubed.core.layer import Layer, PixelKind
from daubed.core.palette import Palette
from daubed.core.selection import Selection
from daubed.core.stamp import (
    aa_box_side,
    blend_through,
    dab_coverage,
    dab_coverage_at,
    fine_box,
    stipple_mask,
)
from daubed.core.transform import PointF
from daubed.tools import clone as clone_module
from daubed.tools.base import MOD_CTRL, ToolContext
from daubed.tools.clone import (
    MATCH_TONE_INDEXED,
    NO_SOURCE_CURSOR,
    TONE_NOT_MATCHED,
    CloneTool,
)
from daubed.tools.clone import MIN_SIZE as CLONE_MIN_SIZE
from daubed.tools.stroke import MAX_SIZE, MAX_SPACING, copy_limit_refusal, disc_mask

SIZE = Size(24, 20)

#: Away from 0 on purpose, and never used by a pixel of the pattern.
TRANSPARENT_INDEX = 5

#: The pattern's values start here, clear of 0 and the transparent index.
PATTERN_FLOOR = 16
PATTERN_SPAN = 240


def pattern(w: int, h: int) -> np.ndarray:
    yy, xx = np.mgrid[0:h, 0:w]
    return (PATTERN_FLOOR + (xx * 7 + yy * 13) % PATTERN_SPAN).astype(np.uint8)


def make_palette() -> Palette:
    entries = np.zeros((256, 4), dtype=np.uint8)
    for i in range(256):
        entries[i] = (i, 255 - i, (i * 5) % 256, 255)
    entries[TRANSPARENT_INDEX, 3] = 0
    return Palette(entries=entries, trns_length=256)


def make_indexed_doc(size: Size = SIZE) -> Document:
    layer = Layer(pixels=pattern(size.w, size.h), name="L0")
    return Document(
        size=size, kind=PixelKind.INDEX8, layers=[layer], palette=make_palette()
    )


def make_rgba_doc(size: Size = SIZE) -> Document:
    base = pattern(size.w, size.h)
    pixels = np.empty((size.h, size.w, 4), dtype=np.uint8)
    pixels[..., 0] = base
    pixels[..., 1] = 255 - base
    pixels[..., 2] = (base.astype(np.int32) * 3 % 256).astype(np.uint8)
    pixels[..., 3] = 255
    return Document(
        size=size, kind=PixelKind.RGBA8, layers=[Layer(pixels=pixels, name="L0")]
    )


DOC_MAKERS = {"indexed": make_indexed_doc, "rgba": make_rgba_doc}


class Recorder:
    """Stands in for the canvas, capturing what the tool asked to redraw."""

    def __init__(self) -> None:
        self.calls: list[tuple[Rect, Layer | None]] = []

    def __call__(self, rect, layer=None) -> None:
        self.calls.append((rect, layer))


def context_for(doc: Document) -> tuple[ToolContext, Recorder, list]:
    """A context plus a list every `show_clone_source` push lands in.

    The marker is recorded because `ToolContext`'s default for it is a no-op,
    so a tool that never pushed would otherwise look exactly like one that did.
    """
    recorder = Recorder()
    marker: list = []
    ctx = ToolContext(document=doc, invalidate=recorder, palette_index=7)
    ctx.show_clone_source = marker.append
    return ctx, recorder, marker


def stroke(tool, ctx, points) -> None:
    """Press at the first point, move through the rest, release at the last."""
    tool.on_press(ctx, *points[0])
    for point in points[1:]:
        tool.on_move(ctx, *point)
    tool.on_release(ctx, *points[-1])


def expected_copy(original, dabs, radius, offset, selection_mask=None):
    """Every dab copied from `original`, the stroke's pixels at press time.

    A reference written without the tool's own geometry: per destination pixel
    of each disc, copy if both it and its source are on the image.
    """
    h, w = original.shape[:2]
    out = original.copy()
    dx, dy = offset
    mask = disc_mask(radius)
    for cx, cy in dabs:
        for my in range(mask.shape[0]):
            for mx in range(mask.shape[1]):
                if not mask[my, mx]:
                    continue
                x, y = cx - radius + mx, cy - radius + my
                sx, sy = x - dx, y - dy
                if not (0 <= x < w and 0 <= y < h and 0 <= sx < w and 0 <= sy < h):
                    continue
                if selection_mask is not None and not selection_mask[y, x]:
                    continue
                out[y, x] = original[sy, sx]
    return out


def horizontal(x0: int, x1: int, y: int) -> list[tuple[int, int]]:
    step = 1 if x1 >= x0 else -1
    return [(x, y) for x in range(x0, x1 + step, step)]


# ----------------------------------------------------------------------
# The fixture is not hollow
# ----------------------------------------------------------------------


@pytest.mark.parametrize(
    "offset", [(2, 0), (5, 2), (6, 0), (-21, 2), (8, 0), (5, 8), (940, 940)]
)
def test_the_fixture_differs_from_itself_at_every_offset_used(offset):
    dx, dy = offset
    assert (7 * dx + 13 * dy) % PATTERN_SPAN != 0


def test_the_fixture_holds_neither_zero_nor_the_transparent_index():
    values = pattern(SIZE.w, SIZE.h)
    assert values.min() >= PATTERN_FLOOR > TRANSPARENT_INDEX > 0


# ----------------------------------------------------------------------
# The tool's shape
# ----------------------------------------------------------------------


def test_the_schema_is_the_brushs_order_with_the_stroke_bounds():
    """Size, Tip, Hardness, Anti-alias, Spacing: the Brush's order, without
    its Edge, Blend or Smoothing, then the Clone Stamp's own Match tone, off.
    Hardness 100 keeps the hard copy the default."""
    schema = {option.name: option for option in CloneTool().options_schema()}
    assert tuple(schema) == (
        "size",
        "tip",
        "hardness",
        "antialias",
        "spacing",
        "match_tone",
    )
    assert schema["match_tone"].default is False
    assert schema["size"].minimum == CLONE_MIN_SIZE == 3
    assert schema["size"].maximum == MAX_SIZE
    assert schema["size"].default == 7
    assert schema["tip"].default == "round"
    assert schema["hardness"].default == 100
    assert schema["antialias"].default is False
    assert schema["spacing"].minimum == 1
    assert schema["spacing"].maximum == MAX_SPACING


def test_the_class_declares_what_the_registry_and_canvas_read():
    tool = CloneTool()
    assert tool.name == "clone"
    assert tool.title == "Clone Stamp"
    assert tool.history_description == "Clone Stamp"
    assert tool.wants_secondary_drag is False
    assert tool.status_tip == ""
    assert tool.is_live is False


# ----------------------------------------------------------------------
# Setting the source
# ----------------------------------------------------------------------


@pytest.mark.parametrize("kind", sorted(DOC_MAKERS))
def test_a_press_with_no_source_does_nothing(kind):
    doc = DOC_MAKERS[kind]()
    before = doc.layers[0].pixels.copy()
    ctx, recorder, marker = context_for(doc)
    tool = CloneTool()
    stroke(tool, ctx, horizontal(5, 9, 5))

    np.testing.assert_array_equal(doc.layers[0].pixels, before)
    assert tool._scratch is None
    assert not doc.history.can_undo
    assert recorder.calls == []
    assert marker == []


def test_ctrl_click_sets_the_source_and_records_nothing():
    doc = make_indexed_doc()
    before = doc.layers[0].pixels.copy()
    ctx, recorder, marker = context_for(doc)
    tool = CloneTool()
    tool.on_press(ctx, 4, 6, MOD_CTRL)
    tool.on_release(ctx, 4, 6, MOD_CTRL)

    assert marker == [Point(4, 6)]
    assert tool._scratch is None
    np.testing.assert_array_equal(doc.layers[0].pixels, before)
    assert not doc.history.can_undo
    assert recorder.calls == []


def test_the_marker_tracks_the_moving_source_and_stays_on_it_after_release():
    """Not back on the anchor: with the offset fixed, the anchor is a source
    no later press can reach."""
    doc = make_indexed_doc()
    ctx, _, marker = context_for(doc)
    tool = CloneTool()
    tool.on_press(ctx, 4, 6, MOD_CTRL)
    stroke(tool, ctx, horizontal(10, 12, 8))

    # The first press fixes the offset at (6, 2), so it samples the anchor.
    assert marker == [
        Point(4, 6),
        Point(4, 6),
        Point(5, 6),
        Point(6, 6),
        Point(6, 6),
    ]
    assert tool._anchor == Point(4, 6)


def test_hovering_after_a_stroke_keeps_the_marker_at_the_offset():
    doc = make_indexed_doc()
    ctx, _, marker = context_for(doc)
    tool = CloneTool()
    tool.on_press(ctx, 4, 6, MOD_CTRL)
    stroke(tool, ctx, horizontal(10, 12, 8))
    tool.on_hover(ctx, 20, 15)
    tool.on_hover(ctx, -3, 1)

    # Offset (6, 2), and a pointer off the image still has a source.
    assert marker[-2:] == [Point(14, 13), Point(-9, -1)]
    assert tool._anchor == Point(4, 6)


def test_the_marker_rests_on_the_release_points_source_not_the_last_moves():
    """Released away from the last move: the release point is where the
    pointer is, so it is what a later tool switch puts the marker back at."""
    doc = make_indexed_doc()
    ctx, _, marker = context_for(doc)
    tool = CloneTool()
    tool.on_press(ctx, 4, 6, MOD_CTRL)
    tool.on_press(ctx, 10, 8)
    tool.on_move(ctx, 11, 8)
    tool.on_release(ctx, 13, 9)
    assert marker[-1] == Point(7, 7)
    tool.stand_down(ctx)
    tool.adopt_selection(ctx)
    assert marker[-1] == Point(7, 7)


def test_a_cancelled_press_leaves_the_marker_on_the_press_points_source():
    """Cancelled before any move: the press is the last place the pointer was
    seen, not the hover before it."""
    doc = make_indexed_doc()
    ctx, _, marker = context_for(doc)
    tool = CloneTool()
    tool.on_press(ctx, 4, 6, MOD_CTRL)
    stroke(tool, ctx, horizontal(10, 12, 8))
    tool.on_hover(ctx, 20, 15)
    tool.on_press(ctx, 15, 10)
    tool.on_cancel(ctx)
    assert marker[-1] == Point(9, 8)


def test_hovering_before_the_first_stroke_leaves_the_marker_on_the_anchor():
    """**Named control.** With no offset fixed yet, the next press decides
    where the source sits relative to it, so the anchor is the only answer."""
    doc = make_indexed_doc()
    ctx, _, marker = context_for(doc)
    tool = CloneTool()
    tool.on_press(ctx, 4, 6, MOD_CTRL)
    tool.on_release(ctx, 4, 6, MOD_CTRL)
    tool.on_hover(ctx, 20, 15)
    assert marker == [Point(4, 6)]


def test_a_new_ctrl_click_puts_a_hovering_marker_back_on_the_anchor():
    doc = make_indexed_doc()
    ctx, _, marker = context_for(doc)
    tool = CloneTool()
    tool.on_press(ctx, 4, 6, MOD_CTRL)
    stroke(tool, ctx, horizontal(10, 12, 8))
    tool.on_press(ctx, 2, 3, MOD_CTRL)
    tool.on_release(ctx, 2, 3, MOD_CTRL)
    tool.on_hover(ctx, 20, 15)
    assert marker[-1] == Point(2, 3)


# ----------------------------------------------------------------------
# Copying
# ----------------------------------------------------------------------


@pytest.mark.parametrize("kind", sorted(DOC_MAKERS))
def test_a_stroke_copies_from_the_source_at_the_press_offset(kind):
    doc = DOC_MAKERS[kind]()
    original = doc.layers[0].pixels.copy()
    ctx, _, _ = context_for(doc)
    tool = CloneTool()
    tool.set_option("size", 5)
    tool.on_press(ctx, 4, 4, MOD_CTRL)
    points = horizontal(9, 14, 6)
    stroke(tool, ctx, points)

    expected = expected_copy(original, points, 2, (5, 2))
    np.testing.assert_array_equal(doc.layers[0].pixels, expected)
    assert not np.array_equal(expected, original)


@pytest.mark.parametrize("kind", sorted(DOC_MAKERS))
def test_a_self_overlapping_stroke_copies_the_pixels_as_they_were_at_the_press(kind):
    """**Named control 1.** Source two pixels behind a rightward drag, so every
    dab's source lands on what an earlier dab of the same stroke wrote. Read
    live, the stroke drags its own output forward; read from the scratch, the
    result is one clean copy of the original."""
    doc = DOC_MAKERS[kind]()
    original = doc.layers[0].pixels.copy()
    ctx, _, _ = context_for(doc)
    tool = CloneTool()
    tool.set_option("size", 3)
    tool.on_press(ctx, 4, 10, MOD_CTRL)
    points = horizontal(6, 18, 10)
    stroke(tool, ctx, points)

    expected = expected_copy(original, points, 1, (2, 0))
    np.testing.assert_array_equal(doc.layers[0].pixels, expected)


def test_the_offset_survives_across_strokes():
    doc = make_indexed_doc()
    ctx, _, _ = context_for(doc)
    tool = CloneTool()
    tool.set_option("size", 3)
    tool.on_press(ctx, 4, 4, MOD_CTRL)
    stroke(tool, ctx, horizontal(6, 8, 4))

    between = doc.layers[0].pixels.copy()
    second = horizontal(12, 15, 14)
    stroke(tool, ctx, second)

    # Still (2, 0): the second stroke samples two pixels left of itself, not
    # the anchor.
    expected = expected_copy(between, second, 1, (2, 0))
    np.testing.assert_array_equal(doc.layers[0].pixels, expected)
    assert len(doc.history.undo_items()) == 2


def test_a_new_ctrl_click_resets_the_offset():
    doc = make_indexed_doc()
    ctx, _, marker = context_for(doc)
    tool = CloneTool()
    tool.set_option("size", 3)
    tool.on_press(ctx, 4, 4, MOD_CTRL)
    stroke(tool, ctx, horizontal(6, 8, 4))

    tool.on_press(ctx, 3, 12, MOD_CTRL)
    assert marker[-1] == Point(3, 12)
    between = doc.layers[0].pixels.copy()
    second = horizontal(8, 11, 14)
    stroke(tool, ctx, second)

    expected = expected_copy(between, second, 1, (5, 2))
    np.testing.assert_array_equal(doc.layers[0].pixels, expected)


@pytest.mark.parametrize("kind", sorted(DOC_MAKERS))
def test_a_dab_shrinks_where_its_source_leaves_the_image(kind):
    """The source is three pixels off the left edge at the stroke's start: the
    part of each dab whose source is off-image keeps its pixels, rather than
    wrapping round to the right-hand side or raising."""
    doc = DOC_MAKERS[kind]()
    original = doc.layers[0].pixels.copy()
    ctx, _, _ = context_for(doc)
    tool = CloneTool()
    tool.set_option("size", 7)
    tool.on_press(ctx, 0, 10, MOD_CTRL)
    points = horizontal(6, 8, 10)
    stroke(tool, ctx, points)

    expected = expected_copy(original, points, 3, (6, 0))
    np.testing.assert_array_equal(doc.layers[0].pixels, expected)
    # Column 3 is the dab's left edge, whose source is column -3.
    np.testing.assert_array_equal(doc.layers[0].pixels[:, 3], original[:, 3])


@pytest.mark.parametrize("kind", sorted(DOC_MAKERS))
def test_a_dab_shrinks_where_its_destination_leaves_the_image(kind):
    doc = DOC_MAKERS[kind]()
    original = doc.layers[0].pixels.copy()
    ctx, _, _ = context_for(doc)
    tool = CloneTool()
    tool.set_option("size", 7)
    tool.on_press(ctx, 22, 17, MOD_CTRL)
    points = horizontal(1, 0, 19)
    stroke(tool, ctx, points)

    expected = expected_copy(original, points, 3, (-21, 2))
    np.testing.assert_array_equal(doc.layers[0].pixels, expected)
    # Nothing wrapped onto the far edges of the image.
    np.testing.assert_array_equal(doc.layers[0].pixels[:, -4:], original[:, -4:])
    np.testing.assert_array_equal(doc.layers[0].pixels[:4], original[:4])


def test_a_source_wholly_off_the_image_paints_and_records_nothing():
    doc = make_indexed_doc()
    before = doc.layers[0].pixels.copy()
    ctx, recorder, _ = context_for(doc)
    tool = CloneTool()
    tool.set_option("size", 5)
    tool.on_press(ctx, -30, 5, MOD_CTRL)
    stroke(tool, ctx, horizontal(4, 8, 5))

    np.testing.assert_array_equal(doc.layers[0].pixels, before)
    assert not doc.history.can_undo
    assert recorder.calls == []


@pytest.mark.parametrize("kind", sorted(DOC_MAKERS))
def test_the_selection_limits_where_pixels_land_not_where_they_are_read(kind):
    doc = DOC_MAKERS[kind]()
    original = doc.layers[0].pixels.copy()
    region = Rect(12, 4, 6, 6)
    doc.selection = Selection.from_rect(region)
    ctx, _, _ = context_for(doc)
    tool = CloneTool()
    tool.set_option("size", 5)
    # The source sits wholly outside the selection.
    tool.on_press(ctx, 2, 7, MOD_CTRL)
    points = horizontal(10, 20, 7)
    stroke(tool, ctx, points)

    allowed = np.zeros((SIZE.h, SIZE.w), dtype=bool)
    allowed[region.slices()] = True
    expected = expected_copy(original, points, 2, (8, 0), allowed)
    np.testing.assert_array_equal(doc.layers[0].pixels, expected)
    assert not np.array_equal(expected, original)


# ----------------------------------------------------------------------
# The stroke behaviours every stroke tool owes
# ----------------------------------------------------------------------


@pytest.mark.parametrize("kind", sorted(DOC_MAKERS))
def test_a_whole_stroke_is_one_history_item_and_undo_restores_it(kind):
    doc = DOC_MAKERS[kind]()
    before = doc.layers[0].pixels.copy()
    ctx, _, _ = context_for(doc)
    tool = CloneTool()
    tool.on_press(ctx, 3, 3, MOD_CTRL)
    stroke(tool, ctx, horizontal(8, 16, 9))
    after = doc.layers[0].pixels.copy()
    assert not np.array_equal(before, after)

    assert len(doc.history.undo_items()) == 1
    assert doc.history.undo_description == "Clone Stamp"
    doc.history.undo(doc)
    np.testing.assert_array_equal(doc.layers[0].pixels, before)
    doc.history.redo(doc)
    np.testing.assert_array_equal(doc.layers[0].pixels, after)


def test_cancelling_a_stroke_puts_the_pixels_back_and_records_nothing():
    doc = make_indexed_doc()
    before = doc.layers[0].pixels.copy()
    ctx, _, marker = context_for(doc)
    tool = CloneTool()
    tool.on_press(ctx, 3, 3, MOD_CTRL)
    tool.on_press(ctx, 8, 9)
    tool.on_move(ctx, 14, 9)
    assert not np.array_equal(doc.layers[0].pixels, before)
    tool.on_cancel(ctx)

    np.testing.assert_array_equal(doc.layers[0].pixels, before)
    assert not doc.history.can_undo
    # Offset (5, 6): left where the last move put it, not back on (3, 3).
    assert marker[-1] == Point(9, 3)


def test_each_segment_invalidates_a_rect_naming_the_layer():
    doc = make_indexed_doc()
    ctx, recorder, _ = context_for(doc)
    tool = CloneTool()
    tool.set_option("size", 3)
    tool.on_press(ctx, 3, 3, MOD_CTRL)
    tool.on_press(ctx, 8, 9)
    assert recorder.calls == [(Rect(7, 8, 3, 3), doc.layers[0])]


@pytest.mark.parametrize("refusal", ["locked", "hidden"])
def test_a_refused_layer_paints_nothing_and_does_not_fix_the_offset(refusal):
    doc = make_indexed_doc()
    layer = doc.layers[0]
    if refusal == "locked":
        layer.set_locked(True)
    else:
        layer.set_visible(False)
    before = layer.pixels.copy()
    ctx, recorder, _ = context_for(doc)
    messages = []
    ctx.show_status = messages.append
    tool = CloneTool()
    tool.set_option("size", 3)
    tool.on_press(ctx, 4, 4, MOD_CTRL)
    stroke(tool, ctx, horizontal(6, 9, 4))

    np.testing.assert_array_equal(layer.pixels, before)
    assert not doc.history.can_undo
    assert recorder.calls == []
    assert messages == [f"{layer.name} is {refusal}."], "said once, not twice"

    # The press that is accepted is the one that fixes the offset.
    layer.set_locked(False)
    layer.set_visible(True)
    points = horizontal(9, 12, 12)
    stroke(tool, ctx, points)
    expected = expected_copy(before, points, 1, (5, 8))
    np.testing.assert_array_equal(layer.pixels, expected)
    assert len(messages) == 1, "an accepted stroke says nothing"


def test_a_large_layer_notes_the_source_tiles_before_reading_them():
    """**Named control 2.** 2048x2048 indexed is exactly the size a tile
    scratch opens at, and the source sits in a tile the destination never
    touches, so nothing but the tool's own note has captured it."""
    size = Size(2048, 2048)
    doc = make_indexed_doc(size)
    assert doc.layers[0].pixels.nbytes == CLONE_THRESHOLD_BYTES
    original = doc.layers[0].pixels.copy()
    ctx, _, _ = context_for(doc)
    tool = CloneTool()
    tool.set_option("size", 5)
    tool.on_press(ctx, 60, 60, MOD_CTRL)
    points = horizontal(1000, 1004, 1000)
    tool.on_press(ctx, *points[0])
    assert isinstance(tool._scratch, TileScratch)
    for point in points[1:]:
        tool.on_move(ctx, *point)
    tool.on_release(ctx, *points[-1])

    # The offset is (940, 940), so the 20x20 window at 990 copies from 50.
    local = [(x - 990, y - 990) for x, y in points]
    footprint = np.zeros((20, 20), dtype=bool)
    for cx, cy in local:
        footprint[cy - 2 : cy + 3, cx - 2 : cx + 3] |= disc_mask(2)
    expected = original[990:1010, 990:1010].copy()
    expected[footprint] = original[50:70, 50:70][footprint]
    assert not np.array_equal(expected, original[990:1010, 990:1010])

    changed = doc.layers[0].pixels != original
    np.testing.assert_array_equal(doc.layers[0].pixels[990:1010, 990:1010], expected)
    changed[990:1010, 990:1010] = False
    assert not changed.any()

    doc.history.undo(doc)
    np.testing.assert_array_equal(doc.layers[0].pixels, original)


# ----------------------------------------------------------------------
# The marker across tool switches and document swaps
# ----------------------------------------------------------------------


def test_standing_down_with_no_source_pushes_nothing():
    """**Named control.** The window stands every inactive tool down at every
    selection change, so a tool holding nothing must not clear the shared
    marker slot."""
    doc = make_indexed_doc()
    ctx, _, marker = context_for(doc)
    tool = CloneTool()
    tool.stand_down(ctx)
    tool.adopt_selection(ctx)
    assert marker == []


def test_standing_down_hides_the_marker_and_adopting_puts_it_back():
    doc = make_indexed_doc()
    ctx, _, marker = context_for(doc)
    tool = CloneTool()
    tool.on_press(ctx, 4, 6, MOD_CTRL)
    tool.stand_down(ctx)
    assert marker == [Point(4, 6), None]
    tool.adopt_selection(ctx)
    assert marker == [Point(4, 6), None, Point(4, 6)]
    assert tool._anchor == Point(4, 6)


def test_adopting_after_a_stroke_puts_the_marker_at_the_last_pointers_source():
    """Not the stale anchor: switching away and back keeps the offset, so the
    marker returns to where the pointer was last seen, at that offset."""
    doc = make_indexed_doc()
    ctx, _, marker = context_for(doc)
    tool = CloneTool()
    tool.on_press(ctx, 4, 6, MOD_CTRL)
    stroke(tool, ctx, horizontal(10, 12, 8))
    tool.on_hover(ctx, 20, 15)
    tool.stand_down(ctx)
    assert marker[-1] is None
    tool.adopt_selection(ctx)
    assert marker[-1] == Point(14, 13)


def test_a_document_swap_drops_the_source():
    """**Named control.** An anchor is a point in one image: carried into
    another it would copy from coordinates that mean nothing there."""
    first = make_indexed_doc()
    second = make_indexed_doc()
    second.layers[0].pixels[:] = pattern(SIZE.w, SIZE.h)[::-1, ::-1]
    before = second.layers[0].pixels.copy()
    first_ctx, _, _ = context_for(first)
    second_ctx, recorder, marker = context_for(second)
    tool = CloneTool()
    tool.on_press(first_ctx, 3, 3, MOD_CTRL)

    tool.adopt_selection(second_ctx)
    assert marker == []
    assert tool.cursor_at(second_ctx, 5, 5) == NO_SOURCE_CURSOR
    stroke(tool, second_ctx, horizontal(8, 14, 9))
    np.testing.assert_array_equal(second.layers[0].pixels, before)
    assert not second.history.can_undo
    assert recorder.calls == []

    # Nor does it come back on returning to the first image.
    assert tool.cursor_at(first_ctx, 5, 5) == NO_SOURCE_CURSOR


def test_hovering_another_document_does_not_drop_the_source():
    """**Named control.** The cursor is asked on every mouse move, so a
    query that dropped the anchor would forget the source merely because the
    pointer crossed another image. It reports no source there and keeps it."""
    first = make_indexed_doc()
    second = make_indexed_doc()
    first_ctx, _, _ = context_for(first)
    second_ctx, _, _ = context_for(second)
    tool = CloneTool()
    tool.on_press(first_ctx, 3, 4, MOD_CTRL)

    assert tool.cursor_at(second_ctx, 5, 5) == NO_SOURCE_CURSOR
    assert tool.cursor_at(first_ctx, 5, 5) is None
    assert tool._anchor == Point(3, 4)


def test_hovering_another_document_does_not_move_the_marker():
    """**Named control.** The offset describes the first image, so a pointer
    over another says nothing about where the source is, and must not count
    as the last place the pointer was seen."""
    first = make_indexed_doc()
    second = make_indexed_doc()
    first_ctx, _, first_marker = context_for(first)
    second_ctx, _, second_marker = context_for(second)
    tool = CloneTool()
    tool.on_press(first_ctx, 4, 6, MOD_CTRL)
    stroke(tool, first_ctx, horizontal(10, 12, 8))
    tool.on_hover(second_ctx, 20, 15)
    assert second_marker == []

    tool.adopt_selection(first_ctx)
    assert first_marker[-1] == Point(6, 6), "the release point's source"


def test_a_press_on_another_document_still_refuses_to_clone_from_the_first():
    """**Named control.** Hover keeping the source must not let it copy across
    documents: with no switch in between to drop it, the press itself refuses
    and drops it, so it does not come back on returning either."""
    first = make_indexed_doc()
    second = make_indexed_doc()
    second.layers[0].pixels[:] = pattern(SIZE.w, SIZE.h)[::-1, ::-1]
    before = second.layers[0].pixels.copy()
    first_ctx, _, _ = context_for(first)
    second_ctx, recorder, _ = context_for(second)
    tool = CloneTool()
    tool.on_press(first_ctx, 3, 3, MOD_CTRL)
    tool.cursor_at(second_ctx, 5, 5)

    stroke(tool, second_ctx, horizontal(8, 14, 9))
    np.testing.assert_array_equal(second.layers[0].pixels, before)
    assert not second.history.can_undo
    assert recorder.calls == []
    assert tool.cursor_at(first_ctx, 5, 5) == NO_SOURCE_CURSOR


def test_the_cursor_says_there_is_no_source_until_one_is_set():
    doc = make_indexed_doc()
    ctx, _, _ = context_for(doc)
    tool = CloneTool()
    assert tool.cursor_at(ctx, 5, 5) == NO_SOURCE_CURSOR
    tool.on_press(ctx, 4, 6, MOD_CTRL)
    assert tool.cursor_at(ctx, 5, 5) is None


# ----------------------------------------------------------------------
# Mirror painting
# ----------------------------------------------------------------------

MIRROR_SYMMETRIES = {
    "h": Symmetry(horizontal=True),
    "v": Symmetry(vertical=True),
    "both": Symmetry(horizontal=True, vertical=True),
}


def expected_mirrored_copy(original, dabs, radius, offset, symmetry):
    """The primary copy in the top-left quarter, and in each mirrored quarter
    the mirror image of that copy: the same copy made on the mirrored image
    and mirrored back. Written without reflecting any offset, so it cannot
    share a mistake with the tool's own arithmetic."""
    h, w = original.shape[:2]
    out = original.copy()
    for flip_h in (False, True) if symmetry.horizontal else (False,):
        for flip_v in (False, True) if symmetry.vertical else (False,):
            axes = tuple(axis for axis, on in ((1, flip_h), (0, flip_v)) if on)
            source = np.flip(original, axes) if axes else original
            copy = expected_copy(source, dabs, radius, offset)
            copy = np.flip(copy, axes) if axes else copy
            rows = slice(h // 2, h) if flip_v else slice(0, h // 2)
            cols = slice(w // 2, w) if flip_h else slice(0, w // 2)
            out[rows, cols] = copy[rows, cols]
    return out


@pytest.mark.parametrize("symmetry", sorted(MIRROR_SYMMETRIES))
@pytest.mark.parametrize("kind", sorted(DOC_MAKERS))
def test_a_mirrored_clone_copies_the_mirror_image_of_the_primary_copy(kind, symmetry):
    """Through the unreflected offset, a mirrored destination would copy a
    translated patch of some other region, the mirror image of nothing."""
    doc = DOC_MAKERS[kind]()
    original = doc.layers[0].pixels.copy()
    ctx, _, _ = context_for(doc)
    ctx.symmetry = MIRROR_SYMMETRIES[symmetry]
    tool = CloneTool()
    tool.set_option("size", 5)
    tool.on_press(ctx, 8, 12, MOD_CTRL)
    tool.on_release(ctx, 8, 12, MOD_CTRL)
    points = horizontal(3, 6, 4)
    stroke(tool, ctx, points)

    expected = expected_mirrored_copy(original, points, 2, (-5, -8), ctx.symmetry)
    np.testing.assert_array_equal(doc.layers[0].pixels, expected)
    h, w = original.shape[:2]
    far = (slice(0, h // 2), slice(w // 2, w)) if ctx.symmetry.horizontal else (
        slice(h // 2, h),
        slice(0, w // 2),
    )
    assert not np.array_equal(expected[far], original[far]), "the twin copied nothing"


def expected_crossing_copy(original, dabs, radius, offset, twin_first=False):
    """Dab by dab, each copy and then its horizontal twin written in turn,
    every one reading `original`: where they overlap, the later one wins."""
    h, w = original.shape[:2]
    dx, dy = offset
    mask = disc_mask(radius)
    out = original.copy()
    for x, y in dabs:
        stamps = [((x, y), (dx, dy)), ((w - 1 - x, y), (-dx, dy))]
        for (cx, cy), (sdx, sdy) in stamps[::-1] if twin_first else stamps:
            for my, mx in zip(*np.nonzero(mask)):
                px, py = cx - radius + mx, cy - radius + my
                sx, sy = px - sdx, py - sdy
                if 0 <= px < w and 0 <= py < h and 0 <= sx < w and 0 <= sy < h:
                    out[py, px] = original[sy, sx]
    return out


@pytest.mark.parametrize("kind", sorted(DOC_MAKERS))
def test_a_mirrored_clone_stroke_crossing_the_line_keeps_the_later_copy(kind):
    """The help page's promise for a stroke over the centre line: copy and
    twin overlap there, and whichever was written later shows."""
    doc = DOC_MAKERS[kind]()
    original = doc.layers[0].pixels.copy()
    ctx, _, _ = context_for(doc)
    ctx.symmetry = Symmetry(horizontal=True)
    tool = CloneTool()
    tool.set_option("size", 5)
    tool.on_press(ctx, 13, 12, MOD_CTRL)
    tool.on_release(ctx, 13, 12, MOD_CTRL)
    points = horizontal(9, 13, 4)  # over the line, and not its own mirror
    stroke(tool, ctx, points)

    pixels = doc.layers[0].pixels
    expected = expected_crossing_copy(original, points, 2, (-4, -8))
    np.testing.assert_array_equal(pixels, expected)
    # Not hollow: the overlap is no exact mirror, and the order is visible.
    assert not np.array_equal(pixels, np.flip(pixels, axis=1))
    reordered = expected_crossing_copy(original, points, 2, (-4, -8), twin_first=True)
    assert not np.array_equal(expected, reordered)


# ----------------------------------------------------------------------
# Tiling: the image is a torus on each glued axis
# ----------------------------------------------------------------------

TILE_H = Symmetry(tile_horizontal=True)
TILE_BOTH = Symmetry(tile_horizontal=True, tile_vertical=True)


def expected_torus_copy(original, dabs, radius, offset, symmetry):
    """Every dab copied from `original` with the image a torus on each tiled
    axis: a destination pixel `q` anywhere on the lattice lands at
    `q mod size` and takes `original[(q - offset) mod size]`. An untiled axis
    keeps `expected_copy`'s rule, both ends on the image."""
    h, w = original.shape[:2]
    out = original.copy()
    dx, dy = offset
    mask = disc_mask(radius)
    for cx, cy in dabs:
        for my, mx in zip(*np.nonzero(mask)):
            x, y = cx - radius + mx, cy - radius + my
            sx, sy = x - dx, y - dy
            if symmetry.tile_horizontal:
                x, sx = x % w, sx % w
            if symmetry.tile_vertical:
                y, sy = y % h, sy % h
            if 0 <= x < w and 0 <= y < h and 0 <= sx < w and 0 <= sy < h:
                out[y, x] = original[sy, sx]
    return out


#: (symmetry, anchor, stroke): a source reaching past the right edge, a
#: destination reaching past it, and both reaching past the top-left corner.
SEAM_CASES = {
    "source-across": (TILE_H, (22, 10), horizontal(9, 12, 10)),
    "destination-across": (TILE_H, (8, 10), horizontal(21, 23, 10)),
    "both-across-a-corner": (TILE_BOTH, (22, 18), [(3, 2), (2, 1), (1, 1)]),
}


# Control: `_stamp` treating no axis as glued keeps today's shrinking, so the
# pixels whose source or destination crosses the seam stay put: red.
@pytest.mark.parametrize("case", sorted(SEAM_CASES))
@pytest.mark.parametrize("kind", sorted(DOC_MAKERS))
def test_a_tiled_clone_copies_across_the_seam(kind, case):
    symmetry, anchor, points = SEAM_CASES[case]
    doc = DOC_MAKERS[kind]()
    original = doc.layers[0].pixels.copy()
    ctx, _, _ = context_for(doc)
    ctx.symmetry = symmetry
    tool = CloneTool()
    tool.set_option("size", 5)
    tool.on_press(ctx, *anchor, MOD_CTRL)
    stroke(tool, ctx, points)

    offset = (points[0][0] - anchor[0], points[0][1] - anchor[1])
    expected = expected_torus_copy(original, points, 2, offset, symmetry)
    assert not np.array_equal(expected, expected_copy(original, points, 2, offset))
    np.testing.assert_array_equal(doc.layers[0].pixels, expected)
    assert len(doc.history.undo_items()) == 1


# Control: `_stamp` treating no axis as glued paints nothing at x = 10, red.
# Giving each tiled copy the primary's offset plus its translation stays green:
# on a glued axis the two read the same pixel modulo the image size.
@pytest.mark.parametrize("kind", sorted(DOC_MAKERS))
def test_a_press_on_a_ghost_tile_clones_the_anchor_into_the_real_one(kind):
    """Tiling Horizontal draws ghost tiles beside the image, and a press on
    one paints the real tile: Ctrl+click at x = 5,
    press at `w + 10`, and the real x = 10 receives the anchor's pixels."""
    doc = DOC_MAKERS[kind]()
    original = doc.layers[0].pixels.copy()
    ctx, _, _ = context_for(doc)
    ctx.symmetry = TILE_H
    tool = CloneTool()
    tool.set_option("size", 5)
    tool.on_press(ctx, 5, 10, MOD_CTRL)
    stroke(tool, ctx, [(SIZE.w + 10, 10)])

    pixels = doc.layers[0].pixels
    np.testing.assert_array_equal(pixels[8:13, 10], original[8:13, 5])
    np.testing.assert_array_equal(
        pixels, expected_torus_copy(original, [(SIZE.w + 10, 10)], 2, (SIZE.w + 5, 0), TILE_H)
    )


# Control: dropping the note of either wrapped source piece trips
# `TileScratch.window`'s assert, red.
def test_a_large_layer_notes_each_wrapped_source_piece_before_reading_it():
    """2048x2048 indexed opens a tile scratch. The source straddles the right
    edge, in tile columns 15 and 0, and the destination sits in column 7, so
    only the source's own notes have captured either piece."""
    size = Size(2048, 2048)
    doc = make_indexed_doc(size)
    original = doc.layers[0].pixels.copy()
    ctx, _, _ = context_for(doc)
    ctx.symmetry = TILE_H
    tool = CloneTool()
    tool.set_option("size", 5)
    tool.on_press(ctx, 2046, 1000, MOD_CTRL)
    points = horizontal(1000, 1003, 1000)
    tool.on_press(ctx, *points[0])
    assert isinstance(tool._scratch, TileScratch)
    for point in points[1:]:
        tool.on_move(ctx, *point)
    tool.on_release(ctx, *points[-1])

    expected = expected_torus_copy(original, points, 2, (-1046, 0), TILE_H)
    np.testing.assert_array_equal(doc.layers[0].pixels, expected)
    doc.history.undo(doc)
    np.testing.assert_array_equal(doc.layers[0].pixels, original)


# Control: calling the guard after the offset is fixed lets the refused press
# fix (2, 1), red.
def test_a_press_refused_at_the_copy_limit_does_not_fix_the_offset():
    """A 4x4 image tiled both ways refuses a size-65 press, saying so once
    and painting nothing; the accepted press after it fixes the offset."""
    size = Size(4, 4)
    doc = make_indexed_doc(size)
    before = doc.layers[0].pixels.copy()
    ctx, recorder, _ = context_for(doc)
    messages = []
    ctx.show_status = messages.append
    ctx.symmetry = TILE_BOTH
    tool = CloneTool()
    tool.on_press(ctx, 0, 0, MOD_CTRL)
    tool.set_option("size", MAX_SIZE)
    stroke(tool, ctx, [(2, 1)])

    assert messages == [copy_limit_refusal(TILE_BOTH.copy_bound(size, MAX_SIZE // 2))]
    np.testing.assert_array_equal(doc.layers[0].pixels, before)
    assert recorder.calls == []
    assert not doc.history.can_undo

    tool.set_option("size", 3)
    stroke(tool, ctx, [(3, 3)])
    expected = expected_torus_copy(before, [(3, 3)], 1, (3, 3), TILE_BOTH)
    assert not np.array_equal(
        expected, expected_torus_copy(before, [(3, 3)], 1, (2, 1), TILE_BOTH)
    )
    np.testing.assert_array_equal(doc.layers[0].pixels, expected)
    assert len(messages) == 1, "an accepted stroke says nothing"


# ----------------------------------------------------------------------
# Tiling at an interval below the image size: each copy keeps the offset
# ----------------------------------------------------------------------

#: Wide enough for two intervals, 16 dividing it and 24 not.
WIDE = Size(64, 20)


def expected_interval_copy(original, dabs, radius, offset, interval, glued):
    """Every dab and each of its copies `interval` apart across, cloned with
    the primary's offset: a destination pixel `q` on the image takes
    `original[q - offset]`, the source read modulo the image width when
    `glued` and the pixel left alone where the source leaves the image when
    not. Every copy reads through the same offset, so where two overlap they
    write the same pixel. `glued` is the case's own answer, written without
    `Symmetry.glued`."""
    h, w = original.shape[:2]
    out = original.copy()
    dx, dy = offset
    mask = disc_mask(radius)
    reach = w // interval + 2
    for cx, cy in dabs:
        for k in range(-reach, reach + 1):
            for my, mx in zip(*np.nonzero(mask)):
                x, y = cx + k * interval - radius + mx, cy - radius + my
                sx, sy = x - dx, y - dy
                if glued:
                    sx %= w
                if 0 <= x < w and 0 <= y < h and 0 <= sx < w and 0 <= sy < h:
                    out[y, x] = original[sy, sx]
    return out


# Control: `Symmetry.glued` returning the toggle state alone wraps the copy at
# x = 6 at interval 24 instead of leaving it, red; `_stamp` treating no axis as
# glued shrinks the copies at 14 and -2 at interval 16, red.
@pytest.mark.parametrize("interval,glued", [(16, True), (24, False)])
@pytest.mark.parametrize("kind", sorted(DOC_MAKERS))
def test_a_copy_at_an_interval_clones_through_the_primarys_offset(kind, interval, glued):
    """Ctrl+click at x = 5, stroke at x = 30 to 32: every copy reads 25 to its
    left, its own neighbourhood, as Mirror's conjugation rule has it for a
    translation. Width 64 at interval 16 is glued, so the copy at x = 14,
    whose source is off the left edge, reads it modulo 64 (not modulo the
    interval); at interval 24 it is not, so the copy at x = 6 paints nothing
    and the one at 54 copies from 29."""
    doc = DOC_MAKERS[kind](WIDE)
    original = doc.layers[0].pixels.copy()
    ctx, _, _ = context_for(doc)
    ctx.symmetry = Symmetry(tile_horizontal=True, interval_horizontal=interval)
    tool = CloneTool()
    tool.set_option("size", 5)
    tool.on_press(ctx, 5, 10, MOD_CTRL)
    points = horizontal(30, 32, 10)
    stroke(tool, ctx, points)

    expected = expected_interval_copy(original, points, 2, (25, 0), interval, glued)
    other = expected_interval_copy(original, points, 2, (25, 0), interval, not glued)
    assert not np.array_equal(expected, other), "the premise: gluing shows"
    assert not np.array_equal(expected, expected_copy(original, points, 2, (25, 0)))
    np.testing.assert_array_equal(doc.layers[0].pixels, expected)
    assert len(doc.history.undo_items()) == 1
    doc.history.undo(doc)
    np.testing.assert_array_equal(doc.layers[0].pixels, original)


def expected_run_copy(original, dabs, radius, offset, interval, count):
    """Every dab and the next `count - 1` copies `interval` apart to its
    right, cloned with the primary's offset and planar: a destination pixel
    whose source leaves the image is left alone, never wrapped."""
    h, w = original.shape[:2]
    out = original.copy()
    dx, dy = offset
    mask = disc_mask(radius)
    for cx, cy in dabs:
        for k in range(count):
            for my, mx in zip(*np.nonzero(mask)):
                x, y = cx + k * interval - radius + mx, cy - radius + my
                sx, sy = x - dx, y - dy
                if 0 <= x < w and 0 <= y < h and 0 <= sx < w and 0 <= sy < h:
                    out[y, x] = original[sy, sx]
    return out


# Control: `Symmetry.glued` ignoring the counts glues width 64 at interval 16,
# so the third copy reads its source wrapped instead of painting nothing, red.
@pytest.mark.parametrize("kind", sorted(DOC_MAKERS))
def test_a_run_clones_planar_even_at_an_interval_that_glues(kind):
    """Ctrl+click at x = 40, stroke at x = 5 to 7 with a run of 3 at interval
    16 on width 64: every copy reads 35 to its right. Unlimited, that
    interval glues, but a finite run is not a torus, so the copy at 37,
    whose source is off the right edge, paints nothing."""
    doc = DOC_MAKERS[kind](WIDE)
    original = doc.layers[0].pixels.copy()
    ctx, _, _ = context_for(doc)
    ctx.symmetry = Symmetry(tile_horizontal=True, interval_horizontal=16, count_horizontal=3)
    tool = CloneTool()
    tool.set_option("size", 5)
    tool.on_press(ctx, 40, 10, MOD_CTRL)
    points = horizontal(5, 7, 10)
    stroke(tool, ctx, points)

    expected = expected_run_copy(original, points, 2, (-35, 0), 16, 3)
    wrapped = expected_interval_copy(original, points, 2, (-35, 0), 16, True)
    assert not np.array_equal(expected[:, 30:46], wrapped[:, 30:46]), "the premise: wrap shows"
    np.testing.assert_array_equal(doc.layers[0].pixels, expected)
    assert len(doc.history.undo_items()) == 1


# ----------------------------------------------------------------------
# A source picked on the ring of tile copies is the image pixel shown there
# ----------------------------------------------------------------------


def ring_context(doc: Document, symmetry: Symmetry | None = None, preview: bool = True):
    """`preview` stands for the canvas drawing a full 3x3 ring of copies,
    passed in `ring_axes` apart from `symmetry` the way the window does."""
    ctx, recorder, marker = context_for(doc)
    ctx.ring_axes = (True, True) if preview else (False, False)
    if symmetry is not None:
        ctx.symmetry = symmetry
    return ctx, recorder, marker


def paint_after_pick(doc, click, points, *, symmetry=None, preview=True, size=5):
    """Ctrl+click `click`, stroke `points`, and return the layer's pixels."""
    ctx, _, _ = ring_context(doc, symmetry, preview)
    tool = CloneTool()
    tool.set_option("size", size)
    tool.on_press(ctx, *click, MOD_CTRL)
    tool.on_release(ctx, *click, MOD_CTRL)
    stroke(tool, ctx, points)
    return doc.layers[0].pixels.copy()


# Control: dropping the `ring_pixel` branch from `on_press` stores (-5, 10),
# whose source is off the image, so the dab paints nothing: red.
@pytest.mark.parametrize("kind", sorted(DOC_MAKERS))
def test_a_ring_pick_with_no_glued_edge_copies_the_pixel_the_ring_shows(kind):
    """The ring at (-5, 10) shows image pixel (19, 10). With no edge glued in
    the tool's symmetry (as under No Overpainting) the raw point is off the
    image and a dab copying from it shrinks to nothing."""
    doc = DOC_MAKERS[kind]()
    original = doc.layers[0].pixels.copy()
    ctx, _, marker = ring_context(doc)
    tool = CloneTool()
    tool.set_option("size", 3)
    tool.on_press(ctx, -5, 10, MOD_CTRL)
    tool.on_release(ctx, -5, 10, MOD_CTRL)
    assert tool._anchor == Point(19, 10)
    assert marker[-1] == Point(19, 10)
    stroke(tool, ctx, [(3, 10)])

    expected = expected_copy(original, [(3, 10)], 1, (3 - 19, 0))
    assert not np.array_equal(expected, original), "the copy paints something"
    np.testing.assert_array_equal(doc.layers[0].pixels, expected)
    assert marker[-1] == Point(19, 10), "on the release point's source"


@pytest.mark.parametrize("kind", sorted(DOC_MAKERS))
def test_a_ring_pick_past_the_corner_wraps_on_both_axes(kind):
    doc = DOC_MAKERS[kind]()
    ctx, _, marker = ring_context(doc)
    tool = CloneTool()
    tool.on_press(ctx, -1, -1, MOD_CTRL)
    assert tool._anchor == Point(SIZE.w - 1, SIZE.h - 1)
    assert marker == [Point(SIZE.w - 1, SIZE.h - 1)]


# Control: dropping the `ring_pixel` branch makes the ring pick the raw
# (-5, 10), which paints a different set of pixels from (59, 10): red.
@pytest.mark.parametrize("kind", sorted(DOC_MAKERS))
def test_a_ring_pick_at_an_unglued_interval_paints_what_the_pixel_shown_paints(kind):
    """Width 64 at interval 24 is not glued, so the raw point and the pixel
    the ring shows there, (59, 10), are different sources."""
    symmetry = Symmetry(tile_horizontal=True, interval_horizontal=24)
    points = horizontal(30, 32, 10)
    original = DOC_MAKERS[kind](WIDE).layers[0].pixels.copy()

    on_ring = paint_after_pick(DOC_MAKERS[kind](WIDE), (-5, 10), points, symmetry=symmetry)
    on_image = paint_after_pick(DOC_MAKERS[kind](WIDE), (59, 10), points, symmetry=symmetry)
    raw = paint_after_pick(
        DOC_MAKERS[kind](WIDE), (-5, 10), points, symmetry=symmetry, preview=False
    )
    assert not np.array_equal(on_image, original), "the stroke paints something"
    assert not np.array_equal(on_image, raw), "the premise: the raw point differs"
    np.testing.assert_array_equal(on_ring, on_image)


#: (symmetry, image size, click on the ring, stroke over the seam). Each click
#: is off the image only on an axis the case glues.
GLUED_RING_CASES = {
    "tile-h": (TILE_H, SIZE, (-5, 10), horizontal(-2, 2, 10)),
    "tile-both": (TILE_BOTH, SIZE, (-5, -3), [(-2, -1), (0, 0), (2, 1)]),
    "interval-16": (
        Symmetry(tile_horizontal=True, interval_horizontal=16),
        WIDE,
        (-5, 10),
        horizontal(-2, 2, 10),
    ),
}


# Cannot go red with the `ring_pixel` branch dropped, by design: it pins that
# wrapping changes no pixel where the axis is glued. Control: mapping the ring
# point by clamping it to the nearest edge pixel instead of wrapping: red.
@pytest.mark.parametrize("mirror", [False, True], ids=["plain", "mirror-h"])
@pytest.mark.parametrize("case", sorted(GLUED_RING_CASES))
@pytest.mark.parametrize("kind", sorted(DOC_MAKERS))
def test_on_a_glued_axis_a_ring_pick_paints_what_the_raw_point_paints(kind, case, mirror):
    """Every read on a glued axis is taken modulo the image size, mirrored
    offsets included, and the two anchors differ by a multiple of it."""
    symmetry, size, click, points = GLUED_RING_CASES[case]
    if mirror:
        symmetry = dataclasses.replace(symmetry, horizontal=True)
    original = DOC_MAKERS[kind](size).layers[0].pixels.copy()

    on_ring = paint_after_pick(DOC_MAKERS[kind](size), click, points, symmetry=symmetry)
    raw = paint_after_pick(
        DOC_MAKERS[kind](size), click, points, symmetry=symmetry, preview=False
    )
    assert not np.array_equal(raw, original), "the stroke paints something"
    np.testing.assert_array_equal(on_ring, raw)


@pytest.mark.parametrize("kind", sorted(DOC_MAKERS))
def test_with_no_ring_a_pick_off_the_image_stores_the_raw_point(kind):
    doc = DOC_MAKERS[kind]()
    ctx, _, marker = ring_context(doc, preview=False)
    tool = CloneTool()
    tool.on_press(ctx, -5, 10, MOD_CTRL)
    assert tool._anchor == Point(-5, 10)
    assert marker == [Point(-5, 10)]


@pytest.mark.parametrize("kind", sorted(DOC_MAKERS))
def test_a_pick_past_the_ring_stores_the_raw_point(kind):
    """One ring of copies round the image: one pixel further out shows nothing."""
    doc = DOC_MAKERS[kind]()
    ctx, _, marker = ring_context(doc)
    tool = CloneTool()
    tool.on_press(ctx, -SIZE.w - 1, 10, MOD_CTRL)
    assert tool._anchor == Point(-SIZE.w - 1, 10)
    assert marker == [Point(-SIZE.w - 1, 10)]


# ----------------------------------------------------------------------
# Hardness and Anti-alias: the Brush's coverage buffer
# ----------------------------------------------------------------------


def soft_tool(size=9, hardness=50, antialias=False) -> CloneTool:
    tool = CloneTool()
    tool.set_option("size", size)
    tool.set_option("hardness", hardness)
    tool.set_option("antialias", antialias)
    return tool


def folded_coverage(dabs, kernel, size, offset, glued=(False, False), feather=None):
    """Every dab's `kernel` folded by maximum into a document-sized uint8
    buffer, placed by hand at `x - box // 2`.

    A pixel whose source leaves the image on an axis not `glued` gets none,
    and a glued axis wraps the destination onto the image, where the tool's
    lattice copy lands. `feather`, a document-sized uint8 coverage, multiplies
    each dab in before it is rounded, as a feathered selection does.
    """
    h, w = size.h, size.w
    dx, dy = offset
    box = kernel.shape[0]
    yy, xx = np.mgrid[0:box, 0:box]
    out = np.zeros((h, w), dtype=np.uint8)
    for cx, cy in dabs:
        xs, ys = cx - box // 2 + xx, cy - box // 2 + yy
        keep = np.ones((box, box), dtype=bool)
        if glued[0]:
            xs = xs % w
        else:
            keep &= (xs - dx >= 0) & (xs - dx < w)
        if glued[1]:
            ys = ys % h
        else:
            keep &= (ys - dy >= 0) & (ys - dy < h)
        keep &= (xs >= 0) & (xs < w) & (ys >= 0) & (ys < h)
        weight = np.asarray(kernel, dtype=np.float32)
        if feather is not None:
            sampled = feather[ys.clip(0, h - 1), xs.clip(0, w - 1)]
            weight = weight * (sampled.astype(np.float32) / np.float32(255.0))
        dab = np.rint(np.minimum(np.maximum(weight, 0.0), 1.0) * 255.0).astype(np.uint8)
        np.maximum.at(out, (ys[keep], xs[keep]), dab[keep])
    return out


def shifted_source(original, offset, glued=(False, False)):
    """`original[p - offset]` at every pixel `p` whose source is on the image
    (modulo the size on a glued axis), and `original[p]` elsewhere."""
    h, w = original.shape[:2]
    dx, dy = offset
    yy, xx = np.mgrid[0:h, 0:w]
    sx, sy = xx - dx, yy - dy
    if glued[0]:
        sx = sx % w
    if glued[1]:
        sy = sy % h
    valid = (sx >= 0) & (sx < w) & (sy >= 0) & (sy < h)
    out = original.copy()
    out[valid] = original[sy[valid], sx[valid]]
    return out


def composited(original, layers, pattern=None):
    """`(coverage, source)` pairs written over `original` in order, each over
    the last: blended by coverage on truecolour, stippled on indexed."""
    out = original.copy()
    for coverage, source in layers:
        if out.ndim == 3:
            out = blend_through(out, source, coverage)
        else:
            painted = stipple_mask(coverage.astype(np.float32) / 255.0, 0, 0, pattern=pattern)
            out[painted] = source[painted]
    return out


def soft_copy(original, dabs, side, hardness, offset, *, antialias=False, glued=(False, False)):
    """The single-orientation oracle: the folded coverage and the copy it
    makes, both computed without the tool."""
    h, w = original.shape[:2]
    kernel = dab_coverage(side, hardness, antialias)
    coverage = folded_coverage(dabs, kernel, Size(w, h), offset, glued)
    source = shifted_source(original, offset, glued)
    return coverage, composited(original, [(coverage, source)])


def assert_ramp(coverage) -> None:
    """The oracle reaches a partial pixel, so a ramp nothing lands in fails."""
    assert ((coverage > 0) & (coverage < 255)).any(), "no pixel is partly covered"


@pytest.mark.parametrize("kind", sorted(DOC_MAKERS))
def test_hardness_100_without_antialias_allocates_no_buffer(kind):
    """The default stays the hard fast path. The bytes alone could not show it,
    since coverage 255 copies verbatim, so the buffer is what is pinned."""
    doc = DOC_MAKERS[kind]()
    ctx, _, _ = context_for(doc)
    tool = soft_tool(size=5, hardness=100)
    tool.on_press(ctx, 4, 4, MOD_CTRL)
    tool.on_press(ctx, 9, 6)
    assert tool._layer is not None
    assert tool._coverage is None
    tool.on_release(ctx, 9, 6)

    soft = soft_tool(size=5, hardness=99)
    soft.on_press(ctx, 4, 4, MOD_CTRL)
    soft.on_press(ctx, 9, 6)
    assert soft._coverage is not None
    soft.on_release(ctx, 9, 6)


# Control: assigning each dab's coverage instead of the `np.maximum` fold in
# `BrushTool._accumulate` leaves the trailing dab's rim along the centre row, red.
def test_a_soft_stroke_does_not_show_each_dabs_rim_where_dabs_overlap():
    """A spacing-1 run of overlapping soft dabs: the centre row between the
    first and last dab is the source exactly, and the rim is the max fold."""
    doc = make_rgba_doc()
    original = doc.layers[0].pixels.copy()
    ctx, _, _ = context_for(doc)
    tool = soft_tool()
    tool.on_press(ctx, 2, 3, MOD_CTRL)
    points = horizontal(5, 18, 10)
    stroke(tool, ctx, points)

    coverage, expected = soft_copy(original, points, 9, 50, (3, 7))
    assert_ramp(coverage)
    pixels = doc.layers[0].pixels
    np.testing.assert_array_equal(pixels[10, 5:19], original[3, 2:16])
    np.testing.assert_array_equal(pixels, expected)


@pytest.mark.parametrize("tier", TIERS)
@pytest.mark.parametrize("side,hardness", [(9, 50), (10, 0)])
def test_a_soft_truecolour_copy_blends_by_the_folded_coverage(monkeypatch, tier, side, hardness):
    """On both scratch tiers, and a clear source pixel lerps the destination
    toward a hole at partial coverage, as the hard copy's Overwrite would at full."""
    apply_tier(monkeypatch, tier)
    doc = make_rgba_doc()
    doc.layers[0].pixels[:, 3:5, 3] = 0
    original = doc.layers[0].pixels.copy()
    ctx, _, _ = context_for(doc)
    tool = soft_tool(side, hardness)
    tool.on_press(ctx, 5, 14, MOD_CTRL)
    points = horizontal(15, 19, 12)
    tool.on_press(ctx, *points[0])
    assert isinstance(tool._scratch, TileScratch) == (tier == "tile16")
    for point in points[1:]:
        tool.on_move(ctx, *point)
    tool.on_release(ctx, *points[-1])
    coverage, expected = soft_copy(original, points, side, hardness, (10, -2))
    assert_ramp(coverage)
    np.testing.assert_array_equal(doc.layers[0].pixels, expected)

    source = shifted_source(original, (10, -2))
    holes = (source[..., 3] == 0) & (coverage > 0) & (coverage < 255)
    assert holes.any()
    alpha = doc.layers[0].pixels[..., 3][holes]
    assert ((alpha > 0) & (alpha < 255)).all()


def make_holed_indexed_doc() -> Document:
    """The indexed fixture with a block of the transparent index, 5, in the
    source region, so a copied hole is a real index and not a zeroed one."""
    doc = make_indexed_doc()
    doc.layers[0].pixels[8:12, 4:8] = TRANSPARENT_INDEX
    return doc


@pytest.mark.parametrize("tier", TIERS)
def test_a_soft_indexed_copy_stipples_between_the_source_and_what_was_there(monkeypatch, tier):
    apply_tier(monkeypatch, tier)
    doc = make_holed_indexed_doc()
    original = doc.layers[0].pixels.copy()
    ctx, _, _ = context_for(doc)
    tool = soft_tool()
    tool.on_press(ctx, 5, 10, MOD_CTRL)
    points = horizontal(13, 17, 10)
    stroke(tool, ctx, points)

    offset = (8, 0)
    coverage, expected = soft_copy(original, points, 9, 50, offset)
    assert_ramp(coverage)
    pixels = doc.layers[0].pixels
    np.testing.assert_array_equal(pixels, expected)

    source = shifted_source(original, offset)
    changed = pixels != original
    np.testing.assert_array_equal(pixels[changed], source[changed])
    assert (pixels[changed] == TRANSPARENT_INDEX).any(), "the hole was copied"
    stippled = stipple_mask(coverage.astype(np.float32) / 255.0, 0, 0)
    np.testing.assert_array_equal(changed, stippled & (source != original))
    assert ((pixels == original) | (pixels == source)).all()


@pytest.mark.parametrize("tier", TIERS)
@pytest.mark.parametrize("kind", sorted(DOC_MAKERS))
def test_a_self_overlapping_soft_stroke_copies_the_pixels_as_they_were_at_the_press(
    monkeypatch, tier, kind
):
    """Source two pixels behind a rightward drag, so every flush reads where
    an earlier one wrote: the source tiles still hold the press-time pixels."""
    apply_tier(monkeypatch, tier)
    doc = DOC_MAKERS[kind]()
    original = doc.layers[0].pixels.copy()
    ctx, _, _ = context_for(doc)
    tool = soft_tool()
    tool.on_press(ctx, 4, 10, MOD_CTRL)
    points = horizontal(6, 20, 10)
    tool.on_press(ctx, *points[0])
    for point in points[1:]:
        tool.on_move(ctx, *point)
    tool.on_release(ctx, *points[-1])

    coverage, expected = soft_copy(original, points, 9, 50, (2, 0))
    assert_ramp(coverage)
    np.testing.assert_array_equal(doc.layers[0].pixels, expected)


# Control: `_source_window` reading without its note trips `TileScratch.window`'s
# assert at the flush, red.
@pytest.mark.parametrize("kind", sorted(DOC_MAKERS))
def test_a_soft_flush_notes_a_source_tile_the_destination_never_touched(monkeypatch, kind):
    """16-pixel tiles on a 48x40 image: the dabs stay inside tile (1, 1) and
    the source sits in tile (0, 0), so only the flush's own note captures it."""
    apply_tier(monkeypatch, "tile16")
    size = Size(48, 40)
    doc = DOC_MAKERS[kind](size)
    original = doc.layers[0].pixels.copy()
    ctx, _, _ = context_for(doc)
    tool = soft_tool()
    tool.on_press(ctx, 5, 7, MOD_CTRL)
    points = horizontal(21, 26, 23)
    tool.on_press(ctx, *points[0])
    assert isinstance(tool._scratch, TileScratch)
    for point in points[1:]:
        tool.on_move(ctx, *point)
    tool.on_release(ctx, *points[-1])

    kernel = dab_coverage(9, 50)
    coverage = folded_coverage(points, kernel, size, (16, 16))
    assert_ramp(coverage)
    rows, cols = np.nonzero(coverage)
    assert rows.min() >= 16 and rows.max() < 32 and cols.min() >= 16 and cols.max() < 32
    expected = composited(original, [(coverage, shifted_source(original, (16, 16)))])
    np.testing.assert_array_equal(doc.layers[0].pixels, expected)
    doc.history.undo(doc)
    np.testing.assert_array_equal(doc.layers[0].pixels, original)


def test_a_feathered_selection_multiplies_into_a_soft_copy():
    doc = make_rgba_doc()
    original = doc.layers[0].pixels.copy()
    yy, xx = np.mgrid[0 : SIZE.h, 0 : SIZE.w]
    feather = (xx * 255 // (SIZE.w - 1)).astype(np.uint8)
    doc.selection = Selection.from_coverage(Rect(0, 0, SIZE.w, SIZE.h), feather)
    ctx, _, _ = context_for(doc)
    tool = soft_tool()
    tool.on_press(ctx, 2, 3, MOD_CTRL)
    points = horizontal(6, 17, 10)
    stroke(tool, ctx, points)

    kernel = dab_coverage(9, 50)
    coverage = folded_coverage(points, kernel, SIZE, (4, 7), feather=feather)
    assert_ramp(coverage)
    unfeathered = folded_coverage(points, kernel, SIZE, (4, 7))
    assert not np.array_equal(coverage, unfeathered)
    expected = composited(original, [(coverage, shifted_source(original, (4, 7)))])
    np.testing.assert_array_equal(doc.layers[0].pixels, expected)


def expected_mirrored_soft(original, dabs, offset, symmetry):
    """`expected_mirrored_copy`'s quarters with the soft oracle: in each
    mirrored quarter, the copy made on the mirrored image and mirrored back."""
    h, w = original.shape[:2]
    out = original.copy()
    for flip_h in (False, True) if symmetry.horizontal else (False,):
        for flip_v in (False, True) if symmetry.vertical else (False,):
            axes = tuple(axis for axis, on in ((1, flip_h), (0, flip_v)) if on)
            source = np.flip(original, axes) if axes else original
            _, copy = soft_copy(source, dabs, 9, 50, offset)
            copy = np.flip(copy, axes) if axes else copy
            rows = slice(h // 2, h) if flip_v else slice(0, h // 2)
            cols = slice(w // 2, w) if flip_h else slice(0, w // 2)
            out[rows, cols] = copy[rows, cols]
    return out


@pytest.mark.parametrize("symmetry", sorted(MIRROR_SYMMETRIES))
@pytest.mark.parametrize("kind", sorted(DOC_MAKERS))
def test_a_mirrored_soft_clone_copies_the_mirror_image_of_the_primary_copy(kind, symmetry):
    doc = DOC_MAKERS[kind]()
    original = doc.layers[0].pixels.copy()
    ctx, _, _ = context_for(doc)
    ctx.symmetry = MIRROR_SYMMETRIES[symmetry]
    tool = soft_tool()
    tool.on_press(ctx, 10, 13, MOD_CTRL)
    tool.on_release(ctx, 10, 13, MOD_CTRL)
    points = horizontal(5, 7, 5)  # x 1..11 and y 1..9: clear of both lines
    stroke(tool, ctx, points)

    expected = expected_mirrored_soft(original, points, (-5, -8), ctx.symmetry)
    np.testing.assert_array_equal(doc.layers[0].pixels, expected)
    h, w = original.shape[:2]
    far = (slice(0, h // 2), slice(w // 2, w)) if ctx.symmetry.horizontal else (
        slice(h // 2, h),
        slice(0, w // 2),
    )
    assert not np.array_equal(expected[far], original[far]), "the twin copied nothing"
    assert tool._flipped == {} and tool._coverage is None, "freed at release"


# Control: routing every orientation into `self._coverage` (`_coverage_buffer`
# returning it outright) copies the twin through the primary's offset, red.
def test_a_soft_mirrored_stroke_over_the_line_composites_the_twins_in_a_fixed_order():
    """Copy and twin overlap at the centre line, each with its own source. The
    primary orientation is written first and its twin over it, whatever order
    the dabs were drawn in."""
    doc = make_rgba_doc()
    original = doc.layers[0].pixels.copy()
    ctx, _, _ = context_for(doc)
    ctx.symmetry = Symmetry(horizontal=True)
    tool = soft_tool()
    tool.on_press(ctx, 13, 12, MOD_CTRL)
    tool.on_release(ctx, 13, 12, MOD_CTRL)
    points = horizontal(9, 13, 4)
    stroke(tool, ctx, points)

    w = SIZE.w
    kernel = dab_coverage(9, 50)
    primary = folded_coverage(points, kernel, SIZE, (-4, -8))
    twins = [(w - 1 - x, y) for x, y in points]
    twin = folded_coverage(twins, kernel, SIZE, (4, -8))
    assert_ramp(primary)
    assert ((primary > 0) & (twin > 0)).any(), "the twins overlap"
    layers = [
        (primary, shifted_source(original, (-4, -8))),
        (twin, shifted_source(original, (4, -8))),
    ]
    expected = composited(original, layers)
    np.testing.assert_array_equal(doc.layers[0].pixels, expected)
    assert not np.array_equal(expected, composited(original, layers[::-1]))


@pytest.mark.parametrize("case", sorted(SEAM_CASES))
@pytest.mark.parametrize("kind", sorted(DOC_MAKERS))
def test_a_soft_tiled_clone_copies_across_the_seam(kind, case):
    symmetry, anchor, points = SEAM_CASES[case]
    doc = DOC_MAKERS[kind]()
    original = doc.layers[0].pixels.copy()
    ctx, _, _ = context_for(doc)
    ctx.symmetry = symmetry
    tool = soft_tool(size=5)
    tool.on_press(ctx, *anchor, MOD_CTRL)
    stroke(tool, ctx, points)

    offset = (points[0][0] - anchor[0], points[0][1] - anchor[1])
    glued = (symmetry.tile_horizontal, symmetry.tile_vertical)
    kernel = dab_coverage(5, 50)
    coverage = folded_coverage(points, kernel, SIZE, offset, glued)
    assert_ramp(coverage)
    pattern = PatternLattice.of(symmetry, SIZE)
    expected = composited(original, [(coverage, shifted_source(original, offset, glued))], pattern)
    np.testing.assert_array_equal(doc.layers[0].pixels, expected)
    _, planar = soft_copy(original, points, 5, 50, offset)
    assert not np.array_equal(expected, planar)


def fine_context(doc: Document, symmetry=None):
    ctx, _, _ = context_for(doc)
    ctx.scale = 4.0
    if symmetry is not None:
        ctx.symmetry = symmetry
    return ctx


def fine_stroke(tool, ctx, pointers) -> bool:
    """Press, move and release at scene `pointers`, each event carrying it as
    `ctx.pointer` and its floored pixel as `x, y`. Returns whether the press
    latched the between-pixels path."""

    def at(point):
        ctx.pointer = PointF(*point)
        return math.floor(point[0]), math.floor(point[1])

    first, *rest = pointers
    tool.on_press(ctx, *at(first))
    fine = tool._fine
    for point in rest:
        tool.on_move(ctx, *at(point))
    tool.on_release(ctx, *at(pointers[-1]))
    return fine


#: Dab centres 3.9 to 5.2 across, so the size-9 rim stays left of x = 12,
#: the horizontal mirror line, and its box reaches past x = 0.
FINE_POINTERS = [(4.3, 10.4), (4.9, 10.6), (5.6, 10.9)]


# Control: `_stamp_fine` clipping with `_clipped_box` instead of `_copy_box`
# reads the source off the image's left edge, red.
@pytest.mark.parametrize("kind", sorted(DOC_MAKERS))
def test_a_fine_soft_clone_paints_nothing_where_its_source_leaves_the_image(kind):
    """Anti-aliased at 400%, between pixels: the source sits four pixels left
    of a dab whose box reaches past the image's left edge."""
    doc = DOC_MAKERS[kind]()
    original = doc.layers[0].pixels.copy()
    ctx = fine_context(doc)
    tool = soft_tool(antialias=True)
    tool.on_press(ctx, 0, 10, MOD_CTRL)
    assert fine_stroke(tool, ctx, FINE_POINTERS)

    pixels = doc.layers[0].pixels
    np.testing.assert_array_equal(pixels[:, :4], original[:, :4])
    changed = (pixels != original).reshape(SIZE.h, SIZE.w, -1).any(axis=2)
    assert changed[:, 4:].any()
    if kind == "indexed":
        source = shifted_source(original, (4, 0))
        np.testing.assert_array_equal(pixels[changed], source[changed])


def test_a_fine_soft_truecolour_dab_blends_by_its_phase_kernel():
    """One between-pixels dab at a fractional pointer, against its phase kernel
    placed by hand: the pointer's pixel centre, `fine_box` and
    `dab_coverage_at`, cut where the source leaves the image."""
    doc = make_rgba_doc()
    original = doc.layers[0].pixels.copy()
    ctx = fine_context(doc)
    tool = soft_tool(antialias=True)
    tool.on_press(ctx, 0, 10, MOD_CTRL)
    pointer = FINE_POINTERS[0]
    assert fine_stroke(tool, ctx, [pointer])

    half = 0.5 / ctx.scale
    cx = round((pointer[0] + half - 0.5) * SUBPIXEL)
    cy = round((pointer[1] + half - 0.5) * SUBPIXEL)
    left, top, fx, fy = fine_box(cx, cy, aa_box_side(9))
    assert fx or fy, "the dab sits between pixels"
    kernel = dab_coverage_at(9, 50, fx, fy)
    coverage = np.zeros((SIZE.h, SIZE.w), dtype=np.uint8)
    for ky, kx in zip(*np.nonzero(kernel)):
        x, y = left + kx, top + ky
        if 0 <= x - 4 and x < SIZE.w and 0 <= y < SIZE.h:
            weight = np.minimum(np.maximum(kernel[ky, kx], 0.0), 1.0)
            coverage[y, x] = np.rint(weight * 255.0).astype(np.uint8)
    assert_ramp(coverage)
    expected = blend_through(original, shifted_source(original, (4, 0)), coverage)
    np.testing.assert_array_equal(doc.layers[0].pixels, expected)


def test_a_fine_mirrored_clone_reads_the_twin_through_the_reflected_offset():
    """The twin's source leaves the image's right edge as the primary's leaves
    its left, and every pixel either copies is its own orientation's source."""
    doc = make_indexed_doc()
    original = doc.layers[0].pixels.copy()
    ctx = fine_context(doc, Symmetry(horizontal=True))
    tool = soft_tool(antialias=True)
    tool.on_press(ctx, 0, 10, MOD_CTRL)
    assert fine_stroke(tool, ctx, FINE_POINTERS)

    pixels = doc.layers[0].pixels
    w = SIZE.w
    np.testing.assert_array_equal(pixels[:, :4], original[:, :4])
    np.testing.assert_array_equal(pixels[:, w - 4 :], original[:, w - 4 :])
    changed = pixels != original
    half = w // 2
    left, right = changed[:, :half], changed[:, half:]
    assert left.any() and right.any()
    primary = shifted_source(original, (4, 0))
    twin = shifted_source(original, (-4, 0))
    np.testing.assert_array_equal(pixels[:, :half][left], primary[:, :half][left])
    np.testing.assert_array_equal(pixels[:, half:][right], twin[:, half:][right])


# Control: reverting the press pre-check to the default reach lets the refused
# press fix (1, 1) before the base press refuses it, red.
def test_an_antialiased_press_refused_at_the_copy_limit_does_not_fix_the_offset():
    """A 2x2 image tiled both ways at size 28: the default reach `side // 2`
    is inside the limit, the anti-aliased box's reach is not."""
    size = Size(2, 2)
    assert TILE_BOTH.copy_bound(size, 28 // 2) <= MAX_SYMMETRY_COPIES
    assert TILE_BOTH.copy_bound(size, aa_box_side(28) // 2) > MAX_SYMMETRY_COPIES
    doc = make_indexed_doc(size)
    ctx, recorder, _ = context_for(doc)
    messages = []
    ctx.show_status = messages.append
    ctx.symmetry = TILE_BOTH
    tool = soft_tool(size=28, hardness=100, antialias=True)
    tool.on_press(ctx, 0, 0, MOD_CTRL)
    tool.on_press(ctx, 1, 1)
    tool.on_release(ctx, 1, 1)

    assert tool._offset is None
    assert messages == [copy_limit_refusal(TILE_BOTH.copy_bound(size, tool.reach()))]
    assert recorder.calls == []
    assert not doc.history.can_undo


@pytest.mark.parametrize("kind", sorted(DOC_MAKERS))
def test_a_soft_stroke_is_one_history_item_and_undo_restores_it(kind):
    doc = DOC_MAKERS[kind]()
    before = doc.layers[0].pixels.copy()
    ctx, _, _ = context_for(doc)
    tool = soft_tool(antialias=True)
    tool.on_press(ctx, 3, 3, MOD_CTRL)
    stroke(tool, ctx, horizontal(8, 16, 9))
    after = doc.layers[0].pixels.copy()
    assert not np.array_equal(before, after)

    assert len(doc.history.undo_items()) == 1
    assert doc.history.undo_description == "Clone Stamp"
    doc.history.undo(doc)
    np.testing.assert_array_equal(doc.layers[0].pixels, before)
    doc.history.redo(doc)
    np.testing.assert_array_equal(doc.layers[0].pixels, after)


def test_cancelling_a_soft_mirrored_stroke_puts_the_pixels_back_and_frees_its_buffers():
    doc = make_rgba_doc()
    before = doc.layers[0].pixels.copy()
    ctx, _, _ = context_for(doc)
    ctx.symmetry = Symmetry(horizontal=True)
    tool = soft_tool()
    tool.on_press(ctx, 3, 3, MOD_CTRL)
    tool.on_press(ctx, 6, 9)
    tool.on_move(ctx, 9, 9)
    assert not np.array_equal(doc.layers[0].pixels, before)
    assert set(tool._flipped) == {(True, False)}
    tool.on_cancel(ctx)

    np.testing.assert_array_equal(doc.layers[0].pixels, before)
    assert not doc.history.can_undo
    assert tool._flipped == {} and tool._coverage is None


# ----------------------------------------------------------------------
# Match tone: the copy shifted to meet what surrounds the stroke
# ----------------------------------------------------------------------

TONE_SIZE = Size(64, 48)

#: The gesture most tests below make, at Size 9: the offset is (29, 3).
TONE_ANCHOR = (15, 21)
TONE_POINTS = horizontal(44, 50, 24)
TONE_OFFSET = (29, 3)

TONE_MIRROR = Symmetry(horizontal=True)

#: Clear, with RGB unlike any wall pixel: a pass that read a clear pixel's
#: stored colour as a tone would shift the copy by a hundred levels.
CLEAR = (255, 0, 255, 0)


def wall(light=None) -> np.ndarray:
    """A 64x48 opaque texture of period 16 on both axes, plus `light`, a
    per-pixel brightness added to every channel."""
    h, w = TONE_SIZE.h, TONE_SIZE.w
    yy, xx = np.mgrid[0:h, 0:w]
    t = ((xx % 16) * 7 + (yy % 16) * 11) % 23
    rgb = np.stack([t, 22 - t, (t * 3) % 23], axis=2) + np.array([110, 120, 100])
    if light is not None:
        rgb = rgb + np.rint(light)[..., None]
    pixels = np.empty((h, w, 4), dtype=np.uint8)
    pixels[..., :3] = np.clip(rgb, 0, 255)
    pixels[..., 3] = 255
    return pixels


def ramp_lit() -> np.ndarray:
    """The wall under a lighting ramp of 80 levels, left to right."""
    xx = np.mgrid[0 : TONE_SIZE.h, 0 : TONE_SIZE.w][1]
    return wall(-40 + 80 * xx / (TONE_SIZE.w - 1))


@dataclasses.dataclass
class ToneRun:
    doc: Document
    #: The layer as the drag left it, just before the release (or cancel).
    mid: np.ndarray
    #: Every invalidation as `(rect, layer, the layer's revision then)`.
    calls: list
    #: How many of `calls` came before the release.
    drag_calls: int
    messages: list
    scratch_type: type

    @property
    def pixels(self) -> np.ndarray:
        return self.doc.layers[0].pixels


def tone_run(
    pixels,
    anchor,
    points,
    *,
    match=True,
    hardness=100,
    spacing=1,
    symmetry=None,
    selection=None,
    before_release=None,
    cancel=False,
) -> ToneRun:
    """A Size 9 stroke through `points` on a copy of `pixels`, the source set
    at `anchor`. `before_release(tool)` runs with the pointer still down."""
    doc = Document(
        size=TONE_SIZE, kind=PixelKind.RGBA8, layers=[Layer(pixels=pixels.copy(), name="L0")]
    )
    doc.selection = selection
    calls: list = []
    messages: list = []
    ctx = ToolContext(
        document=doc,
        invalidate=lambda rect, layer=None: calls.append((rect, layer, doc.layers[0].revision)),
    )
    ctx.show_status = messages.append
    if symmetry is not None:
        ctx.symmetry = symmetry
    tool = soft_tool(9, hardness)
    tool.set_option("spacing", spacing)
    tool.set_option("match_tone", match)
    tool.on_press(ctx, *anchor, MOD_CTRL)
    tool.on_press(ctx, *points[0])
    scratch_type = type(tool._scratch)
    for point in points[1:]:
        tool.on_move(ctx, *point)
    if before_release is not None:
        before_release(tool)
    mid = doc.layers[0].pixels.copy()
    drag_calls = len(calls)
    if cancel:
        tool.on_cancel(ctx)
    else:
        tool.on_release(ctx, *points[-1])
    return ToneRun(doc, mid, calls, drag_calls, messages, scratch_type)


def tone_coverage(dabs, offset, hardness=100, glued=(False, False), feather=None):
    """The stroke's outline as the tool's coverage buffer holds it."""
    return folded_coverage(dabs, dab_coverage(9, hardness), TONE_SIZE, offset, glued, feather)


def plain_copy(original, layers, glued=(False, False)):
    """`(coverage, offset)` layers copied with no tone matched."""
    return composited(
        original,
        [(coverage, shifted_source(original, offset, glued)) for coverage, offset in layers],
    )


def expected_matched(original, layers, glued=(False, False), running=True):
    """Match tone worked out without the tool's windows: each `(coverage,
    offset)` layer, in the order the orientations composite, is solved over
    the whole image (a torus on a `glued` axis) by the direct reference,
    against the result so far.

    A cell outside the coverage is boundary data where its source is on the
    image and both it and its source are opaque, and absent otherwise. A part
    of the coverage no boundary data reaches shifts by zero. `running=False`
    takes every layer's boundary data from `original` instead, the mistake
    the mirror test tells apart.
    """
    h, w = original.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w]
    out = original.copy()
    for coverage, (dx, dy) in layers:
        sx, sy = xx - dx, yy - dy
        present = np.ones((h, w), dtype=bool)
        if glued[0]:
            sx = sx % w
        else:
            present &= (sx >= 0) & (sx < w)
        if glued[1]:
            sy = sy % h
        else:
            present &= (sy >= 0) & (sy < h)
        source = np.zeros_like(original)
        source[present] = original[sy[present], sx[present]]
        dest = out if running else original
        inside = coverage > 0
        known = ~inside & present & (dest[..., 3] > 0) & (source[..., 3] > 0)
        anchored = anchored_flood(inside, known, glued)
        shift = np.zeros((h, w, 3), dtype=np.float64)
        shift[known] = dest[known, :3].astype(np.float64) - source[known, :3]
        if anchored.any():
            shift = reference_membrane(shift, anchored, ~anchored & ~known, glued)
        matched = source.copy()
        moved = anchored & (source[..., 3] > 0)
        matched[moved, :3] = np.clip(np.rint(source[moved, :3] + shift[moved]), 0, 255)
        out = blend_through(out, matched, coverage)
    return out


def assert_tone(pixels, expected, original, covered) -> None:
    """Within one level of the oracle (float32 sweeps against an exact
    solve), alpha to the byte, and nothing outside the stroke written."""
    np.testing.assert_array_equal(pixels[..., 3], expected[..., 3])
    off = np.abs(pixels[..., :3].astype(np.int32) - expected[..., :3])
    assert off.max() <= 1, f"{int(off.max())} levels from the oracle"
    np.testing.assert_array_equal(pixels[~covered], original[~covered])


def levels_apart(a, b) -> int:
    return int(np.abs(a[..., :3].astype(np.int32) - b[..., :3]).max())


def grown_box(coverage) -> Rect:
    """The coverage's bounding box grown by the ring's one pixel, cut to the image."""
    h, w = coverage.shape
    rows = np.flatnonzero(coverage.any(axis=1))
    cols = np.flatnonzero(coverage.any(axis=0))
    x0, x1 = max(int(cols[0]) - 1, 0), min(int(cols[-1]) + 1, w - 1)
    y0, y1 = max(int(rows[0]) - 1, 0), min(int(rows[-1]) + 1, h - 1)
    return Rect(x0, y0, x1 - x0 + 1, y1 - y0 + 1)


def test_match_tone_where_the_ring_already_matches_is_the_plain_copy():
    """An unlit wall copied two texture periods along: the copy's ring equals
    what surrounds the stroke, so there is nothing to shift. A blob inside
    the source keeps the plain copy from being a no-op."""
    base = wall()
    base[23:26, 12:18] = (200, 40, 90, 255)
    on = tone_run(base, (12, 24), TONE_POINTS)
    off = tone_run(base, (12, 24), TONE_POINTS, match=False)
    assert not np.array_equal(off.pixels, base)
    np.testing.assert_array_equal(on.pixels, off.pixels)


def test_an_evenly_darker_source_comes_back_as_the_destinations_own_bytes():
    """The same texture 40 levels darker where the source and its ring sit:
    the mismatch is 40 all round, so the matched copy is what was there."""
    dark = wall()
    dark[:, :31, :3] -= 40
    on = tone_run(dark, (12, 24), TONE_POINTS)
    off = tone_run(dark, (12, 24), TONE_POINTS, match=False)
    assert levels_apart(off.pixels, dark) == 40
    np.testing.assert_array_equal(on.pixels, dark)


@pytest.mark.parametrize("tier", TIERS)
@pytest.mark.parametrize("hardness", [100, 50])
def test_a_matched_copy_is_the_source_plus_the_membrane_of_the_ring_mismatch(
    monkeypatch, tier, hardness
):
    """Across a lighting ramp, on both scratch tiers. At Hardness 50 the soft
    rim fades the matched copy as it fades the plain one."""
    apply_tier(monkeypatch, tier)
    lit = ramp_lit()
    run = tone_run(lit, TONE_ANCHOR, TONE_POINTS, hardness=hardness)
    assert (run.scratch_type is TileScratch) == (tier == "tile16")

    coverage = tone_coverage(TONE_POINTS, TONE_OFFSET, hardness)
    if hardness < 100:
        assert_ramp(coverage)
    expected = expected_matched(lit, [(coverage, TONE_OFFSET)])
    assert levels_apart(expected, plain_copy(lit, [(coverage, TONE_OFFSET)])) > 20
    assert_tone(run.pixels, expected, lit, coverage > 0)


@pytest.mark.parametrize("tier", TIERS)
def test_the_drag_shows_the_plain_copy_and_one_history_item_holds_the_matched_one(
    monkeypatch, tier
):
    apply_tier(monkeypatch, tier)
    lit = ramp_lit()
    run = tone_run(lit, TONE_ANCHOR, TONE_POINTS)
    coverage = tone_coverage(TONE_POINTS, TONE_OFFSET)
    plain = plain_copy(lit, [(coverage, TONE_OFFSET)])
    np.testing.assert_array_equal(run.mid, plain)
    matched = run.pixels.copy()
    assert levels_apart(matched, plain) > 20

    doc = run.doc
    assert len(doc.history.undo_items()) == 1
    assert doc.history.undo_description == "Clone Stamp"
    doc.history.undo(doc)
    np.testing.assert_array_equal(doc.layers[0].pixels, lit)
    doc.history.redo(doc)
    np.testing.assert_array_equal(doc.layers[0].pixels, matched)


# Control: `_finish_stroke` called after `record_pixel_edit` records a copy that
# changed nothing: no item on the large tier, a redo to it on the small, red.
@pytest.mark.parametrize("tier", TIERS)
def test_a_tone_shift_over_a_copy_that_changed_no_pixel_is_still_one_undo_step(
    monkeypatch, tier
):
    """Two texture periods along an unlit wall, the plain copy writes the
    bytes already there. A dark band under one side of the source's ring
    still shifts the tone, and the history item must hold that shift. The
    lit fixture above cannot show the order on the large tier, whose item
    swaps bytes with the layer at undo time."""
    apply_tier(monkeypatch, tier)
    base = wall()
    base[:, :8, :3] -= 40
    run = tone_run(base, (12, 24), TONE_POINTS)
    np.testing.assert_array_equal(run.mid, base)
    matched = run.pixels.copy()
    assert levels_apart(matched, base) > 10

    doc = run.doc
    assert len(doc.history.undo_items()) == 1
    doc.history.undo(doc)
    np.testing.assert_array_equal(doc.layers[0].pixels, base)
    doc.history.redo(doc)
    np.testing.assert_array_equal(doc.layers[0].pixels, matched)


def test_cancelling_a_match_tone_stroke_puts_the_pixels_back_and_records_nothing():
    lit = ramp_lit()
    run = tone_run(lit, TONE_ANCHOR, TONE_POINTS, cancel=True)
    assert not np.array_equal(run.mid, lit)
    np.testing.assert_array_equal(run.pixels, lit)
    assert not run.doc.history.can_undo


def test_match_tone_is_latched_at_the_press():
    """A toggle with the pointer down changes nothing about that stroke, in
    either direction. Hardness 50 for the stroke that starts with it off:
    at 100 it holds no coverage buffer and could not match anyway."""
    lit = ramp_lit()
    coverage = tone_coverage(TONE_POINTS, TONE_OFFSET, 50)
    plain = plain_copy(lit, [(coverage, TONE_OFFSET)])
    kept = tone_run(lit, TONE_ANCHOR, TONE_POINTS, hardness=50)

    switched_off = tone_run(
        lit,
        TONE_ANCHOR,
        TONE_POINTS,
        hardness=50,
        before_release=lambda tool: tool.set_option("match_tone", False),
    )
    np.testing.assert_array_equal(switched_off.pixels, kept.pixels)
    assert levels_apart(kept.pixels, plain) > 20

    switched_on = tone_run(
        lit,
        TONE_ANCHOR,
        TONE_POINTS,
        match=False,
        hardness=50,
        before_release=lambda tool: tool.set_option("match_tone", True),
    )
    np.testing.assert_array_equal(switched_on.pixels, plain)


def test_on_an_indexed_image_match_tone_greys_and_a_stroke_is_the_plain_copy():
    """The Brush's Edge arrangement: the stored value is kept, the strip
    shows off with the reason, and the stroke takes the hard path."""
    tool = CloneTool()
    tool.set_option("match_tone", True)
    greyed = tool.option_state("match_tone", make_indexed_doc())
    assert greyed.enabled is False
    assert greyed.value is False
    assert greyed.reason == MATCH_TONE_INDEXED
    assert tool.option("match_tone") is True
    free = tool.option_state("match_tone", make_rgba_doc())
    assert free.enabled is True and free.value is True

    results = []
    for match in (True, False):
        doc = make_indexed_doc()
        ctx, _, _ = context_for(doc)
        tool = CloneTool()
        tool.set_option("match_tone", match)
        tool.on_press(ctx, 4, 4, MOD_CTRL)
        tool.on_press(ctx, 9, 6)
        assert tool._coverage is None
        tool.on_move(ctx, 14, 8)
        tool.on_release(ctx, 14, 8)
        results.append(doc.layers[0].pixels.copy())
    assert not np.array_equal(results[0], make_indexed_doc().layers[0].pixels)
    np.testing.assert_array_equal(results[0], results[1])


# Control: `known` in `_match_orientation` without the ring pixel's own alpha
# shifts the copy toward the clear pixels' stored colour, red.
def test_a_clear_ring_is_no_tone_to_match_so_the_copy_stays_plain():
    lit = ramp_lit()
    lit[:, 36:] = CLEAR
    run = tone_run(lit, TONE_ANCHOR, TONE_POINTS)
    coverage = tone_coverage(TONE_POINTS, TONE_OFFSET)
    plain = plain_copy(lit, [(coverage, TONE_OFFSET)])
    assert not np.array_equal(plain, lit)
    np.testing.assert_array_equal(run.pixels, plain)


def test_a_clear_source_pixel_is_copied_as_it_is_and_the_rest_is_matched():
    lit = ramp_lit()
    lit[20:23, 16:21] = CLEAR
    run = tone_run(lit, TONE_ANCHOR, TONE_POINTS)
    coverage = tone_coverage(TONE_POINTS, TONE_OFFSET)
    assert (coverage[23:26, 45:50] == 255).all(), "the hole lands inside the stroke"
    expected = expected_matched(lit, [(coverage, TONE_OFFSET)])
    assert_tone(run.pixels, expected, lit, coverage > 0)
    np.testing.assert_array_equal(run.pixels[23:26, 45:50], np.broadcast_to(CLEAR, (3, 5, 4)))
    assert levels_apart(expected, plain_copy(lit, [(coverage, TONE_OFFSET)])) > 20


# Control: `known` without the source's alpha takes that column's mismatch
# from a clear pixel's stored colour, 43 levels off the oracle, red.
def test_a_ring_pixel_whose_source_is_clear_is_no_boundary_data():
    """The source of the ring's left column is clear, while the ring itself
    and the copy are opaque: that side of the stroke is a free edge."""
    lit = ramp_lit()
    lit[:, 39 - TONE_OFFSET[0]] = CLEAR
    run = tone_run(lit, TONE_ANCHOR, TONE_POINTS)
    coverage = tone_coverage(TONE_POINTS, TONE_OFFSET)
    assert coverage[:, 40].any() and not coverage[:, 39].any()
    expected = expected_matched(lit, [(coverage, TONE_OFFSET)])
    assert levels_apart(expected, plain_copy(lit, [(coverage, TONE_OFFSET)])) > 20
    assert_tone(run.pixels, expected, lit, coverage > 0)


def test_a_dab_landing_on_a_clear_area_stays_plain_beside_one_that_is_matched():
    """Two dabs a Spacing of 20 apart under one outline, in two parts. The
    second has no opaque ring, so it must not take the first one's tone."""
    lit = ramp_lit()
    lit[:, 42:] = CLEAR
    run = tone_run(lit, TONE_ANCHOR, horizontal(30, 50, 24), spacing=20)
    offset = (15, 3)
    coverage = tone_coverage([(30, 24), (50, 24)], offset)
    assert not coverage[:, 36:45].any(), "the two dabs do not touch"
    plain = plain_copy(lit, [(coverage, offset)])
    expected = expected_matched(lit, [(coverage, offset)])
    assert_tone(run.pixels, expected, lit, coverage > 0)
    np.testing.assert_array_equal(run.pixels[:, 42:], plain[:, 42:])
    assert not np.array_equal(plain[:, 42:], lit[:, 42:])
    assert levels_apart(run.pixels[:, :42], plain[:, :42]) > 10


@pytest.mark.parametrize("kind", ["rect", "feather"])
def test_a_selection_limits_a_matched_copy_and_a_feathered_one_fades_it(kind):
    lit = ramp_lit()
    h, w = TONE_SIZE.h, TONE_SIZE.w
    if kind == "rect":
        feather = np.zeros((h, w), dtype=np.uint8)
        feather[10:40, 30:48] = 255
        selection = Selection.from_rect(Rect(30, 10, 18, 30))
    else:
        xx = np.mgrid[0:h, 0:w][1]
        feather = (xx * 255 // (w - 1)).astype(np.uint8)
        selection = Selection.from_coverage(Rect(0, 0, w, h), feather)
    run = tone_run(lit, TONE_ANCHOR, TONE_POINTS, selection=selection)

    coverage = tone_coverage(TONE_POINTS, TONE_OFFSET, feather=feather)
    assert not np.array_equal(coverage, tone_coverage(TONE_POINTS, TONE_OFFSET))
    if kind == "feather":
        assert_ramp(coverage)
    expected = expected_matched(lit, [(coverage, TONE_OFFSET)])
    assert_tone(run.pixels, expected, lit, coverage > 0)
    assert levels_apart(expected, plain_copy(lit, [(coverage, TONE_OFFSET)])) > 10


# Control: `_tone_source` handing `_source_window` the ring's rect uncut
# asks the scratch for column -1, red on both tiers.
@pytest.mark.parametrize("tier", TIERS)
def test_a_ring_whose_source_leaves_the_image_is_a_free_edge_there(monkeypatch, tier):
    """The source reaches the image's left edge, so the ring column beside
    the stroke would read source column -1."""
    apply_tier(monkeypatch, tier)
    lit = ramp_lit()
    points = horizontal(36, 40, 24)
    offset = (32, 0)
    run = tone_run(lit, (4, 24), points)
    coverage = tone_coverage(points, offset)
    assert coverage[:, offset[0]].any() and not coverage[:, offset[0] - 1].any()
    expected = expected_matched(lit, [(coverage, offset)])
    assert levels_apart(expected, plain_copy(lit, [(coverage, offset)])) > 20
    assert_tone(run.pixels, expected, lit, coverage > 0)
    run.doc.history.undo(run.doc)
    np.testing.assert_array_equal(run.pixels, lit)


# Control: `_finish_stroke` reading the window without its `scratch.note`
# trips `TileScratch.window`'s assert on the ring's tile, red.
def test_the_tone_pass_notes_a_ring_tile_no_dab_touched(monkeypatch):
    """16-pixel tiles: the outline ends on column 47, a tile's last, with the
    source two tiles away, so only the pass's own note captures the tile
    holding ring column 48."""
    apply_tier(monkeypatch, "tile16")
    lit = ramp_lit()
    points = horizontal(41, 43, 24)
    offset = (32, 0)
    run = tone_run(lit, (9, 24), points)
    assert run.scratch_type is TileScratch
    coverage = tone_coverage(points, offset)
    assert int(np.flatnonzero(coverage.any(axis=0))[-1]) == 47
    expected = expected_matched(lit, [(coverage, offset)])
    assert levels_apart(expected, plain_copy(lit, [(coverage, offset)])) > 20
    assert_tone(run.pixels, expected, lit, coverage > 0)
    run.doc.history.undo(run.doc)
    np.testing.assert_array_equal(run.pixels, lit)


# Control: `_tone_span` taking the whole axis without saying it wraps
# solves the two halves apart, about 11 levels at the seam, red.
def test_a_matched_stroke_over_a_glued_seam_is_solved_on_the_torus():
    """The lighting is one cosine period along the glued axis, so the image
    has no step at its own seam, and the offset makes the mismatch differ
    on the seam's two sides."""
    h, w = TONE_SIZE.h, TONE_SIZE.w
    xx = np.mgrid[0:h, 0:w][1]
    lit = wall(40 * np.cos(2 * np.pi * xx / w))
    points = horizontal(60, 67, 24)
    offset = (30, 0)
    glued = (True, False)
    run = tone_run(lit, (30, 24), points, symmetry=TILE_H)
    coverage = tone_coverage(points, offset, glued=glued)
    assert coverage[:, 0].any() and coverage[:, w - 1].any(), "the stroke meets the seam"
    expected = expected_matched(lit, [(coverage, offset)], glued)
    assert levels_apart(expected, plain_copy(lit, [(coverage, offset)], glued)) > 20
    assert_tone(run.pixels, expected, lit, coverage > 0)


def test_a_matched_stroke_over_a_seam_glued_top_to_bottom_is_solved_on_the_torus():
    h, w = TONE_SIZE.h, TONE_SIZE.w
    yy = np.mgrid[0:h, 0:w][0]
    lit = wall(40 * np.cos(2 * np.pi * yy / h))
    points = [(30, y) for y in range(44, 52)]
    offset = (0, 22)
    glued = (False, True)
    run = tone_run(lit, (30, 22), points, symmetry=Symmetry(tile_vertical=True))
    coverage = tone_coverage(points, offset, glued=glued)
    assert coverage[0].any() and coverage[h - 1].any(), "the stroke meets the seam"
    expected = expected_matched(lit, [(coverage, offset)], glued)
    assert levels_apart(expected, plain_copy(lit, [(coverage, offset)], glued)) > 20
    assert_tone(run.pixels, expected, lit, coverage > 0)


def test_a_stroke_mirrored_on_both_axes_matches_all_four_copies():
    """One copy per orientation, each through its reflected offset, solved
    in the order the flush composites them."""
    lit = ramp_lit()
    h, w = TONE_SIZE.h, TONE_SIZE.w
    points = horizontal(20, 24, 12)
    dx, dy = 5, -6
    layers = []
    for flip_h, flip_v in ((False, False), (True, False), (False, True), (True, True)):
        dabs = [(w - 1 - x if flip_h else x, h - 1 - y if flip_v else y) for x, y in points]
        offset = (-dx if flip_h else dx, -dy if flip_v else dy)
        layers.append((tone_coverage(dabs, offset), offset))
    run = tone_run(lit, (15, 18), points, symmetry=Symmetry(horizontal=True, vertical=True))
    covered = np.zeros((h, w), dtype=bool)
    for coverage, _ in layers:
        assert coverage.any() and not (covered & (coverage > 0)).any()
        covered |= coverage > 0
    expected = expected_matched(lit, layers)
    assert levels_apart(expected, plain_copy(lit, layers)) > 3
    assert_tone(run.pixels, expected, lit, covered)


def mirrored_layers(points, offset):
    """The primary's and its horizontal twin's `(coverage, offset)`."""
    dx, dy = offset
    twins = [(TONE_SIZE.w - 1 - x, y) for x, y in points]
    return [
        (tone_coverage(points, offset), offset),
        (tone_coverage(twins, (-dx, dy)), (-dx, dy)),
    ]


# Control: `_match_orientation` taking `dest` from the scratch, so every
# orientation is solved against the press-time pixels, red.
def test_a_mirrored_matched_stroke_solves_each_twin_against_the_result_so_far():
    """A stroke beside the mirror line, its twin overlapping it. Both are
    matched, and the twin's ring where it borders the primary is the
    primary's matched copy, not what was there at the press."""
    lit = ramp_lit()
    points = [(29, y) for y in range(14, 31)]
    layers = mirrored_layers(points, (19, -6))
    primary, twin = layers[0][0] > 0, layers[1][0] > 0
    assert (primary & twin).any(), "the twins overlap"
    run = tone_run(lit, (10, 20), points, symmetry=TONE_MIRROR)

    expected = expected_matched(lit, layers)
    assert_tone(run.pixels, expected, lit, primary | twin)
    plain = plain_copy(lit, layers)
    assert levels_apart(expected[primary & ~twin], plain[primary & ~twin]) > 10
    assert levels_apart(expected[twin], plain[twin]) > 10
    from_the_press = expected_matched(lit, layers, running=False)
    assert levels_apart(expected, from_the_press) >= 3, "the fixture cannot tell them apart"


def test_a_matched_stroke_over_the_mirror_line_does_not_depend_on_the_drawing_order():
    """At Hardness 100 the plain copy keeps whichever twin was written later.
    With Match tone on the twin lies over the primary, drawn either way."""
    lit = ramp_lit()
    offset = (19, 2)
    forwards = horizontal(25, 34, 22)  # over the line, and not its own mirror

    def drawn(points, match):
        anchor = (points[0][0] - offset[0], points[0][1] - offset[1])
        return tone_run(lit, anchor, points, match=match, symmetry=TONE_MIRROR).pixels

    assert not np.array_equal(drawn(forwards, False), drawn(forwards[::-1], False))
    matched = drawn(forwards, True)
    np.testing.assert_array_equal(matched, drawn(forwards[::-1], True))
    layers = mirrored_layers(forwards, offset)
    covered = (layers[0][0] > 0) | (layers[1][0] > 0)
    assert_tone(matched, expected_matched(lit, layers), lit, covered)


def test_a_stroke_past_the_window_budget_stays_a_plain_copy_and_says_so(monkeypatch):
    """The budget is on the windows' areas summed over the orientations: one
    window exactly at it is solved, two are not, and neither is one past it."""
    lit = ramp_lit()
    layers = mirrored_layers(TONE_POINTS, TONE_OFFSET)
    window = grown_box(layers[0][0])
    plain = plain_copy(lit, layers[:1])
    monkeypatch.setattr(clone_module, "MATCH_TONE_MAX_AREA", window.w * window.h)

    within = tone_run(lit, TONE_ANCHOR, TONE_POINTS)
    assert within.messages == []
    assert levels_apart(within.pixels, plain) > 20

    mirrored = tone_run(lit, TONE_ANCHOR, TONE_POINTS, symmetry=TONE_MIRROR)
    assert mirrored.messages == [TONE_NOT_MATCHED]
    np.testing.assert_array_equal(mirrored.pixels, plain_copy(lit, layers))

    monkeypatch.setattr(clone_module, "MATCH_TONE_MAX_AREA", window.w * window.h - 1)
    over = tone_run(lit, TONE_ANCHOR, TONE_POINTS)
    assert over.messages == [TONE_NOT_MATCHED]
    np.testing.assert_array_equal(over.pixels, plain)
    over.doc.history.undo(over.doc)
    np.testing.assert_array_equal(over.pixels, lit)


def test_the_tone_pass_touches_the_layer_then_invalidates_one_window_per_orientation():
    """Each call carries the layer at the revision the pass left it on, and
    the twins far apart get a rect each, not everything between them."""
    lit = ramp_lit()
    layers = mirrored_layers(TONE_POINTS, TONE_OFFSET)
    run = tone_run(lit, TONE_ANCHOR, TONE_POINTS, symmetry=TONE_MIRROR)
    layer = run.doc.layers[0]
    released = run.calls[run.drag_calls :]
    windows = [grown_box(coverage) for coverage, _ in layers]
    assert windows[0].intersect(windows[1]).is_empty
    assert [rect for rect, _, _ in released] == windows
    assert all(named is layer for _, named, _ in released)
    assert {revision for _, _, revision in released} == {layer.revision}
    assert layer.revision > run.calls[run.drag_calls - 1][2]
