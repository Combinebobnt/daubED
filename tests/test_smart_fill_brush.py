"""The Smart Fill Brush: a stroke that marks a hole, filled by Smart Fill on
release.

**The oracle**: a stroke fills exactly as Effects > Texture > Smart Fill does
under a selection equal to the stroke's mask, so the brush is the effect with
a different way of naming the hole. Every fixture damages the stroke's area
with a value found nowhere else, so a fill that did nothing cannot pass.
"""

from __future__ import annotations

import contextlib

import numpy as np
import pytest

from daubed.core.document import Document
from daubed.core.geometry import Rect, Size, Symmetry
from daubed.core.layer import Layer, PixelKind
from daubed.core.palette import Palette
from daubed.core.progress import NULL_PROGRESS, CancelAfter, Cancelled
from daubed.core.selection import Selection
from daubed.core.stamp import TIP_SQUARE, blend_through
from daubed.ops.smart_fill import (
    SmartFillOperation,
    hole_needed_radius,
    needed_radius,
    smart_fill_hole_render,
)
from daubed.tools.base import ToolContext
from daubed.tools.smart_fill_brush import (
    HISTORY_DESCRIPTION,
    LAYER_CHANGED_REASON,
    NO_SOURCE_REASON,
    WHOLE_LAYER_REASON,
    SmartFillBrushTool,
)
from tests.ops_fixtures import half_feathered_selection

TRANSPARENT = 5
JUNK = 9

#: A size-5 Square stroke along row 12 from x 10 to 20 covers exactly this.
STROKE = ((10, 12), (15, 12), (20, 12))
STROKE_RECT = Rect(8, 10, 15, 5)


def _palette() -> Palette:
    """Ten distinct opaque colours with index 5 transparent, not index 0."""
    entries = np.array(
        [(25 * i, 255 - 20 * i, (70 * i) % 256, 255) for i in range(10)], dtype=np.uint8
    )
    entries[TRANSPARENT] = (90, 60, 30, 0)
    return Palette(entries=entries)


def _indices(h: int, w: int, periodic: bool) -> np.ndarray:
    """Indices 1, 2, 5 and 7: tiling with period 2, which any patch rebuilds
    exactly, or seeded noise, where which patches were candidates shows."""
    if periodic:
        yy, xx = np.mgrid[0:h, 0:w]
        picks = (yy % 2) * 2 + xx % 2
    else:
        picks = np.random.default_rng(7).integers(0, 4, (h, w))
    return np.array([1, 2, TRANSPARENT, 7], dtype=np.uint8)[picks]


def _indexed(
    h: int = 32, w: int = 40, damage: Rect | None = STROKE_RECT, periodic: bool = False
) -> Document:
    pixels = _indices(h, w, periodic)
    if damage is not None:
        pixels[damage.slices()] = JUNK
    return Document(
        size=Size(w, h),
        kind=PixelKind.INDEX8,
        layers=[Layer(pixels=pixels, name="L0")],
        palette=_palette(),
    )


def _rgba(h: int = 32, w: int = 40, damage: Rect | None = STROKE_RECT) -> Document:
    pixels = _palette().entries[_indices(h, w, periodic=False)].copy()
    pixels[..., 3] = 255
    pixels[: h // 4, : w // 4, 3] = 0
    if damage is not None:
        pixels[damage.slices()] = (250, 0, 250, 255)
    return Document(size=Size(w, h), kind=PixelKind.RGBA8, layers=[Layer(pixels=pixels, name="L0")])


DOCUMENTS = {"indexed": _indexed, "rgba": _rgba}


class Recorder:
    """A context's callbacks, recorded."""

    def __init__(self) -> None:
        self.said: list[str] = []
        self.previews: list = []
        self.progress_calls: list[dict] = []
        self.progress = NULL_PROGRESS

    def open_progress(self, title, cancellable=False):
        self.progress_calls.append({"title": title, "cancellable": cancellable})
        return contextlib.nullcontext(self.progress)


def context_for(doc: Document) -> tuple[ToolContext, Recorder]:
    rec = Recorder()
    ctx = ToolContext(
        document=doc,
        primary_color=(250, 0, 250, 255),
        palette_index=JUNK,
        show_status=rec.said.append,
        show_selection_preview=lambda selection, **_: rec.previews.append(selection),
        open_progress=rec.open_progress,
    )
    return ctx, rec


def brush(**options) -> SmartFillBrushTool:
    tool = SmartFillBrushTool()
    options = {"size": 5, "tip": TIP_SQUARE, "patch_size": 3, **options}
    for name, value in options.items():
        tool.set_option(name, value)
    return tool


def stroke(tool, ctx, points=STROKE) -> None:
    tool.on_press(ctx, *points[0])
    for x, y in points[1:]:
        tool.on_move(ctx, x, y)
    tool.on_release(ctx, *points[-1])


def last_mask(rec: Recorder) -> Selection:
    """The mask as the stroke last previewed it, before the release cleared it."""
    assert rec.previews[-1] is None
    return [selection for selection in rec.previews if selection is not None][-1]


# ----------------------------------------------------------------------
# The stroke
# ----------------------------------------------------------------------


# Control: reverted by letting `_stamp` fall back to the Brush's disc write
# when there is no scratch, as the Brush's own `_stamp` does; this goes red.
@pytest.mark.parametrize("kind", DOCUMENTS)
def test_the_drag_writes_nothing(kind):
    doc = DOCUMENTS[kind]()
    before = doc.layers[0].pixels.copy()
    ctx, rec = context_for(doc)
    tool = brush()

    tool.on_press(ctx, *STROKE[0])
    for x, y in STROKE[1:]:
        tool.on_move(ctx, x, y)

    assert np.array_equal(doc.layers[0].pixels, before)
    assert tool._scratch is None
    assert not tool.is_live
    mask = [selection for selection in rec.previews if selection is not None][-1]
    assert mask.bounds == STROKE_RECT
    tool.on_cancel(ctx)


def test_escape_mid_stroke_drops_the_mask_and_records_nothing():
    doc = _indexed()
    before = doc.layers[0].pixels.copy()
    ctx, rec = context_for(doc)
    tool = brush()

    tool.on_press(ctx, *STROKE[0])
    tool.on_move(ctx, *STROKE[-1])
    tool.on_cancel(ctx)
    tool.on_release(ctx, *STROKE[-1])

    assert rec.previews[-1] is None
    assert np.array_equal(doc.layers[0].pixels, before)
    assert doc.history.undo_items() == ()
    assert rec.progress_calls == []


# ----------------------------------------------------------------------
# The oracle
# ----------------------------------------------------------------------


# Control: reverted by passing the hole's bounds grown by 3 as the render's
# `rect`, so Sides samples rows the stroke does not span; this goes red.
@pytest.mark.parametrize("sample_from", ["around", "sides", "top_bottom", "layer"])
@pytest.mark.parametrize("kind", DOCUMENTS)
def test_a_stroke_fills_as_the_effect_does_under_its_mask(kind, sample_from):
    values = {"sample_from": sample_from, "sample_area": 6, "variation": 30, "seed": 4}
    doc = DOCUMENTS[kind]()
    before = doc.layers[0].pixels.copy()
    ctx, rec = context_for(doc)

    stroke(brush(**values), ctx)

    mask = last_mask(rec)
    assert mask.bounds == STROKE_RECT
    reference = DOCUMENTS[kind]()
    reference.selection = mask
    operation = SmartFillOperation()
    full = {**operation.options, "patch_size": 3, **values}
    assert operation.apply(reference, full, NULL_PROGRESS)
    assert (reference.layers[0].pixels != before).any()
    assert rec.said == []
    np.testing.assert_array_equal(doc.layers[0].pixels, reference.layers[0].pixels)


def test_an_indexed_fill_writes_only_indices_from_outside_the_hole():
    doc = _indexed()
    palette_before = doc.palette.entries.copy()
    outside = set(np.unique(doc.layers[0].pixels[~_mask_of(doc, STROKE_RECT)]).tolist())
    ctx, _rec = context_for(doc)

    stroke(brush(), ctx)

    written = set(np.unique(doc.layers[0].pixels[STROKE_RECT.slices()]).tolist())
    assert JUNK not in written
    assert written <= outside
    assert np.array_equal(doc.palette.entries, palette_before)


def _mask_of(doc: Document, rect: Rect) -> np.ndarray:
    mask = np.zeros((doc.size.h, doc.size.w), dtype=bool)
    mask[rect.slices()] = True
    return mask


# ----------------------------------------------------------------------
# The selection
# ----------------------------------------------------------------------


# Control: reverted by stamping with `selection=None` in `_stamp`; this goes red.
def test_a_hard_selection_clips_the_hole():
    doc = _indexed()
    before = doc.layers[0].pixels.copy()
    doc.selection = Selection.from_rect(Rect(0, 0, 15, 32))
    ctx, rec = context_for(doc)

    stroke(brush(), ctx)

    assert last_mask(rec).bounds == Rect(8, 10, 7, 5)
    changed = doc.layers[0].pixels != before
    assert changed[:, :15].any()
    assert not changed[:, 15:].any()
    assert (doc.layers[0].pixels[10:15, 15:23] == JUNK).all()


def test_a_stroke_wholly_outside_the_selection_fills_nothing():
    doc = _indexed()
    before = doc.layers[0].pixels.copy()
    doc.selection = Selection.from_rect(Rect(30, 25, 5, 5))
    ctx, rec = context_for(doc)

    stroke(brush(), ctx)

    assert np.array_equal(doc.layers[0].pixels, before)
    assert doc.history.undo_items() == ()
    assert rec.progress_calls == []


# Control: reverted by passing `coverage=None` to the hole render; this goes red.
def test_a_feathered_selection_blends_the_fill_by_its_coverage_inside_the_stroke():
    doc = _rgba()
    before = doc.layers[0].pixels.copy()
    selection = half_feathered_selection(Rect(4, 8, 14, 7))
    doc.selection = selection
    ctx, rec = context_for(doc)
    tool = brush()

    stroke(tool, ctx)

    hole = last_mask(rec).to_mask(doc.size)
    support = selection.filled_coverage_window(doc.rect) > 0
    assert np.array_equal(hole, _mask_of(doc, STROKE_RECT) & support)
    fill_doc = _rgba()
    render = smart_fill_hole_render(
        fill_doc, last_mask(rec).bounds, hole, None, tool.fill_values() | {"patch_size": 3},
        NULL_PROGRESS,
    )
    fill = render(fill_doc.rect)
    coverage = selection.filled_coverage_window(doc.rect)
    coverage[~hole] = 0
    expected = blend_through(before, fill, coverage)
    np.testing.assert_array_equal(doc.layers[0].pixels, expected)
    assert (doc.layers[0].pixels != before).any()


# ----------------------------------------------------------------------
# History and refusals
# ----------------------------------------------------------------------


def test_one_history_item_per_stroke_and_undo_restores_every_pixel():
    doc = _rgba()
    before = doc.layers[0].pixels.copy()
    ctx, _rec = context_for(doc)

    stroke(brush(), ctx)
    filled = doc.layers[0].pixels.copy()

    items = doc.history.undo_items()
    assert len(items) == 1
    assert items[0].description == HISTORY_DESCRIPTION
    doc.history.undo(doc)
    assert np.array_equal(doc.layers[0].pixels, before)
    doc.history.redo(doc)
    assert np.array_equal(doc.layers[0].pixels, filled)


def test_a_fill_that_changes_nothing_records_nothing():
    doc = _indexed(damage=None, periodic=True)
    ctx, _rec = context_for(doc)

    stroke(brush(), ctx)

    assert doc.history.undo_items() == ()


# Control: reverted by swallowing `NoSourcePatch` without a status; the
# no-source case goes red.
@pytest.mark.parametrize(
    "case",
    ["whole_layer", "no_source", "radius_cap"],
)
def test_a_refused_release_records_nothing_and_says_why(case):
    if case == "whole_layer":
        doc = _indexed(h=6, w=6, damage=None)
        tool, points, reason = brush(size=9), ((3, 3),), WHOLE_LAYER_REASON
    elif case == "no_source":
        doc = _indexed(h=9, w=9, damage=Rect(1, 1, 7, 7))
        tool, points, reason = brush(size=7, patch_size=7), ((4, 4),), NO_SOURCE_REASON
    else:
        doc = _indexed(h=24, w=1040, damage=None)
        tool = brush(sample_from="layer", size=9)
        points, reason = ((4, 12), (1035, 12)), "The stroke is too large to fill"
    before = doc.layers[0].pixels.copy()
    ctx, rec = context_for(doc)

    stroke(tool, ctx, points)

    assert len(rec.said) == 1 and rec.said[0].startswith(reason)
    assert np.array_equal(doc.layers[0].pixels, before)
    assert doc.history.undo_items() == ()


# Control: reverted by swallowing `Cancelled` in `_fill` and committing
# anyway; this goes red.
def test_cancel_leaves_the_layer_and_history_untouched():
    doc = _rgba()
    before = doc.layers[0].pixels.copy()
    ctx, rec = context_for(doc)
    rec.progress = CancelAfter(1)

    stroke(brush(), ctx)

    assert rec.progress_calls == [{"title": "Smart Fill Brush", "cancellable": True}]
    assert len(rec.progress.calls) >= 1
    assert np.array_equal(doc.layers[0].pixels, before)
    assert doc.history.undo_items() == ()


def test_a_cancelled_render_raises_rather_than_answering_partial_pixels():
    doc = _rgba()
    hole = _mask_of(doc, STROKE_RECT)
    render = smart_fill_hole_render(doc, STROKE_RECT, hole, None, {"patch_size": 3}, CancelAfter(1))
    with pytest.raises(Cancelled):
        render(STROKE_RECT)


def test_mirror_painting_fills_both_spots_in_one_item():
    doc = _indexed()
    mirrored = Rect(doc.size.w - STROKE_RECT.right, STROKE_RECT.y, STROKE_RECT.w, STROKE_RECT.h)
    doc.layers[0].pixels[mirrored.slices()] = JUNK
    ctx, _rec = context_for(doc)
    ctx.symmetry = Symmetry(horizontal=True)

    stroke(brush(), ctx)

    pixels = doc.layers[0].pixels
    assert not (pixels[STROKE_RECT.slices()] == JUNK).any()
    assert not (pixels[mirrored.slices()] == JUNK).any()
    assert len(doc.history.undo_items()) == 1


# Control: reverted by checking `needed_radius` over the union's bounds in
# `_fill`; refused, red.
def test_a_mirrored_whole_layer_stroke_is_sized_by_one_copy_not_the_gap():
    """Mirrored copies 1000 px apart would need a radius past the cap if their
    union were one hole; each copy spans only the stroke."""
    doc = _indexed(h=24, w=1100, damage=Rect(8, 10, 15, 5))
    doc.layers[0].pixels[10:15, 1100 - 23 : 1100 - 8] = JUNK
    ctx, rec = context_for(doc)
    ctx.symmetry = Symmetry(horizontal=True)

    stroke(brush(sample_from="layer"), ctx)

    assert rec.said == []
    assert not (doc.layers[0].pixels == JUNK).any()
    assert len(doc.history.undo_items()) == 1


def test_a_hole_s_radius_is_its_widest_part_s_and_near_parts_count_as_one():
    hole = np.zeros((20, 200), dtype=bool)
    hole[5:9, 10:30] = True
    one = hole_needed_radius(hole, Rect(10, 5, 20, 4), 7)
    assert one == needed_radius(Rect(10, 5, 20, 4), 7)
    hole[5:9, 170:180] = True
    assert hole_needed_radius(hole, Rect(10, 5, 170, 4), 7) == one
    hole[5:9, 32:40] = True  # 2 px from the first part, under half a patch
    assert hole_needed_radius(hole, Rect(10, 5, 170, 4), 7) == needed_radius(
        Rect(10, 5, 30, 4), 7
    )


def test_a_stroke_whose_layer_stopped_being_active_says_so():
    doc = _rgba()
    doc.layers.append(Layer(pixels=doc.layers[0].pixels.copy(), name="L1"))
    before = [layer.pixels.copy() for layer in doc.layers]
    ctx, rec = context_for(doc)
    tool = brush()

    tool.on_press(ctx, *STROKE[0])
    tool.on_move(ctx, *STROKE[-1])
    doc.active_index = 1
    tool.on_release(ctx, *STROKE[-1])

    assert rec.said == [LAYER_CHANGED_REASON]
    assert all(np.array_equal(a.pixels, b) for a, b in zip(doc.layers, before))
    assert doc.history.undo_items() == ()


# ----------------------------------------------------------------------
# Options
# ----------------------------------------------------------------------

#: Written out rather than read from the operation: a changed range or
#: default there should be a decision here too.
EXPECTED_OPTIONS = {
    "size": (1, 65, 9),
    "tip": None,
    "sample_area": (1, 512, 16),
    "sample_from": ("around", ("around", "sides", "top_bottom", "layer")),
    "fill_direction": ("inwards", ("inwards", "outwards", "random")),
    "patch_size": (3, 15, 7),
    "variation": (0, 100, 10),
    "seed": None,
}


def test_the_options_are_the_brush_and_fill_options_with_stroke_tips():
    schema = SmartFillBrushTool().options_schema()
    assert [option.name for option in schema] == list(EXPECTED_OPTIONS)
    for option in schema:
        expected = EXPECTED_OPTIONS[option.name]
        if expected is None:
            pass
        elif isinstance(expected[1], tuple):
            assert option.default == expected[0], option.name
            assert tuple(key for key, _label in option.choices) == expected[1], option.name
        else:
            assert (option.minimum, option.maximum, option.default) == expected, option.name
        tip = option.tip.casefold()
        assert "selection" not in tip and "dialog" not in tip, option.name
        assert not getattr(option, "randomize_on_open", False), option.name
