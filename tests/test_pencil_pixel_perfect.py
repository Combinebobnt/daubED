"""The Pencil's Pixel-perfect option: a one-pixel stroke drops the corner of
every L it turns through.

Backgrounds are patterned and the palette's transparent index is 5, never 0,
so a restore that wrote zeros, the paint value or the stroke's press-time
scratch shows up as a wrong pixel rather than passing by coincidence.
"""

from __future__ import annotations

import itertools

import numpy as np
import pytest

from daubed.core.document import Document
from daubed.core.geometry import Rect, Size, Symmetry
from daubed.core.layer import Layer, PixelKind
from daubed.core.palette import Palette
from daubed.core.selection import Selection
from daubed.tools.base import ToolContext
from daubed.tools.defaults import prune_to_overrides
from daubed.tools.pencil import PencilTool
from daubed.tools.stroke import is_l_corner
from tests.ops_fixtures import half_feathered_selection, opaque_rgba_doc

SIZE = Size(10, 8)
PAINT_INDEX = 7
TRANSPARENT_INDEX = 5
PAINT_COLOR = (12, 200, 90, 255)

#: Background indices, clear of the paint value and the transparent index.
PATTERN = (1, 2, 3, 4, 6)

#: The smallest L: right, then down. (3, 2) is its corner.
L_PATH = [(2, 2), (3, 2), (3, 3)]


def palette() -> Palette:
    entries = np.zeros((8, 4), dtype=np.uint8)
    for i in range(8):
        entries[i] = (i * 17 + 9, 255 - i * 11, i * 5 + 3, 255)
    entries[TRANSPARENT_INDEX, 3] = 0
    return Palette(entries=entries, trns_length=8)


def background(size: Size = SIZE) -> np.ndarray:
    """Patterned indices, symmetric left/right so a mirrored stroke's result
    must be its own mirror."""
    yy, xx = np.mgrid[0 : size.h, 0 : size.w]
    fx = np.minimum(xx, size.w - 1 - xx)
    return np.array(PATTERN, dtype=np.uint8)[(fx * 2 + yy * 3) % len(PATTERN)]


def make_doc(kind: str, size: Size = SIZE) -> Document:
    pal = palette()
    indices = background(size)
    if kind == "indexed":
        layer = Layer(pixels=indices, name="L0")
        return Document(size=size, kind=PixelKind.INDEX8, layers=[layer], palette=pal)
    layer = Layer(pixels=pal.entries[indices].copy(), name="L0")
    return Document(size=size, kind=PixelKind.RGBA8, layers=[layer])


def paint_value(doc: Document):
    return PAINT_INDEX if doc.kind is PixelKind.INDEX8 else PAINT_COLOR


class Recorder:
    """The canvas stand-in, noting each rect with the layer revision it was
    handed at the moment of the call."""

    def __init__(self) -> None:
        self.calls: list[tuple[Rect, object, int]] = []

    def __call__(self, rect, layer=None) -> None:
        self.calls.append((rect, layer, None if layer is None else layer.revision))


def context(doc: Document, symmetry: Symmetry | None = None):
    recorder = Recorder()
    ctx = ToolContext(
        document=doc,
        invalidate=recorder,
        palette_index=PAINT_INDEX,
        primary_color=PAINT_COLOR,
        **({} if symmetry is None else {"symmetry": symmetry}),
    )
    return ctx, recorder


def pencil(on: bool = True) -> PencilTool:
    tool = PencilTool()
    tool.set_option("pixel_perfect", on)
    return tool


def stroke(tool, ctx, path, *, release: bool = True) -> None:
    tool.on_press(ctx, *path[0])
    for point in path[1:]:
        tool.on_move(ctx, *point)
    if release:
        tool.on_release(ctx, *path[-1])


def painted_mask(doc: Document, before: np.ndarray) -> np.ndarray:
    pixels = doc.layers[0].pixels
    value = np.asarray(paint_value(doc), dtype=np.uint8)
    hit = pixels == value
    changed = pixels != before
    if pixels.ndim == 3:
        hit, changed = hit.all(axis=2), changed.any(axis=2)
    assert not (changed & ~hit).any(), "something other than the paint value changed"
    return hit & changed


def mask_of(points, size: Size = SIZE) -> np.ndarray:
    mask = np.zeros((size.h, size.w), dtype=bool)
    for x, y in points:
        mask[y, x] = True
    return mask


# ----------------------------------------------------------------------
# The rule
# ----------------------------------------------------------------------


def test_is_l_corner_is_true_for_exactly_the_four_l_shapes():
    """Every triple of consecutive 8-connected steps around a centre pixel,
    checked against the definition: `a` and `c` diagonal, `b` a side
    neighbour of both. Reports every disagreement."""
    centre = (5, 5)
    ring = [(5 + dx, 5 + dy) for dx in (-1, 0, 1) for dy in (-1, 0, 1)]
    corners = {
        ((4, 5), (5, 5), (5, 4)),
        ((4, 5), (5, 5), (5, 6)),
        ((6, 5), (5, 5), (5, 4)),
        ((6, 5), (5, 5), (5, 6)),
        ((5, 4), (5, 5), (4, 5)),
        ((5, 4), (5, 5), (6, 5)),
        ((5, 6), (5, 5), (4, 5)),
        ((5, 6), (5, 5), (6, 5)),
    }
    wrong = [
        (a, c)
        for a, c in itertools.product(ring, ring)
        if is_l_corner(a, centre, c) != ((a, centre, c) in corners)
    ]
    assert wrong == []
    # Non-adjacent and straight triples, spelled out.
    assert not is_l_corner((0, 0), (1, 0), (2, 0))
    assert not is_l_corner((0, 0), (1, 1), (2, 2))
    assert not is_l_corner((0, 0), (1, 0), (0, 0))
    assert not is_l_corner((0, 0), (3, 0), (1, 1))


@pytest.mark.parametrize("kind", ["indexed", "rgba"])
def test_an_l_loses_its_corner_with_the_option_on_and_keeps_it_off(kind):
    """Positive control: drop the restore write in `_paint_pixel_perfect`
    and the "on" assertion goes red."""
    for on, expected in ((True, [(2, 2), (3, 3)]), (False, L_PATH)):
        doc = make_doc(kind)
        before = doc.layers[0].pixels.copy()
        ctx, _ = context(doc)
        stroke(pencil(on), ctx, L_PATH)
        np.testing.assert_array_equal(painted_mask(doc, before), mask_of(expected))
        if on:
            np.testing.assert_array_equal(doc.layers[0].pixels[2, 3], before[2, 3])


def test_the_option_defaults_off_and_a_default_pencil_draws_every_pixel():
    doc = make_doc("indexed")
    before = doc.layers[0].pixels.copy()
    ctx, _ = context(doc)
    stroke(PencilTool(), ctx, L_PATH)
    np.testing.assert_array_equal(painted_mask(doc, before), mask_of(L_PATH))


def test_a_staircase_keeps_no_pixel_with_both_a_side_and_an_upright_neighbour():
    path = [(1, 1)]
    for _ in range(4):
        x, y = path[-1]
        path += [(x + 1, y), (x + 1, y + 1)]
    doc = make_doc("indexed")
    before = doc.layers[0].pixels.copy()
    ctx, _ = context(doc)
    stroke(pencil(), ctx, path)
    mask = painted_mask(doc, before)
    padded = np.pad(mask, 1)
    side = padded[1:-1, :-2] | padded[1:-1, 2:]
    upright = padded[:-2, 1:-1] | padded[2:, 1:-1]
    assert not (mask & side & upright).any()
    # The last pixel of a stroke ending on a turn stays.
    assert mask[path[-1][1], path[-1][0]]


def test_a_corner_on_a_pixel_this_stroke_painted_earlier_keeps_that_paint():
    """Restoring from the stroke's press-time scratch would punch a hole at
    (3, 2), which the vertical run painted before the later L turns there."""
    path = [
        (3, 0), (3, 1), (3, 2), (3, 3), (3, 4),
        (2, 5), (1, 4), (1, 3), (2, 2), (3, 2), (3, 1),
    ]  # fmt: skip
    assert is_l_corner((2, 2), (3, 2), (3, 1))
    doc = make_doc("indexed")
    before = doc.layers[0].pixels.copy()
    ctx, _ = context(doc)
    stroke(pencil(), ctx, path)
    assert painted_mask(doc, before)[2, 3]


@pytest.mark.parametrize("kind", ["indexed", "rgba"])
def test_a_mirrored_stroke_drops_the_corner_of_every_copy(kind):
    doc = make_doc(kind)
    before = doc.layers[0].pixels.copy()
    ctx, _ = context(doc, Symmetry(horizontal=True))
    stroke(pencil(), ctx, L_PATH)
    mine = mask_of([(2, 2), (3, 3)])
    np.testing.assert_array_equal(painted_mask(doc, before), mine | np.flip(mine, axis=1))


@pytest.mark.parametrize("kind", ["indexed", "rgba"])
def test_a_copy_landing_on_the_previous_dab_keeps_it_across_an_even_axis(kind):
    """On a width-10 image the mirror of (5, 2) is (4, 2), the dab before it,
    and the mirror of (4, 2) painted (5, 2) before (5, 2) itself was stamped.
    Restoring each copy's own prior keeps both; the result is
    the mirror union of the unmirrored stroke's."""
    path = [(4, 2), (5, 2), (5, 3)]
    plain = make_doc(kind)
    plain_before = plain.layers[0].pixels.copy()
    stroke(pencil(), context(plain)[0], path)
    mine = painted_mask(plain, plain_before)
    np.testing.assert_array_equal(mine, mask_of([(4, 2), (5, 3)]))

    doc = make_doc(kind)
    before = doc.layers[0].pixels.copy()
    ctx, _ = context(doc, Symmetry(horizontal=True))
    stroke(pencil(), ctx, path)
    np.testing.assert_array_equal(painted_mask(doc, before), mine | np.flip(mine, axis=1))


def test_an_l_turning_off_the_right_edge_paints_only_what_is_on_the_image():
    """(10, 2) and (10, 3) are past the 10-wide image: reading their prior
    unguarded raises, and the corner there has nothing to restore."""
    doc = make_doc("indexed")
    before = doc.layers[0].pixels.copy()
    ctx, _ = context(doc)
    stroke(pencil(), ctx, [(8, 1), (9, 2), (10, 2), (10, 3), (9, 4)])
    np.testing.assert_array_equal(painted_mask(doc, before), mask_of([(8, 1), (9, 2), (9, 4)]))


def test_a_tiled_stroke_drops_the_corner_of_every_tile():
    doc = make_doc("indexed")
    before = doc.layers[0].pixels.copy()
    ctx, _ = context(doc, Symmetry(tile_horizontal=True, interval_horizontal=5))
    stroke(pencil(), ctx, L_PATH)
    expected = [(2, 2), (3, 3), (7, 2), (8, 3)]
    np.testing.assert_array_equal(painted_mask(doc, before), mask_of(expected))


# ----------------------------------------------------------------------
# History, cancel and the compositor
# ----------------------------------------------------------------------


@pytest.mark.parametrize("kind", ["indexed", "rgba"])
def test_the_stroke_is_one_history_item_and_cancel_restores_everything(kind):
    doc = make_doc(kind)
    before = doc.layers[0].pixels.copy()
    ctx, _ = context(doc)
    stroke(pencil(), ctx, L_PATH)
    after = doc.layers[0].pixels.copy()
    assert len(doc.history.undo_items()) == 1
    doc.history.undo(doc)
    np.testing.assert_array_equal(doc.layers[0].pixels, before)
    doc.history.redo(doc)
    np.testing.assert_array_equal(doc.layers[0].pixels, after)

    doc = make_doc(kind)
    ctx, _ = context(doc)
    tool = pencil()
    stroke(tool, ctx, L_PATH, release=False)
    tool.on_cancel(ctx)
    np.testing.assert_array_equal(doc.layers[0].pixels, before)
    assert not doc.history.can_undo


def test_the_restored_pixel_is_invalidated_after_the_touch():
    doc = make_doc("indexed")
    layer = doc.layers[0]
    ctx, recorder = context(doc)
    tool = pencil()
    stroke(tool, ctx, L_PATH[:2], release=False)
    recorder.calls.clear()
    tool.on_move(ctx, *L_PATH[2])
    assert recorder.calls
    assert all(seen is layer and rev == layer.revision for _, seen, rev in recorder.calls)
    covered = np.zeros((SIZE.h, SIZE.w), dtype=bool)
    for rect, _, _ in recorder.calls:
        covered[rect.slices()] = True
    assert covered[2, 3], "the restored corner was never invalidated"
    tool.on_release(ctx, *L_PATH[2])


def test_under_a_feather_the_corner_returns_to_its_exact_original_value():
    doc = opaque_rgba_doc(w=24, h=16)
    doc.selection = half_feathered_selection(Rect(3, 2, 10, 8))
    before = doc.layers[0].pixels.copy()
    ctx, _ = context(doc)
    path = [(4, 4), (5, 4), (5, 5)]
    stroke(pencil(), ctx, path)
    pixels = doc.layers[0].pixels
    np.testing.assert_array_equal(pixels[4, 5], before[4, 5])
    assert not np.array_equal(pixels[4, 4], before[4, 4])
    assert not np.array_equal(pixels[5, 5], before[5, 5])


def test_an_l_wholly_outside_a_hard_selection_records_nothing():
    for on in (True, False):
        doc = make_doc("indexed")
        doc.selection = Selection.from_rect(Rect(6, 5, 3, 2))
        layer = doc.layers[0]
        before, revision = layer.pixels.copy(), layer.revision
        ctx, _ = context(doc)
        stroke(pencil(on), ctx, L_PATH)
        assert not doc.history.can_undo
        assert layer.revision == revision
        np.testing.assert_array_equal(layer.pixels, before)


# ----------------------------------------------------------------------
# Latch and persistence
# ----------------------------------------------------------------------


def test_toggling_the_option_mid_stroke_does_not_change_that_stroke():
    for on in (True, False):
        doc = make_doc("indexed")
        before = doc.layers[0].pixels.copy()
        ctx, _ = context(doc)
        tool = pencil(on)
        tool.on_press(ctx, *L_PATH[0])
        tool.set_option("pixel_perfect", not on)
        for point in L_PATH[1:]:
            tool.on_move(ctx, *point)
        tool.on_release(ctx, *L_PATH[-1])
        expected = [(2, 2), (3, 3)] if on else L_PATH
        np.testing.assert_array_equal(painted_mask(doc, before), mask_of(expected))


def test_only_a_pixel_perfect_pencil_stores_the_option():
    assert prune_to_overrides({"pencil": PencilTool().options}) == {}
    assert prune_to_overrides({"pencil": pencil().options}) == {
        "pencil": {"pixel_perfect": True}
    }
