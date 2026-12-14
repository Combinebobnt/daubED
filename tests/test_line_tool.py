"""The Line/Curve tool: a curve that stays live between mouse-ups, with no
document write until it lands.

**The hollow-test guard this file is built around**: the transparent index is
deliberately not 0, so a numpy-blank layer cannot pass for a document nothing
has been drawn on, and the paint values differ from the background and from
each other.
"""

from __future__ import annotations

import itertools

import numpy as np
import pytest

from daubed.core import geometry, path, pen
from daubed.core.document import Document
from daubed.core.geometry import NO_SYMMETRY, Rect, Size, Symmetry
from daubed.core.history.pixel_diff import PixelDiffItem
from daubed.core.layer import Layer, PixelKind
from daubed.core.palette import Palette
from daubed.core.selection import Selection
from daubed.tools.base import (
    MOD_ALT,
    MOD_CONSTRAIN,
    MOD_CTRL,
    MOD_SECONDARY,
    Handles,
    ToolContext,
)
from daubed.tools.frame import HANDLE_RADIUS_PX
from daubed.tools.line import LineTool
from tests.test_tools import (
    MIRROR_SIZES,
    SYMMETRIES,
    changed_cells,
    fold_torus,
    make_symmetric_doc,
    make_tiled_doc,
    mirror_faults,
    mirrored_footprint,
    near_half,
    shown_footprint,
)

SIZE = Size(30, 24)

PAINT_INDEX = 7
BACKGROUND_INDEX = 1
#: Deliberately not 0: every fixture that puts the transparent index there
#: makes the "paints index 0 over everything" bug invisible.
TRANSPARENT_INDEX = 5
SECONDARY_INDEX = 3

PAINT_COLOR = (12, 200, 90, 255)
BACKGROUND_COLOR = (200, 30, 30, 255)
SECONDARY_COLOR = (240, 40, 160, 255)


def make_palette() -> Palette:
    entries = np.zeros((8, 4), dtype=np.uint8)
    for i in range(8):
        entries[i] = (i * 17, 255 - i * 11, i * 5, 255)
    entries[TRANSPARENT_INDEX, 3] = 0
    return Palette(entries=entries, trns_length=8)


def make_indexed_doc() -> Document:
    layer = Layer(
        pixels=np.full((SIZE.h, SIZE.w), BACKGROUND_INDEX, dtype=np.uint8), name="L0"
    )
    return Document(
        size=SIZE, kind=PixelKind.INDEX8, layers=[layer], palette=make_palette()
    )


def make_rgba_doc() -> Document:
    layer = Layer(
        pixels=np.full((SIZE.h, SIZE.w, 4), BACKGROUND_COLOR, dtype=np.uint8), name="L0"
    )
    return Document(size=SIZE, kind=PixelKind.RGBA8, layers=[layer])


DOC_MAKERS = {"indexed": make_indexed_doc, "rgba": make_rgba_doc}


def paint_value(doc: Document):
    return PAINT_INDEX if doc.kind is PixelKind.INDEX8 else PAINT_COLOR


def cells_holding(doc: Document, value) -> np.ndarray:
    pixels = doc.layers[0].pixels
    if doc.kind is PixelKind.INDEX8:
        return pixels == value
    return (pixels == np.array(value, dtype=np.uint8)).all(axis=2)


# ----------------------------------------------------------------------
# The fixture is not hollow
# ----------------------------------------------------------------------


def test_the_transparent_index_is_not_zero():
    assert TRANSPARENT_INDEX != 0


def test_the_paint_values_differ_from_the_background_and_each_other():
    assert PAINT_INDEX not in (0, BACKGROUND_INDEX, TRANSPARENT_INDEX, SECONDARY_INDEX)
    assert SECONDARY_INDEX not in (0, BACKGROUND_INDEX, TRANSPARENT_INDEX)
    assert PAINT_COLOR != BACKGROUND_COLOR != SECONDARY_COLOR


# ----------------------------------------------------------------------
# Test scaffolding
# ----------------------------------------------------------------------


class InvalidateRecorder:
    def __init__(self) -> None:
        self.calls: list[tuple[Rect, Layer | None]] = []

    def __call__(self, rect, layer=None) -> None:
        self.calls.append((rect, layer))


class PreviewRecorder:
    """Stands in for the canvas's floating-block callback."""

    def __init__(self) -> None:
        self.calls: list = []

    def __call__(self, block) -> None:
        self.calls.append(block)

    @property
    def last(self):
        return self.calls[-1] if self.calls else None


class HandlesRecorder:
    """Stands in for the canvas's handle-chrome callback."""

    def __init__(self) -> None:
        self.calls: list = []

    def __call__(self, handles) -> None:
        self.calls.append(handles)

    @property
    def last(self):
        return self.calls[-1] if self.calls else None


def context_for(doc: Document, *, scale: float = 1.0):
    invalidate = InvalidateRecorder()
    preview = PreviewRecorder()
    handles = HandlesRecorder()
    ctx = ToolContext(
        document=doc,
        invalidate=invalidate,
        show_floating_preview=preview,
        show_handles=handles,
        palette_index=PAINT_INDEX,
        primary_color=PAINT_COLOR,
        secondary_index=SECONDARY_INDEX,
        secondary_color=SECONDARY_COLOR,
        scale=scale,
    )
    return ctx, invalidate, preview, handles


def drag_straight(tool: LineTool, ctx: ToolContext, p0, p3, modifiers: int = 0) -> None:
    """Press, one move, release: the initial straight-line gesture that
    leaves the tool live with its two interior handles placed at thirds."""
    tool.on_press(ctx, *p0, modifiers)
    tool.on_move(ctx, *p3, modifiers)
    tool.on_release(ctx, *p3, modifiers)


# ----------------------------------------------------------------------
# Control A: press-drag-release writes nothing and stays live
# ----------------------------------------------------------------------


@pytest.mark.parametrize("kind", sorted(DOC_MAKERS))
def test_a_press_drag_release_leaves_nothing_written_and_stays_live(kind):
    doc = DOC_MAKERS[kind]()
    before = doc.layers[0].pixels.copy()
    ctx, invalidate, preview, handles = context_for(doc)
    tool = LineTool()

    drag_straight(tool, ctx, (4, 4), (14, 4))

    np.testing.assert_array_equal(doc.layers[0].pixels, before)
    assert invalidate.calls == []
    assert not doc.history.can_undo
    assert tool.is_live
    assert preview.last is not None
    assert preview.last.mask.any()
    assert handles.last is not None


# ----------------------------------------------------------------------
# Control B: an interior handle drag after release recomputes the preview
# ----------------------------------------------------------------------


def test_dragging_an_interior_handle_after_release_changes_the_preview_and_writes_nothing():
    doc = make_indexed_doc()
    before = doc.layers[0].pixels.copy()
    # A deep zoom shrinks each handle's screen-sized reach in image pixels,
    # which is needed here so the thirds sit far enough apart to hit-test
    # unambiguously: at scale 1 they are closer together than the reach.
    ctx, invalidate, preview, handles = context_for(doc, scale=4.0)
    tool = LineTool()
    drag_straight(tool, ctx, (4, 4), (18, 4))
    first_block = preview.last

    c1 = handles.last.controls[0]
    tool.on_press(ctx, *c1)
    tool.on_move(ctx, c1[0], c1[1] - 6)
    tool.on_release(ctx, c1[0], c1[1] - 6)

    assert handles.last.controls[0] == (c1[0], c1[1] - 6)
    assert preview.last is not first_block
    assert (
        preview.last.origin != first_block.origin
        or preview.last.pixels.shape != first_block.pixels.shape
    )
    np.testing.assert_array_equal(doc.layers[0].pixels, before)
    assert invalidate.calls == []
    assert not doc.history.can_undo


@pytest.mark.parametrize("kind", sorted(DOC_MAKERS))
def test_a_released_line_previews_in_the_primary_with_four_handles_on_it(kind):
    """The straight drag's preview carries the primary alone, and release puts
    up both endpoints as nodes plus the two interior handles as controls,
    which start on the line at its thirds."""
    doc = DOC_MAKERS[kind]()
    ctx, _invalidate, preview, handles = context_for(doc)
    drag_straight(LineTool(), ctx, (3, 6), (18, 6))

    block = preview.last
    assert block.mask.any()
    values = block.pixels[block.mask]
    expected = np.array(paint_value(doc), dtype=np.uint8)
    assert (values == expected).all()
    assert handles.last.points == ((3, 6), (18, 6))
    assert handles.last.controls == ((8, 6), (13, 6))
    assert handles.last.corners == ()


def test_the_leashes_follow_an_interior_handle_as_it_is_dragged():
    """Each leash runs from an endpoint to its own interior handle, so bending
    the curve moves the leash end with the handle."""
    doc = make_indexed_doc()
    ctx, _invalidate, _preview, handles = context_for(doc, scale=4.0)
    tool = LineTool()
    drag_straight(tool, ctx, (4, 4), (18, 4))
    p0, p3 = handles.last.points
    c1, c2 = handles.last.controls
    assert handles.last.leashes == ((p0, c1), (p3, c2))

    tool.on_press(ctx, *c2)
    tool.on_move(ctx, c2[0], c2[1] + 7)
    tool.on_release(ctx, c2[0], c2[1] + 7)

    bent = (c2[0], c2[1] + 7)
    assert handles.last.points == (p0, p3)
    assert handles.last.controls == (c1, bent)
    assert handles.last.leashes == ((p0, c1), (p3, bent))


# ----------------------------------------------------------------------
# Control C: commit is exactly one history item, and undo is bit exact
# ----------------------------------------------------------------------


@pytest.mark.parametrize("kind", sorted(DOC_MAKERS))
def test_commit_records_one_item_and_undo_restores_the_layer_bit_exactly(kind):
    doc = DOC_MAKERS[kind]()
    before = doc.layers[0].pixels.copy()
    ctx, *_ = context_for(doc)
    tool = LineTool()
    drag_straight(tool, ctx, (4, 4), (18, 12))

    tool.commit(ctx)

    (item,) = doc.history.undo_items()
    assert isinstance(item, PixelDiffItem)
    assert not np.array_equal(doc.layers[0].pixels, before)
    assert not tool.is_live

    doc.history.undo(doc)
    np.testing.assert_array_equal(doc.layers[0].pixels, before)


@pytest.mark.parametrize("width", [1, 8])
def test_an_indexed_curve_writes_only_the_chosen_index_with_no_dither(width):
    """Palette space: every pixel the curve moves becomes the chosen index,
    at the preview and at the commit, and nothing else in the layer moves."""
    doc = make_indexed_doc()
    before = doc.layers[0].pixels.copy()
    ctx, _invalidate, preview, _handles = context_for(doc)
    tool = LineTool()
    tool.set_option("width", width)
    drag_straight(tool, ctx, (3, 3), (22, 17))

    block = preview.last
    assert set(np.unique(block.pixels[block.mask]).tolist()) == {PAINT_INDEX}
    tool.commit(ctx)

    changed = doc.layers[0].pixels != before
    assert changed.any()
    assert set(np.unique(doc.layers[0].pixels[changed]).tolist()) == {PAINT_INDEX}
    assert set(np.unique(doc.layers[0].pixels).tolist()) == {
        BACKGROUND_INDEX,
        PAINT_INDEX,
    }


# ----------------------------------------------------------------------
# Control D: a selection clips the committed pixels, width above 1
# ----------------------------------------------------------------------


@pytest.mark.parametrize("kind", sorted(DOC_MAKERS))
def test_a_selection_clips_the_committed_pixels_at_width_above_one(kind):
    doc = DOC_MAKERS[kind]()
    doc.selection = Selection.from_rect(Rect(2, 2, 10, 10))
    ctx, *_ = context_for(doc)
    tool = LineTool()
    tool.set_option("width", 5)

    drag_straight(tool, ctx, (0, 11), (20, 11))
    tool.commit(ctx)

    written = cells_holding(doc, paint_value(doc))
    allowed = np.zeros((SIZE.h, SIZE.w), dtype=bool)
    allowed[2:12, 2:12] = True
    assert written.any()
    assert not (written & ~allowed).any()
    # The dab overhangs the selection's bottom edge at width 5 (radius 2):
    # inside the selection it lands, just past it it must not.
    assert written[9, 6]
    assert not written[13, 6]


# ----------------------------------------------------------------------
# Control E: the secondary role is latched, not the value
# ----------------------------------------------------------------------


def test_the_secondary_role_is_latched_at_press_and_resolved_at_commit():
    doc = make_indexed_doc()
    ctx, *_ = context_for(doc)
    tool = LineTool()

    drag_straight(tool, ctx, (4, 4), (14, 4), modifiers=MOD_SECONDARY)
    # Changed after release, before commit: the latched role must still win.
    ctx.palette_index = 66
    ctx.primary_color = (1, 2, 3, 255)
    tool.commit(ctx)

    assert cells_holding(doc, SECONDARY_INDEX).any()
    assert not cells_holding(doc, 66).any()


# ----------------------------------------------------------------------
# Control F: options_changed recomputes the preview, commits nothing
# ----------------------------------------------------------------------


def test_options_changed_after_a_width_change_recomputes_the_preview_without_committing():
    doc = make_indexed_doc()
    before = doc.layers[0].pixels.copy()
    ctx, invalidate, preview, _handles = context_for(doc)
    tool = LineTool()
    drag_straight(tool, ctx, (4, 4), (18, 4))
    first_block = preview.last

    tool.set_option("width", 9)
    tool.options_changed(ctx)

    assert preview.last is not first_block
    assert preview.last.pixels.shape != first_block.pixels.shape
    np.testing.assert_array_equal(doc.layers[0].pixels, before)
    assert invalidate.calls == []
    assert not doc.history.can_undo


@pytest.mark.parametrize("secondary", [False, True], ids=["primary", "right-drag"])
def test_a_colour_change_recolours_a_live_curves_preview(secondary):
    """The role is latched at press but its colour is read on every recompute,
    so a primary change (or a secondary one, for a right-drag) recolours the
    live curve without committing it."""
    doc = make_rgba_doc()
    ctx, invalidate, preview, _handles = context_for(doc)
    tool = LineTool()
    drag_straight(tool, ctx, (4, 4), (18, 4), MOD_SECONDARY if secondary else 0)
    first = preview.last
    assert (first.pixels[first.mask] == (SECONDARY_COLOR if secondary else PAINT_COLOR)).all()

    fresh = (1, 2, 250, 255)
    if secondary:
        ctx.secondary_color = fresh
    else:
        ctx.primary_color = fresh
    tool.options_changed(ctx)

    shown = preview.last
    assert shown is not first
    assert (shown.pixels[shown.mask] == fresh).all()
    assert invalidate.calls == []
    assert not doc.history.can_undo


def test_options_changed_is_safe_with_nothing_live():
    doc = make_indexed_doc()
    ctx, invalidate, preview, handles = context_for(doc)
    tool = LineTool()

    tool.options_changed(ctx)

    assert invalidate.calls == []
    assert preview.calls == []
    assert handles.calls == []


# ----------------------------------------------------------------------
# Control G: the odd-width mapping
# ----------------------------------------------------------------------


def test_every_width_is_its_own_width_and_width_one_is_single_pixel_wide():
    """Even widths are real: a vertical line is exactly `width` columns wide,
    and an even one sits half a pixel left of its points, as a Brush dab does."""
    def mask_for(width: int):
        doc = make_indexed_doc()
        ctx, _invalidate, preview, _handles = context_for(doc)
        tool = LineTool()
        tool.set_option("width", width)
        drag_straight(tool, ctx, (12, 5), (12, 15))
        block = preview.last
        return block.origin, block.mask.copy()

    for width in range(1, 9):
        origin, mask = mask_for(width)
        columns = np.flatnonzero(mask.any(axis=0)) + origin.x
        assert columns.tolist() == list(range(12 - width // 2, 12 - width // 2 + width)), width
    _origin1, mask1 = mask_for(1)
    assert mask1.shape[1] == 1
    assert mask1.all()


@pytest.mark.parametrize("style", ["dash", "dot"])
@pytest.mark.parametrize("width", [1, 5, 8])
def test_a_dashed_or_dotted_line_keeps_visible_gaps(style, width):
    """Along a horizontal run, some columns between the two ends must be
    empty, in the preview and in what the commit writes. Width 5 is the first
    whose unwidened gaps the stamped discs close."""
    doc = make_rgba_doc()
    ctx, _invalidate, preview, _handles = context_for(doc)
    tool = LineTool()
    tool.set_option("width", width)
    tool.set_option("style", style)
    drag_straight(tool, ctx, (2, 12), (27, 12))

    block = preview.last
    inked_columns = block.mask.any(axis=0)
    assert not inked_columns.all(), "the preview shows no gap"

    tool.commit(ctx)
    written = cells_holding(doc, PAINT_COLOR)
    assert not written[:, 2:28].any(axis=0).all(), "the commit writes no gap"


# ----------------------------------------------------------------------
# Control H: a genuine no-op curve records nothing
# ----------------------------------------------------------------------


def test_drawing_the_exact_value_already_there_records_nothing():
    doc = make_indexed_doc()
    doc.layers[0].pixels[:, :] = PAINT_INDEX
    ctx, invalidate, *_ = context_for(doc)
    tool = LineTool()

    drag_straight(tool, ctx, (4, 4), (14, 4))
    tool.commit(ctx)

    assert not doc.history.can_undo
    assert invalidate.calls == []


# ----------------------------------------------------------------------
# Control I: Escape discards; an off-handle press commits and restarts
# ----------------------------------------------------------------------


def test_escape_discards_with_nothing_written_or_recorded():
    doc = make_indexed_doc()
    before = doc.layers[0].pixels.copy()
    ctx, invalidate, preview, handles = context_for(doc)
    tool = LineTool()
    drag_straight(tool, ctx, (4, 4), (14, 4))

    tool.on_cancel(ctx)

    np.testing.assert_array_equal(doc.layers[0].pixels, before)
    assert not doc.history.can_undo
    assert invalidate.calls == []
    assert preview.last is None
    assert handles.last is None
    assert not tool.is_live


@pytest.mark.parametrize("how", ["locked", "hidden"])
def test_a_curve_whose_layer_is_refused_after_release_lands_nothing(how):
    """`can_paint` asked at press only would let Finish write into the layer.
    Set directly rather than by command, so the history holds only the tool's."""
    doc = make_indexed_doc()
    before = doc.layers[0].pixels.copy()
    ctx, invalidate, preview, handles = context_for(doc)
    messages = []
    ctx.show_status = messages.append
    tool = LineTool()
    drag_straight(tool, ctx, (4, 4), (14, 4))
    assert messages == [], "an accepted press says nothing"

    if how == "locked":
        doc.layers[0].locked = True
    else:
        doc.layers[0].visible = False
    tool.commit(ctx)

    np.testing.assert_array_equal(doc.layers[0].pixels, before)
    assert doc.history.undo_items() == ()
    assert not tool.is_live
    assert preview.last is None
    assert handles.last is None
    assert messages == [f"Not applied: {doc.layers[0].name} is {how}."]


@pytest.mark.parametrize("how", ["locked", "hidden"])
def test_a_press_on_a_refused_layer_says_why_and_lands_nothing(how):
    doc = make_indexed_doc()
    before = doc.layers[0].pixels.copy()
    if how == "locked":
        doc.layers[0].locked = True
    else:
        doc.layers[0].visible = False
    ctx, *_ = context_for(doc)
    messages = []
    ctx.show_status = messages.append
    tool = LineTool()

    drag_straight(tool, ctx, (4, 4), (14, 4))
    tool.commit(ctx)

    np.testing.assert_array_equal(doc.layers[0].pixels, before)
    assert not doc.history.can_undo
    assert not tool.is_live
    assert messages == [f"{doc.layers[0].name} is {how}."]


def test_a_press_away_from_every_handle_commits_the_old_curve_and_starts_a_new_one():
    doc = make_indexed_doc()
    ctx, *_ = context_for(doc)
    tool = LineTool()
    drag_straight(tool, ctx, (4, 4), (14, 4))

    # Well clear of every handle of the first curve (roughly spanning
    # x 4..14, y 4).
    tool.on_press(ctx, 25, 20)

    (item,) = doc.history.undo_items()
    assert isinstance(item, PixelDiffItem)
    assert tool.is_live

    tool.on_move(ctx, 27, 22)
    tool.on_release(ctx, 27, 22)
    tool.commit(ctx)

    assert len(doc.history.undo_items()) == 2
    assert cells_holding(doc, PAINT_INDEX)[20, 25]


# ----------------------------------------------------------------------
# Control J: Ctrl+Z steps back through drags one at a time, then Redo
# ----------------------------------------------------------------------


def test_undo_step_reverts_handle_drags_one_at_a_time_then_redo_restores_them_in_order():
    doc = make_indexed_doc()
    ctx, _invalidate, _preview, handles = context_for(doc)
    tool = LineTool()
    drag_straight(tool, ctx, (4, 4), (20, 4))
    straight = handles.last

    c1 = straight.controls[0]
    tool.on_press(ctx, *c1)
    tool.on_move(ctx, c1[0], c1[1] + 5)
    tool.on_release(ctx, c1[0], c1[1] + 5)
    after_first_drag = handles.last
    assert after_first_drag != straight

    p3 = straight.points[1]
    tool.on_press(ctx, *p3)
    tool.on_move(ctx, p3[0] + 6, p3[1])
    tool.on_release(ctx, p3[0] + 6, p3[1])
    after_second_drag = handles.last
    assert after_second_drag != after_first_drag

    assert tool.undo_step(ctx) is True
    assert handles.last == after_first_drag

    assert tool.undo_step(ctx) is True
    assert handles.last == straight

    assert tool.undo_step(ctx) is False

    assert tool.can_redo_step(ctx) is True
    assert tool.redo_step(ctx) is True
    assert handles.last == after_first_drag

    assert tool.can_redo_step(ctx) is True
    assert tool.redo_step(ctx) is True
    assert handles.last == after_second_drag

    assert tool.can_redo_step(ctx) is False
    assert tool.redo_step(ctx) is False


@pytest.mark.parametrize("antialias", [False, True])
def test_undo_step_restores_a_handle_drag_as_the_whole_path_bit_exactly(antialias):
    """A Ctrl+Z after bending a handle puts back the path the release placed,
    every node and handle, and the preview it showed, pixel for pixel; the
    Redo puts the bend back the same way. Control: log the path after the
    drag instead of before it, and the undo restores the bend."""
    doc = make_rgba_doc_filled(CLEAR_RGBA)
    ctx, _invalidate, preview, _handles = context_for(doc, scale=4.0)
    tool = line_tool(width=3, antialias=antialias)
    drag_straight(tool, ctx, (3, 3), (24, 14))
    released, released_block = tool.nodes, preview.last

    c2 = released[1].h_in
    tool.on_press(ctx, *c2)
    tool.on_move(ctx, c2[0] - 2, c2[1] + 9)
    tool.on_release(ctx, c2[0] - 2, c2[1] + 9)
    bent, bent_block = tool.nodes, preview.last
    assert bent[1].h_in == (c2[0] - 2, c2[1] + 9), "the bend missed its handle"
    assert not np.array_equal(bent_block.mask, released_block.mask)

    def same_block(shown, expected) -> None:
        assert shown.origin == expected.origin
        np.testing.assert_array_equal(shown.mask, expected.mask)
        np.testing.assert_array_equal(shown.pixels[shown.mask], expected.pixels[expected.mask])

    assert tool.undo_step(ctx) is True
    assert tool.nodes == released
    same_block(preview.last, released_block)

    assert tool.redo_step(ctx) is True
    assert tool.nodes == bent
    same_block(preview.last, bent_block)


# ----------------------------------------------------------------------
# Mirror painting
# ----------------------------------------------------------------------

#: Deep enough that a handle's reach is under a pixel, so a press lands on
#: the handle it names even where two sit a pixel or two apart.
MIRROR_SCALE = 8.0


def near_line(tool, ctx, size) -> None:
    """A short straight line in the top-left quarter, clear of both centre
    lines at either mirror size, so no copy overlaps it."""
    drag_straight(tool, ctx, (0, 1), (3, 2))


def bent_curve(tool, ctx, size) -> None:
    """A curve from the top-left to the bottom-right, crossing both centre
    lines, then bent by dragging its first interior handle down."""
    tool.on_press(ctx, 1, 1)
    tool.on_move(ctx, size.w - 2, size.h - 2)
    tool.on_release(ctx, size.w - 2, size.h - 2)
    c1 = tool.nodes[0].h_out
    tool.on_press(ctx, *c1)
    tool.on_move(ctx, 1, size.h - 1)
    tool.on_release(ctx, 1, size.h - 1)
    assert tool.nodes[0].h_out == (1, size.h - 1), "the bend missed its handle"


LINE_GESTURES = {"near": near_line, "bent": bent_curve}


def test_a_mirrored_line_lands_its_exact_mirror_image_as_one_undo_item():
    """Every style, mirror, size and gesture below, reported together: the
    result is its own mirror; the near line's primary half is what the line
    alone paints (the bent curve's copies overlap, so it asserts the flip
    only); the live preview's mask is exactly the set of pixels the commit
    changes; one undo and one redo take every copy. Revert: skip the union."""
    failures = []
    for kind, size_name, style, mirror, gesture in itertools.product(
        sorted(DOC_MAKERS), sorted(MIRROR_SIZES), ("solid", "dash"),
        sorted(SYMMETRIES), sorted(LINE_GESTURES),
    ):
        size, symmetry = MIRROR_SIZES[size_name], SYMMETRIES[mirror]
        results = []
        for setting in (NO_SYMMETRY, symmetry):
            doc = make_symmetric_doc(kind, size)
            before = doc.layers[0].pixels.copy()
            ctx, _, preview, _ = context_for(doc, scale=MIRROR_SCALE)
            ctx.symmetry = setting
            tool = LineTool()
            tool.set_option("style", style)
            LINE_GESTURES[gesture](tool, ctx, size)
            shown = shown_footprint(preview.last, size)
            tool.commit(ctx)
            results.append(doc.layers[0].pixels.copy())
        alone, result = results

        faults = mirror_faults(result, symmetry)
        if not mirror_faults(alone, symmetry):
            faults.append("the line alone is already symmetric: a hollow case")
        near = near_half(size, symmetry)
        if gesture == "near" and not np.array_equal(result[near], alone[near]):
            faults.append("the primary differs from the line alone")
        if not np.array_equal(shown, changed_cells(before, result)):
            faults.append("the preview is not what landed")
        if len(doc.history.undo_items()) != 1:
            faults.append(f"{len(doc.history.undo_items())} history items")
        doc.history.undo(doc)
        if not np.array_equal(doc.layers[0].pixels, before):
            faults.append("undo left something behind")
        doc.history.redo(doc)
        if not np.array_equal(doc.layers[0].pixels, result):
            faults.append("redo did not restore every copy")
        if faults:
            case = f"{kind}/{size_name}/{style}/{mirror}/{gesture}"
            failures.append(f"{case}: {'; '.join(faults)}")
    assert not failures, "\n".join(failures)


#: The near line's rect at 10x8 and each of its mirror images, primary first.
LINE_COPY_RECTS = {
    "h": [Rect(0, 1, 4, 2), Rect(6, 1, 4, 2)],
    "v": [Rect(0, 1, 4, 2), Rect(0, 5, 4, 2)],
    "both": [Rect(0, 1, 4, 2), Rect(6, 1, 4, 2), Rect(0, 5, 4, 2), Rect(6, 5, 4, 2)],
}


@pytest.mark.parametrize("mirror", sorted(LINE_COPY_RECTS))
def test_each_mirrored_copy_of_a_line_is_invalidated_on_its_own(mirror):
    """One rect per copy, none spanning the gap, each after the touch.
    Revert: invalidate the union window."""
    doc = make_symmetric_doc("indexed", MIRROR_SIZES["even"])
    seen = []
    ctx = ToolContext(
        document=doc,
        invalidate=lambda rect, layer: seen.append((rect, layer, layer.revision)),
        palette_index=PAINT_INDEX,
        symmetry=SYMMETRIES[mirror],
    )
    revision = doc.layers[0].revision
    tool = LineTool()
    near_line(tool, ctx, doc.size)
    tool.commit(ctx)

    assert [rect for rect, _, _ in seen] == LINE_COPY_RECTS[mirror]
    assert all(layer is doc.layers[0] for _, layer, _ in seen)
    assert all(seen_revision == revision + 1 for _, _, seen_revision in seen)


#: The symmetry a curve is drawn under, then the toggles applied while it is live.
LINE_TOGGLES = {
    "gains": (NO_SYMMETRY, (SYMMETRIES["h"], NO_SYMMETRY, SYMMETRIES["both"])),
    "loses": (SYMMETRIES["both"], (SYMMETRIES["v"], NO_SYMMETRY)),
}


@pytest.mark.parametrize("kind", sorted(DOC_MAKERS))
@pytest.mark.parametrize("sequence", sorted(LINE_TOGGLES))
@pytest.mark.parametrize("hook", ["options_changed", "symmetry_changed"])
def test_a_live_curve_follows_the_mirror_toggles(kind, sequence, hook):
    """Read from each event's context, not latched at press: the preview gains
    or loses its copies as the toggles change, and the commit lands what the
    preview last showed. Revert: latch the symmetry at press, or make
    `symmetry_changed` a no-op."""
    size = MIRROR_SIZES["even"]
    pressed, toggles = LINE_TOGGLES[sequence]
    plain, _, plain_preview, _ = context_for(make_symmetric_doc(kind, size))
    near_line(LineTool(), plain, size)
    alone = shown_footprint(plain_preview.last, size)

    doc = make_symmetric_doc(kind, size)
    before = doc.layers[0].pixels.copy()
    ctx, _, preview, _ = context_for(doc)
    ctx.symmetry = pressed
    tool = LineTool()
    near_line(tool, ctx, size)
    shown = shown_footprint(preview.last, size)
    np.testing.assert_array_equal(shown, mirrored_footprint(alone, pressed))
    for symmetry in toggles:
        ctx.symmetry = symmetry
        getattr(tool, hook)(ctx)
        shown = shown_footprint(preview.last, size)
        np.testing.assert_array_equal(shown, mirrored_footprint(alone, symmetry))

    tool.commit(ctx)
    np.testing.assert_array_equal(changed_cells(before, doc.layers[0].pixels), shown)


# ----------------------------------------------------------------------
# Tile painting
# ----------------------------------------------------------------------

TILE_BOTH = Symmetry(tile_horizontal=True, tile_vertical=True)

#: Even extents only: a curve is sampled in floats and rounded half to even,
#: so the plane's copy, offset by the document's extents, rasterises the same
#: only when those offsets are even.
LINE_TORUS_SIZES = {"16x8": Size(16, 8), "24x12": Size(24, 12)}


def bottom_curve(tool, ctx, size, offset=(0, 0)) -> None:
    """A line from the lower left out past the bottom edge, then bent below
    the image by dragging its first interior handle down, all shifted by
    `offset`."""
    ox, oy = offset
    start, end = (2 + ox, size.h - 3 + oy), (size.w - 4 + ox, size.h + 1 + oy)
    tool.on_press(ctx, *start)
    tool.on_move(ctx, *end)
    tool.on_release(ctx, *end)
    bend = (size.w // 3 + ox, size.h + 3 + oy)
    tool.on_press(ctx, *tool.nodes[0].h_out)
    tool.on_move(ctx, *bend)
    tool.on_release(ctx, *bend)
    assert tool.nodes[0].h_out == bend, "the bend missed its handle"


# Control: `symmetry_union` ignoring the limit builds the live curve's preview
# over every copy, the image's full height: red.
@pytest.mark.parametrize("kind", sorted(DOC_MAKERS))
def test_past_the_preview_window_a_live_curve_shows_its_own_copy_alone(kind, monkeypatch):
    """The bent curve off the bottom edge with wrap: at a limit its tiled
    window meets, the preview is every copy; one pixel under, the curve
    alone, clipped to the image as with tiling off, while the commit still
    lands the torus oracle as one history item that one undo takes whole."""
    size = LINE_TORUS_SIZES["16x8"]
    plane = make_tiled_doc(kind, size, tiles=3)
    plane_before = plane.layers[0].pixels.copy()
    plane_ctx, _, _, _ = context_for(plane, scale=MIRROR_SCALE)
    plane_tool = LineTool()
    bottom_curve(plane_tool, plane_ctx, size, offset=(size.w, size.h))
    plane_tool.commit(plane_ctx)
    expected = fold_torus(plane.layers[0].pixels, plane_before, None, size)

    def live(symmetry):
        doc = make_tiled_doc(kind, size)
        ctx, _, preview, _ = context_for(doc, scale=MIRROR_SCALE)
        ctx.symmetry = symmetry
        tool = LineTool()
        bottom_curve(tool, ctx, size)
        return doc, ctx, tool, preview.last

    alone = live(NO_SYMMETRY)[3]
    tiled = live(TILE_BOTH)[3]
    assert tiled.rect != alone.rect, "the premise: the copies widen the window"
    for limit, shown in ((tiled.rect.area, tiled), (tiled.rect.area - 1, alone)):
        monkeypatch.setattr(geometry, "MAX_PREVIEW_WINDOW", limit)
        doc, ctx, tool, block = live(TILE_BOTH)
        before = doc.layers[0].pixels.copy()
        assert block.rect == shown.rect, limit
        np.testing.assert_array_equal(block.mask, shown.mask)
        tool.commit(ctx)
        np.testing.assert_array_equal(doc.layers[0].pixels, expected, err_msg=str(limit))
        assert len(doc.history.undo_items()) == 1, limit
        doc.history.undo(doc)
        np.testing.assert_array_equal(doc.layers[0].pixels, before, err_msg=str(limit))


# Control: `symmetry_union` ignoring the counts lands four copies: red.
@pytest.mark.parametrize("kind", sorted(DOC_MAKERS))
def test_a_line_with_copies_across_3_lands_three_times_and_not_a_fourth(kind):
    """A straight line down column 2 at interval 8 across on 30 wide with
    Copies across 3 lands as the same line drawn with no symmetry at columns
    2, 10 and 18, and not at 26, where a fourth would fit; previewed as it
    lands, as one undo item."""
    symmetry = Symmetry(tile_horizontal=True, interval_horizontal=8, count_horizontal=3)
    plain = DOC_MAKERS[kind]()
    plain_ctx, _, _, _ = context_for(plain)
    for k in range(3):
        tool = LineTool()
        drag_straight(tool, plain_ctx, (2 + 8 * k, 3), (2 + 8 * k, 10))
        tool.commit(plain_ctx)
    expected = plain.layers[0].pixels

    doc = DOC_MAKERS[kind]()
    before = doc.layers[0].pixels.copy()
    ctx, _, preview, _ = context_for(doc)
    ctx.symmetry = symmetry
    tool = LineTool()
    drag_straight(tool, ctx, (2, 3), (2, 10))
    shown = shown_footprint(preview.last, SIZE)
    tool.commit(ctx)
    np.testing.assert_array_equal(doc.layers[0].pixels, expected)
    changed = changed_cells(before, doc.layers[0].pixels)
    assert changed[:, 2].any() and not changed[:, 26:].any()
    np.testing.assert_array_equal(shown, changed)
    assert len(doc.history.undo_items()) == 1


# Control: `_clipped_mask` clipping the window to the document on a tiled axis
# loses the part below the bottom edge: red for every case.
def test_a_curve_tiled_both_ways_is_the_same_curve_on_the_torus():
    """**The torus oracle**, solid and dashed, widths 1 and 3: a bent curve
    run off the bottom edge with wrap equals the same curve drawn with no
    symmetry on a 3x3 plane of the document, offset into its middle tile and
    folded back. The live preview's mask is the set of pixels the commit
    changes, and one undo and one redo take every copy."""
    failures = []
    for kind, size_name, style, width in itertools.product(
        sorted(DOC_MAKERS), sorted(LINE_TORUS_SIZES), ("solid", "dash"), (1, 3)
    ):
        size = LINE_TORUS_SIZES[size_name]

        def make_tool():
            tool = LineTool()
            tool.set_option("style", style)
            tool.set_option("width", width)
            return tool

        plane = make_tiled_doc(kind, size, tiles=3)
        plane_before = plane.layers[0].pixels.copy()
        plane_ctx, _, _, _ = context_for(plane, scale=MIRROR_SCALE)
        plane_tool = make_tool()
        bottom_curve(plane_tool, plane_ctx, size, offset=(size.w, size.h))
        plane_tool.commit(plane_ctx)
        expected = fold_torus(plane.layers[0].pixels, plane_before, None, size)

        doc = make_tiled_doc(kind, size)
        before = doc.layers[0].pixels.copy()
        ctx, _, preview, _ = context_for(doc, scale=MIRROR_SCALE)
        ctx.symmetry = TILE_BOTH
        tool = make_tool()
        bottom_curve(tool, ctx, size)
        shown = shown_footprint(preview.last, size)
        tool.commit(ctx)
        result = doc.layers[0].pixels.copy()

        faults = []
        if not changed_cells(before, expected)[:2].any():
            faults.append("nothing wraps onto the top rows: a hollow case")
        if not np.array_equal(result, expected):
            faults.append("differs from the torus")
        if not np.array_equal(shown, changed_cells(before, result)):
            faults.append("the preview is not what landed")
        if len(doc.history.undo_items()) != 1:
            faults.append(f"{len(doc.history.undo_items())} history items")
        doc.history.undo(doc)
        if not np.array_equal(doc.layers[0].pixels, before):
            faults.append("undo left a copy behind")
        doc.history.redo(doc)
        if not np.array_equal(doc.layers[0].pixels, result):
            faults.append("redo did not restore every copy")
        if faults:
            failures.append(f"{kind}/{size_name}/{style}/w{width}: {'; '.join(faults)}")
    assert not failures, "\n".join(failures)


# ----------------------------------------------------------------------
# Brush parity: hardness, anti-alias, edge, tip and blend
# ----------------------------------------------------------------------

CLEAR_RGBA = (0, 0, 0, 0)
GREY = (128, 128, 128, 255)


def make_rgba_doc_filled(colour) -> Document:
    layer = Layer(pixels=np.full((SIZE.h, SIZE.w, 4), colour, dtype=np.uint8), name="L0")
    return Document(size=SIZE, kind=PixelKind.RGBA8, layers=[layer])


def line_tool(**options) -> LineTool:
    tool = LineTool()
    for name, value in options.items():
        tool.set_option(name, value)
    return tool


def feathered_over(rect: Rect) -> Selection:
    """A feathered selection: full inside, half in its last two columns."""
    coverage = np.full((rect.h, rect.w), 255, dtype=np.uint8)
    coverage[:, -2:] = 128
    return Selection.from_coverage(rect, coverage)


#: Selections the hard path keeps, by name; the feathered one on truecolour only.
HARD_SELECTIONS = {
    "none": lambda: None,
    "rect": lambda: Selection.from_rect(Rect(2, 2, 20, 16)),
    "feathered": lambda: feathered_over(Rect(2, 2, 20, 16)),
}


def test_the_hard_settings_never_reach_the_coverage_path(monkeypatch):
    """Hardness 100, no anti-alias, an opaque Normal or Overwrite colour at
    odd Round widths, under no, a hard or (truecolour) a feathered selection,
    with Mirror and Tile on or off: the commit never builds coverage or
    composites, so it is the boolean write the existing tests pin. Control:
    route the hard case through the coverage path."""
    import daubed.core.pen as pen_module
    import daubed.tools.line as line_module

    calls = []

    def spy(module, name):
        real = getattr(module, name)

        def wrapper(*args, **kwargs):
            calls.append(name)
            return real(*args, **kwargs)

        monkeypatch.setattr(module, name, wrapper)

    # The footprint is built in `core.pen`, the composite in the tool.
    for name in ("pen_coverage", "pen_coverage_fine", "cap_coverage", "cap_coverage_fine"):
        spy(pen_module, name)
    spy(line_module, "paint_composite")
    mirror_tile = Symmetry(horizontal=True, tile_vertical=True)
    cases = itertools.product(
        sorted(DOC_MAKERS), ("normal", "overwrite"), (1, 3, 5),
        sorted(HARD_SELECTIONS), (NO_SYMMETRY, mirror_tile),
    )
    failures = []
    for kind, blend, width, selection, symmetry in cases:
        if kind == "indexed" and selection == "feathered":
            continue
        doc = DOC_MAKERS[kind]()
        doc.selection = HARD_SELECTIONS[selection]()
        before = doc.layers[0].pixels.copy()
        ctx, *_ = context_for(doc)
        ctx.symmetry = symmetry
        tool = line_tool(width=width, blend=blend)
        drag_straight(tool, ctx, (3, 3), (18, 14))
        tool.commit(ctx)
        case = f"{kind}/{blend}/w{width}/{selection}/{symmetry.active}"
        if calls:
            failures.append(f"{case}: {sorted(set(calls))}")
        if np.array_equal(doc.layers[0].pixels, before):
            failures.append(f"{case}: nothing landed")
        calls.clear()
    assert not failures, "\n".join(failures)


def test_an_antialiased_truecolour_line_commits_a_fractional_rim():
    """On a clear layer, an anti-aliased line's rim lands partial alpha.
    Control: drop `antialias` from the derivation."""
    doc = make_rgba_doc_filled(CLEAR_RGBA)
    ctx, *_ = context_for(doc)
    tool = line_tool(width=4, antialias=True)
    drag_straight(tool, ctx, (3, 3), (22, 17))
    tool.commit(ctx)
    alpha = doc.layers[0].pixels[..., 3]
    assert (alpha == 255).any()
    assert ((alpha > 0) & (alpha < 255)).any()


def antialiased_rim(width: int, p0, p3):
    """The core (full) and rim (partial) pixels of an anti-aliased line, read
    off a truecolour commit on a clear layer."""
    doc = make_rgba_doc_filled(CLEAR_RGBA)
    ctx, *_ = context_for(doc)
    tool = line_tool(width=width, antialias=True)
    drag_straight(tool, ctx, p0, p3)
    tool.commit(ctx)
    alpha = doc.layers[0].pixels[..., 3]
    return alpha == 255, (alpha > 0) & (alpha < 255)


@pytest.mark.parametrize("transparent", [0, TRANSPARENT_INDEX])
def test_an_antialiased_indexed_line_stipples_part_of_its_rim_in_the_one_index(transparent):
    """The chosen index lands on the whole core and on part of the rim, never
    a full ring, and no other index appears. Control: stipple the uint8
    union, which paints every covered pixel solid."""
    core, rim = antialiased_rim(4, (3, 3), (22, 17))
    assert rim.any()
    doc = make_indexed_doc()
    if transparent != TRANSPARENT_INDEX:
        entries = doc.palette.entries.copy()
        entries[TRANSPARENT_INDEX, 3] = 255
        entries[transparent, 3] = 0
        doc.palette = Palette(entries=entries, trns_length=8)
    before = doc.layers[0].pixels.copy()
    ctx, *_ = context_for(doc)
    tool = line_tool(width=4, antialias=True)
    drag_straight(tool, ctx, (3, 3), (22, 17))
    tool.commit(ctx)
    after = doc.layers[0].pixels
    changed = after != before
    assert set(np.unique(after[changed]).tolist()) == {PAINT_INDEX}
    assert (changed[core]).all()
    assert not (changed & ~(core | rim)).any()
    landed = changed & rim
    assert landed.any() and not np.array_equal(landed, rim)


def test_hardness_50_keeps_a_full_centre_and_a_soft_rim():
    doc = make_rgba_doc_filled(CLEAR_RGBA)
    ctx, *_ = context_for(doc)
    tool = line_tool(width=9, hardness=50)
    drag_straight(tool, ctx, (3, 12), (26, 12))
    tool.commit(ctx)
    alpha = doc.layers[0].pixels[..., 3]
    middle = slice(10, 20)
    assert (alpha[12, middle] == 255).all()
    rim = alpha[[8, 16], middle]
    assert ((rim > 0) & (rim < 255)).all()


def test_multiply_darkens_an_opaque_grey_by_the_product():
    """Control: force Normal, which lands the colour itself."""
    doc = make_rgba_doc_filled(GREY)
    ctx, *_ = context_for(doc)
    tool = line_tool(width=3, blend="multiply")
    drag_straight(tool, ctx, (3, 12), (26, 12))
    tool.commit(ctx)
    expected = np.array(PAINT_COLOR[:3]) * 128 / 255
    got = doc.layers[0].pixels[12, 14, :3].astype(float)
    assert np.abs(got - expected).max() <= 1, got
    assert doc.layers[0].pixels[12, 14, 3] == 255


def test_overwrite_with_a_clear_colour_cuts_a_hole():
    doc = make_rgba_doc()
    ctx, *_ = context_for(doc)
    ctx.primary_color = CLEAR_RGBA
    tool = line_tool(width=3, blend="overwrite")
    drag_straight(tool, ctx, (3, 12), (26, 12))
    tool.commit(ctx)
    assert (doc.layers[0].pixels[11:14, 4:26, 3] == 0).all()
    assert len(doc.history.undo_items()) == 1


@pytest.mark.parametrize("blend", ["normal", "multiply"])
@pytest.mark.parametrize("antialias", [False, True])
def test_a_clear_colour_outside_overwrite_lands_nothing_and_records_nothing(blend, antialias):
    """Over an alpha-0 pixel with nonzero RGB, where the source-over would zero
    the RGB and record an undo item that visibly does nothing. Control: narrow
    the alpha-0 short-circuit to Normal only (Multiply goes red)."""
    doc = make_rgba_doc_filled((50, 60, 70, 0))
    before = doc.layers[0].pixels.copy()
    ctx, invalidate, preview, _ = context_for(doc)
    ctx.primary_color = CLEAR_RGBA
    tool = line_tool(width=3, blend=blend, antialias=antialias)
    drag_straight(tool, ctx, (3, 12), (26, 12))
    assert preview.last is None
    tool.commit(ctx)
    np.testing.assert_array_equal(doc.layers[0].pixels, before)
    assert not doc.history.can_undo
    assert invalidate.calls == []


def test_a_translucent_colour_under_normal_composites_over_the_pixel():
    """Control: force the hard path, which replaces the pixel with the colour."""
    doc = make_rgba_doc()
    ctx, *_ = context_for(doc)
    translucent = (12, 200, 90, 128)
    ctx.primary_color = translucent
    tool = line_tool(width=3)
    drag_straight(tool, ctx, (3, 12), (26, 12))
    tool.commit(ctx)
    pixel = doc.layers[0].pixels[12, 14].astype(int)
    assert pixel[3] == 255
    for channel in range(3):
        low, high = sorted((BACKGROUND_COLOR[channel], translucent[channel]))
        assert low < pixel[channel] < high, pixel


def test_blend_and_edge_grey_on_an_indexed_document_keeping_their_stored_values():
    from daubed.tools.paint_blend import INDEXED_FORCES_OVERWRITE
    from daubed.tools.paint_options import INDEXED_FORCES_STIPPLE

    tool = line_tool(blend="multiply", edge="smooth")
    blend = tool.option_state("blend", make_indexed_doc())
    edge = tool.option_state("edge", make_indexed_doc())
    assert (blend.enabled, blend.value, blend.reason) == (
        False, "overwrite", INDEXED_FORCES_OVERWRITE,
    )
    assert (edge.enabled, edge.value, edge.reason) == (False, "stipple", INDEXED_FORCES_STIPPLE)
    assert tool.option("blend") == "multiply"
    assert tool.option("edge") == "smooth"
    assert tool.option_state("blend", make_rgba_doc()).enabled is True
    assert tool.option_state("edge", make_rgba_doc()).enabled is True


def test_a_mirrored_antialiased_indexed_line_stipples_as_its_exact_mirror():
    """Control: stipple the union with `pattern=None`, the plain matrix, which
    does not dither a copy as its twin."""
    for mirror in sorted(SYMMETRIES):
        symmetry = SYMMETRIES[mirror]
        doc = make_indexed_doc()
        before = doc.layers[0].pixels.copy()
        ctx, _, preview, _ = context_for(doc)
        ctx.symmetry = symmetry
        tool = line_tool(width=4, antialias=True)
        drag_straight(tool, ctx, (2, 2), (11, 9))
        shown = shown_footprint(preview.last, SIZE)
        tool.commit(ctx)
        changed = changed_cells(before, doc.layers[0].pixels)
        assert changed.any(), mirror
        assert mirror_faults(changed, symmetry) == [], mirror
        np.testing.assert_array_equal(shown, changed, err_msg=mirror)


def test_a_tiled_antialiased_indexed_line_stipples_every_copy_alike():
    """At an interval off the dither's period, so a document-anchored matrix
    would dither each copy differently. Control: `pattern=None`."""
    symmetry = Symmetry(tile_horizontal=True, interval_horizontal=7, count_horizontal=3)
    doc = make_indexed_doc()
    before = doc.layers[0].pixels.copy()
    ctx, *_ = context_for(doc)
    ctx.symmetry = symmetry
    tool = line_tool(width=3, antialias=True)
    drag_straight(tool, ctx, (3, 3), (4, 18))
    tool.commit(ctx)
    changed = changed_cells(before, doc.layers[0].pixels)
    first = changed[:, 0:7]
    assert first.any()
    np.testing.assert_array_equal(changed[:, 7:14], first)
    np.testing.assert_array_equal(changed[:, 14:21], first)
    assert not changed[:, 21:].any()


def test_the_preview_composites_the_latched_layer_not_the_active_one():
    """Control: read `ctx.layer`, which follows the switch."""
    first = Layer(pixels=np.full((SIZE.h, SIZE.w, 4), GREY, dtype=np.uint8), name="L0")
    white = np.full((SIZE.h, SIZE.w, 4), 255, dtype=np.uint8)
    second = Layer(pixels=white, name="L1")
    doc = Document(size=SIZE, kind=PixelKind.RGBA8, layers=[first, second])
    ctx, _, preview, _ = context_for(doc)
    tool = line_tool(width=3, blend="multiply")
    drag_straight(tool, ctx, (3, 12), (26, 12))
    latched = preview.last.pixels[preview.last.mask].copy()

    doc.active_index = 1
    tool.options_changed(ctx)
    shown = preview.last
    np.testing.assert_array_equal(shown.pixels[shown.mask], latched)
    expected = np.array(PAINT_COLOR[:3]) * 128 / 255
    centre = shown.pixels[12 - shown.origin.y, 14 - shown.origin.x, :3].astype(float)
    assert np.abs(centre - expected).max() <= 1


@pytest.mark.parametrize(
    "option, value", [("hardness", 40), ("antialias", True), ("blend", "multiply")]
)
def test_changing_a_paint_option_while_live_rerenders_and_writes_nothing(option, value):
    doc = make_rgba_doc_filled(GREY)
    before = doc.layers[0].pixels.copy()
    ctx, invalidate, preview, _ = context_for(doc)
    tool = line_tool(width=5)
    drag_straight(tool, ctx, (4, 4), (20, 14))
    first = preview.last

    tool.set_option(option, value)
    tool.options_changed(ctx)

    shown = preview.last
    assert shown is not first
    assert shown.mask.shape != first.mask.shape or not (
        np.array_equal(shown.mask, first.mask) and np.array_equal(shown.pixels, first.pixels)
    )
    np.testing.assert_array_equal(doc.layers[0].pixels, before)
    assert invalidate.calls == []
    assert not doc.history.can_undo


@pytest.mark.parametrize("kind", sorted(DOC_MAKERS))
def test_undo_restores_a_coverage_line_bit_exactly_faint_tail_included(kind):
    doc = DOC_MAKERS[kind]()
    doc.selection = feathered_over(Rect(2, 2, 20, 16))
    before = doc.layers[0].pixels.copy()
    ctx, *_ = context_for(doc)
    tool = line_tool(width=4, antialias=True, hardness=60)
    tool.on_press(ctx, 3, 4)
    tool.on_move(ctx, 24, 15)
    tool.on_release(ctx, 24, 15)
    tool.on_press(ctx, *tool.nodes[0].h_out)
    tool.on_move(ctx, 6, 16)
    tool.on_release(ctx, 6, 16)
    assert tool.nodes[0].h_out == (6, 16), "the bend missed its handle"
    tool.commit(ctx)
    result = doc.layers[0].pixels.copy()
    assert not np.array_equal(result, before)
    (item,) = doc.history.undo_items()
    doc.history.undo(doc)
    np.testing.assert_array_equal(doc.layers[0].pixels, before)
    doc.history.redo(doc)
    np.testing.assert_array_equal(doc.layers[0].pixels, result)


def test_a_released_straight_line_walks_the_exact_segment():
    """The rounded default controls sit off the segment, so a float Bezier
    through them wobbles; the released line's coverage is the first drag's.
    Control: always walk the float Bezier."""
    from daubed.tools.line import _default_controls

    p0, p3 = (3, 3), (20, 10)
    c1, c2 = _default_controls(p0, p3)
    assert c1 != (3 + 17 / 3, 3 + 7 / 3), "the premise: the defaults are rounded"
    blocks = []
    for release in (False, True):
        doc = make_rgba_doc_filled(CLEAR_RGBA)
        ctx, _, preview, _ = context_for(doc)
        tool = line_tool(width=3, antialias=True)
        tool.on_press(ctx, *p0)
        tool.on_move(ctx, *p3)
        if release:
            tool.on_release(ctx, *p3)
            assert (tool.nodes[0].h_out, tool.nodes[1].h_in) == (c1, c2)
        blocks.append(preview.last)
    drag, released = blocks
    assert drag.origin == released.origin
    np.testing.assert_array_equal(drag.mask, released.mask)
    np.testing.assert_array_equal(drag.pixels[drag.mask], released.pixels[released.mask])


@pytest.mark.parametrize("antialias", [False, True])
def test_a_coverage_line_that_moves_nothing_records_nothing(antialias):
    """White under Multiply leaves grey as it is. Control: drop the
    nothing-moved return, which records an empty undo item."""
    doc = make_rgba_doc_filled(GREY)
    before = doc.layers[0].pixels.copy()
    ctx, invalidate, _, _ = context_for(doc)
    ctx.primary_color = (255, 255, 255, 255)
    tool = line_tool(width=5, blend="multiply", antialias=antialias)
    drag_straight(tool, ctx, (3, 12), (26, 12))
    tool.commit(ctx)
    np.testing.assert_array_equal(doc.layers[0].pixels, before)
    assert not doc.history.can_undo
    assert invalidate.calls == []


# ----------------------------------------------------------------------
# Nodes: insert, append, delete, retype
# ----------------------------------------------------------------------

#: A handle's reach is 1.5 image px here, so every node and handle of
#: `node_line` is grabbable apart from its neighbours.
NODE_SCALE = 4.0
NODE_START, NODE_END = (2, 10), (28, 10)
#: The released line's handles, at its rounded thirds.
NODE_C1, NODE_C2 = (11, 10), (19, 10)
#: On the body halfway along, clear of every node and handle.
ON_BODY = (15, 11)


def node_line(**options):
    """A released width-1 line on an indexed document at `NODE_SCALE`."""
    doc = make_indexed_doc()
    ctx, _invalidate, _preview, handles = context_for(doc, scale=NODE_SCALE)
    tool = line_tool(**options)
    drag_straight(tool, ctx, NODE_START, NODE_END)
    return doc, ctx, tool, handles


def click(tool: LineTool, ctx: ToolContext, x: int, y: int, modifiers: int = 0) -> None:
    tool.on_press(ctx, x, y, modifiers)
    tool.on_release(ctx, x, y, modifiers)


def double_click(tool: LineTool, ctx: ToolContext, x: int, y: int, modifiers: int = 0) -> bool:
    """What the canvas delivers: the first click's press and release, then
    the double-click itself in place of the second press."""
    click(tool, ctx, x, y, modifiers)
    return tool.on_double_click(ctx, x, y, modifiers)


def logged_steps(tool: LineTool, ctx: ToolContext) -> int:
    """How many Ctrl+Z steps the live path holds, counted by stepping back
    through every one and forward again, which must put the path back."""
    nodes, count = tool.nodes, 0
    while tool.undo_step(ctx):
        count += 1
    for _ in range(count):
        assert tool.redo_step(ctx) is True
    assert tool.nodes == nodes
    return count


def points_of(tool: LineTool) -> list:
    return [node.point for node in tool.nodes]


def kinds_of(tool: LineTool) -> list:
    return [node.kind for node in tool.nodes]


def test_the_released_node_line_has_its_handles_where_the_tests_below_press():
    _doc, _ctx, tool, handles = node_line()
    assert handles.last.points == (NODE_START, NODE_END)
    assert handles.last.controls == (NODE_C1, NODE_C2)


def test_a_press_on_the_body_inserts_a_node_it_drags_and_one_ctrl_z_takes_back():
    """The insert and its drag are one step. Control: insert without logging
    (the drag's before-path taken after the insert)."""
    doc, ctx, tool, _ = node_line()
    released = tool.nodes

    tool.on_press(ctx, *ON_BODY)
    assert len(tool.nodes) == 3
    inserted_at = tool.nodes[1].point
    assert inserted_at[1] == NODE_START[1] and abs(inserted_at[0] - ON_BODY[0]) <= 1
    tool.on_move(ctx, 16, 17)
    tool.on_release(ctx, 16, 17)
    assert points_of(tool) == [NODE_START, (16, 17), NODE_END]
    assert not doc.history.can_undo
    inserted = tool.nodes

    assert tool.undo_step(ctx) is True
    assert tool.nodes == released
    assert tool.undo_step(ctx) is False
    assert tool.redo_step(ctx) is True
    assert tool.nodes == inserted


def test_a_plain_click_on_the_body_inserts_a_node_as_one_step():
    doc, ctx, tool, _ = node_line()
    click(tool, ctx, *ON_BODY)
    assert len(tool.nodes) == 3
    assert logged_steps(tool, ctx) == 1
    assert not doc.history.can_undo


@pytest.mark.parametrize("scale", [0.25, 1.0, 8.0])
def test_the_body_reaches_half_the_width_and_a_pixel_from_its_centre_line(scale):
    """Width 9 at every zoom: 5 px from the centre line inserts, and just past
    the larger of that reach and the handle reach commits. Control: use the
    handle reach alone, and zoom 8 (0.75 px) commits instead."""
    width = 9
    size = Size(320, 90)
    layer = Layer(pixels=np.full((size.h, size.w), BACKGROUND_INDEX, dtype=np.uint8), name="L0")
    doc = Document(size=size, kind=PixelKind.INDEX8, layers=[layer], palette=make_palette())
    ctx, *_ = context_for(doc, scale=scale)
    tool = line_tool(width=width)
    drag_straight(tool, ctx, (0, 40), (300, 40))
    reach = HANDLE_RADIUS_PX / scale
    inside = int(width / 2 + 1)
    outside = int(max(reach, width / 2 + 1)) + 1

    click(tool, ctx, 150, 40 + inside)
    assert len(tool.nodes) == 3, "the press inside the body's reach did not insert"
    assert not doc.history.can_undo
    assert tool.undo_step(ctx) is True

    click(tool, ctx, 150, 40 + outside)
    assert len(doc.history.undo_items()) == 1, "the press past the reach did not commit"
    assert points_of(tool) == [(150, 40 + outside)] * 2


def test_a_secondary_press_on_the_body_commits_and_starts_a_secondary_line():
    """Control: let a secondary press insert, and the first line stays live."""
    doc, ctx, tool, _ = node_line()

    tool.on_press(ctx, *ON_BODY, MOD_SECONDARY)
    assert len(doc.history.undo_items()) == 1
    assert points_of(tool) == [ON_BODY, ON_BODY]
    tool.on_move(ctx, ON_BODY[0], 20, MOD_SECONDARY)
    tool.on_release(ctx, ON_BODY[0], 20, MOD_SECONDARY)
    tool.commit(ctx)

    assert cells_holding(doc, PAINT_INDEX)[10, 4]
    assert cells_holding(doc, SECONDARY_INDEX)[12:21, ON_BODY[0]].all()


def test_a_secondary_press_on_a_node_drags_it_even_with_ctrl():
    doc, ctx, tool, _ = node_line()
    click(tool, ctx, *ON_BODY)
    middle = tool.nodes[1].point

    tool.on_press(ctx, *middle, MOD_SECONDARY | MOD_CTRL)
    tool.on_move(ctx, middle[0], 16, MOD_SECONDARY | MOD_CTRL)
    tool.on_release(ctx, middle[0], 16, MOD_SECONDARY | MOD_CTRL)

    assert points_of(tool) == [NODE_START, (middle[0], 16), NODE_END]
    assert not doc.history.can_undo


def test_ctrl_press_on_a_node_deletes_it_down_to_two_nodes_and_no_further():
    doc, ctx, tool, _ = node_line()
    click(tool, ctx, *ON_BODY)
    three = tool.nodes
    middle = three[1].point

    click(tool, ctx, *middle, MOD_CTRL)
    assert points_of(tool) == [NODE_START, NODE_END]
    assert logged_steps(tool, ctx) == 2
    two = tool.nodes
    assert tool.undo_step(ctx) is True
    assert tool.nodes == three
    assert tool.redo_step(ctx) is True

    click(tool, ctx, *NODE_END, MOD_CTRL)
    click(tool, ctx, *NODE_START, MOD_CTRL)
    assert tool.nodes == two
    assert logged_steps(tool, ctx) == 2
    assert tool.is_live
    assert not doc.history.can_undo


def test_ctrl_press_on_a_handle_drags_it_as_without_ctrl():
    doc, ctx, tool, _ = node_line()
    tool.on_press(ctx, *NODE_C1, MOD_CTRL)
    tool.on_move(ctx, NODE_C1[0], 4, MOD_CTRL)
    tool.on_release(ctx, NODE_C1[0], 4, MOD_CTRL)
    assert points_of(tool) == [NODE_START, NODE_END]
    assert tool.nodes[0].h_out == (NODE_C1[0], 4)


def test_ctrl_press_off_the_path_appends_after_the_nearer_end_and_drags_it():
    doc, ctx, tool, _ = node_line()
    released = tool.nodes

    tool.on_press(ctx, 29, 20, MOD_CTRL)
    assert points_of(tool) == [NODE_START, NODE_END, (29, 20)]
    tool.on_move(ctx, 27, 21, MOD_CTRL)
    tool.on_release(ctx, 27, 21, MOD_CTRL)
    assert points_of(tool) == [NODE_START, NODE_END, (27, 21)]
    # The end node turned interior gains a second handle, opposite its first.
    end = tool.nodes[1]
    assert end.h_in == NODE_C2 and end.h_out is not None and end.h_out[0] > NODE_END[0]
    appended = tool.nodes

    click(tool, ctx, 1, 20, MOD_CTRL)
    assert points_of(tool) == [(1, 20), NODE_START, NODE_END, (27, 21)]
    assert logged_steps(tool, ctx) == 2
    assert not doc.history.can_undo
    assert tool.undo_step(ctx) is True
    assert tool.nodes == appended
    assert tool.undo_step(ctx) is True
    assert tool.nodes == released


def test_an_append_dragged_away_places_its_handles_for_where_it_lands():
    """The handles are a third of the segment as it ends up, not as it was
    pressed: the old end's mirrors its first handle, the new node's points
    back at the old end, and the segment stays inside its own box. Control:
    drop the recompute, and the new node keeps a handle aimed from (34, 20)."""
    _doc, ctx, tool, _ = node_line()
    tool.on_press(ctx, 34, 20, MOD_CTRL)
    tool.on_move(ctx, 40, 13, MOD_CTRL)
    tool.on_release(ctx, 40, 13, MOD_CTRL)

    end, new = tool.nodes[1], tool.nodes[2]
    assert (end.point, new.point) == (NODE_END, (40, 13))
    # A third of the 12.4 px segment: 4 px on from (28, 10), along its own line.
    assert end.h_out == (32, 10)
    assert new.h_in == (36, 12)
    run = path.flatten(tool.nodes[1:])
    assert all(28 <= x <= 40 and 10 <= y <= 13 for x, y in run), run


def test_a_body_press_that_would_stack_on_a_node_grabs_that_node():
    """Beside a click's dot at zoom 8 the body reaches past the node's own
    reach, and the insert would land on the dot. Control: drop the rule, and
    the press adds a third node on top of the other two."""
    doc = make_indexed_doc()
    ctx, *_ = context_for(doc, scale=8.0)
    tool = LineTool()
    click(tool, ctx, 10, 10)

    tool.on_press(ctx, 11, 10)
    assert len(tool.nodes) == 2
    tool.on_move(ctx, 14, 12)
    tool.on_release(ctx, 14, 12)

    assert points_of(tool) == [(14, 12), (10, 10)]
    assert logged_steps(tool, ctx) == 1
    assert not doc.history.can_undo


def test_ctrl_press_on_the_body_appends_rather_than_inserts():
    _doc, ctx, tool, _ = node_line()
    click(tool, ctx, 22, 11, MOD_CTRL)
    assert points_of(tool) == [NODE_START, NODE_END, (22, 11)]


def test_a_ctrl_double_click_deletes_once_and_retypes_what_slid_under_it_never():
    """Control: drop the Ctrl guard in `on_double_click`, and the node that
    slid within reach of the second click is retyped."""
    _doc, ctx, tool, _ = node_line()
    tool.on_press(ctx, 38, 10, MOD_CTRL)
    tool.on_move(ctx, 29, 10, MOD_CTRL)
    tool.on_release(ctx, 29, 10, MOD_CTRL)
    assert points_of(tool) == [NODE_START, NODE_END, (29, 10)]

    assert double_click(tool, ctx, *NODE_END, MOD_CTRL) is True

    assert points_of(tool) == [NODE_START, (29, 10)]
    assert kinds_of(tool) == ["bezier", "bezier"]
    assert logged_steps(tool, ctx) == 2


def test_a_double_click_on_a_node_cycles_its_type_and_leaves_the_strip_alone():
    _doc, ctx, tool, handles = node_line()
    released = tool.nodes

    seen, paths = [], []
    for _ in range(3):
        assert double_click(tool, ctx, *NODE_START) is True
        seen.append(kinds_of(tool))
        paths.append(tool.nodes)
        if seen[-1][0] == "straight":
            assert handles.last.corners == (NODE_START,)

    assert seen == [["spline", "bezier"], ["straight", "bezier"], ["bezier", "bezier"]]
    assert tool.option("nodes") == "bezier"
    # Back to Bezier with the handles it held all along.
    assert tool.nodes == released
    assert logged_steps(tool, ctx) == 3
    for earlier in reversed([released] + paths[:-1]):
        assert tool.undo_step(ctx) is True
        assert tool.nodes == earlier


def test_a_double_click_off_every_node_is_not_taken():
    _doc, ctx, tool, _ = node_line()
    assert tool.on_double_click(ctx, *ON_BODY) is False
    assert tool.on_double_click(ctx, *NODE_C1) is False
    assert logged_steps(tool, ctx) == 0


def test_a_strip_change_retypes_every_node_as_one_ctrl_z():
    _doc, ctx, tool, handles = node_line()
    click(tool, ctx, *ON_BODY)
    before = tool.nodes

    tool.set_option("nodes", "spline")
    tool.options_changed(ctx)

    assert kinds_of(tool) == ["spline"] * 3
    assert handles.last.controls == () and handles.last.corners == ()
    assert tool.undo_step(ctx) is True
    assert tool.nodes == before
    assert tool.undo_step(ctx) is True
    assert tool.undo_step(ctx) is False


def test_a_strip_change_while_idle_reaches_the_next_path_and_a_colour_change_retypes_nothing():
    """Set before the drag, as an idle strip change is (the window does not
    notify a tool that is not live). Control: latch only at construction, and
    the colour change retypes the node the double-click made straight."""
    _doc, ctx, tool, _ = node_line(nodes="spline")
    assert kinds_of(tool) == ["spline", "spline"]
    assert double_click(tool, ctx, *NODE_START) is True
    assert kinds_of(tool) == ["straight", "spline"]

    ctx.palette_index = SECONDARY_INDEX
    tool.options_changed(ctx)

    assert kinds_of(tool) == ["straight", "spline"]
    assert logged_steps(tool, ctx) == 1


def test_a_settings_default_edit_that_changes_no_node_logs_nothing():
    """What `set_tool_option_default` does to a live tool: set, then notify.
    Control: log the retype without checking that a node changed."""
    _doc, ctx, tool, _ = node_line()
    for point in (NODE_START, NODE_END):
        assert double_click(tool, ctx, *point) is True
    assert kinds_of(tool) == ["spline", "spline"]
    nodes = tool.nodes

    tool.set_option("nodes", "spline")
    tool.options_changed(ctx)
    tool.set_option("width", 3)
    tool.options_changed(ctx)

    assert tool.nodes == nodes
    assert logged_steps(tool, ctx) == 2


def test_a_strip_change_mid_drag_only_latches():
    _doc, ctx, tool, _ = node_line()
    tool.on_press(ctx, *NODE_C1)
    tool.on_move(ctx, NODE_C1[0], 4)
    tool.set_option("nodes", "spline")
    tool.options_changed(ctx)
    assert kinds_of(tool) == ["bezier", "bezier"]
    tool.on_release(ctx, NODE_C1[0], 4)

    ctx.palette_index = SECONDARY_INDEX
    tool.options_changed(ctx)
    assert kinds_of(tool) == ["bezier", "bezier"]
    assert logged_steps(tool, ctx) == 1


def test_a_strip_change_during_the_initial_drag_only_latches():
    doc = make_indexed_doc()
    ctx, *_ = context_for(doc, scale=NODE_SCALE)
    tool = LineTool()
    tool.on_press(ctx, *NODE_START)
    tool.set_option("nodes", "straight")
    tool.options_changed(ctx)
    tool.on_move(ctx, *NODE_END)
    tool.on_release(ctx, *NODE_END)
    assert kinds_of(tool) == ["bezier", "bezier"]

    ctx.palette_index = SECONDARY_INDEX
    tool.options_changed(ctx)
    assert kinds_of(tool) == ["bezier", "bezier"]
    assert logged_steps(tool, ctx) == 0


def three_node_line():
    """`node_line` with a node inserted halfway, its handles at the rounded
    thirds toward each neighbour."""
    doc, ctx, tool, handles = node_line()
    click(tool, ctx, *ON_BODY)
    middle = tool.nodes[1]
    assert (middle.point, middle.h_in, middle.h_out) == ((15, 10), (11, 10), (19, 10))
    return doc, ctx, tool, handles


def test_alt_drag_moves_one_handle_alone_and_a_plain_drag_swings_the_other():
    _doc, ctx, tool, _ = three_node_line()
    tool.on_press(ctx, 19, 10, MOD_ALT)
    tool.on_move(ctx, 19, 4, MOD_ALT)
    tool.on_release(ctx, 19, 4, MOD_ALT)
    assert (tool.nodes[1].h_in, tool.nodes[1].h_out) == ((11, 10), (19, 4))

    _doc, ctx, tool, _ = three_node_line()
    tool.on_press(ctx, 19, 10)
    tool.on_move(ctx, 19, 4)
    tool.on_release(ctx, 19, 4)
    # Collinear through (15, 10), opposite, keeping its length of 4.
    assert (tool.nodes[1].h_in, tool.nodes[1].h_out) == ((13, 13), (19, 4))


def test_constrain_on_an_interior_node_snaps_fifteen_degrees_from_its_previous_neighbour():
    """From node 0 at (2, 10) the drag to (22, 13) lands on the 15-degree
    ray; from the next node at (28, 10) it would stay where it is, and a
    45-degree snap would flatten it to (22, 10)."""
    _doc, ctx, tool, _ = three_node_line()
    tool.on_press(ctx, 15, 10, MOD_CONSTRAIN)
    tool.on_move(ctx, 22, 13, MOD_CONSTRAIN)
    tool.on_release(ctx, 22, 13, MOD_CONSTRAIN)
    assert geometry.snap_angle(NODE_END, 22, 13, 15) == (22, 13)
    assert geometry.snap_line_end(NODE_START, 22, 13) == (22, 10)
    assert points_of(tool) == [NODE_START, (21, 15), NODE_END]


def test_the_constrain_key_on_a_node_drag_is_read_live():
    """Pressed with the pointer still it snaps the node at once; let go, the
    node goes back under the pointer."""
    _doc, ctx, tool, _ = three_node_line()
    tool.on_press(ctx, 15, 10)
    tool.on_move(ctx, 22, 13)
    assert points_of(tool)[1] == (22, 13)
    tool.on_modifiers_changed(ctx, 22, 13, MOD_CONSTRAIN)
    assert points_of(tool)[1] == (21, 15)
    tool.on_modifiers_changed(ctx, 22, 13, 0)
    tool.on_release(ctx, 22, 13, 0)
    assert points_of(tool)[1] == (22, 13)


@pytest.mark.parametrize(
    "moved, released, end",
    [
        (MOD_CONSTRAIN, MOD_CONSTRAIN, (23, 16)),
        (0, MOD_CONSTRAIN, (23, 16)),
        (MOD_CONSTRAIN, 0, (22, 18)),
    ],
    ids=["held", "pressed-before-release", "let-go-before-release"],
)
def test_the_first_drag_snaps_to_fifteen_degrees_by_the_release(moved, released, end):
    """(2, 10) to (22, 18) is 21.8 degrees: 15 at a 15-degree step, where a
    45-degree snap would flatten it to (22, 10). The release's own state
    decides, as the preview at that moment showed."""
    doc = make_indexed_doc()
    ctx, *_ = context_for(doc, scale=NODE_SCALE)
    tool = line_tool()
    tool.on_press(ctx, *NODE_START, 0)
    tool.on_move(ctx, 22, 18, moved)
    if moved:
        assert points_of(tool)[-1] == (23, 16), "the preview snaps on the move"
    tool.on_release(ctx, 22, 18, released)
    assert points_of(tool) == [NODE_START, end]


def test_a_key_change_mid_first_drag_snaps_with_the_pointer_still():
    doc = make_indexed_doc()
    ctx, *_ = context_for(doc, scale=NODE_SCALE)
    tool = line_tool()
    tool.on_press(ctx, *NODE_START, 0)
    tool.on_move(ctx, 22, 18, 0)
    tool.on_modifiers_changed(ctx, 22, 18, MOD_CONSTRAIN)
    assert points_of(tool)[-1] == (23, 16)


def test_the_cursor_says_move_over_a_node_or_handle_and_nothing_over_the_body():
    _doc, ctx, tool, _ = node_line()
    assert tool.cursor_at(ctx, *NODE_START) == "move"
    assert tool.cursor_at(ctx, *NODE_C1) == "move"
    assert tool.cursor_at(ctx, *ON_BODY) is None
    assert tool.cursor_at(ctx, 15, 20) is None


@pytest.mark.parametrize(
    ("kind", "corners"),
    [("straight", (NODE_START, NODE_END)), ("spline", ())],
)
def test_straight_nodes_are_corners_and_neither_kind_shows_controls(kind, corners):
    _doc, _ctx, _tool, handles = node_line(nodes=kind)
    assert handles.last == Handles(
        points=(NODE_START, NODE_END), leashes=(), controls=(), corners=corners
    )


def test_a_mixed_path_shows_only_its_bezier_nodes_controls():
    _doc, ctx, tool, handles = node_line()
    for _ in range(2):
        double_click(tool, ctx, *NODE_START)
    assert kinds_of(tool) == ["straight", "bezier"]
    assert handles.last == Handles(
        points=(NODE_START, NODE_END),
        leashes=((NODE_END, NODE_C2),),
        controls=(NODE_C2,),
        corners=(NODE_START,),
    )


def test_a_redone_discarded_path_latches_the_strip_as_it_now_stands():
    """A strip change while the path was discarded is not a retype of it.
    Control: drop the latch from `redo_step`'s restore, and the colour change
    after the Redo retypes the restored path."""
    _doc, ctx, tool, _ = node_line()
    released = tool.nodes
    tool.discard_for_step_back(ctx)
    tool.set_option("nodes", "spline")
    assert tool.redo_step(ctx) is True
    assert tool.nodes == released

    ctx.palette_index = SECONDARY_INDEX
    tool.options_changed(ctx)
    assert tool.nodes == released
    assert logged_steps(tool, ctx) == 0


@pytest.mark.parametrize("kind", ["straight", "spline"])
def test_inserted_and_appended_nodes_take_the_strips_kind(kind):
    """Control: insert or append as Bezier whatever the strip says."""
    _doc, ctx, tool, _ = node_line(nodes=kind)
    click(tool, ctx, *ON_BODY)
    click(tool, ctx, 29, 20, MOD_CTRL)
    assert len(tool.nodes) == 4
    assert kinds_of(tool) == [kind] * 4


def test_a_double_click_with_nothing_live_retypes_the_click_its_first_press_drew():
    """Pinned as the gesture rules give it rather than special-cased: the
    first press starts a click-line, and the double-click then lands on that
    line's first node. One Ctrl+Z takes the retype back."""
    doc = make_indexed_doc()
    ctx, *_ = context_for(doc, scale=NODE_SCALE)
    tool = LineTool()
    assert double_click(tool, ctx, 10, 10) is True
    assert points_of(tool) == [(10, 10), (10, 10)]
    assert kinds_of(tool) == ["spline", "bezier"]
    assert logged_steps(tool, ctx) == 1
    assert not doc.history.can_undo


# ----------------------------------------------------------------------
# End caps
# ----------------------------------------------------------------------


def test_the_cap_options_follow_nodes_as_one_group_defaulting_to_none():
    """Start cap faces the group, End cap and Cap size sit behind it, and the
    choices are exactly the pen's cap kinds, so none can reach it unknown."""
    schema = LineTool().options_schema()
    names = [option.name for option in schema]
    assert names[names.index("nodes") + 1 :] == ["start_cap", "end_cap", "cap_size"]
    start, end, size = schema[-3:]
    assert {start.group, end.group, size.group} == {"caps"}
    assert (start.label, end.label, size.label) == ("Start cap", "End cap", "Cap size")
    assert [value for value, _label in start.choices] == list(pen.CAP_KINDS)
    assert start.choices == end.choices
    assert [label for _value, label in start.choices] == ["None", "Round", "Dot", "Arrow"]
    assert (start.default, end.default) == ("none", "none")
    assert (size.minimum, size.maximum, size.default) == (2, 8, 3)
    assert "first" in start.tip and "last" in end.tip
    assert "solid line with the Round tip or Anti-alias" in start.tip


def test_a_round_cap_is_none_where_its_tip_says_and_rounds_a_square_tip():
    """The Start cap tip's claim, through the tool: on a solid line Round
    draws what None does with the Round tip, hard or soft, and anti-aliased,
    but rounds off a Square tip's corners and changes a dashed line."""

    def shown(**options):
        doc = make_rgba_doc_filled(CLEAR_RGBA)
        ctx, _, preview, _ = context_for(doc)
        drag_straight(line_tool(width=6, **options), ctx, (4, 8), (22, 14))
        return preview.last

    def same(a, b) -> bool:
        return (
            a.origin == b.origin
            and np.array_equal(a.mask, b.mask)
            and np.array_equal(a.pixels[a.mask], b.pixels[b.mask])
        )

    for settings in ({}, {"hardness": 60}, {"antialias": True}):
        rounded = shown(start_cap="round", end_cap="round", **settings)
        assert same(rounded, shown(**settings)), settings
    square = {"tip": "square"}
    assert not same(shown(end_cap="round", **square), shown(**square))
    # Dashed, the end goes solid and a start cap shifts the dashes: not None.
    for settings in ({"style": "dash"}, {"style": "dash", "antialias": True}):
        rounded = shown(start_cap="round", end_cap="round", **settings)
        assert not same(rounded, shown(**settings)), settings


def make_clear_indexed_doc(transparent: int) -> Document:
    """`make_indexed_doc` on a fully transparent layer, the transparent index
    `transparent`, so a write of 0 outside the line shows unless that is 0."""
    doc = make_indexed_doc()
    if transparent != TRANSPARENT_INDEX:
        entries = doc.palette.entries.copy()
        entries[TRANSPARENT_INDEX, 3] = 255
        entries[transparent, 3] = 0
        doc.palette = Palette(entries=entries, trns_length=8)
    doc.layers[0].pixels[...] = transparent
    return doc


def rightward_arrow(start_x: int, apex: tuple[int, int]) -> np.ndarray:
    """The width-1 line along row `apex[1]` from `start_x` to the apex, with
    the Cap size 3 (5 px) rightward head, at `SIZE`: by hand, each column
    back from the apex keeps the rows within half its distance back."""
    ax, ay = apex
    out = np.zeros((SIZE.h, SIZE.w), dtype=bool)
    out[ay, start_x : ax + 1] = True
    for back, half in ((2, 1), (3, 1), (4, 2), (5, 2)):
        out[ay - half : ay + half + 1, ax - back] = True
    return out


# Controls: drop the cap parts from the fold (no head, every case); write the
# head's whole window as value-or-0 (only the index-5 case goes red).
@pytest.mark.parametrize("transparent", [0, TRANSPARENT_INDEX])
def test_an_arrow_capped_line_on_indexed_writes_the_head_in_the_chosen_index_only(
    transparent,
):
    doc = make_clear_indexed_doc(transparent)
    before = doc.layers[0].pixels.copy()
    ctx, _, preview, _ = context_for(doc)
    tool = line_tool(end_cap="arrow")
    drag_straight(tool, ctx, (3, 10), (20, 10))
    block = preview.last
    assert set(np.unique(block.pixels[block.mask]).tolist()) == {PAINT_INDEX}
    shown = shown_footprint(block, SIZE)
    tool.commit(ctx)

    after = doc.layers[0].pixels
    changed = after != before
    np.testing.assert_array_equal(changed, rightward_arrow(3, (20, 10)))
    np.testing.assert_array_equal(shown, changed)
    assert set(np.unique(after[changed]).tolist()) == {PAINT_INDEX}
    assert set(np.unique(after).tolist()) == {transparent, PAINT_INDEX}


# Control: `symmetry_union` placing each copy unflipped (red).
def test_a_mirrored_arrow_lands_a_copy_whose_head_points_the_mirrored_way():
    doc = make_clear_indexed_doc(TRANSPARENT_INDEX)
    before = doc.layers[0].pixels.copy()
    ctx, _, preview, _ = context_for(doc)
    ctx.symmetry = SYMMETRIES["h"]
    tool = line_tool(end_cap="arrow")
    drag_straight(tool, ctx, (3, 10), (10, 10))
    shown = shown_footprint(preview.last, SIZE)
    tool.commit(ctx)

    primary = rightward_arrow(3, (10, 10))
    # The copy's apex is at column 19 with its base at 24: it points left.
    copy = np.flip(primary, axis=1)
    assert copy[8, 24] and not copy[8, 14]
    changed = changed_cells(before, doc.layers[0].pixels)
    np.testing.assert_array_equal(changed, primary | copy)
    np.testing.assert_array_equal(shown, changed)
    assert len(doc.history.undo_items()) == 1


# Control: clip `_shape`'s window to the document on the tiled axis too (red).
@pytest.mark.parametrize("kind", sorted(DOC_MAKERS))
def test_a_tiled_arrow_run_off_an_edge_comes_back_in_at_the_other(kind):
    """The torus oracle with a head: the same line drawn untiled on a 3x3
    plane and folded back, its apex two columns past the right edge."""
    size = LINE_TORUS_SIZES["16x8"]
    start, apex = (4, 4), (size.w + 1, 4)

    plane = make_tiled_doc(kind, size, tiles=3)
    plane_before = plane.layers[0].pixels.copy()
    plane_ctx, *_ = context_for(plane)
    plane_tool = line_tool(end_cap="arrow")
    drag_straight(
        plane_tool, plane_ctx, (start[0] + size.w, start[1] + size.h),
        (apex[0] + size.w, apex[1] + size.h),
    )
    plane_tool.commit(plane_ctx)
    expected = fold_torus(plane.layers[0].pixels, plane_before, None, size)

    doc = make_tiled_doc(kind, size)
    before = doc.layers[0].pixels.copy()
    ctx, _, preview, _ = context_for(doc)
    ctx.symmetry = Symmetry(tile_horizontal=True)
    tool = line_tool(end_cap="arrow")
    drag_straight(tool, ctx, start, apex)
    shown = shown_footprint(preview.last, size)
    tool.commit(ctx)

    changed = changed_cells(before, doc.layers[0].pixels)
    # The apex and the column behind it wrap onto columns 1 and 0; the line
    # itself starts at column 4, so only the head can reach them.
    assert changed[4, 0] and changed[4, 1] and not changed[:, 2:4].any()
    np.testing.assert_array_equal(doc.layers[0].pixels, expected)
    np.testing.assert_array_equal(shown, changed)
    assert len(doc.history.undo_items()) == 1


# Controls: drop `_preview` from `options_changed` (the re-render goes red);
# log a step on every `options_changed` (the step count goes red).
@pytest.mark.parametrize(
    "preset, option, value",
    [
        ({}, "end_cap", "arrow"),
        ({}, "start_cap", "dot"),
        ({"end_cap": "arrow"}, "cap_size", 8),
        ({"start_cap": "round"}, "start_cap", "none"),
    ],
)
def test_a_cap_change_while_live_rerenders_and_writes_and_logs_nothing(preset, option, value):
    doc = make_rgba_doc_filled(GREY)
    before = doc.layers[0].pixels.copy()
    ctx, invalidate, preview, handles = context_for(doc)
    tool = line_tool(width=3, tip="square", **preset)
    drag_straight(tool, ctx, (4, 4), (20, 14))
    first, chrome, nodes = preview.last, handles.last, tool.nodes

    tool.set_option(option, value)
    tool.options_changed(ctx)

    shown = preview.last
    assert shown is not first
    assert shown.rect != first.rect or not np.array_equal(shown.mask, first.mask)
    assert tool.nodes == nodes and handles.last == chrome
    np.testing.assert_array_equal(doc.layers[0].pixels, before)
    assert invalidate.calls == []
    assert not doc.history.can_undo
    assert logged_steps(tool, ctx) == 0

    tool.commit(ctx)
    changed = changed_cells(before, doc.layers[0].pixels)
    np.testing.assert_array_equal(changed, shown_footprint(shown, SIZE))


#: The hard path on indexed and the coverage path on truecolour.
CAP_UNDO_CASES = {
    "indexed-hard": (make_indexed_doc, {}),
    "rgba-soft": (lambda: make_rgba_doc_filled(CLEAR_RGBA), {"antialias": True, "hardness": 60}),
}


# Controls: `undo_step` without its re-render (the stepped-back preview goes
# red); record the pixels after the write instead of before (the document
# undo goes red).
@pytest.mark.parametrize("case", sorted(CAP_UNDO_CASES))
def test_ctrl_z_on_live_steps_then_commit_and_undo_restore_a_capped_line_bit_exactly(case):
    make_doc, options = CAP_UNDO_CASES[case]
    doc = make_doc()
    before = doc.layers[0].pixels.copy()
    ctx, _, preview, _ = context_for(doc, scale=4.0)
    tool = line_tool(width=3, start_cap="dot", end_cap="arrow", **options)
    drag_straight(tool, ctx, (3, 4), (24, 15))
    released, released_block = tool.nodes, preview.last

    tool.on_press(ctx, *released[0].h_out)
    tool.on_move(ctx, 6, 18)
    tool.on_release(ctx, 6, 18)
    assert tool.nodes[0].h_out == (6, 18), "the bend missed its handle"
    tool.on_press(ctx, 24, 15)
    tool.on_move(ctx, 27, 9)
    tool.on_release(ctx, 27, 9)
    assert tool.nodes[-1].point == (27, 9), "the drag missed the end node"
    assert not np.array_equal(shown_footprint(preview.last, SIZE), shown_footprint(
        released_block, SIZE
    ))

    assert tool.undo_step(ctx) and tool.undo_step(ctx)
    assert tool.nodes == released
    shown = preview.last
    assert shown.origin == released_block.origin
    np.testing.assert_array_equal(shown.mask, released_block.mask)
    np.testing.assert_array_equal(shown.pixels[shown.mask], released_block.pixels[shown.mask])

    tool.commit(ctx)
    result = doc.layers[0].pixels.copy()
    np.testing.assert_array_equal(changed_cells(before, result), shown_footprint(shown, SIZE))
    (item,) = doc.history.undo_items()
    doc.history.undo(doc)
    np.testing.assert_array_equal(doc.layers[0].pixels, before)
    doc.history.redo(doc)
    np.testing.assert_array_equal(doc.layers[0].pixels, result)


def cap_pixels(tool: LineTool, block) -> np.ndarray:
    """What the caps add to a hard width-1 preview: its mask less the same
    path drawn with no caps."""
    rect, body = pen.line_footprint(tool.nodes, 1, "round", 100, hard=True)
    window = rect.intersect(Rect(0, 0, SIZE.w, SIZE.h))
    plain = np.zeros((SIZE.h, SIZE.w), dtype=bool)
    plain[window.slices()] = body[window.translated(-rect.x, -rect.y).slices()]
    return shown_footprint(block, SIZE) & ~plain


def near(mask: np.ndarray, point, reach: float) -> np.ndarray:
    """`mask` within `reach` px of `point`."""
    yy, xx = np.mgrid[0 : mask.shape[0], 0 : mask.shape[1]]
    return mask & (np.hypot(xx - point[0], yy - point[1]) <= reach)


# Control: fold each cap at the first two nodes' ends, as if latched when the
# line was drawn (the first append goes red).
def test_a_delete_or_append_moves_the_cap_to_the_new_end():
    """A Dot start and an Arrow end, each 5 px: after every append and delete
    the caps' own pixels sit at the path's current first and last node, and
    some sit at each."""
    doc = make_indexed_doc()
    ctx, _, preview, _ = context_for(doc, scale=NODE_SCALE)
    tool = line_tool(start_cap="dot", end_cap="arrow")
    drag_straight(tool, ctx, NODE_START, NODE_END)
    reach = {"start": 2 * 2**0.5, "end": 5 * 2**0.5}

    def caps_at_the_ends(step: str) -> None:
        caps = cap_pixels(tool, preview.last)
        first, last = tool.nodes[0].point, tool.nodes[-1].point
        at_start, at_end = near(caps, first, reach["start"]), near(caps, last, reach["end"])
        assert at_start.any() and at_end.any(), step
        np.testing.assert_array_equal(caps, at_start | at_end, err_msg=step)

    caps_at_the_ends("released")
    click(tool, ctx, 29, 20, MOD_CTRL)
    assert points_of(tool)[-1] == (29, 20)
    caps_at_the_ends("appended at the end")
    click(tool, ctx, 1, 20, MOD_CTRL)
    assert points_of(tool)[0] == (1, 20)
    caps_at_the_ends("appended at the start")
    click(tool, ctx, 1, 20, MOD_CTRL)
    assert points_of(tool)[0] == NODE_START
    caps_at_the_ends("start deleted")
    click(tool, ctx, 29, 20, MOD_CTRL)
    assert points_of(tool) == [NODE_START, NODE_END]
    caps_at_the_ends("end deleted")
    assert not doc.history.can_undo


@pytest.mark.parametrize(
    "grab, modifiers",
    [(NODE_END, 0), (NODE_C1, 0), ((40, 10), MOD_CTRL)],
    ids=["node", "handle", "append"],
)
def test_ctrl_z_mid_drag_abandons_that_drag_and_the_drag_goes_quiet(grab, modifiers):
    _doc, ctx, tool, _handles = node_line()
    click(tool, ctx, *ON_BODY)
    inserted = tool.nodes
    assert len(inserted) == 3
    tool.on_press(ctx, *grab, modifiers)
    tool.on_move(ctx, grab[0] + 2, grab[1] + 4, modifiers)
    assert tool.can_redo_step(ctx) is False
    assert tool.undo_step(ctx) is True
    assert tool.nodes == inserted
    # The rest of the drag moves nothing and logs nothing.
    tool.on_move(ctx, grab[0] + 5, grab[1] + 6, modifiers)
    tool.on_release(ctx, grab[0] + 5, grab[1] + 6, modifiers)
    assert tool.nodes == inserted
    assert logged_steps(tool, ctx) == 1
