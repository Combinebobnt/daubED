"""The tool protocol and the pencil.

**The hollow-test guard this file is built around**: every fixture's paint
value differs from its background *and* from the transparent index. Where those
coincide (and this repo has shipped a fixture where they did), a pencil that
writes nothing at all passes every assertion, because the pixel it was supposed
to change was already the value it was supposed to become.

The two document kinds are separate cases throughout. They are different code
paths (one uint8 index, one RGBA quad) and covering one is covering half.
"""

from __future__ import annotations

import itertools
from dataclasses import replace

import numpy as np
import pytest

from daubed.core.document import Document
from daubed.core.geometry import MAX_SYMMETRY_COPIES, NO_SYMMETRY, MirrorAxes, Rect, Size, Symmetry
from daubed.core.layer import Layer, PixelKind
from daubed.core.palette import Palette
from daubed.core.selection import Selection, pack_mask
from daubed.core.stamp import TIP_ROUND, TIP_SHAPES, TIP_SQUARE, dab_mask
from daubed.tools.base import (
    MOD_CTRL,
    MOD_SECONDARY,
    MOD_SHIFT,
    OptionState,
    Tool,
    ToolContext,
    layer_refusal,
)
from daubed.tools.brush import BrushTool
from daubed.tools.clone import CloneTool
from daubed.tools.eraser import EraserTool
from daubed.tools.fill import FillTool
from daubed.tools.gradient import GradientTool
from daubed.tools.line import LineTool
from daubed.tools.pencil import MAX_SIZE, PencilTool, disc_mask, line_points
from daubed.tools.recolour import RecolourTool
from daubed.tools.select import MATCH_CONTIGUOUS
from daubed.tools.shapes import ShapesTool
from daubed.tools.spray import SprayTool
from daubed.tools.stroke import (
    TIP_CHOICES,
    StrokeTool,
    copy_limit_refusal,
)
from daubed.tools.text import TextTool
from daubed.tools.text_edit import INSERT, TextEdit
from tests.hard_stroke_reference import HardStrokeReference

SIZE = Size(10, 8)

#: Deliberately none of 0 (a numpy blank), 1 (the background below) or 5 (the
#: transparent index). A fixture where the paint value coincides with any of
#: those cannot tell a working pencil from one that never writes.
PAINT_INDEX = 7
BACKGROUND_INDEX = 1
TRANSPARENT_INDEX = 5
PAINT_COLOR = (12, 200, 90, 255)
BACKGROUND_COLOR = (200, 30, 30, 255)

#: The right button's value, and it has to clear the same three plus the paint
#: value itself: a secondary stroke that quietly wrote the *primary* value
#: would pass every assertion below if the two were equal.
SECONDARY_INDEX = 3
SECONDARY_COLOR = (240, 40, 160, 255)


def make_palette() -> Palette:
    entries = np.zeros((8, 4), dtype=np.uint8)
    for i in range(8):
        entries[i] = (i * 17, 255 - i * 11, i * 5, 255)
    entries[TRANSPARENT_INDEX, 3] = 0
    return Palette(entries=entries, trns_length=8)


def make_indexed_doc(layers: int = 1) -> Document:
    palette = make_palette()
    stack = [
        Layer(
            pixels=np.full((SIZE.h, SIZE.w), BACKGROUND_INDEX, dtype=np.uint8),
            name=f"L{i}",
        )
        for i in range(layers)
    ]
    return Document(size=SIZE, kind=PixelKind.INDEX8, layers=stack, palette=palette)


def make_rgba_doc(layers: int = 1) -> Document:
    stack = [
        Layer(
            pixels=np.full((SIZE.h, SIZE.w, 4), BACKGROUND_COLOR, dtype=np.uint8),
            name=f"L{i}",
        )
        for i in range(layers)
    ]
    return Document(size=SIZE, kind=PixelKind.RGBA8, layers=stack)


class Recorder:
    """Stands in for the canvas, capturing what the tool asked to redraw."""

    def __init__(self) -> None:
        self.calls: list[tuple[Rect, Layer | None]] = []

    def __call__(self, rect, layer=None) -> None:
        self.calls.append((rect, layer))


def context_for(doc: Document) -> tuple[ToolContext, Recorder]:
    recorder = Recorder()
    ctx = ToolContext(
        document=doc,
        invalidate=recorder,
        palette_index=PAINT_INDEX,
        primary_color=PAINT_COLOR,
        secondary_index=SECONDARY_INDEX,
        secondary_color=SECONDARY_COLOR,
    )
    return ctx, recorder


def painted_value(doc: Document):
    return PAINT_INDEX if doc.kind is PixelKind.INDEX8 else PAINT_COLOR


def secondary_painted_value(doc: Document):
    return SECONDARY_INDEX if doc.kind is PixelKind.INDEX8 else SECONDARY_COLOR


def background_value(doc: Document):
    return BACKGROUND_INDEX if doc.kind is PixelKind.INDEX8 else BACKGROUND_COLOR


DOC_MAKERS = {"indexed": make_indexed_doc, "rgba": make_rgba_doc}


# ----------------------------------------------------------------------
# The guard that the fixtures are not hollow
# ----------------------------------------------------------------------


def test_the_fixture_paint_value_differs_from_everything_it_could_hide_behind():
    """Without this, a pencil that writes nothing passes the whole file."""
    assert PAINT_INDEX not in (0, BACKGROUND_INDEX, TRANSPARENT_INDEX)
    assert PAINT_COLOR != BACKGROUND_COLOR
    assert make_palette().transparent_index == TRANSPARENT_INDEX


def test_the_fixture_secondary_value_differs_from_the_primary_as_well():
    """One more thing to hide behind than the primary has. A right-drag that
    silently painted the primary value would pass every secondary-button test
    in this file if these two matched."""
    assert SECONDARY_INDEX not in (
        0,
        BACKGROUND_INDEX,
        TRANSPARENT_INDEX,
        PAINT_INDEX,
    )
    assert SECONDARY_COLOR not in (BACKGROUND_COLOR, PAINT_COLOR)


# ----------------------------------------------------------------------
# Bresenham
# ----------------------------------------------------------------------


def test_a_line_includes_both_endpoints():
    assert line_points(2, 3, 2, 3) == [(2, 3)]
    points = line_points(0, 0, 4, 2)
    assert points[0] == (0, 0)
    assert points[-1] == (4, 2)


def test_a_line_is_connected_with_no_gaps():
    points = line_points(-3, 2, 9, 7)
    for (x0, y0), (x1, y1) in zip(points, points[1:]):
        assert max(abs(x1 - x0), abs(y1 - y0)) == 1


def test_a_line_and_its_reverse_cover_the_same_pixels():
    """A float-stepped implementation rounds differently at the two ends, so
    retracing a stroke leaves a one-pixel wobble."""
    assert set(line_points(1, 1, 8, 5)) == set(line_points(8, 5, 1, 1))


# ----------------------------------------------------------------------
# Drawing, both document kinds
# ----------------------------------------------------------------------


@pytest.mark.parametrize("kind", sorted(DOC_MAKERS))
def test_a_press_paints_one_pixel_and_nothing_else(kind):
    doc = DOC_MAKERS[kind]()
    ctx, _ = context_for(doc)
    PencilTool().on_press(ctx, 3, 4)

    np.testing.assert_array_equal(doc.layers[0].pixels[4, 3], painted_value(doc))
    others = np.ones((SIZE.h, SIZE.w), dtype=bool)
    others[4, 3] = False
    np.testing.assert_array_equal(
        doc.layers[0].pixels[others],
        np.broadcast_to(
            np.asarray(background_value(doc), dtype=np.uint8),
            doc.layers[0].pixels[others].shape,
        ),
    )


@pytest.mark.parametrize("kind", sorted(DOC_MAKERS))
def test_a_fast_drag_leaves_a_continuous_line_not_a_dotted_one(kind):
    """The defect no single-event test can see. Two events eight pixels apart
    is an ordinary fast drag, not a contrived one."""
    doc = DOC_MAKERS[kind]()
    ctx, _ = context_for(doc)
    tool = PencilTool()
    tool.on_press(ctx, 0, 0)
    tool.on_move(ctx, 8, 6)
    tool.on_release(ctx, 8, 6)

    pixels = doc.layers[0].pixels
    for x, y in line_points(0, 0, 8, 6):
        np.testing.assert_array_equal(pixels[y, x], painted_value(doc))


@pytest.mark.parametrize("kind", sorted(DOC_MAKERS))
def test_a_whole_stroke_is_one_history_item(kind):
    doc = DOC_MAKERS[kind]()
    ctx, _ = context_for(doc)
    tool = PencilTool()
    tool.on_press(ctx, 1, 1)
    for x in range(2, 8):
        tool.on_move(ctx, x, 1)
    tool.on_release(ctx, 7, 1)

    assert len(doc.history.undo_items()) == 1
    assert doc.history.undo_description == "Pencil"


# ----------------------------------------------------------------------
# The secondary button
# ----------------------------------------------------------------------


@pytest.mark.parametrize("kind", sorted(DOC_MAKERS))
def test_a_secondary_drag_paints_the_secondary_value(kind):
    """The whole point of the button. Asserted over a drag rather than a
    single press, because the modifier has to reach `_paint` on the moves as
    well: a press-only implementation looks right for one pixel."""
    doc = DOC_MAKERS[kind]()
    ctx, _ = context_for(doc)
    tool = PencilTool()
    tool.on_press(ctx, 0, 0, MOD_SECONDARY)
    tool.on_move(ctx, 8, 6, MOD_SECONDARY)
    tool.on_release(ctx, 8, 6, MOD_SECONDARY)

    pixels = doc.layers[0].pixels
    for x, y in line_points(0, 0, 8, 6):
        np.testing.assert_array_equal(pixels[y, x], secondary_painted_value(doc))


@pytest.mark.parametrize("kind", sorted(DOC_MAKERS))
def test_a_primary_drag_still_paints_the_primary_value(kind):
    """The other half of the pair, and not redundant with the drag tests
    above: those ran before the context had a second value to pick wrongly."""
    doc = DOC_MAKERS[kind]()
    ctx, _ = context_for(doc)
    tool = PencilTool()
    tool.on_press(ctx, 0, 0)
    tool.on_move(ctx, 8, 6)
    tool.on_release(ctx, 8, 6)

    pixels = doc.layers[0].pixels
    for x, y in line_points(0, 0, 8, 6):
        np.testing.assert_array_equal(pixels[y, x], painted_value(doc))


@pytest.mark.parametrize("kind", sorted(DOC_MAKERS))
def test_a_secondary_stroke_is_one_history_item_described_the_same_way(kind):
    """Same operation, different colour. A history list saying "Pencil
    (secondary)" would be describing the input device rather than the edit."""
    doc = DOC_MAKERS[kind]()
    ctx, _ = context_for(doc)
    tool = PencilTool()
    tool.on_press(ctx, 1, 1, MOD_SECONDARY)
    tool.on_move(ctx, 5, 1, MOD_SECONDARY)
    tool.on_release(ctx, 5, 1, MOD_SECONDARY)

    assert len(doc.history.undo_items()) == 1
    assert doc.history.undo_description == "Pencil"


@pytest.mark.parametrize("kind", sorted(DOC_MAKERS))
def test_the_fill_takes_the_secondary_button_too(kind):
    doc = DOC_MAKERS[kind]()
    ctx, _ = context_for(doc)
    FillTool().on_press(ctx, 4, 4, MOD_SECONDARY)
    np.testing.assert_array_equal(
        doc.layers[0].pixels[4, 4], secondary_painted_value(doc)
    )


@pytest.mark.parametrize("kind", sorted(DOC_MAKERS))
def test_the_fills_no_op_guard_tests_the_colour_it_is_about_to_use(kind):
    """The one site that *compares* the value rather than only writing it. A
    fill choosing its value after the guard would record an undo step for a
    right-click on a region already the secondary colour, and refuse one on a
    region that is merely the primary."""
    doc = DOC_MAKERS[kind]()
    ctx, _ = context_for(doc)
    FillTool().on_press(ctx, 4, 4, MOD_SECONDARY)
    assert len(doc.history.undo_items()) == 1

    # Now the whole layer is the secondary value, so a second right-click has
    # nothing to write.
    FillTool().on_press(ctx, 4, 4, MOD_SECONDARY)
    assert len(doc.history.undo_items()) == 1

    # ...but a left-click still does.
    FillTool().on_press(ctx, 4, 4)
    assert len(doc.history.undo_items()) == 2


@pytest.mark.parametrize("kind", sorted(DOC_MAKERS))
def test_undoing_a_stroke_restores_every_pixel(kind):
    doc = DOC_MAKERS[kind]()
    before = doc.layers[0].pixels.copy()
    ctx, _ = context_for(doc)
    tool = PencilTool()
    tool.on_press(ctx, 0, 0)
    tool.on_move(ctx, 9, 7)
    tool.on_release(ctx, 9, 7)
    after = doc.layers[0].pixels.copy()
    assert not np.array_equal(before, after)

    doc.history.undo(doc)
    np.testing.assert_array_equal(doc.layers[0].pixels, before)
    doc.history.redo(doc)
    np.testing.assert_array_equal(doc.layers[0].pixels, after)


def test_a_stroke_is_recorded_against_the_layer_it_started_on():
    """Not against whatever is active at release. Nothing in the UI changes the
    active layer mid-drag today, and this is what keeps that from mattering."""
    doc = make_indexed_doc(layers=2)
    doc.active_index = 1
    started_on = doc.layers[1]
    ctx, _ = context_for(doc)
    tool = PencilTool()
    tool.on_press(ctx, 2, 2)
    doc.active_index = 0
    tool.on_move(ctx, 4, 2)
    tool.on_release(ctx, 4, 2)

    assert doc.history.undo_items()[0].layer_uid == started_on.uid
    np.testing.assert_array_equal(doc.layers[0].pixels[2, 3], BACKGROUND_INDEX)


# ----------------------------------------------------------------------
# Refusals and clamping
# ----------------------------------------------------------------------


def test_a_locked_layer_refuses_the_stroke():
    """`Layer.locked` is stored and settable and, until now, enforced nowhere.
    The pencil is its first consumer."""
    doc = make_indexed_doc()
    doc.layers[0].set_locked(True)
    ctx, recorder = context_for(doc)
    messages = []
    ctx.show_status = messages.append
    tool = PencilTool()
    tool.on_press(ctx, 3, 3)
    tool.on_move(ctx, 5, 3)
    tool.on_release(ctx, 5, 3)

    assert (doc.layers[0].pixels == BACKGROUND_INDEX).all()
    assert not doc.history.can_undo
    assert recorder.calls == []
    assert messages == [f"{doc.layers[0].name} is locked."]


def test_a_hidden_layer_refuses_the_stroke():
    """Painting into something the user cannot see gives no feedback at all,
    which reads as the tool being broken rather than as a refusal."""
    doc = make_indexed_doc()
    doc.layers[0].set_visible(False)
    ctx, _ = context_for(doc)
    messages = []
    ctx.show_status = messages.append
    PencilTool().on_press(ctx, 3, 3)
    assert (doc.layers[0].pixels == BACKGROUND_INDEX).all()
    assert not doc.history.can_undo
    assert messages == [f"{doc.layers[0].name} is hidden."]


def test_an_accepted_stroke_says_nothing():
    doc = make_indexed_doc()
    ctx, _ = context_for(doc)
    messages = []
    ctx.show_status = messages.append
    tool = PencilTool()
    tool.on_press(ctx, 3, 3)
    tool.on_release(ctx, 3, 3)
    assert doc.history.can_undo
    assert messages == []


def test_can_paint_explains_itself():
    doc = make_indexed_doc()
    ctx, _ = context_for(doc)
    assert ctx.can_paint() == (True, "")
    doc.layers[0].set_locked(True)
    ok, reason = ctx.can_paint()
    assert ok is False and "locked" in reason


def test_layer_refusal_words_each_case_as_a_sentence():
    doc = make_indexed_doc()
    layer = doc.layers[0]
    assert layer_refusal(layer) == ""
    layer.visible = False
    assert layer_refusal(layer) == f"{doc.layers[0].name} is hidden."
    layer.locked = True
    assert layer_refusal(layer) == f"{doc.layers[0].name} is locked.", "locked is named first"


def test_layer_refusal_is_re_exported_from_core_rather_than_copied():
    """Operations ask the `core/` one, so a copy here could word a tool's
    refusal differently from an Adjustment's on the same layer."""
    from daubed.core.layer import layer_refusal as core_layer_refusal

    assert layer_refusal is core_layer_refusal


def test_the_pure_queries_never_speak():
    """`can_paint` and `refuses_commit_to` are asked by code deciding whether to
    offer something, which must not put a refusal in the status bar."""
    doc = make_indexed_doc()
    doc.layers[0].locked = True
    ctx, _ = context_for(doc)
    messages = []
    ctx.show_status = messages.append

    assert ctx.can_paint()[0] is False
    assert ctx.refuses_commit_to(doc.layers[0].uid) is True
    assert messages == []


def test_check_commit_to_says_not_applied_only_for_a_refused_layer():
    doc = make_indexed_doc()
    uid = doc.layers[0].uid
    ctx, _ = context_for(doc)
    messages = []
    ctx.show_status = messages.append

    assert ctx.check_commit_to(uid) is True
    assert ctx.check_commit_to(None) is True, "nothing latched"
    assert ctx.check_commit_to(uid + 1000) is True, "a layer that is gone"
    assert messages == []

    doc.layers[0].locked = True
    assert ctx.check_commit_to(uid) is False
    assert messages == [f"Not applied: {doc.layers[0].name} is locked."]


@pytest.mark.parametrize("how", ["locked", "hidden"])
def test_check_latched_speaks_a_fresh_presss_words_for_a_refused_layer(how):
    """A press on a live tool whose latched layer is refused says what a fresh
    press on that layer would, not the commit path's "Not applied"."""
    doc = make_indexed_doc()
    uid = doc.layers[0].uid
    ctx, _ = context_for(doc)
    messages = []
    ctx.show_status = messages.append

    assert ctx.check_latched(uid) is True
    assert ctx.check_latched(None) is True, "nothing latched"
    assert ctx.check_latched(uid + 1000) is True, "a layer that is gone"
    assert messages == []

    if how == "locked":
        doc.layers[0].locked = True
    else:
        doc.layers[0].visible = False
    assert ctx.check_latched(uid) is False
    assert messages == [f"{doc.layers[0].name} is {how}."]


@pytest.mark.parametrize(
    "start,end",
    [((-5, -5), (-1, -1)), ((20, 20), (30, 30)), ((-4, 3), (-1, 3))],
    ids=["negative", "past-the-edge", "margin-only"],
)
def test_a_stroke_entirely_outside_the_document_paints_and_records_nothing(start, end):
    """The overscroll margin returns genuinely negative coordinates, which are
    scene space rather than an error."""
    doc = make_indexed_doc()
    ctx, recorder = context_for(doc)
    tool = PencilTool()
    tool.on_press(ctx, *start)
    tool.on_move(ctx, *end)
    tool.on_release(ctx, *end)

    assert (doc.layers[0].pixels == BACKGROUND_INDEX).all()
    assert not doc.history.can_undo
    assert recorder.calls == []


def test_a_stroke_from_outside_paints_the_part_that_lands_inside():
    """The ordinary gesture of starting a drag off-image and pulling it in."""
    doc = make_indexed_doc()
    ctx, _ = context_for(doc)
    tool = PencilTool()
    tool.on_press(ctx, -3, 2)
    tool.on_move(ctx, 3, 2)
    tool.on_release(ctx, 3, 2)

    assert (doc.layers[0].pixels[2, 0:4] == PAINT_INDEX).all()
    assert doc.history.can_undo


# ----------------------------------------------------------------------
# Cancel
# ----------------------------------------------------------------------


def test_cancelling_a_stroke_puts_the_pixels_back_and_records_nothing():
    """Merely stopping would leave an edit in the document with no history item
    able to reverse it: the one edit in the program that cannot be undone."""
    doc = make_indexed_doc()
    before = doc.layers[0].pixels.copy()
    ctx, _ = context_for(doc)
    tool = PencilTool()
    tool.on_press(ctx, 2, 2)
    tool.on_move(ctx, 6, 4)
    tool.on_cancel(ctx)

    np.testing.assert_array_equal(doc.layers[0].pixels, before)
    assert not doc.history.can_undo


def test_cancelling_before_anything_was_painted_is_a_no_op():
    doc = make_indexed_doc()
    ctx, recorder = context_for(doc)
    tool = PencilTool()
    tool.on_cancel(ctx)
    assert recorder.calls == []
    assert not doc.history.can_undo


def test_a_move_after_a_cancel_does_not_resume_the_stroke():
    doc = make_indexed_doc()
    ctx, _ = context_for(doc)
    tool = PencilTool()
    tool.on_press(ctx, 1, 1)
    tool.on_cancel(ctx)
    tool.on_move(ctx, 5, 5)
    assert (doc.layers[0].pixels == BACKGROUND_INDEX).all()


def test_a_move_without_a_press_is_ignored():
    doc = make_indexed_doc()
    ctx, _ = context_for(doc)
    PencilTool().on_move(ctx, 4, 4)
    assert (doc.layers[0].pixels == BACKGROUND_INDEX).all()


# ----------------------------------------------------------------------
# What the compositor is told
# ----------------------------------------------------------------------


def test_each_segment_invalidates_its_own_bounding_box_and_names_the_layer():
    """Naming the layer is what lets the compositor keep the narrow rect. A
    stroke that invalidated without it would be correct and 3600x slower on a
    large truecolour document.

    The move's rect starts at (3, 3), not at the press point: a segment's first
    point is the previous segment's last, already painted, and counting it
    again would both widen this rect and make the spacing counter measure mouse
    events rather than distance along the stroke.
    """
    doc = make_indexed_doc()
    ctx, recorder = context_for(doc)
    tool = PencilTool()
    tool.on_press(ctx, 2, 2)
    tool.on_move(ctx, 5, 4)

    assert len(recorder.calls) == 2
    assert recorder.calls[0][0] == Rect(2, 2, 1, 1)
    assert recorder.calls[1][0] == Rect(3, 3, 3, 2)
    assert all(layer is doc.layers[0] for _, layer in recorder.calls)


def test_the_invalidated_rect_never_leaves_the_document():
    doc = make_indexed_doc()
    ctx, recorder = context_for(doc)
    tool = PencilTool()
    tool.on_press(ctx, -4, -4)
    tool.on_move(ctx, 4, 4)
    for rect, _ in recorder.calls:
        assert rect.x >= 0 and rect.y >= 0
        assert rect.x + rect.w <= SIZE.w and rect.y + rect.h <= SIZE.h


def test_the_layer_revision_is_bumped_before_the_invalidate_is_issued():
    """The compositor records the revision it is handed, so an acknowledgement
    taken before the touch names a revision the layer has already moved past,
    and the fallback is silent, which reads as the narrow rect not working."""
    doc = make_indexed_doc()
    seen = []
    ctx = ToolContext(
        document=doc,
        invalidate=lambda rect, layer=None: seen.append(layer.revision),
        palette_index=PAINT_INDEX,
    )
    revision = doc.layers[0].revision
    PencilTool().on_press(ctx, 1, 1)
    assert seen == [revision + 1]


# ----------------------------------------------------------------------
# The protocol itself
# ----------------------------------------------------------------------


def test_the_base_tool_handlers_are_all_no_ops():
    """A tool that implements only what it needs must not have to write empty
    overrides for the rest."""
    doc = make_indexed_doc()
    ctx, recorder = context_for(doc)

    class Bare(Tool):
        pass

    tool = Bare()
    tool.on_press(ctx, 1, 1)
    tool.on_move(ctx, 2, 2)
    tool.on_release(ctx, 2, 2)
    tool.on_cancel(ctx)
    tool.commit(ctx)
    assert recorder.calls == []
    assert (doc.layers[0].pixels == BACKGROUND_INDEX).all()


def test_the_pencil_declares_size_tip_spacing_and_pixel_perfect_only():
    """What the options strip reads. Hardness used to sit here as a declared,
    refusing option; it is now the Brush's, so the Pencil advertises only what
    it does, and the Pencil having no unbuilt option at all is the point.
    The Fill's and then the Recolour's tolerance carried the refusal after it;
    both are built, so the seam is asserted on a stub below.
    """
    schema = {option.name: option for option in PencilTool().options_schema()}
    assert set(schema) == {"size", "tip", "spacing", "pixel_perfect"}
    assert schema["size"].default == 1
    assert (schema["size"].minimum, schema["size"].maximum) == (1, 1)
    assert MAX_SIZE == 65, "the shared hard-dab maximum is unchanged"
    assert schema["tip"].default == "round"
    assert schema["spacing"].default == 1
    assert schema["pixel_perfect"].default is False
    assert all(option.is_built for option in schema.values())

    assert RecolourTool().find_option("tolerance").is_built
    assert FillTool().find_option("tolerance").is_built


def test_live_strokes_are_reserved_and_off():
    assert Tool.is_live is False
    assert PencilTool().is_live is False


def test_the_paint_value_follows_the_document_kind_not_the_caller():
    indexed, _ = context_for(make_indexed_doc())
    rgba, _ = context_for(make_rgba_doc())
    assert indexed.paint_value == PAINT_INDEX
    assert rgba.paint_value == PAINT_COLOR


def test_the_secondary_value_follows_the_document_kind_the_same_way():
    indexed, _ = context_for(make_indexed_doc())
    rgba, _ = context_for(make_rgba_doc())
    assert indexed.secondary_value == SECONDARY_INDEX
    assert rgba.secondary_value == SECONDARY_COLOR


@pytest.mark.parametrize("kind", sorted(DOC_MAKERS))
def test_value_for_answers_with_the_modifiers_rather_than_the_caller(kind):
    """The seam the right button reaches. Here rather than in each tool so
    that four call sites cannot disagree about a question with one answer."""
    doc = DOC_MAKERS[kind]()
    ctx, _ = context_for(doc)
    assert ctx.value_for(0) == painted_value(doc)
    assert ctx.value_for(MOD_SECONDARY) == secondary_painted_value(doc)
    # Combined with a keyboard modifier, not only alone: the button is one bit
    # among several on the same parameter.
    assert ctx.value_for(MOD_SECONDARY | MOD_SHIFT) == secondary_painted_value(doc)
    assert ctx.value_for(MOD_SHIFT) == painted_value(doc)


def test_a_context_with_no_invalidate_callback_still_paints():
    """The default is a no-op rather than None, so a headless caller does not
    have to supply a stub."""
    doc = make_indexed_doc()
    ctx = ToolContext(document=doc, palette_index=PAINT_INDEX)
    PencilTool().on_press(ctx, 1, 1)
    assert doc.layers[0].pixels[1, 1] == PAINT_INDEX


# ----------------------------------------------------------------------
# Option storage
# ----------------------------------------------------------------------


def test_option_values_are_clamped_rather_than_refused():
    """A spin box cannot produce an out-of-range value; a settings file
    written by an older build can, and this program degrades a broken config
    to something usable rather than refusing to start."""
    tool = PencilTool()
    tool.set_option("size", 19999)
    assert tool.option("size") == 1
    tool.set_option("size", -7)
    assert tool.option("size") == 1
    tool.set_option("spacing", 0)
    assert tool.option("spacing") == 1


@pytest.mark.parametrize("kind", sorted(DOC_MAKERS))
@pytest.mark.parametrize("requested", [-7, 1, 2, 11, 19999])
def test_pencil_size_writes_always_paint_only_the_one_pixel_path(kind, requested):
    doc = DOC_MAKERS[kind]()
    ctx, _ = context_for(doc)
    tool = PencilTool()
    tool.set_option("size", requested)
    assert tool.option("size") == 1
    drag(tool, ctx, [(1, 3), (8, 3)])
    expected = np.zeros((SIZE.h, SIZE.w), dtype=bool)
    expected[3, 1:9] = True
    np.testing.assert_array_equal(painted_mask(doc), expected)


def test_pencil_size_is_disabled_with_a_reason_but_tip_and_spacing_stay_live():
    tool = PencilTool()
    for document in (None, make_indexed_doc(), make_rgba_doc()):
        assert tool.option_state("size", document) == OptionState(
            False, 1, "Pencil is always 1 px. Use Brush for larger strokes."
        )
        assert tool.option_state("tip", document) == OptionState(True, "round")
        assert tool.option_state("spacing", document) == OptionState(True, 1)


def test_setting_an_unbuilt_option_refuses_and_says_why():
    """The seam, asserted. Without this test the option could quietly grow a
    stored value that nothing reads, which is worse than the refusal because
    the control would appear to work.

    On a local stub since the Recolour's tolerance, the last builtin
    refusal, was built: addon tools can still declare an unbuilt option.
    """
    from daubed.core.options import IntOption

    reason = "Not built yet: the stub's depth."

    class Refusing(Tool):
        def options_schema(self):
            return (IntOption("depth", "Depth", 0, 4, 0, unbuilt_reason=reason),)

    tool = Refusing()
    with pytest.raises(NotImplementedError) as raised:
        tool.set_option("depth", 3)
    assert str(raised.value) == reason
    assert tool.option("depth") == 0


def test_an_unknown_option_is_a_keyerror_not_a_silent_store():
    with pytest.raises(KeyError):
        PencilTool().set_option("wobble", 3)


def test_options_start_at_their_schema_defaults():
    """The strip is a view over these, never their source. A tool that had to
    be handed its defaults would have two copies of them."""
    assert PencilTool().options == {"size": 1, "tip": "round", "spacing": 1, "pixel_perfect": False}


def test_the_base_tool_has_no_options_and_still_works():
    class Bare(Tool):
        pass

    assert Bare().options == {}


# ----------------------------------------------------------------------
# Size
# ----------------------------------------------------------------------

#: Large enough that a size-11 disc fits with room around it. A canvas where
#: size 3 and size 11 both fill the whole thing cannot tell them apart,
#: which is this repo's recurring hollow-fixture failure in another form.
BIG = Size(41, 41)


def make_big_doc(kind: PixelKind = PixelKind.INDEX8) -> Document:
    if kind is PixelKind.INDEX8:
        pixels = np.full((BIG.h, BIG.w), BACKGROUND_INDEX, dtype=np.uint8)
        return Document(
            size=BIG,
            kind=kind,
            layers=[Layer(pixels=pixels, name="L0")],
            palette=make_palette(),
        )
    pixels = np.full((BIG.h, BIG.w, 4), BACKGROUND_COLOR, dtype=np.uint8)
    return Document(size=BIG, kind=kind, layers=[Layer(pixels=pixels, name="L0")])


def painted_mask(doc: Document) -> np.ndarray:
    pixels = doc.layers[0].pixels
    if doc.kind is PixelKind.INDEX8:
        return pixels == PAINT_INDEX
    return (pixels == np.array(PAINT_COLOR, dtype=np.uint8)).all(axis=2)


def dab_at(doc: Document, x: int, y: int, size: int) -> np.ndarray:
    ctx, _ = context_for(doc)
    tool = HardStrokeReference()
    tool.set_option("size", size)
    tool.on_press(ctx, x, y)
    tool.on_release(ctx, x, y)
    return painted_mask(doc)


def test_size_one_paints_exactly_one_pixel():
    """The default, and the whole of 5a's behaviour. Asserted as an exact
    count rather than as "the centre is painted", so a size that silently
    became 3 would fail here."""
    doc = make_big_doc()
    ctx, _ = context_for(doc)
    drag(PencilTool(), ctx, [(20, 20)])
    mask = painted_mask(doc)
    assert mask.sum() == 1
    assert mask[20, 20]


def test_a_round_dab_is_round_rather_than_square():
    """The discriminating check. A square stamp of the same bounding box would
    paint 121 pixels and would light the corners; the disc paints 81 and does
    not."""
    mask = dab_at(make_big_doc(), 20, 20, size=11)
    assert mask[20, 20] and mask[15, 20] and mask[20, 25]
    assert not mask[15, 15]  # a corner of the bounding box
    assert not mask[16, 16]
    assert mask.sum() == 81
    assert mask.sum() < 11 * 11


def test_a_bigger_size_paints_a_strict_superset():
    small = dab_at(make_big_doc(), 20, 20, size=3)
    big = dab_at(make_big_doc(), 20, 20, size=11)
    assert small.sum() == 5  # the plus shape, not a 3x3 block
    assert (big & small == small).all()
    assert big.sum() > small.sum()


def test_a_sized_dab_works_the_same_on_a_truecolour_document():
    """Two different buffer shapes and one assignment. Covering only the
    indexed kind covers half the code."""
    mask = dab_at(make_big_doc(PixelKind.RGBA8), 20, 20, size=11)
    assert mask.sum() == 81
    assert not mask[15, 15]


def test_a_dab_is_clipped_to_the_document_rather_than_wrapping():
    doc = make_big_doc()
    mask = dab_at(doc, 0, 0, size=11)
    assert mask[0, 0] and mask[0, 5] and mask[5, 0]
    # A numpy negative index would wrap a clipped dab onto the far edge.
    assert not mask[BIG.h - 1].any()
    assert not mask[:, BIG.w - 1].any()


def test_a_dab_entirely_off_the_document_invalidates_nothing():
    """The overscroll margin is real scene space, so this is an ordinary
    gesture rather than an error, but a rect for pixels that were never
    written would make the compositor redraw a region nothing changed."""
    doc = make_big_doc()
    ctx, recorder = context_for(doc)
    tool = HardStrokeReference()
    tool.set_option("size", 7)
    tool.on_press(ctx, -20, -20)
    assert recorder.calls == []
    assert not painted_mask(doc).any()


def test_the_invalidated_rect_covers_the_whole_dab_not_just_its_centre():
    doc = make_big_doc()
    ctx, recorder = context_for(doc)
    tool = HardStrokeReference()
    tool.set_option("size", 9)
    tool.on_press(ctx, 20, 20)
    rect, layer = recorder.calls[0]
    assert rect == Rect(16, 16, 9, 9)
    assert layer is doc.layers[0]


# ----------------------------------------------------------------------
# Spacing
# ----------------------------------------------------------------------


def drag(tool: StrokeTool, ctx, points) -> None:
    tool.on_press(ctx, *points[0])
    for point in points[1:]:
        tool.on_move(ctx, *point)
    tool.on_release(ctx, *points[-1])


def painted_columns(doc: Document, row: int) -> list[int]:
    return sorted(np.flatnonzero(painted_mask(doc)[row]).tolist())


def test_spacing_leaves_regular_gaps():
    """Asserted as the exact set of painted columns, not as "some pixels
    changed". A pencil that ignored spacing entirely would paint all 31 and
    still satisfy a looser assertion."""
    doc = make_big_doc()
    ctx, _ = context_for(doc)
    tool = PencilTool()
    tool.set_option("spacing", 4)
    drag(tool, ctx, [(5, 20), (35, 20)])
    assert painted_columns(doc, 20) == list(range(5, 36, 4))


def test_spacing_does_not_restart_at_each_mouse_event():
    """The property a per-event counter would break, and the one no
    single-event test can see: the same gesture sampled coarsely and finely
    must leave the same marks."""
    one_move = make_big_doc()
    ctx_one, _ = context_for(one_move)
    tool_one = PencilTool()
    tool_one.set_option("spacing", 4)
    drag(tool_one, ctx_one, [(5, 20), (35, 20)])

    many_moves = make_big_doc()
    ctx_many, _ = context_for(many_moves)
    tool_many = PencilTool()
    tool_many.set_option("spacing", 4)
    drag(tool_many, ctx_many, [(5, 20), (12, 20), (13, 20), (27, 20), (35, 20)])

    assert painted_columns(one_move, 20) == painted_columns(many_moves, 20)


def test_the_press_always_lands_a_dab_whatever_the_spacing():
    doc = make_big_doc()
    ctx, _ = context_for(doc)
    tool = PencilTool()
    tool.set_option("spacing", 64)
    tool.on_press(ctx, 7, 9)
    assert painted_mask(doc)[9, 7]


def test_spacing_one_is_the_continuous_line_the_pencil_shipped_with():
    doc = make_big_doc()
    ctx, _ = context_for(doc)
    drag(PencilTool(), ctx, [(5, 20), (35, 20)])
    assert painted_columns(doc, 20) == list(range(5, 36))


def test_size_and_spacing_compose_into_separated_discs():
    """A large size with a large spacing is a row of discs rather than a
    line. That is what those numbers mean; it is asserted so it is a decision
    rather than a surprise."""
    doc = make_big_doc()
    ctx, _ = context_for(doc)
    tool = HardStrokeReference()
    tool.set_option("size", 5)
    tool.set_option("spacing", 12)
    drag(tool, ctx, [(5, 20), (35, 20)])
    mask = painted_mask(doc)
    assert mask[20, 5] and mask[20, 17] and mask[20, 29]
    assert not mask[20, 11]  # the gap between two size-5 discs


def test_a_whole_stroke_is_still_one_history_item_at_any_size():
    doc = make_big_doc()
    ctx, _ = context_for(doc)
    tool = HardStrokeReference()
    tool.set_option("size", 7)
    drag(tool, ctx, [(5, 20), (20, 20), (35, 20)])
    assert len(doc.history.undo_items()) == 1
    doc.history.undo(doc)
    assert not painted_mask(doc).any()


def test_the_disc_mask_is_round_frozen_and_shared():
    """Frozen because the cache hands every caller the same array: a mutation
    would change the brush shape for the rest of the session, and it would
    read as a drawing bug rather than as shared state."""
    assert disc_mask(0).shape == (1, 1) and disc_mask(0).all()
    assert disc_mask(2).shape == (5, 5)
    assert disc_mask(2).sum() == 13
    assert not disc_mask(2)[0, 0]
    assert disc_mask(3) is disc_mask(3)
    assert not disc_mask(3).flags.writeable


# ----------------------------------------------------------------------
# A selection clips the pencil
# ----------------------------------------------------------------------


@pytest.mark.parametrize("kind", sorted(DOC_MAKERS))
def test_a_stroke_cannot_paint_outside_the_selection(kind):
    doc = DOC_MAKERS[kind]()
    doc.selection = Selection.from_rect(Rect(3, 2, 4, 3))
    ctx, _ = context_for(doc)
    tool = PencilTool()
    # Straight across the whole width, entering and leaving the selection.
    drag(tool, ctx, [(0, 3), (SIZE.w - 1, 3)])

    painted = painted_mask(doc)
    assert painted[3, 3:7].all()
    assert not painted[3, :3].any()
    assert not painted[3, 7:].any()


@pytest.mark.parametrize("kind", sorted(DOC_MAKERS))
def test_a_dab_entirely_outside_the_selection_paints_nothing(kind):
    doc = DOC_MAKERS[kind]()
    doc.selection = Selection.from_rect(Rect(0, 0, 2, 2))
    ctx, recorder = context_for(doc)
    tool = PencilTool()
    tool.on_press(ctx, 8, 6)
    tool.on_release(ctx, 8, 6)

    assert not painted_mask(doc).any()
    # Nothing changed, so nothing should have been asked to redraw either: an
    # invalidation for a dab that wrote no pixels is a recomposite for nothing.
    assert recorder.calls == []


@pytest.mark.parametrize("kind", sorted(DOC_MAKERS))
def test_a_fully_clipped_stroke_records_no_history_item(kind):
    """A stroke that changed nothing must not put a step in the undo stack:
    it would appear to do nothing when the user took it."""
    doc = DOC_MAKERS[kind]()
    doc.selection = Selection.from_rect(Rect(0, 0, 2, 2))
    ctx, _ = context_for(doc)
    drag(PencilTool(), ctx, [(6, 6), (8, 6)])
    assert not doc.history.can_undo


def test_a_masked_selection_clips_the_brush_cell_by_cell():
    """The rectangle path answers with one comparison; this is the other
    branch, and it is the one the non-rectangular shapes will use."""
    doc = make_indexed_doc()
    mask = np.zeros((SIZE.h, SIZE.w), dtype=bool)
    mask[::2, :] = True  # every other row
    doc.selection = Selection(bounds=doc.rect, packed=pack_mask(mask))
    ctx, _ = context_for(doc)
    tool = HardStrokeReference()
    tool.set_option("size", 7)
    tool.on_press(ctx, 5, 4)
    tool.on_release(ctx, 5, 4)

    painted = painted_mask(doc)
    assert painted.any()
    assert not (painted & ~mask).any()


@pytest.mark.parametrize("kind", sorted(DOC_MAKERS))
def test_selecting_everything_paints_the_same_pixels_as_no_selection(kind):
    """"Select All" and "no selection" are different document states but must
    be the same drawing. They take different code paths (the None branch
    skips clipping entirely), so agreeing is a property to check, not one to
    assume."""
    unselected = DOC_MAKERS[kind]()
    ctx, _ = context_for(unselected)
    tool = PencilTool()
    drag(tool, ctx, [(1, 1), (8, 6)])

    selected = DOC_MAKERS[kind]()
    selected.selection = Selection.all_of(selected.size)
    ctx, _ = context_for(selected)
    tool = PencilTool()
    drag(tool, ctx, [(1, 1), (8, 6)])

    np.testing.assert_array_equal(
        unselected.layers[0].pixels, selected.layers[0].pixels
    )


@pytest.mark.parametrize("kind", sorted(DOC_MAKERS))
def test_undo_restores_pixels_the_selection_let_through(kind):
    doc = DOC_MAKERS[kind]()
    before = doc.layers[0].pixels.copy()
    doc.selection = Selection.from_rect(Rect(3, 2, 4, 3))
    ctx, _ = context_for(doc)
    drag(PencilTool(), ctx, [(0, 3), (SIZE.w - 1, 3)])

    doc.history.undo(doc)
    np.testing.assert_array_equal(doc.layers[0].pixels, before)


# ----------------------------------------------------------------------
# Footprint preview
# ----------------------------------------------------------------------

#: Every tool whose schema declares a dab `size`, named rather than derived so
#: a new size-bearing tool that forgets its footprint shows up as a failure.
SIZE_TOOLS = (
    "pencil",
    "brush",
    "eraser",
    "recolour",
    "clone",
    "spray",
    "smudge",
    "effect_brush",
    "smart_fill_brush",
)


@pytest.mark.parametrize("tip", TIP_SHAPES)
@pytest.mark.parametrize("name", SIZE_TOOLS)
def test_a_sized_tool_reports_the_mask_it_stamps_as_its_footprint(name, tip):
    """An `s x s` mask for every size from 1 to 6, odd and even (clamped to
    the tool's own minimum), and the mask `_stamp` takes."""
    from daubed.tools import TOOL_CLASSES

    tool = TOOL_CLASSES[name]()
    tool.set_option("tip", tip)
    ctx, _ = context_for(make_indexed_doc())
    side = int(tool.option("size"))
    np.testing.assert_array_equal(tool.footprint(ctx), dab_mask(side, tip))

    # Follows the options rather than caching the size and shape it was built with.
    minimum = tool.find_option("size").minimum
    maximum = 1 if name == "pencil" else MAX_SIZE
    assert tool.find_option("size").maximum == maximum
    for size in (*range(1, 7), 15):
        tool.set_option("size", size)
        side = max(minimum, min(maximum, size))
        footprint = tool.footprint(ctx)
        assert footprint.shape == (side, side), size
        np.testing.assert_array_equal(footprint, dab_mask(side, tip))


@pytest.mark.parametrize("name", SIZE_TOOLS)
def test_every_sized_tool_has_a_tip_directly_after_its_size(name):
    """One rule, so it is one thing to document: every tool with a Size has
    a Tip, beside it in the strip, defaulting to the Round every stored
    setting from before tips existed was painted with."""
    from daubed.tools import TOOL_CLASSES

    order = [option.name for option in TOOL_CLASSES[name]().options_schema()]
    assert order.index("tip") == order.index("size") + 1
    tip = TOOL_CLASSES[name]().find_option("tip")
    assert tip.default == TIP_ROUND
    assert tip.choices == TIP_CHOICES


#: Adjustable tools whose Size goes down to 1; Pencil is fixed there.
SMALL_SIZE_TOOLS = (
    "brush", "eraser", "recolour", "smudge", "effect_brush", "smart_fill_brush",
)


@pytest.mark.parametrize("small", [1, 2])
@pytest.mark.parametrize("name", SIZE_TOOLS)
def test_tip_stays_live_at_sizes_one_and_two_showing_its_stored_value(name, small):
    """Every tip is the same block at sizes 1 and 2 (one pixel, or 2x2), so
    the stored tip stays editable for when the size goes up. The Clone and
    Spray stop at size 3, and theirs stays live too."""
    from daubed.tools import TOOL_CLASSES

    tool = TOOL_CLASSES[name]()
    tool.set_option("tip", TIP_SQUARE)
    tool.set_option("size", small)
    expected = 1 if name == "pencil" else small if name in SMALL_SIZE_TOOLS else 3
    assert tool.option("size") == expected
    for document in (None, make_rgba_doc(), make_indexed_doc()):
        state = tool.option_state("tip", document)
        assert state == OptionState(True, TIP_SQUARE)
    tool.set_option("size", 3)
    assert tool.option_state("tip", make_rgba_doc()) == OptionState(True, TIP_SQUARE)


def test_a_stroke_tool_whose_schema_has_no_tip_stamps_round():
    """An addon subclass written before tips existed declares no `tip`. Its
    footprint, asked on every hover, and its dabs read Round rather than
    raising."""

    class OldStroke(HardStrokeReference):
        def options_schema(self):
            return tuple(
                option for option in super().options_schema() if option.name != "tip"
            )

    tool = OldStroke()
    tool.set_option("size", 5)
    doc = make_rgba_doc()
    ctx, _ = context_for(doc)
    np.testing.assert_array_equal(tool.footprint(ctx), disc_mask(2))
    before = doc.layers[0].pixels.copy()
    drag(tool, ctx, [(4, 4)])
    changed = (doc.layers[0].pixels != before).any(axis=2)
    np.testing.assert_array_equal(changed[2:7, 2:7], disc_mask(2))
    assert int(changed.sum()) == int(disc_mask(2).sum())


def test_a_stroke_tool_declaring_a_radius_and_no_size_keeps_its_old_dab():
    """An addon subclass written before sizes declares `radius`; radius 2
    paints and outlines the 5x5 Round it always did, and one declaring
    neither paints a single pixel, rather than raising from `footprint` on
    every hover. Control: read `self.option("size")` outright in `_side`
    (KeyError, red)."""
    from daubed.core.options import IntOption

    def without_size(tool):
        return tuple(option for option in PencilTool.options_schema(tool) if option.name != "size")

    class OldRadius(PencilTool):
        def options_schema(self):
            return (IntOption("radius", "Radius", 0, 32, 2), *without_size(self))

    class Neither(PencilTool):
        def options_schema(self):
            return without_size(self)

    for cls, expected in ((OldRadius, disc_mask(2)), (Neither, np.ones((1, 1), dtype=bool))):
        tool = cls()
        doc = make_rgba_doc()
        ctx, _ = context_for(doc)
        np.testing.assert_array_equal(tool.footprint(ctx), expected)
        before = doc.layers[0].pixels.copy()
        drag(tool, ctx, [(4, 4)])
        changed = (doc.layers[0].pixels != before).any(axis=2)
        side = expected.shape[0]
        np.testing.assert_array_equal(
            changed[4 - side // 2 : 4 - side // 2 + side, 4 - side // 2 : 4 - side // 2 + side],
            expected,
        )
        assert int(changed.sum()) == int(expected.sum()), cls.__name__


def test_an_addon_stamp_still_taking_a_radius_raises_rather_than_painting_wide():
    """`_stamp` is the subclass extension point, and its side is passed by
    keyword: an override written when the second argument was a radius would
    otherwise be handed the side there and paint about twice as wide.
    Control: pass `side` positionally on the way to `_stamp` (it paints,
    red)."""

    class OldStamp(PencilTool):
        def _stamp(self, layer, radius, x, y, size, value, selection=None):
            return StrokeTool._stamp(
                self, layer, x, y, size, value, selection, side=2 * radius + 1
            )

    tool = OldStamp()
    doc = make_rgba_doc()
    ctx, _ = context_for(doc)
    before = doc.layers[0].pixels.copy()
    with pytest.raises(TypeError):
        tool.on_press(ctx, 4, 4)
    np.testing.assert_array_equal(doc.layers[0].pixels, before)


def _changed(doc: Document, before: np.ndarray) -> np.ndarray:
    differs = doc.layers[0].pixels != before
    return differs if differs.ndim == 2 else differs.any(axis=2)


def _placed(mask: np.ndarray, x: int, y: int) -> np.ndarray:
    """`mask` anchored on `(x, y)` in a document-sized boolean array: its box
    starts `side // 2` before the anchor, so an even mask puts the anchor on
    the lower-right of its four middle pixels."""
    out = np.zeros((SIZE.h, SIZE.w), dtype=bool)
    side = mask.shape[0]
    left, top = x - side // 2, y - side // 2
    out[top : top + side, left : left + side] = mask
    return out


#: Each sized tool set to paint its whole mask in one press: hardness 100
#: where it has one, and the Spray at flow 100, where one tick saturates
#: every pixel the kernel reaches.
TIP_PAINTERS = {
    "pencil": lambda: PencilTool(),
    "hard-reference": lambda: HardStrokeReference(),
    "brush": lambda: BrushTool(),
    "eraser": lambda: EraserTool(),
    "recolour": lambda: RecolourTool(),
    "spray": lambda: SprayTool(),
    "clone": lambda: CloneTool(),
}

#: Pencil at 1; size 5 and even sizes 2 and 4 on adjustable painters.
#: Clone and Spray stop at 3, so their size-2 cells are not generated.
TIP_PAINTER_SIZES = [
    (name, size)
    for name in sorted(TIP_PAINTERS)
    for size in ((1,) if name == "pencil" else (5, 2, 4))
    if size >= TIP_PAINTERS[name]().find_option("size").minimum
]


@pytest.mark.parametrize("kind", sorted(DOC_MAKERS))
@pytest.mark.parametrize("tip", TIP_SHAPES)
@pytest.mark.parametrize("name, size", TIP_PAINTER_SIZES)
def test_every_tip_paints_exactly_its_mask(name, size, tip, kind):
    """One press changes exactly `dab_mask(size, tip)` at its anchor and
    nothing else, odd and even, on both document kinds (the indexed one's
    transparent index is 5, so an Eraser writing index 0 would show). At size
    2 Tip stays live, though all tips paint the same block. The Recolour paints
    over a uniform background its click matches everywhere; the Clone copies
    a block of the paint value from a Ctrl+clicked source onto the
    background. Control: anchor the box at `x - (side - 1) // 2` (every even
    cell one pixel off, red)."""
    tool = TIP_PAINTERS[name]()
    tool.set_option("size", size)
    tool.set_option("tip", tip)
    if tool.find_option("hardness") is not None:
        tool.set_option("hardness", 100)
    if name == "spray":
        tool.set_option("flow", 100)
    doc = DOC_MAKERS[kind]()
    ctx, _ = context_for(doc)
    x, y = 4, 4
    if name == "clone":
        doc.layers[0].pixels[0:5, 0:5] = painted_value(doc)
        tool.on_press(ctx, 2, 2, MOD_CTRL)
        tool.on_release(ctx, 2, 2, MOD_CTRL)
        x, y = 7, 5
    before = doc.layers[0].pixels.copy()
    drag(tool, ctx, [(x, y)])
    expected = _placed(dab_mask(size, tip), x, y)
    np.testing.assert_array_equal(_changed(doc, before), expected)
    if name == "clone":
        assert (doc.layers[0].pixels[expected] == painted_value(doc)).all()


@pytest.mark.parametrize("size", [5, 8])
def test_a_soft_square_brush_changes_the_whole_box(size):
    """The coverage path's leg: at hardness 40 the Brush reaches the box's
    corners only if `dab_coverage` is handed the Square tip, since a Round
    kernel is cut off before them. At size 8 it also needs the even side
    itself: handed one less, the kernel no longer fits the box (red)."""
    tool = BrushTool()
    tool.set_option("size", size)
    tool.set_option("tip", TIP_SQUARE)
    tool.set_option("hardness", 40)
    doc = make_rgba_doc()
    ctx, _ = context_for(doc)
    before = doc.layers[0].pixels.copy()
    drag(tool, ctx, [(4, 4)])
    np.testing.assert_array_equal(
        _changed(doc, before), _placed(np.ones((size, size), dtype=bool), 4, 4)
    )


#: Sized tools kept out of `SIZE_TOOLS` and the rules it carries, each with
#: its reason. Liquify moves pixels through a radial falloff, so a Tip has no
#: meaning for it, and its Size passes `MAX_SIZE` because the brush has to
#: span what it reshapes (a 128x128 sprite's head).
ROUND_ONLY_SIZE_TOOLS = ("liquify",)


def test_the_sized_tools_named_here_are_exactly_the_ones_with_a_size():
    """The Text tool's `size` is its font size, not a dab's, so it is the one
    other tool declaring the name."""
    from daubed.tools import TOOL_CLASSES

    declared = {
        name for name, cls in TOOL_CLASSES.items()
        if cls().find_option("size") is not None
    }
    assert declared == {*SIZE_TOOLS, *ROUND_ONLY_SIZE_TOOLS, "text"}


@pytest.mark.parametrize("name", ROUND_ONLY_SIZE_TOOLS)
def test_a_round_only_sized_tool_outlines_a_disc_of_its_size_and_has_no_tip(name):
    from daubed.tools import TOOL_CLASSES

    tool = TOOL_CLASSES[name]()
    assert tool.find_option("tip") is None
    size = tool.find_option("size")
    assert size.minimum == 1 and size.maximum > MAX_SIZE
    ctx, _ = context_for(make_indexed_doc())
    for side in (1, 2, 6, 15, size.maximum):
        tool.set_option("size", side)
        np.testing.assert_array_equal(tool.footprint(ctx), dab_mask(side, TIP_ROUND))


#: Tools with a footprint and no size, named for the same reason: the Picker
#: outlines the one pixel it samples.
FIXED_FOOTPRINT_TOOLS = ("eyedropper",)


def test_a_tool_without_a_size_has_no_footprint():
    from daubed.tools import TOOL_CLASSES

    ctx, _ = context_for(make_indexed_doc())
    for name, cls in TOOL_CLASSES.items():
        if name not in SIZE_TOOLS + ROUND_ONLY_SIZE_TOOLS + FIXED_FOOTPRINT_TOOLS:
            assert cls().footprint(ctx) is None, name
    for name in FIXED_FOOTPRINT_TOOLS:
        assert TOOL_CLASSES[name]().footprint(ctx) is not None, name


def test_the_pencils_single_pixel_footprint_is_one_true_cell():
    ctx, _ = context_for(make_indexed_doc())
    pencil = PencilTool()
    pencil.set_option("size", 1)
    np.testing.assert_array_equal(pencil.footprint(ctx), np.ones((1, 1), dtype=bool))


# ----------------------------------------------------------------------
# Mirror painting
# ----------------------------------------------------------------------

H_ONLY = Symmetry(horizontal=True)
V_ONLY = Symmetry(vertical=True)
BOTH = Symmetry(horizontal=True, vertical=True)
SYMMETRIES = {"h": H_ONLY, "v": V_ONLY, "both": BOTH}

#: An even size and an odd one, where the centre column and row map onto
#: themselves.
MIRROR_SIZES = {"even": Size(10, 8), "odd": Size(9, 7)}

#: Indices the symmetric background is built from: clear of the paint value,
#: the secondary value and the transparent index.
PATTERN_INDICES = (1, 2, 4, 6)


def make_symmetric_doc(kind: str, size: Size) -> Document:
    """A varied background that is its own mirror across both centre lines, so
    every mirror-painted result must be too. Varied so the Clone Stamp copies
    something visible and a mirrored copy through the wrong offset shows."""
    yy, xx = np.mgrid[0 : size.h, 0 : size.w]
    fx = np.minimum(xx, size.w - 1 - xx)
    fy = np.minimum(yy, size.h - 1 - yy)
    choice = (fx * 3 + fy * 2 + fx * fy) % len(PATTERN_INDICES)
    indices = np.array(PATTERN_INDICES, dtype=np.uint8)[choice]
    palette = make_palette()
    if kind == "indexed":
        layer = Layer(pixels=indices, name="L0")
        return Document(
            size=size, kind=PixelKind.INDEX8, layers=[layer], palette=palette
        )
    layer = Layer(pixels=palette.entries[indices].copy(), name="L0")
    return Document(size=size, kind=PixelKind.RGBA8, layers=[layer])


def mirror_faults(pixels: np.ndarray, symmetry: Symmetry) -> list[str]:
    """Each active axis `pixels` is not its own flip along; empty for an
    exact mirror."""
    faults = []
    if symmetry.horizontal and not np.array_equal(pixels, np.flip(pixels, axis=1)):
        faults.append("not its own left/right mirror")
    if symmetry.vertical and not np.array_equal(pixels, np.flip(pixels, axis=0)):
        faults.append("not its own top/bottom mirror")
    return faults


def near_half(size: Size, symmetry: Symmetry) -> tuple[slice, slice]:
    """The rows and columns on the near (top, left) side of each active line,
    the centre row or column of an odd extent excluded; all of an inactive
    axis."""
    rows = slice(0, size.h // 2) if symmetry.vertical else slice(None)
    columns = slice(0, size.w // 2) if symmetry.horizontal else slice(None)
    return rows, columns


def changed_cells(before: np.ndarray, after: np.ndarray) -> np.ndarray:
    """Which pixels differ, as an `(h, w)` boolean for either document kind."""
    changed = before != after
    return changed.any(axis=2) if changed.ndim == 3 else changed


def shown_footprint(block, size: Size) -> np.ndarray:
    """A preview block's mask placed on a document-sized canvas, the block
    lying inside the document."""
    footprint = np.zeros((size.h, size.w), dtype=bool)
    if block is not None:
        footprint[block.rect.slices()] = block.mask
    return footprint


def mirrored_footprint(footprint: np.ndarray, symmetry: Symmetry) -> np.ndarray:
    """`footprint` and each of its mirror images: a flip oracle for what a
    mirrored preview shows."""
    out = footprint.copy()
    if symmetry.horizontal:
        out |= np.flip(footprint, axis=1)
    if symmetry.vertical:
        out |= np.flip(footprint, axis=0)
    if symmetry.horizontal and symmetry.vertical:
        out |= np.flip(footprint, axis=(0, 1))
    return out


def configured(tool, **options):
    for name, value in options.items():
        tool.set_option(name, value)
    return tool


#: Every stroke tool, each in the settings that reach a different write path.
MIRROR_TOOLS = {
    "pencil": lambda: PencilTool(),
    "hard-reference": lambda: configured(HardStrokeReference(), size=5),
    "brush-hard": lambda: configured(BrushTool(), size=5, hardness=100),
    "brush-soft": lambda: configured(BrushTool(), size=7, hardness=30),
    "brush-soft-aa": lambda: configured(
        BrushTool(), size=7, hardness=60, antialias=True
    ),
    "brush-soft-aa-even": lambda: configured(
        BrushTool(), size=6, hardness=60, antialias=True
    ),
    # Sizes 1 to 4 anti-aliased: a box two pixels wider than the size, odd
    # and even, reaching past the edge on these small images.
    "brush-aa-1": lambda: configured(BrushTool(), size=1, hardness=100, antialias=True),
    "brush-aa-2": lambda: configured(BrushTool(), size=2, hardness=100, antialias=True),
    "brush-aa-2-square": lambda: configured(
        BrushTool(), size=2, hardness=60, antialias=True, tip="square"
    ),
    "brush-aa-3": lambda: configured(BrushTool(), size=3, hardness=100, antialias=True),
    "brush-aa-4": lambda: configured(BrushTool(), size=4, hardness=100, antialias=True),
    "brush-stipple": lambda: configured(
        BrushTool(), size=7, hardness=30, edge="stipple"
    ),
    "eraser-hard": lambda: configured(EraserTool(), size=5, hardness=100),
    "eraser-soft": lambda: configured(EraserTool(), size=7, hardness=30),
    "eraser-stipple": lambda: configured(
        EraserTool(), size=7, hardness=30, edge="stipple"
    ),
    "recolour": lambda: configured(RecolourTool(), size=5),
    "recolour-soft": lambda: configured(RecolourTool(), size=5, hardness=40),
    "recolour-contiguous": lambda: configured(
        RecolourTool(), size=5, flood=MATCH_CONTIGUOUS
    ),
    "spray-random": lambda: configured(SprayTool(), size=7, scatter="random"),
    "spray-bayer": lambda: configured(SprayTool(), size=7, scatter="bayer"),
    "spray-aa-random": lambda: configured(
        SprayTool(), size=7, scatter="random", antialias=True
    ),
    "spray-aa-bayer": lambda: configured(
        SprayTool(), size=7, scatter="bayer", antialias=True
    ),
    "clone": lambda: configured(CloneTool(), size=3),
}


def mirror_gesture(tool, ctx) -> None:
    """One off-axis stroke in the top-left quarter, in whatever shape the tool
    takes input: ticks for the Spray, a source click first for the Clone."""
    if isinstance(tool, SprayTool):
        tool.on_press(ctx, 1, 2)
        for _ in range(6):
            tool.on_tick(ctx, 1, 2)
        tool.on_move(ctx, 2, 1)
        for _ in range(4):
            tool.on_tick(ctx, 2, 1)
        tool.on_release(ctx, 2, 1)
        return
    if isinstance(tool, CloneTool):
        # Kept clear of the axis: where a copy and its twin overlap, each
        # writes a different patch and the later one wins.
        tool.on_press(ctx, 3, 3, MOD_CTRL)
        tool.on_release(ctx, 3, 3, MOD_CTRL)
        tool.on_press(ctx, 1, 1)
        tool.on_move(ctx, 2, 1)
        tool.on_release(ctx, 2, 1)
        return
    tool.on_press(ctx, 1, 2)
    tool.on_move(ctx, 3, 1)
    tool.on_move(ctx, 2, 3)
    tool.on_release(ctx, 2, 3)


@pytest.mark.parametrize("symmetry", sorted(SYMMETRIES))
@pytest.mark.parametrize("size", sorted(MIRROR_SIZES))
@pytest.mark.parametrize("kind", sorted(DOC_MAKERS))
@pytest.mark.parametrize("name", sorted(MIRROR_TOOLS))
def test_every_stroke_tool_paints_its_own_mirror_image(name, kind, size, symmetry):
    """On a background that is its own mirror, a mirrored stroke must leave
    the whole image its own mirror across each active axis, byte for byte,
    as one undo item that one undo removes. Covers the dither too: a soft dab
    on an indexed image is symmetric only if the stipple is folded."""
    doc = make_symmetric_doc(kind, MIRROR_SIZES[size])
    original = doc.layers[0].pixels.copy()
    ctx, _ = context_for(doc)
    ctx.symmetry = SYMMETRIES[symmetry]
    mirror_gesture(MIRROR_TOOLS[name](), ctx)

    result = doc.layers[0].pixels.copy()
    assert not np.array_equal(result, original), "the stroke painted nothing"
    if ctx.symmetry.horizontal:
        assert np.array_equal(result, np.flip(result, axis=1))
    if ctx.symmetry.vertical:
        assert np.array_equal(result, np.flip(result, axis=0))

    assert len(doc.history.undo_items()) == 1
    doc.history.undo(doc)
    np.testing.assert_array_equal(doc.layers[0].pixels, original)


def test_a_mirrored_press_paints_the_twin_pixels_and_nothing_else():
    doc = make_indexed_doc()
    ctx, _ = context_for(doc)
    ctx.symmetry = H_ONLY
    tool = PencilTool()
    tool.on_press(ctx, 1, 2)
    tool.on_release(ctx, 1, 2)
    painted = np.argwhere(doc.layers[0].pixels == PAINT_INDEX)
    assert sorted(map(tuple, painted)) == [(2, 1), (2, SIZE.w - 2)]

    doc = make_indexed_doc()
    ctx, _ = context_for(doc)
    ctx.symmetry = BOTH
    tool.on_press(ctx, 1, 2)
    tool.on_release(ctx, 1, 2)
    painted = np.argwhere(doc.layers[0].pixels == PAINT_INDEX)
    assert sorted(map(tuple, painted)) == [
        (2, 1),
        (2, SIZE.w - 2),
        (SIZE.h - 3, 1),
        (SIZE.h - 3, SIZE.w - 2),
    ]


# Control for the three even-dab mirror tests below: drop `even` from
# `_paint`'s `symmetry_copies` call (each twin lands a pixel off, red).
def test_an_even_dab_on_the_centre_column_of_an_odd_image_paints_the_union():
    """A size-2 hard stroke on column 7 of a 15-wide image covers columns 6 and 7;
    its mirror covers 7 and 8, a distinct pixel set, so both are kept and
    three columns change, the exact union."""
    doc = make_plain_doc("indexed", Size(15, 8))
    ctx, _ = context_for(doc)
    ctx.symmetry = H_ONLY
    drag(configured(HardStrokeReference(), size=2), ctx, [(7, 4)])
    painted = painted_mask(doc)
    expected = np.zeros_like(painted)
    expected[3:5, 6:9] = True
    np.testing.assert_array_equal(painted, expected)


def test_a_mirrored_soft_even_brush_dithers_as_the_exact_mirror():
    """A size-4 Brush at hardness 40 on an indexed image stipples, and under
    both mirrors every copy is the exact pixel mirror of the original in both
    axes: the even anchor and the stipple lattice agree."""
    doc = make_plain_doc("indexed", Size(16, 12))
    ctx, _ = context_for(doc)
    ctx.symmetry = BOTH
    drag(configured(BrushTool(), size=4, hardness=40), ctx, [(4, 3)])
    result = doc.layers[0].pixels
    painted = result != BACKGROUND_INDEX
    assert painted[1:5, 2:6].any() and not painted[1:5, 2:6].all()
    assert not painted[:, 6:10].any(), "the copies must not meet"
    np.testing.assert_array_equal(result, np.flip(result, axis=1))
    np.testing.assert_array_equal(result, np.flip(result, axis=0))


def test_a_mirrored_even_clone_copy_is_the_exact_mirror():
    """A size-4 Clone press far enough from the line that the copy and its
    twin do not overlap (where they do, the later write wins), on a
    background that is its own mirror: the result stays its own mirror."""
    size = Size(16, 8)
    doc = make_symmetric_doc("indexed", size)
    original = doc.layers[0].pixels.copy()
    ctx, _ = context_for(doc)
    ctx.symmetry = H_ONLY
    tool = configured(CloneTool(), size=4)
    tool.on_press(ctx, 2, 4, MOD_CTRL)
    tool.on_release(ctx, 2, 4, MOD_CTRL)
    drag(tool, ctx, [(5, 4)])
    result = doc.layers[0].pixels
    changed = result != original
    assert changed[2:6, 3:7].any()
    assert not changed[:, 7:9].any(), "the copies must not meet"
    np.testing.assert_array_equal(result, np.flip(result, axis=1))


#: Both lines moved on a 16x12 image, to x = 5.5 and y = 4.5. `w - x2` (5)
#: and `h - y2` (3) are off the 8 grid, so a dither folded through the centre
#: instead puts a twin on another Bayer phase; every twin of a gesture near
#: the top-left corner lands on the image, Clone sources included.
MOVED_SIZE = Size(16, 12)
MOVED_AXES = MirrorAxes(11, 9, MOVED_SIZE)


def moved(symmetry: Symmetry) -> Symmetry:
    """`symmetry`'s mirror flags about `MOVED_AXES`."""
    return Symmetry(symmetry.horizontal, symmetry.vertical, axes=MOVED_AXES)


def mirror_in_place(pixels: np.ndarray, symmetry: Symmetry) -> None:
    """Copy each pixel near each moved line onto its twin, wherever the twin
    is on the image, so `pixels` becomes its own mirror there."""
    height, width = pixels.shape[:2]
    x2, y2 = symmetry.axes.lines(Size(width, height))
    if symmetry.horizontal:
        for x in range(width):
            if 2 * x < x2 - 1 and 0 <= x2 - 1 - x < width:
                pixels[:, x2 - 1 - x] = pixels[:, x]
    if symmetry.vertical:
        for y in range(height):
            if 2 * y < y2 - 1 and 0 <= y2 - 1 - y < height:
                pixels[y2 - 1 - y] = pixels[y]


def make_symmetric_doc_about(kind: str, symmetry: Symmetry) -> Document:
    """`make_symmetric_doc` at `MOVED_SIZE`, then mirrored about the moved
    lines, so a pixel and its twin match wherever both are on the image."""
    doc = make_symmetric_doc(kind, MOVED_SIZE)
    mirror_in_place(doc.layers[0].pixels, symmetry)
    return doc


def moved_mirror_faults(pixels: np.ndarray, symmetry: Symmetry) -> list[str]:
    """Each active axis along which some pixel differs from its twin about
    the moved line, both on the image; empty for an exact mirror there."""
    height, width = pixels.shape[:2]
    x2, y2 = symmetry.axes.lines(Size(width, height))
    faults = []
    columns = [x for x in range(width) if 0 <= x2 - 1 - x < width]
    rows = [y for y in range(height) if 0 <= y2 - 1 - y < height]
    twins_x = [x2 - 1 - x for x in columns]
    twins_y = [y2 - 1 - y for y in rows]
    if symmetry.horizontal and not np.array_equal(pixels[:, columns], pixels[:, twins_x]):
        faults.append("not its own left/right mirror about the moved line")
    if symmetry.vertical and not np.array_equal(pixels[rows], pixels[twins_y]):
        faults.append("not its own top/bottom mirror about the moved line")
    return faults


# Control: `PatternLattice.of` folding through the extents dithers the soft
# Brush, Eraser and the Spray apart from their twins: red. `mirror_lines`
# ignoring `axes` puts every tool's twin about the centre: red.
@pytest.mark.parametrize("symmetry", sorted(SYMMETRIES))
@pytest.mark.parametrize("kind", sorted(DOC_MAKERS))
@pytest.mark.parametrize("name", sorted(MIRROR_TOOLS))
def test_every_stroke_tool_paints_its_own_mirror_image_about_a_moved_line(name, kind, symmetry):
    """The moved-line twin of the centred test above: the Clone's sources,
    the Recolour's seeds and the dither and position hash each follow the
    line, so every pair on the image matches, as one undo item."""
    setting = moved(SYMMETRIES[symmetry])
    doc = make_symmetric_doc_about(kind, setting)
    original = doc.layers[0].pixels.copy()
    assert not moved_mirror_faults(original, setting), "the premise: a symmetric background"
    ctx, _ = context_for(doc)
    ctx.symmetry = setting
    mirror_gesture(MIRROR_TOOLS[name](), ctx)

    result = doc.layers[0].pixels.copy()
    assert not np.array_equal(result, original), "the stroke painted nothing"
    assert not moved_mirror_faults(result, setting)
    assert len(doc.history.undo_items()) == 1
    doc.history.undo(doc)
    np.testing.assert_array_equal(doc.layers[0].pixels, original)


def _fill_in_a_box(ctx):
    doc = ctx.document
    box = doc.layers[0].pixels
    box[1:5, 1:5] = secondary_painted_value(doc)
    box[2:4, 2:4] = background_value(doc)
    FillTool().on_press(ctx, 2, 2)


def _rectangle(ctx):
    tool = ShapesTool()
    tool.on_press(ctx, 1, 1)
    tool.on_move(ctx, 3, 5)
    tool.on_release(ctx, 3, 5)
    tool.commit(ctx)


def _line(ctx):
    tool = LineTool()
    tool.on_press(ctx, 1, 1)
    tool.on_move(ctx, 6, 4)
    tool.on_release(ctx, 6, 4)
    tool.commit(ctx)


def _gradient(ctx):
    tool = GradientTool()
    tool.on_press(ctx, 1, 1)
    tool.on_move(ctx, 7, 5)
    tool.on_release(ctx, 7, 5)
    tool.commit(ctx)


def _text(ctx):
    tool = configured(TextTool(), size=8)
    tool.on_press(ctx, 1, 0)
    tool.on_text_edit(ctx, TextEdit(INSERT, text="Hi"))
    tool.commit(ctx)


#: The five tools that write no paint until a gesture ends, one gesture each.
NON_STROKE_GESTURES = {
    "fill": _fill_in_a_box,
    "gradient": _gradient,
    "line": _line,
    "shapes": _rectangle,
    "text": _text,
}

#: Tile flags on and both mirror flags off: wrap, then a lattice small enough
#: that a tool honouring it would land copies on this 10x8 image.
TILING_ONLY = {
    "wrap": Symmetry(tile_horizontal=True, tile_vertical=True),
    "lattice": Symmetry(
        tile_horizontal=True,
        tile_vertical=True,
        interval_horizontal=3,
        interval_vertical=3,
        shift=1,
    ),
}


#: The non-stroke tools that build one mask and tile it; the other two flood
#: from every copy or ramp through the start's domain.
MASK_TOOLS = ("line", "shapes", "text")


# Control: Fill seeding from `mirror_positions`, or Gradient passing the
# mirror flags alone, lands the gesture once under the lattice: red for each.
def test_fill_and_gradient_honour_a_tiling_only_symmetry():
    """At wrap a gesture inside the image lands exactly what it lands with no
    symmetry. On the interval 3 brick lattice the Fill keeps its own region
    and floods more from the copies, and the Gradient's pixels (its dither
    included) are invariant under both lattice steps. One history item each.
    Every tool, kind and setting is reported together."""
    failures = []
    for name, kind, setting in itertools.product(
        ("fill", "gradient"), sorted(DOC_MAKERS), sorted(TILING_ONLY)
    ):
        label = f"{name}/{kind}/{setting}"
        results = []
        for symmetry in (NO_SYMMETRY, TILING_ONLY[setting]):
            doc = DOC_MAKERS[kind]()
            before = doc.layers[0].pixels.copy()
            ctx, _ = context_for(doc)
            ctx.symmetry = symmetry
            NON_STROKE_GESTURES[name](ctx)
            results.append(doc.layers[0].pixels.copy())
            if len(doc.history.undo_items()) != 1:
                failures.append(f"{label}: {len(doc.history.undo_items())} history items")
        plain, tiled = results
        if not changed_cells(before, plain).any():
            failures.append(f"{label}: painted nothing, a hollow case")
        if setting == "wrap":
            if not np.array_equal(tiled, plain):
                failures.append(f"{label}: differs from no symmetry")
            continue
        if np.array_equal(tiled, plain):
            failures.append(f"{label}: landed no copy")
        if name == "fill":
            own = changed_cells(before, plain)
            if (own & ~changed_cells(before, tiled)).any():
                failures.append(f"{label}: lost its own region")
        else:
            # One value per pixel, as `lattice_faults` compares: RGBA packed.
            values = tiled.view(np.uint32)[..., 0] if tiled.ndim == 3 else tiled
            failures += [f"{label}: {fault}" for fault in lattice_faults(values, ((3, 0), (1, 3)))]
    assert not failures, "\n".join(failures)


def lattice_faults(changed: np.ndarray, steps) -> list[str]:
    """Each lattice step `(dx, dy)` that `changed` is not invariant under,
    wherever a pixel and its translate are both on the image."""
    h, w = changed.shape
    faults = []
    for dx, dy in steps:
        here = changed[max(0, -dy) : h - max(0, dy), max(0, -dx) : w - max(0, dx)]
        there = changed[max(0, dy) : h + min(0, dy), max(0, dx) : w + min(0, dx)]
        if not np.array_equal(here, there):
            faults.append(f"not invariant under ({dx}, {dy})")
    return faults


# Control: Shapes, Line/Curve or Text keeping the mirror flags alone lands the
# gesture once under the lattice: red for each.
def test_a_mask_tool_lands_its_gesture_at_every_tiled_copy():
    """Shapes, Line/Curve and Text tile: at wrap a gesture inside the image
    lands exactly what it lands with no symmetry, and on the interval 3 brick
    lattice the result holds the gesture and is invariant under both lattice
    steps, as one history item. Every tool, kind and setting is reported
    together."""
    failures = []
    for name, kind, setting in itertools.product(
        MASK_TOOLS, sorted(DOC_MAKERS), sorted(TILING_ONLY)
    ):
        label = f"{name}/{kind}/{setting}"
        results = []
        for symmetry in (NO_SYMMETRY, TILING_ONLY[setting]):
            doc = DOC_MAKERS[kind]()
            before = doc.layers[0].pixels.copy()
            ctx, _ = context_for(doc)
            ctx.symmetry = symmetry
            NON_STROKE_GESTURES[name](ctx)
            results.append(changed_cells(before, doc.layers[0].pixels))
            if len(doc.history.undo_items()) != 1:
                failures.append(f"{label}: {len(doc.history.undo_items())} history items")
        plain, tiled = results
        if not plain.any():
            failures.append(f"{label}: painted nothing, a hollow case")
        if setting == "wrap":
            if not np.array_equal(tiled, plain):
                failures.append(f"{label}: differs from no symmetry")
            continue
        if (plain & ~tiled).any():
            failures.append(f"{label}: lost part of the gesture itself")
        if np.array_equal(tiled, plain):
            failures.append(f"{label}: landed no copy")
        failures += [f"{label}: {fault}" for fault in lattice_faults(tiled, ((3, 0), (1, 3)))]
    assert not failures, "\n".join(failures)


def _fill_in_mirrored_boxes(ctx):
    """`_fill_in_a_box` with the box drawn at each of its twins first, so the
    twin seeds land inside a box of their own."""
    doc = ctx.document
    box = doc.layers[0].pixels
    box[1:5, 1:5] = secondary_painted_value(doc)
    box[2:4, 2:4] = background_value(doc)
    mirror_in_place(box, ctx.symmetry)
    FillTool().on_press(ctx, 2, 2)


#: `NON_STROKE_GESTURES` about the moved lines.
MOVED_GESTURES = {**NON_STROKE_GESTURES, "fill": _fill_in_mirrored_boxes}


# Control: `mirror_lines` ignoring `axes` mirrors each tool about the centre,
# and `symmetry_pattern` dropping them dithers the indexed Gradient about it:
# red.
def test_a_non_stroke_tool_lands_its_exact_mirror_about_a_moved_line():
    """Shapes, Line/Curve, Fill, Gradient and Text read the moved lines too:
    on a plain background each lands a result whose every pixel matches its
    twin wherever both are on the image, as one history item. Every tool,
    kind and setting is reported together."""
    failures = []
    for name, kind, flags in itertools.product(
        sorted(MOVED_GESTURES), sorted(DOC_MAKERS), sorted(SYMMETRIES)
    ):
        doc = make_plain_doc(kind, MOVED_SIZE)
        before = doc.layers[0].pixels.copy()
        ctx, _ = context_for(doc)
        ctx.symmetry = moved(SYMMETRIES[flags])
        MOVED_GESTURES[name](ctx)
        after = doc.layers[0].pixels
        label = f"{name}/{kind}/{flags}"
        if len(doc.history.undo_items()) != 1:
            failures.append(f"{label}: {len(doc.history.undo_items())} history items")
        if not changed_cells(before, after).any():
            failures.append(f"{label}: painted nothing, a hollow case")
        failures += [f"{label}: {fault}" for fault in moved_mirror_faults(after, ctx.symmetry)]
    assert not failures, "\n".join(failures)


@pytest.mark.parametrize("symmetry", [NO_SYMMETRY, V_ONLY])
def test_spacing_counts_the_stroke_not_the_mirrored_copies(symmetry):
    """A 20-pixel drag at spacing 5 lands the same four primary dabs with the
    mirror on or off, and every mirrored dab sits exactly opposite one."""
    doc = Document(
        size=Size(24, 8),
        kind=PixelKind.INDEX8,
        layers=[
            Layer(pixels=np.full((8, 24), BACKGROUND_INDEX, dtype=np.uint8), name="L0")
        ],
        palette=make_palette(),
    )
    ctx, _ = context_for(doc)
    ctx.symmetry = symmetry
    tool = PencilTool()
    tool.set_option("spacing", 5)
    drag(tool, ctx, [(0, 1), (19, 1)])
    assert painted_columns(doc, 1) == [0, 5, 10, 15]
    if symmetry.vertical:
        assert painted_columns(doc, 6) == [0, 5, 10, 15]
    else:
        assert painted_columns(doc, 6) == []


@pytest.mark.parametrize("kind", sorted(DOC_MAKERS))
def test_cancelling_a_mirrored_stroke_restores_both_halves(kind):
    doc = DOC_MAKERS[kind]()
    before = doc.layers[0].pixels.copy()
    ctx, _ = context_for(doc)
    ctx.symmetry = BOTH
    tool = PencilTool()
    tool.on_press(ctx, 1, 1)
    tool.on_move(ctx, 3, 2)
    assert not np.array_equal(doc.layers[0].pixels, before)
    tool.on_cancel(ctx)
    np.testing.assert_array_equal(doc.layers[0].pixels, before)
    assert not doc.history.can_undo


@pytest.mark.parametrize("kind", sorted(DOC_MAKERS))
def test_the_selection_is_not_mirrored(kind):
    """A mirrored copy landing outside the selection paints nothing, as in
    other editors: the selection says where paint may land."""
    doc = DOC_MAKERS[kind]()
    doc.selection = Selection.from_rect(Rect(0, 0, SIZE.w // 2, SIZE.h))
    ctx, _ = context_for(doc)
    ctx.symmetry = H_ONLY
    tool = PencilTool()
    drag(tool, ctx, [(1, 2), (3, 2)])
    mask = painted_mask(doc)
    assert mask[:, : SIZE.w // 2].any()
    assert not mask[:, SIZE.w // 2 :].any()


def test_the_mirror_setting_is_latched_at_the_press():
    """Toggled mid-stroke, the stroke in progress keeps the setting it
    started with, both ways round."""
    doc = make_indexed_doc()
    ctx, _ = context_for(doc)
    ctx.symmetry = H_ONLY
    tool = PencilTool()
    tool.on_press(ctx, 1, 2)
    ctx.symmetry = NO_SYMMETRY
    tool.on_move(ctx, 3, 2)
    tool.on_release(ctx, 3, 2)
    mask = painted_mask(doc)
    assert np.array_equal(mask, np.flip(mask, axis=1))
    assert mask[2, SIZE.w - 4]

    doc = make_indexed_doc()
    ctx, _ = context_for(doc)
    tool.on_press(ctx, 1, 2)
    ctx.symmetry = H_ONLY
    tool.on_move(ctx, 3, 2)
    tool.on_release(ctx, 3, 2)
    assert not painted_mask(doc)[:, SIZE.w // 2 :].any()


def make_plain_doc(kind: str, size: Size) -> Document:
    """One layer of the background value at `size`."""
    if kind == "indexed":
        pixels = np.full((size.h, size.w), BACKGROUND_INDEX, dtype=np.uint8)
        layer = Layer(pixels=pixels, name="L0")
        return Document(size=size, kind=PixelKind.INDEX8, layers=[layer], palette=make_palette())
    pixels = np.full((size.h, size.w, 4), BACKGROUND_COLOR, dtype=np.uint8)
    return Document(size=size, kind=PixelKind.RGBA8, layers=[Layer(pixels=pixels, name="L0")])


def disc_on(size: Size, radius: int, x: int, y: int) -> np.ndarray:
    """Where a dab of `radius` at `(x, y)` lands on an image of `size`."""
    out = np.zeros((size.h, size.w), dtype=bool)
    for dy, dx in np.argwhere(disc_mask(radius)):
        px, py = x - radius + dx, y - radius + dy
        if 0 <= px < size.w and 0 <= py < size.h:
            out[py, px] = True
    return out


# Control: `mirror_positions` dropping a twin off the image leaves columns 0
# and 1 bare: red.
def test_a_twin_centred_off_the_image_still_paints_what_its_dab_reaches():
    """Line at x = 4 (`x2 = 8`) on a 20-wide image. A size-5 dab at x 8
    has its twin centred at -1, which still reaches columns 0 and 1; a
    size-3 dab at x 12 has its twin at -5, which reaches nothing, so the
    press paints its primary alone, as one history item."""
    size = Size(20, 8)
    setting = Symmetry(horizontal=True, axes=MirrorAxes(8, None, size))
    doc = make_plain_doc("indexed", size)
    ctx, _ = context_for(doc)
    ctx.symmetry = setting
    drag(configured(HardStrokeReference(), size=5), ctx, [(8, 4)])
    expected = disc_on(size, 2, 8, 4) | disc_on(size, 2, -1, 4)
    assert expected[:, :2].any(), "the premise: the twin reaches the image"
    assert np.array_equal(painted_mask(doc), expected)

    doc = make_plain_doc("indexed", size)
    ctx, _ = context_for(doc)
    ctx.symmetry = setting
    drag(configured(HardStrokeReference(), size=3), ctx, [(12, 4)])
    assert np.array_equal(painted_mask(doc), disc_on(size, 1, 12, 4))
    assert len(doc.history.undo_items()) == 1


# Control: `_paint` reading `ctx.symmetry` per segment rather than the
# setting latched at press puts the later twins about the new line: red.
def test_a_moved_line_is_latched_at_the_press():
    """Moved mid-stroke, from x = 5.5 to x = 3.5, the stroke in progress
    keeps mirroring about the line it started with."""
    doc = make_plain_doc("indexed", MOVED_SIZE)
    ctx, _ = context_for(doc)
    ctx.symmetry = Symmetry(horizontal=True, axes=MOVED_AXES)
    tool = configured(PencilTool(), size=1)
    tool.on_press(ctx, 1, 2)
    ctx.symmetry = Symmetry(horizontal=True, axes=MirrorAxes(7, None, MOVED_SIZE))
    tool.on_move(ctx, 3, 2)
    tool.on_release(ctx, 3, 2)
    assert painted_columns(doc, 2) == [1, 2, 3, 7, 8, 9]


def test_a_context_built_without_a_mirror_setting_mirrors_nothing():
    assert context_for(make_indexed_doc())[0].symmetry == NO_SYMMETRY


# ----------------------------------------------------------------------
# What a mirrored segment asks to have redrawn
# ----------------------------------------------------------------------

#: The flips of each copy a setting paints, the original first, in the order
#: the copies are reported.
COPY_FLIPS = {
    "off": [(False, False)],
    "h": [(False, False), (True, False)],
    "v": [(False, False), (False, True)],
    "both": [(False, False), (True, False), (False, True), (True, True)],
}
COPY_SYMMETRIES = {"off": NO_SYMMETRY, **SYMMETRIES}

#: Large enough that a dab near one corner and its twins are far apart.
COPY_SIZE = Size(64, 48)


def mirrored_rect(rect: Rect, size: Size, flip_h: bool, flip_v: bool) -> Rect:
    return Rect(
        size.w - rect.right if flip_h else rect.x,
        size.h - rect.bottom if flip_v else rect.y,
        rect.w,
        rect.h,
    )


# Control: `_paint` going back to one bounding box of every copy records a
# single rect per segment, red for every setting but "off".
@pytest.mark.parametrize("setting", sorted(COPY_FLIPS))
@pytest.mark.parametrize("kind", sorted(DOC_MAKERS))
@pytest.mark.parametrize("name", ["pencil", "hard-reference", "brush-soft"])
def test_a_mirrored_segment_invalidates_one_rect_per_copy(name, kind, setting):
    """Near a corner, each copy's rect is the mirror of the original's, and
    with the mirror off there is the one rect there always was. Every call
    names the layer, after the segment's single touch."""
    doc = make_symmetric_doc(kind, COPY_SIZE)
    layer = doc.layers[0]
    ctx, recorder = context_for(doc)
    ctx.symmetry = COPY_SYMMETRIES[setting]
    tool = MIRROR_TOOLS[name]()
    radius = int(tool.option("size")) // 2
    assert int(tool.option("size")) % 2 == 1
    revision = layer.revision

    tool.on_press(ctx, 6, 5)
    tool.on_move(ctx, 10, 7)
    tool.on_release(ctx, 10, 7)

    segments = [[(6, 5)], line_points(6, 5, 10, 7)[1:]]
    expected = []
    for points in segments:
        xs, ys = [x for x, _ in points], [y for _, y in points]
        original = Rect(
            min(xs) - radius,
            min(ys) - radius,
            max(xs) - min(xs) + 2 * radius + 1,
            max(ys) - min(ys) + 2 * radius + 1,
        )
        expected += [
            (mirrored_rect(original, COPY_SIZE, flip_h, flip_v), layer)
            for flip_h, flip_v in COPY_FLIPS[setting]
        ]
    assert recorder.calls == expected
    assert layer.revision == revision + len(segments), "one touch per segment"


def test_a_dab_on_a_centre_line_invalidates_one_rect_per_surviving_copy():
    """On an odd extent the centre line is its own mirror, so the copy that
    would land on the original is dropped and reports no rect."""
    size = MIRROR_SIZES["odd"]
    assert (size.w, size.h) == (9, 7)
    cases = [
        (H_ONLY, (4, 1), [Rect(4, 1, 1, 1)]),
        (V_ONLY, (1, 3), [Rect(1, 3, 1, 1)]),
        (BOTH, (4, 1), [Rect(4, 1, 1, 1), Rect(4, 5, 1, 1)]),
        (BOTH, (1, 3), [Rect(1, 3, 1, 1), Rect(7, 3, 1, 1)]),
        (BOTH, (4, 3), [Rect(4, 3, 1, 1)]),
    ]
    for symmetry, at, expected in cases:
        ctx, recorder = context_for(make_symmetric_doc("indexed", size))
        ctx.symmetry = symmetry
        tool = configured(PencilTool(), size=1)
        tool.on_press(ctx, *at)
        tool.on_release(ctx, *at)
        assert [rect for rect, _ in recorder.calls] == expected, (symmetry, at)


# Control: bounds keyed on a copy's position in `mirror_positions`' result,
# not its flips, put the bottom twin's dab in the right twin's rect, red.
def test_a_segment_reaching_the_centre_line_keeps_each_copys_rect_its_own():
    """Two dabs, the second on the centre column, where only the original
    and its vertical twin survive."""
    ctx, recorder = context_for(make_symmetric_doc("indexed", MIRROR_SIZES["odd"]))
    ctx.symmetry = BOTH
    tool = configured(PencilTool(), size=1)
    tool.on_press(ctx, 2, 1)
    del recorder.calls[:]
    tool.on_move(ctx, 4, 1)
    tool.on_release(ctx, 4, 1)

    assert [rect for rect, _ in recorder.calls] == [
        Rect(3, 1, 2, 1),
        Rect(5, 1, 1, 1),
        Rect(3, 5, 2, 1),
        Rect(5, 5, 1, 1),
    ]


# ----------------------------------------------------------------------
# Tiling
# ----------------------------------------------------------------------

TILE_H = Symmetry(tile_horizontal=True)
TILE_BOTH = Symmetry(tile_horizontal=True, tile_vertical=True)
EVERYTHING = Symmetry(
    horizontal=True, vertical=True, tile_horizontal=True, tile_vertical=True
)


def make_tiled_doc(kind: str, size: Size, tiles: int = 1) -> Document:
    """A varied background with no symmetry of its own, laid `tiles` times
    each way: the 3x3 one is the plane the 1x1 one wraps onto."""
    yy, xx = np.mgrid[0 : size.h, 0 : size.w]
    choice = (xx * 3 + yy * 5 + xx * yy) % len(PATTERN_INDICES)
    indices = np.tile(np.array(PATTERN_INDICES, dtype=np.uint8)[choice], (tiles, tiles))
    full = Size(size.w * tiles, size.h * tiles)
    palette = make_palette()
    if kind == "indexed":
        layer = Layer(pixels=indices, name="L0")
        return Document(size=full, kind=PixelKind.INDEX8, layers=[layer], palette=palette)
    layer = Layer(pixels=palette.entries[indices].copy(), name="L0")
    return Document(size=full, kind=PixelKind.RGBA8, layers=[layer])


#: The stroke tools' write paths the torus oracle covers. Radius below the
#: smaller extent of every size it runs on, or the plane run spills out of its
#: 3x3 ring and the fold loses ink the torus kept.
TORUS_TOOLS = {
    "pencil": lambda: PencilTool(),
    "hard-reference": lambda: configured(HardStrokeReference(), size=7),
    "brush-hard": lambda: configured(BrushTool(), size=7, hardness=100),
    "brush-soft": lambda: configured(BrushTool(), size=11, hardness=30),
    "eraser-hard": lambda: configured(EraserTool(), size=7, hardness=100),
    "eraser-soft": lambda: configured(EraserTool(), size=11, hardness=30),
}

#: The soft cases only on a multiple of 8, where the 8x8 dither's phase runs
#: on across the seam; the hard ones on an odd size as well.
TORUS_SIZES = {"even": Size(16, 8), "odd": Size(9, 7)}
TORUS_CASES = [
    (name, size)
    for name in sorted(TORUS_TOOLS)
    for size in sorted(TORUS_SIZES)
    if size == "even" or not name.endswith("soft")
]


def torus_gesture(size: Size) -> list[tuple[int, int]]:
    """Over the bottom-right corner, out past the right edge onto the ring,
    then back across to just above the top: every seam and the corner."""
    return [(size.w - 2, size.h - 2), (size.w + 1, size.h // 2), (size.w // 2, -1)]


def fold_torus(plane, plane_before, coverage, size: Size) -> np.ndarray:
    """The 3x3 plane folded onto one tile: per pixel, the tile where the
    stroke laid the most coverage, or for a tool with no coverage buffer any
    tile it changed, asserting every changed tile agrees."""
    h, w = size.h, size.w

    def tiles_of(array):
        tail = array.shape[2:]
        return np.moveaxis(array.reshape(3, h, 3, w, *tail), 2, 1).reshape(9, h, w, *tail)

    tiles = tiles_of(plane)
    if coverage is not None:
        weight = tiles_of(coverage)
    else:
        changed = tiles != tiles_of(plane_before)
        if changed.ndim == 4:
            changed = changed.any(axis=3)
        weight = changed.astype(np.uint8)
    rows, cols = np.mgrid[0:h, 0:w]
    folded = tiles[weight.argmax(axis=0), rows, cols]
    if coverage is None:
        for tile, hit in zip(tiles, weight.astype(bool)):
            assert np.array_equal(tile[hit], folded[hit]), "two tiles disagree"
    return folded


# Control: `_paint` skipping every copy with a nonzero translation leaves the
# wrapped half of each seam dab unpainted, red for every case.
@pytest.mark.parametrize("kind", sorted(DOC_MAKERS))
@pytest.mark.parametrize("name,size", TORUS_CASES)
def test_a_stroke_tiled_both_ways_is_the_same_stroke_on_the_torus(name, size, kind):
    """**The torus oracle.** Tiled both ways, the document is a torus, so the
    stroke must equal the same stroke painted untiled on a 3x3 plane of the
    document, offset into its middle tile and folded back. Soft cases fold
    by the plane run's coverage, read before the release drops it."""
    size = TORUS_SIZES[size]
    doc = make_tiled_doc(kind, size)
    original = doc.layers[0].pixels.copy()
    ctx, _ = context_for(doc)
    ctx.symmetry = TILE_BOTH
    drag(TORUS_TOOLS[name](), ctx, torus_gesture(size))
    result = doc.layers[0].pixels.copy()

    plane = make_tiled_doc(kind, size, tiles=3)
    plane_before = plane.layers[0].pixels.copy()
    plane_ctx, _ = context_for(plane)
    tool = TORUS_TOOLS[name]()
    points = [(x + size.w, y + size.h) for x, y in torus_gesture(size)]
    tool.on_press(plane_ctx, *points[0])
    for point in points[1:]:
        tool.on_move(plane_ctx, *point)
    coverage = getattr(tool, "_coverage", None)
    coverage = None if coverage is None else coverage.copy()
    tool.on_release(plane_ctx, *points[-1])

    expected = fold_torus(plane.layers[0].pixels, plane_before, coverage, size)
    assert not np.array_equal(expected, original), "the stroke painted nothing"
    np.testing.assert_array_equal(result, expected)
    assert len(doc.history.undo_items()) == 1
    doc.history.undo(doc)
    np.testing.assert_array_equal(doc.layers[0].pixels, original)


# Control: moving the copy loop above the spacing check counts the wrapped
# copies of the dabs off the left edge too, shifting every later dab: red.
@pytest.mark.parametrize("symmetry", [NO_SYMMETRY, TILE_H], ids=["off", "tile-h"])
def test_spacing_counts_the_stroke_not_the_tiled_copies(symmetry):
    """From three pixels off the left edge at spacing 5 the primary dabs land
    at -3, 2, 7 and 12 with tiling on or off; tiled, the one off the image
    wraps to column 21 and nothing else is added."""
    doc = Document(
        size=Size(24, 8),
        kind=PixelKind.INDEX8,
        layers=[
            Layer(pixels=np.full((8, 24), BACKGROUND_INDEX, dtype=np.uint8), name="L0")
        ],
        palette=make_palette(),
    )
    ctx, _ = context_for(doc)
    ctx.symmetry = symmetry
    tool = PencilTool()
    tool.set_option("spacing", 5)
    drag(tool, ctx, [(-3, 1), (16, 1)])
    wrapped = [21] if symmetry.tiling else []
    assert painted_columns(doc, 1) == [2, 7, 12, *wrapped]


# Control: bounds keyed on the flips alone merge each dab with its wrapped
# copies into one rect spanning the image, red for both settings.
@pytest.mark.parametrize("kind", sorted(DOC_MAKERS))
@pytest.mark.parametrize("name", ["hard-reference", "brush-soft"])
def test_a_dab_across_a_tiled_edge_invalidates_each_side_apart(name, kind):
    """A size-7 dab two pixels in from an edge reaches across it: with one
    axis tiled that is two narrow rects, one per side; at a corner with both
    tiled, four, one per corner. None is wider than the dab."""
    cases = [
        (TILE_H, (62, 10), {Rect(59, 7, 5, 7), Rect(0, 7, 2, 7)}),
        (
            TILE_BOTH,
            (62, 46),
            {Rect(59, 43, 5, 5), Rect(0, 0, 2, 2), Rect(59, 0, 5, 2), Rect(0, 43, 2, 5)},
        ),
    ]
    for symmetry, at, expected in cases:
        doc = make_tiled_doc(kind, COPY_SIZE)
        ctx, recorder = context_for(doc)
        ctx.symmetry = symmetry
        tool = configured(MIRROR_TOOLS[name](), size=7)
        tool.on_press(ctx, *at)
        tool.on_release(ctx, *at)
        rects = [rect for rect, _ in recorder.calls]
        assert len(rects) == len(expected) and set(rects) == expected, symmetry
        assert all(layer is doc.layers[0] for _, layer in recorder.calls)


#: Too small for a size-65 dab tiled both ways: `copy_bound` says 1296 with
#: every toggle on, 324 with the tiling toggles alone.
LIMIT_SIZE = Size(4, 4)


# Control: dropping the press-time guard paints all 1296 copies, red for every
# case.
@pytest.mark.parametrize("kind", sorted(DOC_MAKERS))
@pytest.mark.parametrize(
    "name", ["hard-reference", "brush-soft", "eraser-hard", "recolour", "spray-random"]
)
def test_a_press_past_the_copy_limit_refuses_and_says_why(name, kind):
    """The guard, before any scratch is opened: the status sentence with the
    bound and the limit, no pixel changed, nothing redrawn, no history."""
    doc = make_tiled_doc(kind, LIMIT_SIZE)
    before = doc.layers[0].pixels.copy()
    ctx, recorder = context_for(doc)
    messages = []
    ctx.show_status = messages.append
    ctx.symmetry = EVERYTHING
    bound = EVERYTHING.copy_bound(LIMIT_SIZE, MAX_SIZE // 2)
    assert bound > MAX_SYMMETRY_COPIES
    tool = configured(MIRROR_TOOLS[name](), size=MAX_SIZE)

    tool.on_press(ctx, 1, 1)
    assert tool._scratch is None
    if isinstance(tool, SprayTool):
        tool.on_tick(ctx, 1, 1)
    tool.on_move(ctx, 2, 2)
    tool.on_release(ctx, 2, 2)

    assert messages == [copy_limit_refusal(bound)]
    assert str(bound) in messages[0] and str(MAX_SYMMETRY_COPIES) in messages[0]
    np.testing.assert_array_equal(doc.layers[0].pixels, before)
    assert recorder.calls == []
    assert not doc.history.can_undo


# Control: `Symmetry.copy_bound` ignoring the counts keeps the 1296, so the
# press refuses, red.
@pytest.mark.parametrize("kind", sorted(DOC_MAKERS))
def test_a_short_run_lets_a_press_past_the_copy_limit_paint(kind):
    """The same size-65 press with every toggle on and runs of 2 across and
    down makes at most 16 copies: it paints, as one history item, and says
    nothing."""
    doc = make_tiled_doc(kind, LIMIT_SIZE)
    ctx, _ = context_for(doc)
    messages = []
    ctx.show_status = messages.append
    ctx.symmetry = replace(EVERYTHING, count_horizontal=2, count_vertical=2)
    tool = configured(MIRROR_TOOLS["hard-reference"](), size=MAX_SIZE)
    tool.on_press(ctx, 1, 1)
    tool.on_release(ctx, 1, 1)
    assert messages == []
    assert painted_mask(doc).all()
    assert len(doc.history.undo_items()) == 1


# Control: dropping `_paint`'s per-segment check lets the size-65 moves
# paint the whole image, red.
def test_a_size_raised_past_the_copy_limit_mid_stroke_paints_nothing_more():
    """The size is read per segment, so each segment checks again: over
    the limit it paints nothing and says so once, however many segments, and
    the stroke stays one history item that resumes once the size drops."""
    doc = make_tiled_doc("indexed", LIMIT_SIZE)
    ctx, _ = context_for(doc)
    messages = []
    ctx.show_status = messages.append
    ctx.symmetry = TILE_BOTH
    tool = HardStrokeReference()
    tool.on_press(ctx, 1, 1)
    after_press = doc.layers[0].pixels.copy()
    assert painted_mask(doc).any()

    tool.set_option("size", MAX_SIZE)
    tool.on_move(ctx, 2, 1)
    tool.on_move(ctx, 3, 2)
    np.testing.assert_array_equal(doc.layers[0].pixels, after_press)
    assert messages == [copy_limit_refusal(TILE_BOTH.copy_bound(LIMIT_SIZE, MAX_SIZE // 2))]

    tool.set_option("size", 1)
    tool.on_move(ctx, 3, 3)
    tool.on_release(ctx, 3, 3)
    assert painted_mask(doc)[3, 3]
    assert len(messages) == 1
    assert len(doc.history.undo_items()) == 1


# Control: `_paint` reading `ctx.symmetry` instead of the latched setting,
# red both ways round.
def test_the_tiling_setting_is_latched_at_the_press():
    """Toggled mid-stroke, the stroke keeps the setting it started with: the
    move's dab across the right edge wraps to column 0 only if the press had
    Tile Horizontally on."""
    for at_press, mid_stroke, wraps in ((TILE_H, NO_SYMMETRY, True), (NO_SYMMETRY, TILE_H, False)):
        doc = make_indexed_doc()
        ctx, _ = context_for(doc)
        ctx.symmetry = at_press
        tool = PencilTool()
        tool.on_press(ctx, SIZE.w - 2, 2)
        assert not painted_mask(doc)[:, 0].any()
        ctx.symmetry = mid_stroke
        tool.on_move(ctx, SIZE.w, 4)
        tool.on_release(ctx, SIZE.w, 4)
        assert bool(painted_mask(doc)[4, 0]) == wraps, at_press


def test_the_copy_limit_refusal_names_three_ways_down_and_fits_the_status_bar():
    """The status bar elides past its readouts, so the sentence stays short:
    at most 95 characters at the largest count the New Image dialog's biggest
    image can reach, every toggle on at interval 1 under the largest brush."""
    every = Symmetry(
        horizontal=True,
        vertical=True,
        tile_horizontal=True,
        tile_vertical=True,
        interval_horizontal=1,
        interval_vertical=1,
    )
    largest = every.copy_bound(Size(10000, 10000), MAX_SIZE // 2)
    message = copy_limit_refusal(largest)
    assert message.startswith(f"Up to {largest} copies a dab, limit 256: ")
    for way in ("smaller brush", "wider interval", "fewer axes"):
        assert way in message
    assert len(message) <= 95


# ----------------------------------------------------------------------
# Tiling at a custom interval, with a row shift: the copy oracle
# ----------------------------------------------------------------------


def make_flat_doc(kind: str, size: Size) -> Document:
    """One background value everywhere, so every copy map leaves it alone and
    a copy can differ from the primary only through the stroke itself."""
    if kind == "indexed":
        layer = Layer(pixels=np.full((size.h, size.w), BACKGROUND_INDEX, np.uint8), name="L0")
        return Document(size=size, kind=PixelKind.INDEX8, layers=[layer], palette=make_palette())
    layer = Layer(pixels=np.full((size.h, size.w, 4), BACKGROUND_COLOR, np.uint8), name="L0")
    return Document(size=size, kind=PixelKind.RGBA8, layers=[layer])


#: (size, symmetry, press point, dab radius, so side `2r + 1`): interval 12 on 48x24, off the 8
#: grid; a mirror at interval 12 on width 20, which 12 does not divide; Px 16,
#: Py 8 on 64x32 with shift 8 and, mirrored, shift 4, where the mirror narrows
#: the lookup to `gcd(16, 8)`; odd sizes, both mirrors with a shift, a
#: vertical mirror with one; and a mirror with tiling at the image size,
#: which checks the mirrored copy only: at that period a translated pixel on
#: the image comes from one off it, so the torus oracle covers the wrap.
ORACLE_CASES = {
    "interval-12-on-48x24": (
        Size(48, 24), Symmetry(tile_horizontal=True, interval_horizontal=12), (17, 9), 3
    ),
    "mirror-interval-12-on-20": (
        Size(20, 13),
        Symmetry(horizontal=True, tile_horizontal=True, interval_horizontal=12),
        (6, 6),
        2,
    ),
    "intervals-11x9-on-37x23": (
        Size(37, 23), Symmetry(False, False, True, True, 11, 9), (14, 10), 3
    ),
    "shift-8-on-64x32": (Size(64, 32), Symmetry(False, False, True, True, 16, 8, 8), (21, 12), 3),
    "mirror-shift-4-on-64x32": (
        Size(64, 32), Symmetry(True, False, True, True, 16, 8, 4), (28, 12), 3
    ),
    "mirrors-shift-4-on-45x27": (
        Size(45, 27), Symmetry(True, True, True, True, 15, 9, 4), (19, 11), 3
    ),
    "mirror-v-shift-3-on-30x26": (
        Size(30, 26), Symmetry(False, True, True, True, 10, 7, 3), (13, 9), 2
    ),
    "mirror-tiled-at-the-image-size": (
        Size(20, 13), Symmetry(True, False, True, False), (1, 6), 2
    ),
    # Runs: three across at interval 12, off the 8 grid; and mirrored brick
    # walls, each image's rows leaning its own way: Mirror Horizontally,
    # Vertically, and both, where the doubly flipped image keeps the shift.
    "mirror-v-runs-shift-3-on-30x26": (
        Size(30, 26),
        Symmetry(False, True, True, True, 10, 7, 3, count_horizontal=3, count_vertical=3),
        (13, 9),
        2,
    ),
    "mirrors-runs-shift-4-on-45x27": (
        Size(45, 27),
        Symmetry(True, True, True, True, 15, 9, 4, count_horizontal=2, count_vertical=2),
        (19, 11),
        3,
    ),
    "run-3-interval-12-on-48x24": (
        Size(48, 24),
        Symmetry(tile_horizontal=True, interval_horizontal=12, count_horizontal=3),
        (17, 9),
        3,
    ),
    "mirror-runs-shift-4-on-64x32": (
        Size(64, 32),
        Symmetry(True, False, True, True, 16, 8, 4, count_horizontal=3, count_vertical=2),
        (28, 12),
        3,
    ),
}

#: The soft write paths, each reading the document-anchored pattern: the
#: Brush's coverage (stippled on an indexed document, blended on truecolour),
#: its Stipple edge, the soft Eraser, and the Spray through either field.
ORACLE_TOOLS = {
    "brush-soft": lambda: configured(BrushTool(), hardness=30),
    "brush-stipple": lambda: configured(BrushTool(), hardness=30, edge="stipple"),
    "eraser-soft": lambda: configured(EraserTool(), hardness=30),
    "spray-random": lambda: configured(SprayTool(), scatter="random", flow=20),
    "spray-bayer": lambda: configured(SprayTool(), scatter="bayer", flow=20),
}


def lattice_copy_maps(size: Size, symmetry: Symmetry, x: int, y: int, reach: int):
    """Every copy of a dab at `(x, y)`, from the lattice's definition rather
    than from `symmetry_copies`: each position a mirror image moved by
    `a * (px, 0) + b * (shift, py)` reaches with its box touching the canvas,
    mapped to every `(flip_h, flip_v, tx, ty)` that puts it there. Twelve
    steps each way is more than any case here needs to cross its image. On
    an axis with a count only the run's steps: `0..N-1`, the other way on a
    flipped axis, and the shift negated for an image flipped on one axis
    alone, so its brick wall is the primary's exact mirror."""
    px, py = symmetry.periods(size)
    counted = symmetry.counts(size) != (None, None)

    def run(count, flipped):
        if count is None:
            return range(-12, 13)
        return range(1 - count, 1) if flipped else range(count)

    copies: dict[tuple[int, int], list[tuple[bool, bool, int, int]]] = {}
    for flip_v in (False, True) if symmetry.vertical else (False,):
        for flip_h in (False, True) if symmetry.horizontal else (False,):
            shift = symmetry.row_shift(size)
            if counted and flip_h != flip_v:
                shift = -shift
            mx = size.w - 1 - x if flip_h else x
            my = size.h - 1 - y if flip_v else y
            for b in run(symmetry.count_vertical, flip_v) if py else [0]:
                for a in run(symmetry.count_horizontal, flip_h) if px else [0]:
                    tx, ty = a * (px or 0) + b * shift, b * (py or 0)
                    cx, cy = mx + tx, my + ty
                    if -reach <= cx < size.w + reach and -reach <= cy < size.h + reach:
                        copies.setdefault((cx, cy), []).append((flip_h, flip_v, tx, ty))
    return copies


def assert_every_copy_is_the_image_of_the_primary(result, before, size, copies, primary, radius):
    """Per copy, per map putting it there: every canvas pixel of the primary's
    disc that no other copy's disc reaches, carried by the map to a canvas pixel
    no other copy's disc reaches, holds what the primary's pixel holds. A
    coverage there is one dab's alone, so equal pixels need only an equal
    pattern lookup. Nothing changes outside every copy's disc. Returns how
    many copy pixels were compared."""
    w, h = size.w, size.h
    dys, dxs = np.nonzero(disc_mask(radius))
    dxs, dys = dxs - radius, dys - radius
    count = np.zeros((h, w), dtype=np.int32)
    for cx, cy in copies:
        xs, ys = cx + dxs, cy + dys
        on = (xs >= 0) & (xs < w) & (ys >= 0) & (ys < h)
        np.add.at(count, (ys[on], xs[on]), 1)
    changed = result != before
    if changed.ndim == 3:
        changed = changed.any(axis=2)
    assert not (changed & (count == 0)).any(), "a pixel changed outside every copy"

    qx, qy = primary[0] + dxs, primary[1] + dys
    alone = (qx >= 0) & (qx < w) & (qy >= 0) & (qy < h)
    alone[alone] = count[qy[alone], qx[alone]] == 1
    assert changed[qy[alone], qx[alone]].any(), "the premise: the primary painted alone"
    compared = 0
    for position, maps in copies.items():
        for flip_h, flip_v, tx, ty in maps:
            if not (flip_h or flip_v or tx or ty):
                continue
            ax = (w - 1 - qx if flip_h else qx) + tx
            ay = (h - 1 - qy if flip_v else qy) + ty
            on = alone & (ax >= 0) & (ax < w) & (ay >= 0) & (ay < h)
            on[on] = count[ay[on], ax[on]] == 1
            np.testing.assert_array_equal(
                result[ay[on], ax[on]], result[qy[on], qx[on]], err_msg=str(position)
            )
            compared += int(on.sum())
    return compared


# Control: an identity lookup (`PatternLattice.of` returning the untiled,
# unmirrored lattice) dithers each translate on its own Bayer phase, red for
# every case that reads the pattern (all but truecolour's blended Brush and
# Eraser), except the Bayer ones at shift 8 on 64x32, whose every step is a
# multiple of the 8x8 matrix. Dropping the fold term (`_fold_axis` returning
# `reduced` alone) reds the mirrored ones; keeping `step_x = px` under a
# mirror reds the mirrored shifted ones.
@pytest.mark.parametrize("kind", sorted(DOC_MAKERS))
@pytest.mark.parametrize("tool_name", sorted(ORACLE_TOOLS))
@pytest.mark.parametrize("case", sorted(ORACLE_CASES))
def test_every_tiled_copy_of_a_soft_dab_is_the_exact_image_of_the_primary(
    case, tool_name, kind
):
    """**The copy oracle.** At an interval below the image size, with or
    without a row shift and mirrors, every copy a soft dab makes writes the
    exact mirror-then-translate image of what the primary writes: the
    dither and the spray hash agree across the copies, and each copy lands
    where the lattice puts it. One history item, which one undo removes."""
    size, symmetry, primary, radius = ORACLE_CASES[case]
    doc = make_flat_doc(kind, size)
    before = doc.layers[0].pixels.copy()
    ctx, _ = context_for(doc)
    ctx.symmetry = symmetry
    tool = ORACLE_TOOLS[tool_name]()
    tool.set_option("size", 2 * radius + 1)
    tool.on_press(ctx, *primary)
    if isinstance(tool, SprayTool):
        for _ in range(6):
            tool.on_tick(ctx, *primary)
    tool.on_release(ctx, *primary)

    result = doc.layers[0].pixels.copy()
    copies = lattice_copy_maps(size, symmetry, *primary, radius)
    assert len(copies) > 2, "the premise: the interval repeats the dab"
    compared = assert_every_copy_is_the_image_of_the_primary(
        result, before, size, copies, primary, radius
    )
    assert compared > 0
    assert len(doc.history.undo_items()) == 1
    doc.history.undo(doc)
    np.testing.assert_array_equal(doc.layers[0].pixels, before)


# Control: an identity lookup (`PatternLattice.of` returning the untiled,
# unmirrored lattice) dithers each copy on its own phase, red.
def test_a_run_of_soft_dabs_dithers_exactly_as_the_unlimited_lattice_does():
    """A finite run is a subset of the lattice's translations, so the lookup
    every copy reads is unchanged. Soft Brush at interval 12 on a 48x24
    indexed image, a run of 3 from x = 17: the copies at 29 and 41 are the
    dab's exact translates, all three are what the same press with no count
    paints there, and the copy at 5 the unlimited lattice adds is absent."""
    size = Size(48, 24)
    lattice = Symmetry(tile_horizontal=True, interval_horizontal=12)
    painted = {}
    for name, symmetry in (("run", replace(lattice, count_horizontal=3)), ("all", lattice)):
        doc = make_flat_doc("indexed", size)
        ctx, _ = context_for(doc)
        ctx.symmetry = symmetry
        tool = configured(BrushTool(), hardness=30, size=7)
        tool.on_press(ctx, 17, 9)
        tool.on_release(ctx, 17, 9)
        painted[name] = doc.layers[0].pixels.copy()
    before = make_flat_doc("indexed", size).layers[0].pixels
    run, unlimited = painted["run"], painted["all"]

    rows = slice(6, 13)
    cells = [slice(x - 3, x + 4) for x in (17, 29, 41)]
    dab = run[rows, cells[0]]
    changed = dab != before[rows, cells[0]]
    assert changed.any() and not changed[disc_mask(3)].all(), "the premise: the dab dithers"
    for cell in cells:
        np.testing.assert_array_equal(run[rows, cell], dab)
        np.testing.assert_array_equal(unlimited[rows, cell], dab)
    np.testing.assert_array_equal(run[:, :14], before[:, :14])
    assert (unlimited[:, :14] != before[:, :14]).any(), "the premise: no count paints at 5"


#: Written out rather than read from the schemas: a table taken from the
#: schemas and compared against them proves only that they equal themselves.
HARDNESS_DEFAULTS = {
    "brush": 75,
    "eraser": 100,
    "spray": 40,
    "smudge": 50,
    "effect_brush": 75,
    "recolour": 100,
    "line": 100,
    "clone": 100,
    "liquify": 50,
}


def _antialias_tips():
    from daubed.tools.paint_options import PAINT_ANTIALIAS_TIP
    from daubed.tools.recolour import RECOLOUR_ANTIALIAS_TIP
    from daubed.tools.shapes import ANTIALIAS_TIP as SHAPES_ANTIALIAS_TIP
    from daubed.tools.spray import SPRAY_ANTIALIAS_TIP

    return {
        "brush": PAINT_ANTIALIAS_TIP,
        "clone": PAINT_ANTIALIAS_TIP,
        "effect_brush": PAINT_ANTIALIAS_TIP,
        "eraser": PAINT_ANTIALIAS_TIP,
        "line": PAINT_ANTIALIAS_TIP,
        "recolour": RECOLOUR_ANTIALIAS_TIP,
        "shapes": SHAPES_ANTIALIAS_TIP,
        "spray": SPRAY_ANTIALIAS_TIP,
    }


def _builtin_schemas():
    from daubed.tools import TOOL_CLASSES, TOOL_REGISTRY

    return {
        name: {option.name: option for option in TOOL_CLASSES[name]().options_schema()}
        for name in TOOL_REGISTRY.builtin_names()
    }


def test_shared_paint_options_come_from_the_one_builder():
    """Every tool offering Hardness or Anti-alias declares exactly what
    `paint_options` builds, so two tools cannot drift apart in range or wording."""
    from daubed.tools.paint_options import antialias_option, hardness_option

    schemas = _builtin_schemas()
    tips = _antialias_tips()
    assert {n for n, s in schemas.items() if "hardness" in s} == set(HARDNESS_DEFAULTS)
    assert {n for n, s in schemas.items() if "antialias" in s} == set(tips)
    wrong = [
        name
        for name, default in HARDNESS_DEFAULTS.items()
        if schemas[name]["hardness"] != hardness_option(default)
    ]
    wrong += [
        name
        for name, tip in tips.items()
        if schemas[name]["antialias"] != antialias_option(tip=tip)
    ]
    assert wrong == []


def test_every_built_tool_option_has_a_tip():
    """The options strip shows an option's `tip` as its tooltip, so an empty one
    is a control with nothing to say on hover."""
    bare = [
        f"{name}.{option.name}"
        for name, schema in _builtin_schemas().items()
        for option in schema.values()
        if option.is_built and not option.tip.strip()
    ]
    assert bare == []


def _edge_tips():
    from daubed.tools.eraser import ERASER_EDGE_TIP
    from daubed.tools.paint_options import EDGE_TIP

    return {
        "brush": EDGE_TIP,
        "effect_brush": EDGE_TIP,
        "eraser": ERASER_EDGE_TIP,
        "line": EDGE_TIP,
    }


def test_every_edge_option_comes_from_the_one_builder():
    """Every tool offering Edge declares exactly what `paint_options.edge_option`
    builds, so Smooth and Stipple cannot drift apart in name or default."""
    from daubed.tools.paint_options import edge_option

    schemas = _builtin_schemas()
    tips = _edge_tips()
    assert {n for n, s in schemas.items() if "edge" in s} == set(tips)
    assert [n for n, tip in tips.items() if schemas[n]["edge"] != edge_option(tip=tip)] == []
