"""The sprite-offset crosshair.

Qt-free like the tool. Two things are worth guarding hardest and neither is
visible in a running window: that the offset is **never clamped** to the image,
because a negative `grAb` offset is how a tall sprite is hung and clamping one
silently rewrites real asset data; and that a drag reaches the document exactly
once, at the release, rather than per mouse-move.
"""

from __future__ import annotations

import numpy as np

from daubed.core.document import Document
from daubed.core.geometry import Point, Size
from daubed.core.layer import Layer, PixelKind
from daubed.core.palette import Palette
from daubed.tools.base import ToolContext
from daubed.tools.offsets import GRAB_RADIUS_PX, OffsetsTool

SIZE = Size(16, 16)


def make_doc(offsets: Point | None = None) -> Document:
    entries = np.zeros((4, 4), dtype=np.uint8)
    entries[:, 3] = 255
    entries[0, 3] = 0
    return Document(
        size=SIZE,
        kind=PixelKind.INDEX8,
        layers=[Layer(pixels=np.zeros((SIZE.h, SIZE.w), dtype=np.uint8))],
        palette=Palette(entries=entries, trns_length=4),
        offsets=offsets,
    )


class Recorder:
    def __init__(self) -> None:
        self.shown: list[object] = []

    def __call__(self, value) -> None:
        self.shown.append(value)

    @property
    def last(self):
        return self.shown[-1] if self.shown else None


def context_for(doc: Document, scale: float = 1.0):
    preview = Recorder()
    return ToolContext(document=doc, show_offset_preview=preview, scale=scale), preview


def drag(tool, ctx, start, end) -> None:
    tool.on_press(ctx, *start)
    tool.on_move(ctx, *end)
    tool.on_release(ctx, *end)


# ----------------------------------------------------------------------
# Placing and dragging
# ----------------------------------------------------------------------


def test_a_drag_sets_the_offset_and_records_one_step():
    doc = make_doc(Point(4, 4))
    tool = OffsetsTool()
    ctx, _ = context_for(doc)

    drag(tool, ctx, (4, 4), (9, 11))

    assert doc.offsets == Point(9, 11)
    assert len(doc.history.undo_items()) == 1
    assert doc.history.undo_description == "Set Offsets"


def test_the_document_is_written_once_at_the_release_not_per_move():
    """A recorded item per mouse-move would put a hundred undo steps behind
    one drag, the same argument the rubber band's preview callback makes."""
    doc = make_doc(Point(4, 4))
    tool = OffsetsTool()
    ctx, preview = context_for(doc)

    tool.on_press(ctx, 4, 4)
    for x in range(5, 10):
        tool.on_move(ctx, x, x)
        assert doc.offsets == Point(4, 4), "still untouched mid-drag"
    tool.on_release(ctx, 9, 9)

    assert doc.offsets == Point(9, 9)
    assert len(doc.history.undo_items()) == 1
    assert len(preview.shown) == 7, "every move previewed, plus press and clear"


def test_undo_puts_the_old_offset_back():
    doc = make_doc(Point(4, 4))
    tool = OffsetsTool()
    ctx, _ = context_for(doc)
    drag(tool, ctx, (4, 4), (9, 11))

    doc.history.undo(doc)

    assert doc.offsets == Point(4, 4)


def test_a_file_that_carried_no_offset_comes_back_to_carrying_none():
    """`None` and `(0, 0)` are different states: the save path writes a chunk
    for the second and none for the first, so an undo must restore the
    absence rather than an origin."""
    doc = make_doc(None)
    tool = OffsetsTool()
    ctx, _ = context_for(doc)
    drag(tool, ctx, (0, 0), (3, 3))
    assert doc.offsets == Point(3, 3)

    doc.history.undo(doc)

    assert doc.offsets is None


def test_a_press_away_from_the_handle_places_the_offset_there():
    doc = make_doc(Point(1, 1))
    tool = OffsetsTool()
    ctx, _ = context_for(doc)

    tool.on_press(ctx, 12, 12)
    tool.on_release(ctx, 12, 12)

    assert doc.offsets == Point(12, 12)


def test_a_press_on_the_handle_picks_it_up_without_moving_it():
    doc = make_doc(Point(6, 6))
    tool = OffsetsTool()
    ctx, preview = context_for(doc)

    tool.on_press(ctx, 7, 7)  # within the grab radius at 1:1

    assert preview.last == Point(6, 6), "grabbed, not jumped to the pointer"


def test_grabbing_the_handle_and_letting_go_records_nothing():
    doc = make_doc(Point(6, 6))
    tool = OffsetsTool()
    ctx, _ = context_for(doc)

    tool.on_press(ctx, 6, 6)
    tool.on_release(ctx, 6, 6)

    assert not doc.history.can_undo, "an undo step that does nothing is worse than none"


def test_grabbing_the_default_handle_does_not_add_an_offset_to_a_file_without_one():
    """**"No `grAb` chunk" and "an offset of (0, 0)" are different states**,
    and the save path writes a chunk for the second and none for the first. On
    a file carrying neither, the crosshair is displayed at the origin as a
    default, so a click that merely lands on it must not turn a look into an
    edit. `set_offsets` alone cannot catch this: absent to (0, 0) is a real
    change by its reckoning.
    """
    doc = make_doc(None)
    tool = OffsetsTool()
    ctx, _ = context_for(doc)

    tool.on_press(ctx, 0, 0)
    tool.on_release(ctx, 0, 0)

    assert doc.offsets is None
    assert not doc.history.can_undo


def test_a_click_away_from_the_handle_still_places_one():
    """The other half of the same branch: placing is the unambiguous "put it
    there" gesture the tool exists for, so it is not suppressed."""
    doc = make_doc(None)
    tool = OffsetsTool()
    ctx, _ = context_for(doc)

    tool.on_press(ctx, 11, 12)
    tool.on_release(ctx, 11, 12)

    assert doc.offsets == Point(11, 12)


# ----------------------------------------------------------------------
# The two things a running window would not show
# ----------------------------------------------------------------------


def test_a_negative_offset_is_kept_exactly_rather_than_clamped():
    """**The defect this tool was most likely to ship with.** A sprite whose
    origin sits above and left of its own bitmap is how tall things are hung,
    and the generated hard-case test set (`tests/hard_cases.py`) carries such
    files deliberately."""
    doc = make_doc(Point(0, 0))
    tool = OffsetsTool()
    ctx, _ = context_for(doc)

    drag(tool, ctx, (0, 0), (-14, -30))

    assert doc.offsets == Point(-14, -30)


def test_an_offset_past_the_far_edge_is_kept_too():
    doc = make_doc(Point(0, 0))
    tool = OffsetsTool()
    ctx, _ = context_for(doc)

    drag(tool, ctx, (0, 0), (100, 60))

    assert doc.offsets == Point(100, 60)


def test_the_grab_radius_shrinks_in_image_pixels_as_the_view_zooms_in():
    """The handle stays the same size *on screen*, which is the whole reason
    `scale` was added to the tool protocol: at 1:1 a press eight pixels away
    grabs it, and at 8x the same press is eight screen pixels times eight and
    misses."""
    doc = make_doc(Point(8, 8))
    reach = int(GRAB_RADIUS_PX)

    at_1to1, preview_1 = context_for(doc, scale=1.0)
    OffsetsTool().on_press(at_1to1, 8 + reach, 8)
    assert preview_1.last == Point(8, 8), "grabbed"

    zoomed_in, preview_8 = context_for(doc, scale=8.0)
    OffsetsTool().on_press(zoomed_in, 8 + reach, 8)
    assert preview_8.last == Point(8 + reach, 8), "placed, not grabbed"


def test_a_cancel_leaves_the_document_untouched():
    doc = make_doc(Point(4, 4))
    tool = OffsetsTool()
    ctx, preview = context_for(doc)

    tool.on_press(ctx, 4, 4)
    tool.on_move(ctx, 11, 11)
    tool.on_cancel(ctx)

    assert doc.offsets == Point(4, 4)
    assert not doc.history.can_undo
    assert preview.last is None


def test_the_crosshair_of_a_document_with_no_offset_sits_at_the_origin():
    assert OffsetsTool.current(make_doc(None)) == Point(0, 0)
    assert OffsetsTool.current(make_doc(Point(-3, 9))) == Point(-3, 9)


def test_the_tool_is_never_live():
    """It writes one scalar on release and holds nothing afterwards, so no
    commit path has anything to land, unlike Move."""
    doc = make_doc(Point(4, 4))
    tool = OffsetsTool()
    ctx, _ = context_for(doc)

    tool.on_press(ctx, 4, 4)
    assert tool.is_live is False
    tool.on_release(ctx, 6, 6)
    assert tool.is_live is False
