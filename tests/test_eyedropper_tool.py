"""The colour picker.

Short, because the tool is: the things worth pinning are that it hands back
whichever of the two value kinds the document can hold, that it edits nothing,
and that it reads a layer the write tools would refuse.
"""

from __future__ import annotations

import numpy as np
import pytest

from daubed.core.document import Document
from daubed.core.geometry import Size
from daubed.core.layer import Layer, PixelKind
from daubed.core.palette import Palette
from daubed.tools.base import MOD_SECONDARY, ToolContext
from daubed.tools.eyedropper import AFTER_PICK_PREVIOUS, AFTER_PICK_STAY, EyedropperTool

SIZE = Size(6, 4)
SAMPLE_INDEX = 5
SAMPLE_COLOR = (11, 222, 33, 128)


def make_palette() -> Palette:
    entries = np.zeros((8, 4), dtype=np.uint8)
    for i in range(8):
        entries[i] = (i * 17 + 3, 255 - i * 11, i * 5 + 1, 255)
    entries[0, 3] = 0
    return Palette(entries=entries, trns_length=8)


def make_indexed_doc() -> Document:
    pixels = np.full((SIZE.h, SIZE.w), 1, dtype=np.uint8)
    pixels[2, 3] = SAMPLE_INDEX
    return Document(
        size=SIZE,
        kind=PixelKind.INDEX8,
        layers=[Layer(pixels=pixels)],
        palette=make_palette(),
    )


def make_rgba_doc() -> Document:
    pixels = np.zeros((SIZE.h, SIZE.w, 4), dtype=np.uint8)
    pixels[2, 3] = SAMPLE_COLOR
    return Document(size=SIZE, kind=PixelKind.RGBA8, layers=[Layer(pixels=pixels)])


def context_for(doc: Document):
    """Records the values picked, dropping which slot each went to.

    The slot is `slotted_context_for`'s business below: most of this file is
    about *what* comes back, and threading a second list through every one of
    those would be noise around the thing being asserted.
    """
    picked: list[object] = []

    def pick(value, secondary=False):
        picked.append(value)

    ctx = ToolContext(document=doc, pick_value=pick)
    return ctx, picked


def slotted_context_for(doc: Document):
    """As above, but keeping the `(value, secondary)` pair."""
    picked: list[tuple[object, bool]] = []

    def pick(value, secondary=False):
        picked.append((value, secondary))

    ctx = ToolContext(document=doc, pick_value=pick)
    return ctx, picked


def test_an_indexed_document_yields_a_palette_index():
    doc = make_indexed_doc()
    ctx, picked = context_for(doc)
    EyedropperTool().on_press(ctx, 3, 2)
    assert picked == [SAMPLE_INDEX]


def test_the_picked_index_is_a_plain_int_not_a_numpy_scalar():
    """It travels straight into a Qt widget, and a numpy scalar there is the
    kind of thing that works until something calls isinstance on it."""
    doc = make_indexed_doc()
    ctx, picked = context_for(doc)
    EyedropperTool().on_press(ctx, 3, 2)
    assert type(picked[0]) is int


def test_a_truecolour_document_yields_an_rgba_quad():
    doc = make_rgba_doc()
    ctx, picked = context_for(doc)
    EyedropperTool().on_press(ctx, 3, 2)
    assert picked == [SAMPLE_COLOR]
    assert all(type(channel) is int for channel in picked[0])


def test_alpha_is_carried_through_rather_than_dropped():
    """A half-transparent pixel picks as half-transparent. Dropping alpha would
    make the picked colour paint differently from the pixel it came from."""
    doc = make_rgba_doc()
    ctx, picked = context_for(doc)
    EyedropperTool().on_press(ctx, 3, 2)
    assert picked[0][3] == 128


def test_dragging_keeps_picking():
    doc = make_indexed_doc()
    ctx, picked = context_for(doc)
    tool = EyedropperTool()
    tool.on_press(ctx, 0, 0)
    tool.on_move(ctx, 3, 2)
    assert picked == [1, SAMPLE_INDEX]


def switching_context_for(doc: Document):
    """`context_for`, also counting requests to switch back."""
    ctx, picked = context_for(doc)
    requests: list[None] = []
    ctx.return_to_previous_tool = lambda: requests.append(None)
    return ctx, picked, requests


def test_after_picking_defaults_to_do_not_switch():
    option = EyedropperTool().find_option("after_pick")
    assert option.label == "After picking"
    assert option.choices == (
        (AFTER_PICK_STAY, "Do not switch"),
        (AFTER_PICK_PREVIOUS, "Switch to previous tool"),
    )
    assert option.default == AFTER_PICK_STAY
    assert EyedropperTool().option("after_pick") == AFTER_PICK_STAY


def test_at_the_default_a_pick_asks_for_no_switch():
    ctx, picked, requests = switching_context_for(make_indexed_doc())
    tool = EyedropperTool()
    tool.on_press(ctx, 3, 2)
    tool.on_release(ctx, 3, 2)
    assert picked == [SAMPLE_INDEX]
    assert requests == []


# Control: `on_release` asking unconditionally reddens the default test above;
# asking from `on_press` or `on_move` instead reddens this one.
def test_switching_back_is_asked_once_on_release_not_during_the_drag():
    ctx, picked, requests = switching_context_for(make_indexed_doc())
    tool = EyedropperTool()
    tool.set_option("after_pick", AFTER_PICK_PREVIOUS)
    tool.on_press(ctx, 0, 0)
    tool.on_move(ctx, 3, 2)
    assert picked == [1, SAMPLE_INDEX]
    assert requests == []
    tool.on_release(ctx, 3, 2)
    assert requests == [None]
    # The next gesture asks afresh.
    tool.on_press(ctx, 3, 2)
    tool.on_release(ctx, 3, 2)
    assert requests == [None, None]


def test_a_gesture_that_picked_nothing_asks_for_no_switch():
    """A press and release in the overscroll margin picks nothing, so there
    is no completed pick to leave the Picker after; a cancelled drag neither."""
    ctx, picked, requests = switching_context_for(make_indexed_doc())
    tool = EyedropperTool()
    tool.set_option("after_pick", AFTER_PICK_PREVIOUS)
    tool.on_press(ctx, -1, 2)
    tool.on_release(ctx, -1, 2)
    assert picked == [] and requests == []

    tool.on_press(ctx, 3, 2)
    tool.on_cancel(ctx)
    tool.on_release(ctx, 3, 2)
    assert picked == [SAMPLE_INDEX] and requests == []


def test_a_drag_that_ends_off_the_image_still_switches_after_its_pick():
    ctx, _picked, requests = switching_context_for(make_indexed_doc())
    tool = EyedropperTool()
    tool.set_option("after_pick", AFTER_PICK_PREVIOUS)
    tool.on_press(ctx, 3, 2)
    tool.on_move(ctx, -4, 2)
    tool.on_release(ctx, -4, 2)
    assert requests == [None]


def test_only_a_change_from_the_default_is_stored():
    from daubed.tools.defaults import prune_to_overrides

    assert prune_to_overrides({"eyedropper": {"after_pick": AFTER_PICK_STAY}}) == {}
    assert prune_to_overrides({"eyedropper": {"after_pick": AFTER_PICK_PREVIOUS}}) == {
        "eyedropper": {"after_pick": AFTER_PICK_PREVIOUS}
    }


def test_picking_edits_nothing_and_records_nothing():
    """The reason there is no command for this: it is not a document edit."""
    doc = make_indexed_doc()
    before = doc.layers[0].pixels.copy()
    revision = doc.layers[0].revision
    ctx, _ = context_for(doc)

    EyedropperTool().on_press(ctx, 3, 2)

    np.testing.assert_array_equal(doc.layers[0].pixels, before)
    assert doc.layers[0].revision == revision
    assert not doc.history.can_undo


@pytest.mark.parametrize("field, value", [("locked", True), ("visible", False)])
def test_neither_lock_nor_hiding_refuses_a_read(field, value):
    """Both guard writes: the pencil refuses on either. A reference layer
    locked precisely so colours can be picked off it is the ordinary case, not
    an edge one."""
    doc = make_indexed_doc()
    setattr(doc.layers[0], field, value)
    ctx, picked = context_for(doc)

    EyedropperTool().on_press(ctx, 3, 2)
    assert picked == [SAMPLE_INDEX]


def test_a_press_in_the_overscroll_margin_picks_nothing():
    doc = make_indexed_doc()
    ctx, picked = context_for(doc)
    tool = EyedropperTool()
    tool.on_press(ctx, -1, 2)
    tool.on_press(ctx, 3, SIZE.h)
    assert picked == []


#: Indexed ring fixture: transparent at 5 rather than 0, so a pick that read
#: a zero-filled blank instead of the wrapped pixel cannot pass by accident.
RING_TRANSPARENT = 5
RING_EDGE_INDEX = 3
RING_EDGE_COLOR = (44, 55, 66, 77)


def make_ring_indexed_doc() -> Document:
    entries = make_palette().entries.copy()
    entries[:, 3] = 255
    entries[RING_TRANSPARENT, 3] = 0
    pixels = np.full((SIZE.h, SIZE.w), RING_TRANSPARENT, dtype=np.uint8)
    pixels[2, SIZE.w - 1] = RING_EDGE_INDEX
    pixels[2, 0] = 1
    return Document(
        size=SIZE,
        kind=PixelKind.INDEX8,
        layers=[Layer(pixels=pixels)],
        palette=Palette(entries=entries, trns_length=8),
    )


def make_ring_rgba_doc() -> Document:
    pixels = np.zeros((SIZE.h, SIZE.w, 4), dtype=np.uint8)
    pixels[2, SIZE.w - 1] = RING_EDGE_COLOR
    pixels[2, 0] = (1, 2, 3, 255)
    return Document(size=SIZE, kind=PixelKind.RGBA8, layers=[Layer(pixels=pixels)])


@pytest.mark.parametrize(
    "make_doc, expected",
    [(make_ring_indexed_doc, RING_EDGE_INDEX), (make_ring_rgba_doc, RING_EDGE_COLOR)],
)
def test_a_press_on_a_tile_copy_picks_the_pixel_shown_there(make_doc, expected):
    """One pixel left of the image is the left-hand copy's last column, so it
    picks `(w - 1, 2)`: the pixel drawn under the pointer, the same one the
    cursor readout names there."""
    doc = make_doc()
    if doc.kind is PixelKind.INDEX8:
        assert doc.palette.transparent_index == RING_TRANSPARENT, "the premise"
    ctx, picked = context_for(doc)
    ctx.ring_axes = (True, True)
    EyedropperTool().on_press(ctx, -1, 2)
    assert picked == [expected]


def test_past_the_ring_of_tile_copies_a_press_still_picks_nothing():
    ctx, picked = context_for(make_ring_indexed_doc())
    ctx.ring_axes = (True, True)
    tool = EyedropperTool()
    tool.on_press(ctx, -SIZE.w - 1, 2)
    tool.on_press(ctx, 3, 2 * SIZE.h)
    assert picked == []


def test_a_one_axis_ring_picks_beside_the_image_and_nothing_above_it():
    """A Horizontal ring has copies left and right only, so a press above
    the image is off every copy and picks nothing."""
    ctx, picked = context_for(make_ring_indexed_doc())
    ctx.ring_axes = (True, False)
    tool = EyedropperTool()
    tool.on_press(ctx, 3, -1)
    assert picked == []
    tool.on_press(ctx, -1, 2)
    assert picked == [RING_EDGE_INDEX]


@pytest.mark.parametrize(
    "make_doc, expected",
    [(make_indexed_doc, SAMPLE_INDEX), (make_rgba_doc, SAMPLE_COLOR)],
)
def test_the_secondary_button_picks_into_the_secondary_slot(make_doc, expected):
    """The mirror of what that button paints with. Both document kinds,
    because the slot and the value kind are independent questions and covering
    one is covering half."""
    ctx, picked = slotted_context_for(make_doc())
    EyedropperTool().on_press(ctx, 3, 2, MOD_SECONDARY)
    assert picked == [(expected, True)]


@pytest.mark.parametrize("make_doc", [make_indexed_doc, make_rgba_doc])
def test_the_primary_button_still_picks_into_the_primary_slot(make_doc):
    ctx, picked = slotted_context_for(make_doc())
    EyedropperTool().on_press(ctx, 3, 2)
    assert [slot for _value, slot in picked] == [False]


def test_a_secondary_drag_keeps_picking_into_the_secondary_slot():
    """The flag has to survive the moves, not only the press: a move event
    reports the buttons held rather than the one that opened the stroke, so a
    tool that re-derived it would flip slot halfway through a drag."""
    ctx, picked = slotted_context_for(make_indexed_doc())
    tool = EyedropperTool()
    tool.on_press(ctx, 0, 0, MOD_SECONDARY)
    tool.on_move(ctx, 3, 2, MOD_SECONDARY)
    assert picked == [(1, True), (SAMPLE_INDEX, True)]


def test_the_footprint_is_the_one_pixel_a_press_samples():
    """What the canvas outlines at the pointer, as it does a Pencil's dab."""
    ctx, _ = context_for(make_indexed_doc())
    mask = EyedropperTool().footprint(ctx)
    assert mask.dtype == bool
    assert mask.shape == (1, 1) and mask.all()


def test_the_active_layer_is_what_is_sampled_not_the_one_below():
    """Picking then drawing has to round-trip, and the pencil writes into the
    active layer."""
    doc = make_indexed_doc()
    top = Layer(pixels=np.full((SIZE.h, SIZE.w), 6, dtype=np.uint8), name="top")
    doc.add_layer(top)
    ctx, picked = context_for(doc)

    EyedropperTool().on_press(ctx, 3, 2)
    assert picked == [6]
