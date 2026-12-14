"""The Text tool: type wording at a click, render and place it live, commit
as one `PixelDiffItem`.

Typed through `on_text_edit` with the `TextEdit` values the canvas would
send: `tools/` is Qt-free, so no key event appears here. Every render uses
the default family (`""`, `BUILTIN_FACE`, Pillow's own embedded font), so
nothing here depends on what is installed on the machine running the suite.
"""

from __future__ import annotations

import itertools

import numpy as np
import pytest
from stroke_fixtures import make_selection

from daubed.core import geometry, text_render
from daubed.core.document import Document
from daubed.core.geometry import NO_SYMMETRY, Point, Rect, Size, Symmetry
from daubed.core.history.pixel_diff import PixelDiffItem
from daubed.core.layer import BlendMode, Layer, PixelKind
from daubed.core.palette import Palette
from daubed.core.selection import Selection
from daubed.core.stamp import composite_blend, composite_over, stipple_mask
from daubed.tools import text_edit
from daubed.tools.base import MOD_SHIFT, OptionState, ToolContext
from daubed.tools.frame import HANDLE_RADIUS_PX
from daubed.tools.text import (
    BOX_CURSOR,
    FLOATING_HINT,
    FRAME_PAD_PX,
    TEXT_CURSOR,
    TRANSPARENT_HINT,
    TRANSPARENT_NO_INK_HINT,
    TRANSPARENT_NO_INK_TYPING_HINT,
    TRANSPARENT_TYPING_HINT,
    TYPING_HINT,
    TextTool,
)
from daubed.tools.text_edit import TextEdit
from tests.test_tools import (
    changed_cells,
    fold_torus,
    make_plain_doc,
    make_symmetric_doc,
    make_tiled_doc,
    mirror_faults,
    mirrored_footprint,
    near_half,
    shown_footprint,
)

SIZE = Size(80, 60)

PAINT_INDEX = 7
BACKGROUND_INDEX = 1
TRANSPARENT_INDEX = 5

PAINT_COLOR = (12, 200, 90, 255)
BACKGROUND_COLOR = (200, 30, 30, 255)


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


class Recorder:
    def __init__(self) -> None:
        self.calls: list[tuple[Rect, Layer | None]] = []

    def __call__(self, rect, layer=None) -> None:
        self.calls.append((rect, layer))


class PreviewRecorder:
    def __init__(self) -> None:
        self.pushes: list = []

    def __call__(self, block) -> None:
        self.pushes.append(block)

    @property
    def last(self):
        return self.pushes[-1] if self.pushes else None


class TypingRecorder:
    """What typing raises besides the block: the caret, the move handle, and
    text handed to the clipboard, each push in order."""

    def __init__(self) -> None:
        self.carets: list = []
        self.handles: list = []
        self.copied: list[str] = []

    @property
    def caret(self):
        return self.carets[-1] if self.carets else None

    @property
    def handle(self):
        """The move handle's point, or None while none is shown: placed text
        raises the frame's four corners alone, typed text leads them with it."""
        last = self.handles[-1] if self.handles else None
        return None if last is None or len(last.points) != 5 else last.points[0]


def context_for(doc: Document):
    recorder = Recorder()
    preview = PreviewRecorder()
    typing = TypingRecorder()
    ctx = ToolContext(
        document=doc,
        invalidate=recorder,
        palette_index=PAINT_INDEX,
        primary_color=PAINT_COLOR,
        show_floating_preview=preview,
        show_text_caret=typing.carets.append,
        show_handles=typing.handles.append,
        copy_text=typing.copied.append,
    )
    return ctx, recorder, preview, typing


def paint_value(doc: Document):
    return PAINT_INDEX if doc.kind is PixelKind.INDEX8 else PAINT_COLOR


def cells_holding(doc: Document, value) -> np.ndarray:
    pixels = doc.layers[0].pixels
    if doc.kind is PixelKind.INDEX8:
        return pixels == value
    return (pixels == np.array(value, dtype=np.uint8)).all(axis=2)


def type_text(tool: TextTool, ctx: ToolContext, text: str) -> None:
    """One insert per character, as typed keys arrive."""
    for character in text:
        assert tool.on_text_edit(ctx, TextEdit(text_edit.INSERT, text=character)) is True


def edit(tool: TextTool, ctx: ToolContext, kind: str, **fields) -> bool:
    return tool.on_text_edit(ctx, TextEdit(kind, **fields))


def place(tool: TextTool, ctx: ToolContext, x: int, y: int, text: str = "Hi") -> None:
    """Press, then the wording in one edit, as a paste arrives: the whole
    placement gesture short of a commit, left typing. One render, so a test
    counting renders counts the ones it caused; `type_text` goes key by key."""
    tool.on_press(ctx, x, y)
    if text:
        assert edit(tool, ctx, text_edit.INSERT, text=text) is True


def placed(tool: TextTool, ctx: ToolContext, x: int, y: int, text: str = "Hi") -> None:
    """`place`, then the first Escape: the text floats placed, not typing."""
    place(tool, ctx, x, y, text)
    assert tool.stop_typing(ctx) is True


# ----------------------------------------------------------------------
# Typing at the click
# ----------------------------------------------------------------------


def test_a_press_starts_an_empty_placement_that_types_with_a_caret_at_the_click():
    """Nothing renders before the first key, and the caret is the font's
    ascent plus descent high at the click."""
    doc = make_indexed_doc()
    ctx, _, preview, typing = context_for(doc)
    tool = TextTool()

    tool.on_press(ctx, 10, 12)

    assert tool.wants_text_input is True
    assert (tool.is_live, tool.is_awaiting_input) == (False, True)
    assert preview.last is None
    ascent, descent = text_render._metrics(text_render._load_font(text_render.BUILTIN_FACE, 16))
    caret = typing.caret
    assert (caret.x, caret.top, caret.height, caret.selection) == (10, 12, ascent + descent, ())
    assert typing.handle is not None


@pytest.mark.parametrize(
    "keys, live",
    [("", False), ("  \n ", False), ("a", True), (" a ", True), ("abc" + "\b" * 3, False)],
    ids=["empty", "whitespace", "typed", "padded", "all deleted"],
)
def test_liveness_is_a_visible_character_typed(keys, live):
    """Whitespace inks nothing, so it is not landable: Finish stays grey and
    the focus loss that liveness decides leaves the placement alone."""
    doc = make_indexed_doc()
    ctx, _, _, _ = context_for(doc)
    tool = TextTool()
    tool.on_press(ctx, 10, 10)
    for key in keys:
        if key == "\b":
            assert edit(tool, ctx, text_edit.BACKSPACE) is True
        else:
            type_text(tool, ctx, key)

    assert (tool.is_live, tool.is_awaiting_input) == (live, not live)
    assert tool.wants_text_input is True


def test_typing_key_by_key_renders_what_one_render_of_the_wording_does():
    doc = make_indexed_doc()
    ctx, _, preview, _ = context_for(doc)
    tool = TextTool()
    place(tool, ctx, 10, 10, text="Hello")

    once, _, once_preview, _ = context_for(make_indexed_doc())
    other = TextTool()
    other.on_press(once, 10, 10)
    edit(other, once, text_edit.INSERT, text="Hello")

    assert preview.last.origin == once_preview.last.origin
    np.testing.assert_array_equal(preview.last.mask, once_preview.last.mask)


def test_styled_text_restyles_on_every_key():
    """An outline rings each key as it arrives, ending where one styled
    render of the whole wording does."""
    shown = []
    for keys in (["H", "i"], ["Hi"]):
        ctx, _, preview, _ = context_for(make_rgba_doc())
        tool = TextTool()
        tool.set_option("outline", True)
        tool.on_press(ctx, 10, 10)
        for key in keys:
            edit(tool, ctx, text_edit.INSERT, text=key)
            shown.append(preview.last)
    one_key, two_keys, once = shown

    assert one_key.rect.w < two_keys.rect.w
    assert two_keys.rect == once.rect
    np.testing.assert_array_equal(two_keys.pixels, once.pixels)
    outlined = (two_keys.pixels[..., :3] == (255, 255, 255)).all(axis=2) & two_keys.mask
    assert outlined.any(), "the ring is the secondary colour"


def test_return_types_a_second_line():
    doc = make_rgba_doc()
    ctx, _, preview, _ = context_for(doc)
    tool = TextTool()
    tool.set_option("size", 12)

    place(tool, ctx, 5, 5, text="Hi\nYo")

    inked = preview.last.mask.any(axis=1)
    bands = int(inked[0]) + int(np.count_nonzero(inked[1:] & ~inked[:-1]))
    assert bands == 2, inked.astype(int).tolist()
    assert tool.is_live and tool.wants_text_input


def test_the_caret_follows_the_typing_and_sits_at_the_inks_right():
    doc = make_indexed_doc()
    ctx, _, preview, typing = context_for(doc)
    tool = TextTool()
    place(tool, ctx, 10, 10, text="Hi")

    block = preview.last
    right = block.origin.x + int(np.nonzero(block.mask.any(axis=0))[0].max()) + 1
    assert abs(typing.caret.x - right) <= 2
    edit(tool, ctx, text_edit.MOVE, unit=text_edit.DOCUMENT, direction=-1)
    assert typing.caret.x == 10


def test_awaiting_input_spans_an_empty_placement_and_ends_on_every_way_out():
    """The canvas's focus loss leaves the tool alone over exactly this span,
    so it must open at the press and close on every way out of it."""
    doc = make_indexed_doc()
    ctx, _, _, _ = context_for(doc)
    tool = TextTool()
    assert tool.is_awaiting_input is False

    tool.on_press(ctx, 10, 10)
    assert tool.is_awaiting_input is True
    type_text(tool, ctx, "Hi")
    assert (tool.is_awaiting_input, tool.is_live) == (False, True)
    tool.commit(ctx)
    assert tool.is_awaiting_input is False

    tool.on_press(ctx, 10, 10)
    tool.on_cancel(ctx)
    assert tool.is_awaiting_input is False
    tool.on_press(ctx, 10, 10)
    tool.commit(ctx)
    assert (tool.is_awaiting_input, tool.wants_text_input) == (False, False)


def test_typing_makes_the_tool_live_and_pushes_a_preview():
    doc = make_indexed_doc()
    ctx, _, preview, _ = context_for(doc)
    tool = TextTool()

    place(tool, ctx, 10, 10)

    assert tool.is_live is True
    assert preview.last is not None


def test_the_indexed_preview_carries_the_palette():
    doc = make_indexed_doc()
    ctx, _, preview, _ = context_for(doc)
    tool = TextTool()

    place(tool, ctx, 10, 10)

    assert preview.last.palette is doc.palette
    assert preview.last.pixels.dtype == np.uint8
    assert preview.last.pixels.ndim == 2


@pytest.mark.parametrize("ending", ["commit", "cancel"])
def test_a_fresh_placement_starts_empty_whatever_the_last_one_held(ending):
    """No prefill: on the canvas it would paint old wording at every click."""
    doc = make_indexed_doc()
    ctx, _, preview, _ = context_for(doc)
    tool = TextTool()
    place(tool, ctx, 10, 10, text="Hello")
    getattr(tool, "commit" if ending == "commit" else "on_cancel")(ctx)

    tool.on_press(ctx, 40, 40)

    assert tool._text == ""
    assert preview.last is None
    assert tool.is_awaiting_input is True


def test_cancelling_an_empty_placement_leaves_no_anchor_behind():
    doc = make_indexed_doc()
    ctx, _, preview, typing = context_for(doc)
    tool = TextTool()

    tool.on_press(ctx, 10, 10)
    tool.on_cancel(ctx)

    assert tool.is_live is False
    assert tool.wants_text_input is False
    assert preview.last is None
    assert (typing.caret, typing.handle) == (None, None)
    # A press right where it was must start fresh, not be misread as a
    # press inside a placement that is no longer there.
    tool.on_press(ctx, 10, 10)
    assert tool.is_awaiting_input is True
    assert not doc.history.can_undo


def test_keys_are_not_the_tools_while_not_typing():
    doc = make_indexed_doc()
    ctx, _, _, _ = context_for(doc)
    tool = TextTool()

    assert edit(tool, ctx, text_edit.INSERT, text="a") is False
    placed(tool, ctx, 10, 10, text="Hi")
    assert edit(tool, ctx, text_edit.INSERT, text="a") is False
    assert tool._text == "Hi"


# ----------------------------------------------------------------------
# Escape: stop typing, then discard
# ----------------------------------------------------------------------


def test_stop_typing_keeps_typed_text_live_and_takes_the_caret_and_move_handle_down():
    """The frame stays, its four corners and edges, without the move handle."""
    doc = make_indexed_doc()
    ctx, _, preview, typing = context_for(doc)
    tool = TextTool()
    place(tool, ctx, 10, 10, text="Hi")
    shown = preview.last

    assert tool.stop_typing(ctx) is True

    assert (tool.is_live, tool.wants_text_input) == (True, False)
    assert typing.caret is None
    frame = typing.handles[-1]
    assert (len(frame.points), len(frame.leashes)) == (4, 4)
    assert preview.last is shown
    tool.on_cancel(ctx)
    assert preview.last is None and not doc.history.can_undo


@pytest.mark.parametrize("keys", ["", "  "], ids=["empty", "whitespace"])
def test_stop_typing_declines_with_nothing_visible_typed(keys):
    """So the same Escape cancels outright: one Escape ends an empty placement."""
    doc = make_indexed_doc()
    ctx, _, _, _ = context_for(doc)
    tool = TextTool()
    place(tool, ctx, 10, 10, text=keys)

    assert tool.stop_typing(ctx) is False
    assert tool.wants_text_input is True


# ----------------------------------------------------------------------
# The caret, the selection and the move handle while typing
# ----------------------------------------------------------------------


def _caret_press(tool, ctx, x, y, modifiers=0):
    tool.on_press(ctx, x, y, modifiers)
    tool.on_release(ctx, x, y, modifiers)


def _centre(block):
    """An inked pixel near the middle."""
    inked = np.argwhere(block.mask)
    y, x = inked[len(inked) // 2]
    return block.origin.x + int(x), block.origin.y + int(y)


def _gap(block):
    """A pixel inside the block's rectangle that no glyph inks."""
    y, x = np.argwhere(~block.mask)[np.count_nonzero(~block.mask) // 2]
    return block.origin.x + int(x), block.origin.y + int(y)


def test_a_press_inside_the_text_while_typing_places_the_caret_and_lands_nothing():
    """Revert: drop the in-box branch from `on_press`; the press lands the
    text and starts a new placement."""
    doc = make_indexed_doc()
    ctx, _, preview, typing = context_for(doc)
    tool = TextTool()
    place(tool, ctx, 10, 10, text="Hello")
    x, y = _gap(preview.last)

    _caret_press(tool, ctx, 10, y)

    assert not doc.history.can_undo
    assert tool._text == "Hello" and tool.wants_text_input
    assert (tool._buffer.caret, typing.caret.x) == (0, 10)
    type_text(tool, ctx, ">")
    assert tool._text == ">Hello"


def test_a_press_outside_the_text_while_typing_lands_it_and_starts_afresh():
    doc = make_indexed_doc()
    ctx, _, _, _ = context_for(doc)
    tool = TextTool()
    place(tool, ctx, 10, 10, text="Hi")

    tool.on_press(ctx, 60, 50)

    assert doc.history.undo_description == "Text"
    assert tool._anchor == (60, 50)
    assert (tool._text, tool.wants_text_input) == ("", True)


def test_a_drag_selects_and_a_shift_press_extends():
    doc = make_indexed_doc()
    ctx, _, preview, typing = context_for(doc)
    tool = TextTool()
    place(tool, ctx, 10, 10, text="Hello")
    block = preview.last
    y = block.origin.y + block.mask.shape[0] // 2
    right = block.origin.x + block.mask.shape[1] - 1

    tool.on_press(ctx, 10, y)
    tool.on_move(ctx, right, y)
    tool.on_release(ctx, right, y)
    assert tool._buffer.selection() == (0, 5)
    assert len(typing.caret.selection) == 1

    _caret_press(tool, ctx, 10, y)
    assert tool._buffer.selection() is None
    _caret_press(tool, ctx, right, y, MOD_SHIFT)
    assert tool._buffer.selection() == (0, 5)
    type_text(tool, ctx, "J")
    assert tool._text == "J"


def test_the_move_handle_drags_the_text_while_typing():
    """Revert: drop the handle branch from `on_press`; the press on it lands
    the text instead."""
    doc = make_indexed_doc()
    ctx, _, preview, typing = context_for(doc)
    tool = TextTool()
    place(tool, ctx, 10, 10, text="Hi")
    first = preview.last.origin
    hx, hy = typing.handle
    caret = typing.caret
    block = preview.last
    assert hy < first.y, "above the text"
    assert first.x <= hx < first.x + block.mask.shape[1], "over its middle"

    tool.on_press(ctx, hx, hy)
    tool.on_move(ctx, hx + 5, hy + 3)
    tool.on_release(ctx, hx + 5, hy + 3)

    assert (preview.last.origin.x, preview.last.origin.y) == (first.x + 5, first.y + 3)
    assert typing.handle == (hx + 5, hy + 3)
    assert (typing.caret.x, typing.caret.top) == (caret.x + 5, caret.top + 3)
    assert tool._text == "Hi" and tool.wants_text_input
    assert not doc.history.can_undo


def test_the_handle_keeps_a_screen_distance_from_the_text_at_any_zoom():
    doc = make_indexed_doc()
    ctx, _, preview, typing = context_for(doc)
    tool = TextTool()
    place(tool, ctx, 30, 30, text="Hi")
    near = typing.handle

    ctx.scale = 8.0
    tool.on_hover(ctx, 0, 0)

    far = typing.handle
    assert far[1] > near[1], "closer in image pixels when zoomed in"
    assert abs(far[0] - near[0]) <= 1, "still over the middle"
    assert tool.cursor_at(ctx, *far) == "move"


def test_the_typing_box_shows_an_i_beam_and_outside_it_the_tool_cursor():
    doc = make_indexed_doc()
    ctx, _, preview, typing = context_for(doc)
    tool = TextTool()
    place(tool, ctx, 10, 10, text="Hi")
    block = preview.last
    inside = (block.origin.x + 1, block.origin.y + block.mask.shape[0] // 2)

    assert tool.cursor_at(ctx, *inside) == TEXT_CURSOR
    assert tool.cursor_at(ctx, *typing.handle) == "move", "the handle wins over the box"
    assert tool.cursor_at(ctx, doc.size.w - 1, doc.size.h - 1) is None


# ----------------------------------------------------------------------
# The frame round floating text
# ----------------------------------------------------------------------


def _frame_corners(handles):
    """The frame's four corners, whichever mode raised them: the move
    handle leads them while typing."""
    return handles.points[-4:]


def _pad(scale: float) -> int:
    return max(1, int(np.ceil(FRAME_PAD_PX / scale)))


@pytest.mark.parametrize("mode", ["typing", "placed"])
def test_the_frame_is_the_text_box_grown_by_a_screen_constant_pad(mode):
    """At two zooms, and a zoom alone re-raises it in either mode."""
    doc = make_indexed_doc()
    ctx, _, _, typing = context_for(doc)
    tool = TextTool()
    (place if mode == "typing" else placed)(tool, ctx, 30, 20, text="Hi")

    for scale in (1.0, 3.0):
        ctx.scale = scale
        tool.on_hover(ctx, 0, 0)
        box, pad = tool._text_box(), _pad(scale)
        left, top, right, bottom = box.x - pad, box.y - pad, box.right + pad, box.bottom + pad
        assert _frame_corners(typing.handles[-1]) == (
            (left, top),
            (right, top),
            (right, bottom),
            (left, bottom),
        ), scale


def test_typing_raises_five_points_and_five_leashes_and_placed_text_four_and_four():
    """The move handle and its stalk lead while typing; placed text has no
    move handle, since a press anywhere in its frame drags it."""
    doc = make_indexed_doc()
    ctx, _, _, typing = context_for(doc)
    tool = TextTool()
    place(tool, ctx, 30, 20, text="Hi")
    shown = typing.handles[-1]
    assert (len(shown.points), len(shown.leashes)) == (5, 5)
    handle, corners = shown.points[0], shown.points[1:]
    top = corners[0][1]
    assert shown.leashes[0] == (handle, (handle[0], top)), "the stalk ends on the top edge"
    assert corners[0][0] < handle[0] < corners[1][0]

    tool.stop_typing(ctx)
    shown = typing.handles[-1]
    assert (len(shown.points), len(shown.leashes)) == (4, 4)
    assert shown.points == corners


@pytest.mark.parametrize("mode", ["typing", "placed"])
def test_a_press_in_the_frames_pad_band_keeps_the_placement(mode):
    """The band between the text and its frame is inside, not away. Revert:
    drop the frame clause from `_inside`; the press lands the text."""
    doc = make_indexed_doc()
    ctx, _, _, typing = context_for(doc)
    tool = TextTool()
    (place if mode == "typing" else placed)(tool, ctx, 30, 20, text="Hello")
    box = tool._text_box()
    x, y = box.x - 2, box.y + box.h // 2
    assert not tool._hits_block(ctx, x, y), "off the block itself"

    tool.on_press(ctx, x, y)
    tool.on_release(ctx, x, y)

    assert not doc.history.can_undo
    assert tool._anchor == (30, 20) and tool._text == "Hello"
    assert tool.wants_text_input is (mode == "typing")
    if mode == "typing":
        assert tool._buffer.caret == 0
    assert tool.cursor_at(ctx, x, y) == (TEXT_CURSOR if mode == "typing" else "move")


@pytest.mark.parametrize("scale", [1.0, 2.0, 8.0])
def test_an_empty_placements_corners_and_handle_have_separate_grab_zones(scale):
    """An empty placement's box is a pixel wide, so the pad alone keeps the
    corners' screen-sized reaches apart."""
    doc = make_indexed_doc()
    ctx, _, _, typing = context_for(doc)
    ctx.scale = scale
    tool = TextTool()
    tool.on_press(ctx, 30, 20)

    points = typing.handles[-1].points
    reach = HANDLE_RADIUS_PX / scale
    for one, other in itertools.combinations(points, 2):
        apart = max(abs(one[0] - other[0]), abs(one[1] - other[1]))
        assert apart > 2 * reach, (one, other)


def test_a_double_click_while_typing_selects_the_word_under_it():
    doc = make_indexed_doc()
    ctx, _, preview, typing = context_for(doc)
    tool = TextTool()
    place(tool, ctx, 10, 10, text="ab cd")
    block = preview.last
    x = block.origin.x + block.mask.shape[1] - 2
    y = block.origin.y + block.mask.shape[0] // 2

    _caret_press(tool, ctx, x, y)
    assert tool.on_double_click(ctx, x, y) is True

    assert tool._buffer.selection() == (3, 5)
    assert typing.caret.selection


def test_a_double_click_in_a_gap_of_placed_text_types_into_it_without_landing_it():
    """The double-click's first press arrives as an ordinary press, so it must
    not read the gap as a click away. Revert: hit-test `block.covers` (the
    ink alone) instead of the rectangle."""
    doc = make_indexed_doc()
    before = doc.layers[0].pixels.copy()
    ctx, _, preview, typing = context_for(doc)
    tool = TextTool()
    placed(tool, ctx, 10, 10, text="Hello")
    x, y = _gap(preview.last)
    assert tool.cursor_at(ctx, x, y) == "move"

    tool.on_press(ctx, x, y)
    tool.on_release(ctx, x, y)
    assert tool.on_double_click(ctx, x, y) is True

    assert tool.wants_text_input is True and tool.is_live
    assert typing.caret is not None
    np.testing.assert_array_equal(doc.layers[0].pixels, before)


def test_a_double_click_on_placed_text_puts_the_caret_at_the_click():
    doc = make_indexed_doc()
    ctx, _, preview, typing = context_for(doc)
    tool = TextTool()
    placed(tool, ctx, 10, 10, text="Hello")
    block = preview.last

    assert tool.on_double_click(ctx, 10, block.origin.y + 2) is True

    assert tool._buffer.caret == 0 and typing.caret.x == 10
    type_text(tool, ctx, "O")
    assert tool._text == "OHello"


@pytest.mark.parametrize("how", ["off the block", "nothing up"])
def test_a_double_click_elsewhere_is_not_the_text_tools(how):
    doc = make_indexed_doc()
    ctx, _, _, _ = context_for(doc)
    tool = TextTool()
    if how == "off the block":
        placed(tool, ctx, 10, 10)

    assert tool.on_double_click(ctx, 70, 55) is False
    assert tool.wants_text_input is False


def test_copy_and_cut_hand_the_selection_to_the_clipboard_and_paste_is_one_step():
    doc = make_indexed_doc()
    ctx, _, _, typing = context_for(doc)
    tool = TextTool()
    place(tool, ctx, 10, 10, text="Hello")
    edit(tool, ctx, text_edit.MOVE, unit=text_edit.WORD, direction=-1, extend=True)

    assert edit(tool, ctx, text_edit.COPY) is True
    assert (typing.copied, tool._text) == (["Hello"], "Hello")
    assert edit(tool, ctx, text_edit.CUT) is True
    assert (typing.copied, tool._text) == (["Hello", "Hello"], "")
    type_text(tool, ctx, "> ")
    edit(tool, ctx, text_edit.INSERT, text="Hello\nthere", paste=True)
    assert tool._text == "> Hello\nthere"
    assert tool.undo_step(ctx) is True
    assert tool._text == "> "
    assert edit(tool, ctx, text_edit.COPY) is True
    assert typing.copied == ["Hello", "Hello"], "nothing selected copies nothing"


def test_up_and_down_move_between_laid_out_lines():
    doc = make_indexed_doc()
    ctx, _, _, _ = context_for(doc)
    tool = TextTool()
    place(tool, ctx, 10, 10, text="abcdef\nab")

    edit(tool, ctx, text_edit.MOVE, unit=text_edit.VERTICAL, direction=-1)
    assert tool._buffer.caret == 2
    edit(tool, ctx, text_edit.MOVE, unit=text_edit.VERTICAL, direction=1, extend=True)
    assert tool._buffer.selection() == (2, 9)


# ----------------------------------------------------------------------
# A set width: a corner drag wraps the words
# ----------------------------------------------------------------------

WORDS = "Hello there"


def _advance(text: str, size: int = 16) -> float:
    font = text_render._load_font(text_render.BUILTIN_FACE, size)
    return text_render._advance(font, text, 0)


#: Wide enough for "Hello", too narrow for "Hello there", at 16 px.
WRAP_WIDTH = int(np.ceil(_advance("Hello"))) + 2


def _drag(tool, ctx, start, end) -> None:
    tool.on_press(ctx, *start)
    tool.on_move(ctx, *end)
    tool.on_release(ctx, *end)


def _set_width(tool, ctx, typing, width: int, side: str = "right") -> None:
    """Drag a corner so the box is `width` wide, grabbing the corner itself."""
    box = tool._text_box()
    corners = _frame_corners(typing.handles[-1])
    if side == "right":
        cx, cy = corners[1]
        target = box.x + width + (cx - box.right)
    else:
        cx, cy = corners[0]
        target = box.right - width + (cx - box.x)
    _drag(tool, ctx, (cx, cy), (target, cy + 3))


def _ink_bands(block) -> int:
    inked = block.mask.any(axis=1)
    return int(inked[0]) + int(np.count_nonzero(inked[1:] & ~inked[:-1]))


def _boxed(kind: str = "indexed", text: str = WORDS):
    doc = DOC_MAKERS[kind]()
    ctx, recorder, preview, typing = context_for(doc)
    tool = TextTool()
    place(tool, ctx, 10, 10, text=text)
    _set_width(tool, ctx, typing, WRAP_WIDTH)
    return doc, ctx, preview, typing, tool


def test_dragging_the_right_corner_left_wraps_the_words_and_the_block_grows_a_line():
    doc = make_indexed_doc()
    ctx, _, preview, typing = context_for(doc)
    tool = TextTool()
    place(tool, ctx, 10, 10, text=WORDS)
    before = preview.last
    left = _frame_corners(typing.handles[-1])[0]
    assert _ink_bands(before) == 1

    _set_width(tool, ctx, typing, WRAP_WIDTH)

    after = preview.last
    assert _ink_bands(after) == 2
    assert after.mask.shape[0] > before.mask.shape[0]
    assert tool._text == WORDS, "the typed text is untouched"
    box = tool._text_box()
    assert (box.x, box.w) == (10, WRAP_WIDTH)
    corners = _frame_corners(typing.handles[-1])
    assert corners[0] == (left[0], corners[0][1]), "the left side stays put"
    assert corners[1][0] == box.right + _pad(1.0)
    assert not doc.history.can_undo, "a corner drag is not an edit"


def _ink_edges(block) -> tuple[int, int]:
    """The leftmost inked column and one past the rightmost, in image pixels."""
    ink = np.nonzero(block.mask.any(axis=0))[0]
    return block.origin.x + int(ink.min()), block.origin.x + int(ink.max()) + 1


@pytest.mark.parametrize("align", ["left", "centre", "right"])
def test_dragging_the_left_corner_pins_the_right_edge(align):
    doc = make_indexed_doc()
    ctx, _, preview, typing = context_for(doc)
    tool = TextTool()
    tool.set_option("align", align)
    place(tool, ctx, 40, 10, text=WORDS)
    right = tool._text_box().right

    _set_width(tool, ctx, typing, WRAP_WIDTH, side="left")

    box = tool._text_box()
    assert (box.right, box.w) == (right, WRAP_WIDTH)
    assert _ink_bands(preview.last) == 2
    ink_left, ink_right = _ink_edges(preview.last)
    assert ink_left >= box.x and ink_right <= box.right + 1, "inside the box"
    if align == "right":
        assert abs(ink_right - right) <= 1, "right-aligned lines end at the pinned edge"


def test_a_plain_click_on_a_corner_pins_no_width_and_lands_nothing():
    doc = make_indexed_doc()
    ctx, _, preview, typing = context_for(doc)
    tool = TextTool()
    place(tool, ctx, 10, 10, text=WORDS)
    corner = _frame_corners(typing.handles[-1])[1]
    assert tool.cursor_at(ctx, *corner) == BOX_CURSOR

    tool.on_press(ctx, *corner)
    tool.on_move(ctx, corner[0], corner[1] + 4)
    tool.on_release(ctx, corner[0], corner[1] + 4)

    assert tool._box is None and _ink_bands(preview.last) == 1
    assert not doc.history.can_undo and tool.wants_text_input


@pytest.mark.parametrize("kind", ["indexed", "rgba"])
def test_wrapped_text_lands_what_the_same_lines_broken_by_hand_land(kind):
    """Indexed on a palette whose transparent entry is 5, not 0. Revert:
    hand `_glyph` the typed text instead of `_display_text`; the commit lands
    one long line while the caret tests below stay green."""
    doc, ctx, _, _, tool = _boxed(kind)
    anchor = tool._anchor
    tool.commit(ctx)

    by_hand = DOC_MAKERS[kind]()
    hand_ctx, _, _, _ = context_for(by_hand)
    other = TextTool()
    place(other, hand_ctx, *anchor, text="Hello\nthere")
    other.commit(hand_ctx)

    assert doc.history.undo_description == "Text"
    np.testing.assert_array_equal(doc.layers[0].pixels, by_hand.layers[0].pixels)


def test_caret_indices_mean_the_same_characters_across_the_wrap():
    doc, ctx, preview, typing, tool = _boxed()
    assert (tool._text, tool._buffer.caret) == (WORDS, len(WORDS))
    # Read off the caret at the end, so this asks the layout and not the ink.
    second_line = typing.caret.top + 1
    assert second_line > 11

    _caret_press(tool, ctx, 10, second_line)

    assert tool._buffer.caret == WORDS.index("there")
    type_text(tool, ctx, ">")
    assert tool._text == "Hello >there"


def test_the_shown_caret_follows_the_typing_onto_the_wrapped_line():
    """Revert: measure `_show_caret`'s caret on the typed text; it stays on
    the first line, past the box's right edge."""
    doc, ctx, preview, typing, tool = _boxed()
    type_text(tool, ctx, "!")

    caret = typing.caret
    assert caret.top > 10, "on the second line"
    assert caret.x <= 10 + _advance("there!") + 1


def test_up_and_down_move_between_wrapped_lines():
    """Revert: resolve the vertical move on the typed text; Up from its only
    line goes to the start."""
    doc, ctx, _, _, tool = _boxed()

    edit(tool, ctx, text_edit.MOVE, unit=text_edit.VERTICAL, direction=-1)
    assert 1 <= tool._buffer.caret <= len("Hello")
    edit(tool, ctx, text_edit.MOVE, unit=text_edit.VERTICAL, direction=1)
    assert tool._buffer.caret > len("Hello ")


def test_home_and_end_stop_at_the_wrapped_lines_edges():
    doc, ctx, _, _, tool = _boxed()
    edit(tool, ctx, text_edit.MOVE, unit=text_edit.DOCUMENT, direction=-1)

    edit(tool, ctx, text_edit.MOVE, unit=text_edit.LINE, direction=1)
    assert tool._buffer.caret == len("Hello")
    edit(tool, ctx, text_edit.MOVE, unit=text_edit.CHAR, direction=1)
    edit(tool, ctx, text_edit.MOVE, unit=text_edit.CHAR, direction=1)
    edit(tool, ctx, text_edit.MOVE, unit=text_edit.LINE, direction=-1)
    assert tool._buffer.caret == len("Hello ")
    edit(tool, ctx, text_edit.MOVE, unit=text_edit.LINE, direction=1, extend=True)
    assert tool._buffer.selection() == (len("Hello "), len(WORDS))


@pytest.mark.parametrize("align", ["centre", "right"])
def test_an_align_change_keeps_the_box_still_and_lines_the_text_up_inside_it(align):
    doc, ctx, preview, typing, tool = _boxed()
    corners = _frame_corners(typing.handles[-1])
    left_aligned = preview.last.origin.x

    tool.set_option("align", align)
    tool.options_changed(ctx)

    assert _frame_corners(typing.handles[-1]) == corners
    assert preview.last.origin.x > left_aligned
    box = tool._text_box()
    ink_left, ink_right = _ink_edges(preview.last)
    assert ink_left >= box.x
    if align == "centre":
        # By the lines' advance, not the ink: "H" has a 2 px left bearing, "o" none.
        lines = tool._line_box()
        assert abs((lines.x - box.x) - (box.right - lines.right)) <= 1, "centred in the box"
    else:
        assert abs(ink_right - box.right) <= 1, "against the box's right edge"


def test_a_size_change_wraps_again_at_the_same_width():
    small = 6
    assert _advance(WORDS, small) <= WRAP_WIDTH, "the fixture fits at the small size"
    doc, ctx, preview, _, tool = _boxed()
    assert _ink_bands(preview.last) == 2

    tool.set_option("size", small)
    tool.options_changed(ctx)

    assert _ink_bands(preview.last) == 1
    assert tool._text_box().w == WRAP_WIDTH


def test_a_double_click_on_a_corner_gives_the_text_its_own_width_back():
    doc, ctx, preview, typing, tool = _boxed()
    corner = _frame_corners(typing.handles[-1])[2]

    tool.on_press(ctx, *corner)
    tool.on_release(ctx, *corner)
    assert tool.on_double_click(ctx, *corner) is True

    assert tool._box is None and _ink_bands(preview.last) == 1
    assert tool._text == WORDS and tool.wants_text_input


def test_moving_boxed_text_carries_its_box():
    doc, ctx, _, typing, tool = _boxed()
    corners = _frame_corners(typing.handles[-1])

    tool.nudge(ctx, 3, 2)
    hx, hy = typing.handle
    _drag(tool, ctx, (hx, hy), (hx + 4, hy))

    assert _frame_corners(typing.handles[-1]) == tuple((x + 7, y + 2) for x, y in corners)
    assert tool._text_box().w == WRAP_WIDTH


def test_redo_of_a_discarded_boxed_block_restores_its_width():
    """And lines it up in the box by the Align it comes back to, which may
    have changed while nothing was up to re-align. Revert: drop
    `_align_to_box` from `redo_step`; right-aligned ink lands left of the box."""
    doc, ctx, preview, _, tool = _boxed()
    box = tool._box
    tool.discard_for_step_back(ctx)
    assert tool._box is None
    tool.set_option("align", "right")
    tool.options_changed(ctx)

    assert tool.redo_step(ctx) is True

    assert tool._box == box and _ink_bands(preview.last) == 2
    shown = tool._text_box()
    ink_left, ink_right = _ink_edges(preview.last)
    assert ink_left >= shown.x and abs(ink_right - shown.right) <= 1


def test_a_new_placement_starts_with_its_own_width():
    """Landed by a press away. The press's own reset and `_reset`'s each
    clear the width, so this guards the pair; the Escape case below guards
    `_reset` alone."""
    doc, ctx, preview, _, tool = _boxed()

    tool.on_press(ctx, 65, 40)
    assert doc.history.undo_description == "Text"
    edit(tool, ctx, text_edit.INSERT, text=WORDS)

    assert tool._box is None and _ink_bands(preview.last) == 1


def test_a_placement_ended_by_escape_leaves_no_width_behind():
    """Revert: drop the box from `_reset`; the cancelled placement's width
    outlives it. Read off the tool itself, since the next press clears it
    again on its own."""
    doc, ctx, preview, _, tool = _boxed()

    tool.on_cancel(ctx)
    assert tool._box is None
    assert tool.redo_step(ctx) is False
    place(tool, ctx, 10, 10, text=WORDS)

    assert tool._box is None and _ink_bands(preview.last) == 1


@pytest.mark.parametrize(
    "style", [{"glow": True}, {"shadow": True, "shadow_x": -3}], ids=["glow", "left shadow"]
)
def test_a_corner_drag_on_styled_text_does_not_move_it(style):
    """A glow or a left shadow widens the frame past the lines, and the box
    starts from the lines, so a 1 px drag that wraps nothing leaves the text
    where it was, and so does a double-click back to its own width, however
    often. Revert: seed the drag from `_text_box`; the text jumps left."""
    doc = make_rgba_doc()
    ctx, _, preview, typing = context_for(doc)
    tool = TextTool()
    for name, value in style.items():
        tool.set_option(name, value)
    place(tool, ctx, 20, 10, text=WORDS)
    origin = preview.last.origin
    assert tool._text_box().x < tool._line_box().x, "the style widens the frame"

    for _ in range(2):
        cx, cy = _frame_corners(typing.handles[-1])[1]
        _drag(tool, ctx, (cx, cy), (cx + 1, cy))
        assert tool._box is not None and _ink_bands(preview.last) == 1
        assert preview.last.origin == origin

        cx, cy = _frame_corners(typing.handles[-1])[1]
        tool.on_press(ctx, cx, cy)
        tool.on_release(ctx, cx, cy)
        assert tool.on_double_click(ctx, cx, cy) is True
        assert tool._box is None and preview.last.origin == origin
    assert tool._anchor == (20, 10)


# ----------------------------------------------------------------------
# Ctrl+Z through the typing
# ----------------------------------------------------------------------


def test_undo_steps_typing_runs_then_discards_the_block_and_redo_brings_it_back():
    doc = make_indexed_doc()
    ctx, _, preview, _ = context_for(doc)
    tool = TextTool()
    place(tool, ctx, 10, 10, text="ab")
    edit(tool, ctx, text_edit.MOVE, direction=-1)
    type_text(tool, ctx, "c")
    assert tool._text == "acb"

    assert tool.undo_step(ctx) is True
    assert tool._text == "ab" and tool.is_live
    # Back to nothing would show nothing: the whole block goes instead.
    assert tool.undo_step(ctx) is False
    tool.discard_for_step_back(ctx)
    assert tool.is_live is False and preview.last is None
    assert tool.can_redo_step(ctx) is True

    assert tool.redo_step(ctx) is True
    assert tool._text == "ab" and tool.is_live and tool.wants_text_input
    assert not doc.history.can_undo


def test_undo_puts_back_deleted_typing_and_stays_offered_while_the_buffer_is_empty():
    doc = make_indexed_doc()
    ctx, _, _, _ = context_for(doc)
    tool = TextTool()
    place(tool, ctx, 10, 10, text="abc")
    for _ in range(3):
        edit(tool, ctx, text_edit.BACKSPACE)
    assert tool.is_live is False

    assert tool.can_undo_step(ctx) is True
    assert tool.undo_step(ctx) is True
    assert tool._text == "abc" and tool.is_live
    assert tool.redo_step(ctx) is True
    assert tool._text == ""


@pytest.mark.parametrize("keys", ["", "   "], ids=["empty", "whitespace"])
def test_undo_on_a_placement_with_nothing_visible_ends_it_silently(keys):
    """Taken by the tool, so it never reaches the document's history."""
    doc = make_indexed_doc()
    ctx, _, _, typing = context_for(doc)
    tool = TextTool()
    place(tool, ctx, 10, 10, text=keys)

    assert tool.undo_step(ctx) is True

    assert (tool.is_awaiting_input, tool.wants_text_input) == (False, False)
    assert typing.caret is None
    assert tool.can_undo_step(ctx) is False
    assert tool.can_redo_step(ctx) is False


def test_undo_on_placed_text_types_into_it_again():
    doc = make_indexed_doc()
    ctx, _, _, typing = context_for(doc)
    tool = TextTool()
    place(tool, ctx, 10, 10, text="ab")
    edit(tool, ctx, text_edit.MOVE, direction=-1)
    type_text(tool, ctx, "c")
    tool.stop_typing(ctx)

    assert tool.undo_step(ctx) is True
    assert tool.wants_text_input is True and typing.caret is not None


# ----------------------------------------------------------------------
# Moving the floating text
# ----------------------------------------------------------------------


def test_dragging_moves_placed_text_by_whole_pixels():
    doc = make_indexed_doc()
    ctx, _, preview, _ = context_for(doc)
    tool = TextTool()
    placed(tool, ctx, 10, 10)
    first = preview.last.origin
    rect = preview.last.rect
    press_x, press_y = rect.x + rect.w // 2, rect.y + rect.h // 2

    tool.on_press(ctx, press_x, press_y)
    tool.on_move(ctx, press_x + 5, press_y + 3)
    tool.on_release(ctx, press_x + 5, press_y + 3)

    moved = preview.last.origin
    assert (moved.x, moved.y) == (first.x + 5, first.y + 3)


def test_nudge_moves_the_floating_text_by_whole_pixels():
    doc = make_indexed_doc()
    ctx, _, preview, _ = context_for(doc)
    tool = TextTool()
    place(tool, ctx, 10, 10)
    first = preview.last.origin

    moved = tool.nudge(ctx, 2, -1)

    assert moved is True
    assert (preview.last.origin.x, preview.last.origin.y) == (
        first.x + 2,
        first.y - 1,
    )


def test_a_press_off_placed_text_commits_it_and_starts_a_new_one():
    doc = make_indexed_doc()
    ctx, _, _, _ = context_for(doc)
    tool = TextTool()
    placed(tool, ctx, 10, 10, text="Hi")

    tool.on_press(ctx, 60, 50)

    assert doc.history.can_undo
    assert doc.history.undo_description == "Text"
    # The new press is already typing its own, empty.
    assert (tool._text, tool.wants_text_input) == ("", True)
    assert tool.is_live is False


# ----------------------------------------------------------------------
# Committing
# ----------------------------------------------------------------------


@pytest.mark.parametrize("kind", sorted(DOC_MAKERS))
def test_commit_pushes_exactly_one_pixel_diff_named_text(kind):
    doc = DOC_MAKERS[kind]()
    ctx, recorder, _, _ = context_for(doc)
    tool = TextTool()
    place(tool, ctx, 10, 10)

    tool.commit(ctx)

    (item,) = doc.history.undo_items()
    assert isinstance(item, PixelDiffItem)
    assert doc.history.undo_description == "Text"
    assert cells_holding(doc, paint_value(doc)).any()
    assert recorder.calls


def test_the_layer_is_touched_before_it_is_acknowledged():
    doc = make_indexed_doc()
    seen = []
    ctx = ToolContext(
        document=doc,
        invalidate=lambda rect, layer: seen.append(layer.revision),
        palette_index=PAINT_INDEX,
    )
    tool = TextTool()
    before = doc.layers[0].revision
    place(tool, ctx, 10, 10, text="Hi")

    tool.commit(ctx)

    assert seen == [before + 1]


def test_an_indexed_commit_writes_only_palette_indices():
    doc = make_indexed_doc()
    ctx, _, _, _ = context_for(doc)
    tool = TextTool()
    place(tool, ctx, 10, 10)

    tool.commit(ctx)

    pixels = doc.layers[0].pixels
    assert pixels.dtype == np.uint8
    assert set(np.unique(pixels).tolist()) <= {BACKGROUND_INDEX, PAINT_INDEX}


@pytest.mark.parametrize("wording", ["", "  \n\t"], ids=["empty", "whitespace"])
def test_blank_wording_places_nothing_and_says_nothing(wording):
    """Not live (Finish would light over nothing), and its commit ends the
    placement without a word or a history item. Revert: drop the `strip()`
    from `is_live`, and the whitespace leg goes live."""
    doc = make_indexed_doc()
    before = doc.layers[0].pixels.copy()
    ctx, _, _, typing = context_for(doc)
    messages = []
    ctx.show_status = messages.append
    tool = TextTool()
    place(tool, ctx, 10, 10, text=wording)

    assert (tool.is_live, tool.is_awaiting_input) == (False, True)
    tool.commit(ctx)

    assert (tool.is_awaiting_input, typing.caret) == (False, None)
    assert messages == []
    np.testing.assert_array_equal(doc.layers[0].pixels, before)
    assert not doc.history.can_undo


def test_an_empty_coverage_is_not_live():
    """What `render("")` returns, reached without a buffer at all."""
    tool = TextTool()
    tool._anchor = (10, 10)
    tool._coverage, tool._offset = text_render.render("", text_render.BUILTIN_FACE, 16)

    assert tool._coverage.size == 0
    assert tool.is_live is False


def test_on_cancel_leaves_the_layer_bit_identical():
    doc = make_indexed_doc()
    before = doc.layers[0].pixels.copy()
    ctx, _, preview, _ = context_for(doc)
    tool = TextTool()
    place(tool, ctx, 10, 10)

    tool.on_cancel(ctx)

    np.testing.assert_array_equal(doc.layers[0].pixels, before)
    assert not doc.history.can_undo
    assert preview.last is None
    assert tool.is_live is False


@pytest.mark.parametrize("how", ["locked", "hidden"])
def test_text_whose_layer_is_refused_after_placing_lands_nothing(how):
    """`can_paint` asked at press only would let Finish write into the layer.
    Set directly rather than by command, so the history holds only the tool's."""
    doc = make_indexed_doc()
    before = doc.layers[0].pixels.copy()
    ctx, _, preview, _ = context_for(doc)
    messages = []
    ctx.show_status = messages.append
    tool = TextTool()
    place(tool, ctx, 10, 10)
    assert tool.is_live
    assert messages == [], "an accepted press says nothing"

    if how == "locked":
        doc.layers[0].locked = True
    else:
        doc.layers[0].visible = False
    tool.commit(ctx)

    np.testing.assert_array_equal(doc.layers[0].pixels, before)
    assert doc.history.undo_items() == ()
    assert preview.last is None
    assert tool.is_live is False
    assert messages == [f"Not applied: {doc.layers[0].name} is {how}."]


@pytest.mark.parametrize("how", ["locked", "hidden"])
def test_a_press_on_a_refused_layer_says_why_and_starts_no_typing(how):
    doc = make_indexed_doc()
    before = doc.layers[0].pixels.copy()
    if how == "locked":
        doc.layers[0].locked = True
    else:
        doc.layers[0].visible = False
    ctx, _, _, typing = context_for(doc)
    messages = []
    ctx.show_status = messages.append
    tool = TextTool()

    tool.on_press(ctx, 10, 10)
    tool.on_release(ctx, 10, 10)
    assert (tool.wants_text_input, tool.is_awaiting_input) == (False, False)
    tool.commit(ctx)

    np.testing.assert_array_equal(doc.layers[0].pixels, before)
    assert not doc.history.can_undo
    assert tool.is_live is False
    assert typing.caret is None
    assert messages == [f"{doc.layers[0].name} is {how}."]


def test_an_empty_placement_on_a_layer_locked_since_says_nothing_at_commit():
    """Nothing is in hand, so there is nothing to call "not applied"."""
    doc = make_indexed_doc()
    ctx, _, preview, _ = context_for(doc)
    messages = []
    ctx.show_status = messages.append
    tool = TextTool()
    place(tool, ctx, 10, 10, text="")

    doc.layers[0].locked = True
    tool.commit(ctx)

    assert not doc.history.can_undo
    assert messages == []


@pytest.mark.parametrize("kind", sorted(DOC_MAKERS))
def test_a_selection_clips_the_committed_text(kind):
    doc = DOC_MAKERS[kind]()
    ctx, _, preview, _ = context_for(doc)
    tool = TextTool()
    place(tool, ctx, 10, 10, text="Hi")
    rect = preview.last.rect
    half = Rect(rect.x, rect.y, max(1, rect.w // 2), rect.h)
    doc.selection = Selection.from_rect(half)

    tool.commit(ctx)

    written = cells_holding(doc, paint_value(doc))
    allowed = np.zeros((SIZE.h, SIZE.w), dtype=bool)
    allowed[half.slices()] = True
    assert written.any()
    assert not (written & ~allowed).any()


def test_a_block_entirely_outside_the_selection_records_nothing():
    doc = make_indexed_doc()
    doc.selection = Selection.from_rect(Rect(60, 45, 6, 6))
    ctx, recorder, _, _ = context_for(doc)
    tool = TextTool()
    place(tool, ctx, 5, 5, text="Hi")

    tool.commit(ctx)

    assert not cells_holding(doc, PAINT_INDEX).any()
    assert not doc.history.can_undo
    assert recorder.calls == []


def test_antialiasing_on_indexed_uses_the_bayer_threshold_not_a_plain_gt_zero():
    """`stipple_mask` writes fewer pixels than a plain `coverage > 0` would,
    since it thresholds the antialiased fringe against the Bayer matrix
    instead of including every pixel that has any coverage at all."""
    doc = make_indexed_doc()
    ctx, _, preview, _ = context_for(doc)
    tool = TextTool()
    tool.set_option("rendering", "smooth")
    tool.set_option("size", 40)
    place(tool, ctx, 5, 5, text="W")

    coverage, _offset = text_render.render(
        "W", text_render.BUILTIN_FACE, 40, rendering="smooth"
    )
    written_count = int(preview.last.mask.sum())
    naive_gt_zero = int((coverage > 0).sum())
    assert 0 < written_count < naive_gt_zero


# ----------------------------------------------------------------------
# Ctrl+Z while live
# ----------------------------------------------------------------------


def test_discard_for_step_back_then_redo_step_restores_the_same_block():
    doc = make_indexed_doc()
    ctx, _, preview, _ = context_for(doc)
    tool = TextTool()
    place(tool, ctx, 10, 10, text="Hi")
    original = preview.last

    tool.discard_for_step_back(ctx)
    assert tool.is_live is False
    assert preview.last is None
    assert tool.can_redo_step(ctx) is True

    restored = tool.redo_step(ctx)

    assert restored is True
    assert tool.is_live is True
    assert preview.last.origin == original.origin
    np.testing.assert_array_equal(preview.last.pixels, original.pixels)


@pytest.mark.parametrize("mode", ["typing", "placed"])
def test_undo_step_declines_one_typing_run_so_the_whole_block_goes(mode):
    """Stepping "Hi" back would leave nothing visible, so it is not a step:
    the canvas then discards the block, redoably."""
    doc = make_indexed_doc()
    ctx, _, _, _ = context_for(doc)
    tool = TextTool()
    (place if mode == "typing" else placed)(tool, ctx, 10, 10)

    assert tool.undo_step(ctx) is False
    tool.discard_for_step_back(ctx)
    assert tool.redo_step(ctx) is True
    assert tool.wants_text_input is (mode == "typing")


def test_forget_step_history_drops_a_pending_redo():
    doc = make_indexed_doc()
    ctx, _, _, _ = context_for(doc)
    tool = TextTool()
    place(tool, ctx, 10, 10)

    tool.discard_for_step_back(ctx)
    tool.forget_step_history()

    assert tool.can_redo_step(ctx) is False


# ----------------------------------------------------------------------
# Live re-render from the options strip
# ----------------------------------------------------------------------


def test_changing_size_while_live_re_renders_the_preview():
    doc = make_indexed_doc()
    ctx, _, preview, _ = context_for(doc)
    tool = TextTool()
    place(tool, ctx, 10, 10, text="Hi")
    small = preview.last

    tool.set_option("size", 40)
    tool.options_changed(ctx)

    large = preview.last
    assert large.pixels.shape[0] > small.pixels.shape[0]


@pytest.mark.parametrize(
    ("name", "value"), [("align", "right"), ("rendering", "smooth")], ids=["align", "aa"]
)
def test_an_align_or_antialias_change_while_live_re_renders_in_place(name, value):
    """Two lines of different lengths, so alignment has somewhere to move the
    short one; truecolour, so anti-aliasing shows as partial alpha."""
    doc = make_rgba_doc()
    ctx, _, preview, _ = context_for(doc)
    tool = TextTool()
    tool.set_option("size", 12)
    place(tool, ctx, 10, 10, text="Hi\nlonger line")
    first = preview.last
    first_alpha = first.pixels[..., 3].copy()

    tool.set_option(name, value)
    tool.options_changed(ctx)

    shown = preview.last
    assert shown is not first
    assert not np.array_equal(shown.pixels[..., 3], first_alpha)
    if name == "rendering":
        alpha = shown.pixels[..., 3]
        assert ((alpha > 0) & (alpha < 255)).any()
    assert tool.is_live
    assert not doc.history.can_undo


def test_a_stored_family_the_machine_lacks_falls_back_to_the_builtin_face():
    """A family carried over from another machine is not an error: the option
    settles on the built-in face and the text still renders."""
    doc = make_indexed_doc()
    ctx, _, preview, _ = context_for(doc)
    tool = TextTool()
    tool.set_option("family", "No Such Family On Any Machine")
    assert tool.option("family") == ""

    place(tool, ctx, 10, 10, text="Hi")

    assert tool.is_live
    assert preview.last is not None and preview.last.mask.any()


def test_options_changed_is_a_no_op_with_nothing_live():
    doc = make_indexed_doc()
    ctx, _, preview, _ = context_for(doc)
    tool = TextTool()

    tool.options_changed(ctx)  # must not raise

    assert preview.pushes == []


@pytest.mark.parametrize("stored", [True, False])
def test_bold_and_italic_stay_live_showing_the_stored_value_without_the_file(stored):
    """The built-in Default family has neither file; the render derives off,
    and the strip shows what is stored for a family that has them."""
    tool = TextTool()
    tool.set_option("bold", stored)
    tool.set_option("italic", stored)
    for name in ("bold", "italic"):
        assert tool.option_state(name) == OptionState(True, stored)


def test_a_style_the_family_lacks_is_dropped_before_the_face_is_chosen(monkeypatch):
    """Bold and Italic both stored on, a family with a Bold file and no
    italic one: asked for Bold Italic, `face_for` would fall back to the
    plain face and lose the bold, so the render asks for Bold alone."""
    name = "Stub Sans"
    faces = tuple(
        text_render.FontFace(family=name, style=style, path=f"/fonts/{style}.ttf")
        for style in ("Regular", "Bold")
    )
    monkeypatch.setattr(text_render, "families", lambda: ("", name))
    monkeypatch.setattr(
        text_render, "_candidates", lambda family: faces if family == name else ()
    )
    chosen = []

    def fake_render(text, face, *args, **kwargs):
        chosen.append(face)
        return np.ones((1, 1), dtype=np.uint8), Point(0, 0)

    monkeypatch.setattr(text_render, "render", fake_render)
    tool = TextTool()
    tool.set_option("family", name)
    tool.set_option("bold", True)
    tool.set_option("italic", True)
    ctx, *_ = context_for(make_indexed_doc())

    tool._glyph(ctx, "Hi")

    assert [face.style for face in chosen] == ["Bold"]
    assert tool.option_state("italic") == OptionState(True, True)


# ----------------------------------------------------------------------
# Mirror painting
# ----------------------------------------------------------------------

H_ONLY = Symmetry(horizontal=True)

#: Wide enough that a size-12 word fits in the left half with room to spare,
#: an even width and an odd one.
TEXT_MIRROR_SIZES = {"even": Size(32, 16), "odd": Size(33, 17)}
#: In the left half at either size: the word's coverage spans columns 1 to 12.
NEAR_ANCHOR = (1, 1)
TEXT_SIZE = 12

#: Each document kind with anti-aliasing off and on.
TEXT_CASES = {
    "rgba-hard": ("rgba", False),
    "rgba-aa": ("rgba", True),
    "indexed-hard": ("indexed", False),
    "indexed-aa": ("indexed", True),
}


def text_tool(antialias: bool) -> TextTool:
    tool = TextTool()
    tool.set_option("size", TEXT_SIZE)
    tool.set_option("rendering", "smooth" if antialias else "hard")
    return tool


def assert_the_unfolded_dither_could_not_mirror(size: Size, antialias: bool) -> None:
    """The fixture can fail: some fractional pixel of the word and its mirror
    twin read different unfolded thresholds, and the dither through them
    lands differently on the two sides."""
    coverage, offset = text_render.render(
        "Hi", text_render.BUILTIN_FACE, TEXT_SIZE, rendering="smooth" if antialias else "hard"
    )
    origin = Point(NEAR_ANCHOR[0] + offset.x, NEAR_ANCHOR[1] + offset.y)
    columns = np.arange(coverage.shape[1]) + origin.x
    fractional = ((coverage > 0) & (coverage < 1)).any(axis=0)
    differs = columns % 8 != (size.w - 1 - columns) % 8
    assert (fractional & differs).any()
    twin_x = size.w - origin.x - coverage.shape[1]
    primary = stipple_mask(coverage, origin.x, origin.y)
    twin = stipple_mask(np.flip(coverage, axis=1), twin_x, origin.y)
    assert not np.array_equal(primary, np.flip(twin, axis=1))


def test_mirrored_text_lands_its_exact_mirror_image_as_one_undo_item():
    """Each document kind, anti-aliased or not, at both sizes, reported
    together: on a background that is its own mirror the result is too; the
    left half is what the word alone paints; the preview shows every copy the
    commit lands; one undo and one redo take all of them. Revert: skip the
    union. On the anti-aliased indexed case, revert the dither lookup: the
    precondition above says that case can then fail."""
    failures = []
    for size_name, case in itertools.product(sorted(TEXT_MIRROR_SIZES), sorted(TEXT_CASES)):
        size = TEXT_MIRROR_SIZES[size_name]
        kind, antialias = TEXT_CASES[case]
        if case == "indexed-aa":
            assert_the_unfolded_dither_could_not_mirror(size, antialias)
        results = []
        for setting in (NO_SYMMETRY, H_ONLY):
            doc = make_symmetric_doc(kind, size)
            before = doc.layers[0].pixels.copy()
            ctx, _, preview, _ = context_for(doc)
            ctx.symmetry = setting
            tool = text_tool(antialias)
            place(tool, ctx, *NEAR_ANCHOR)
            shown = shown_footprint(preview.last, size)
            tool.commit(ctx)
            results.append(doc.layers[0].pixels.copy())
        alone, result = results

        faults = mirror_faults(result, H_ONLY)
        if not mirror_faults(alone, H_ONLY):
            faults.append("the word alone is already symmetric: a hollow case")
        near = near_half(size, H_ONLY)
        if not np.array_equal(result[near], alone[near]):
            faults.append("the primary differs from the word alone")
        changed = changed_cells(before, result)
        # A faint enough anti-aliased fringe can round to no change at all.
        landed = (changed & ~shown).any() if case == "rgba-aa" else (changed != shown).any()
        if landed:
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
            failures.append(f"{size_name}/{case}: {'; '.join(faults)}")
    assert not failures, "\n".join(failures)


def test_text_across_the_centre_line_merges_with_its_copy_symmetrically():
    """The one case where the copies overlap and combine by maximum, and the
    per-copy parts of the shown block overlap too: the result is its own
    mirror and the preview is what landed. Revert: sum the copies' coverage
    in `symmetry_union`, or limit the shown block's parts to the primary."""
    size = TEXT_MIRROR_SIZES["odd"]
    failures = []
    for case, setting in itertools.product(
        sorted(TEXT_CASES), (H_ONLY, Symmetry(horizontal=True, vertical=True))
    ):
        kind, antialias = TEXT_CASES[case]
        doc = make_symmetric_doc(kind, size)
        before = doc.layers[0].pixels.copy()
        ctx, _, preview, _ = context_for(doc)
        ctx.symmetry = setting
        tool = text_tool(antialias)
        place(tool, ctx, 10, 3)
        shown = shown_footprint(preview.last, size)
        tool.commit(ctx)
        result = doc.layers[0].pixels
        faults = mirror_faults(result, setting)
        changed = changed_cells(before, result)
        if not (changed[:, : size.w // 2].any() and changed[:, size.w // 2 + 1 :].any()):
            faults.append("the word does not cross the line: a hollow case")
        landed = (changed & ~shown).any() if case == "rgba-aa" else (changed != shown).any()
        if landed:
            faults.append("the preview is not what landed")
        if faults:
            failures.append(f"{case}/{setting}: {'; '.join(faults)}")
    assert not failures, "\n".join(failures)


def test_a_press_on_the_mirrored_copy_lands_the_text_and_starts_a_new_placement():
    """Only the primary block is hit-tested: a press on a copy is a press off
    the block, not a drag of it."""
    size = TEXT_MIRROR_SIZES["even"]
    doc = make_symmetric_doc("indexed", size)
    ctx, _, preview, typing = context_for(doc)
    ctx.symmetry = H_ONLY
    tool = text_tool(False)
    place(tool, ctx, *NEAR_ANCHOR)
    shown = shown_footprint(preview.last, size)
    far = np.argwhere(shown[:, size.w // 2 :])
    y, x = far[len(far) // 2]

    tool.on_press(ctx, int(x) + size.w // 2, int(y))

    assert doc.history.undo_description == "Text"
    assert tool._anchor == (int(x) + size.w // 2, int(y))
    assert tool.is_live is False


def test_mirror_copies_follow_the_typing_and_only_the_primary_has_a_caret():
    """The preview gains each key at both copies; the one caret stays at the
    primary's end, the side the keys go to."""
    size = TEXT_MIRROR_SIZES["even"]
    doc = make_symmetric_doc("indexed", size)
    ctx, _, preview, typing = context_for(doc)
    ctx.symmetry = H_ONLY
    tool = text_tool(False)
    place(tool, ctx, *NEAR_ANCHOR, text="H")
    one = shown_footprint(preview.last, size).copy()
    type_text(tool, ctx, "i")
    two = shown_footprint(preview.last, size)

    for half in (slice(0, size.w // 2), slice(size.w // 2, size.w)):
        assert two[:, half].sum() > one[:, half].sum(), "each copy gains the key"
    assert typing.caret.x < size.w // 2, "the caret is the primary's"


@pytest.mark.parametrize("kind", sorted(DOC_MAKERS))
def test_with_no_mirror_the_shown_block_is_the_unclipped_primary(kind):
    """Text partly off the canvas keeps its own origin off it: the mirror's
    clipped window is taken only with a flag on."""
    doc = DOC_MAKERS[kind]()
    ctx, _, preview, _ = context_for(doc)
    tool = TextTool()
    place(tool, ctx, -3, -6)

    primary = tool._block(ctx)
    assert primary.origin.x < 0 and primary.origin.y < 0
    assert preview.last.origin == primary.origin
    np.testing.assert_array_equal(preview.last.pixels, primary.pixels)
    np.testing.assert_array_equal(preview.last.mask, primary.mask)


def test_each_mirrored_copy_of_text_is_invalidated_on_its_own():
    """One rect per copy, none spanning the gap, each after the touch.
    Revert: invalidate the union window."""
    doc = make_symmetric_doc("indexed", TEXT_MIRROR_SIZES["even"])
    seen = []
    ctx = ToolContext(
        document=doc,
        invalidate=lambda rect, layer: seen.append((rect, layer, layer.revision)),
        palette_index=PAINT_INDEX,
        symmetry=H_ONLY,
    )
    revision = doc.layers[0].revision
    tool = text_tool(False)
    place(tool, ctx, *NEAR_ANCHOR)
    coverage = tool._coverage
    primary = tool._block(ctx).rect
    tool.commit(ctx)

    twin = Rect(doc.size.w - primary.right, primary.y, primary.w, primary.h)
    assert coverage is not None and primary.right <= doc.size.w // 2
    assert [rect for rect, _, _ in seen] == [primary, twin]
    assert all(layer is doc.layers[0] for _, layer, _ in seen)
    assert all(seen_revision == revision + 1 for _, _, seen_revision in seen)


#: The symmetry text is placed under, then the toggles applied while it floats.
TEXT_TOGGLES = {
    "gains": (NO_SYMMETRY, (H_ONLY, NO_SYMMETRY, Symmetry(horizontal=True, vertical=True))),
    "loses": (H_ONLY, (NO_SYMMETRY,)),
}


@pytest.mark.parametrize("kind", sorted(DOC_MAKERS))
@pytest.mark.parametrize("sequence", sorted(TEXT_TOGGLES))
@pytest.mark.parametrize("hook", ["options_changed", "symmetry_changed"])
def test_floating_text_follows_the_mirror_toggles(kind, sequence, hook):
    """Read from each event's context, not latched at placement: the preview
    gains or loses its copies as the toggles change, and the commit lands
    what the preview last showed. Revert: latch the symmetry at press, or
    make `symmetry_changed` a no-op."""
    size = TEXT_MIRROR_SIZES["even"]
    pressed, toggles = TEXT_TOGGLES[sequence]
    plain, _, plain_preview, _ = context_for(make_symmetric_doc(kind, size))
    place(text_tool(False), plain, *NEAR_ANCHOR)
    alone = shown_footprint(plain_preview.last, size)

    doc = make_symmetric_doc(kind, size)
    before = doc.layers[0].pixels.copy()
    ctx, _, preview, _ = context_for(doc)
    ctx.symmetry = pressed
    tool = text_tool(False)
    place(tool, ctx, *NEAR_ANCHOR)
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

#: Taller than the word, and a multiple of 8 each way, so the plane's 8x8
#: dither runs on across the seams in the same phase as the document's.
TEXT_TORUS_SIZE = Size(32, 16)
#: The word spans columns `x + 0` to `x + 11`: six of them past the right edge.
SEAM_ANCHOR = (TEXT_TORUS_SIZE.w - 6, 1)


# Control: `_copied_coverage` clipping the window to the document on a tiled
# axis drops the wrapped half of the word: red for every case.
def test_text_tiled_both_ways_is_the_same_text_on_the_torus():
    """**The torus oracle**, each document kind anti-aliased or not: a word
    placed across the right edge with wrap equals the same word placed with
    no symmetry on a 3x3 plane of the document, offset into its middle tile
    and folded back by the larger coverage. The preview shows what lands,
    and one undo and one redo take every copy."""
    size = TEXT_TORUS_SIZE
    failures = []
    for case in sorted(TEXT_CASES):
        kind, antialias = TEXT_CASES[case]
        plane = make_tiled_doc(kind, size, tiles=3)
        plane_before = plane.layers[0].pixels.copy()
        plane_ctx, _, _, _ = context_for(plane)
        plane_tool = text_tool(antialias)
        place(plane_tool, plane_ctx, SEAM_ANCHOR[0] + size.w, SEAM_ANCHOR[1] + size.h)
        placed = plane_tool._block(plane_ctx).rect
        coverage = np.zeros((plane.size.h, plane.size.w), dtype=np.float32)
        coverage[placed.slices()] = plane_tool._coverage
        plane_tool.commit(plane_ctx)
        expected = fold_torus(plane.layers[0].pixels, plane_before, coverage, size)

        doc = make_tiled_doc(kind, size)
        before = doc.layers[0].pixels.copy()
        ctx, _, preview, _ = context_for(doc)
        ctx.symmetry = TILE_BOTH
        tool = text_tool(antialias)
        place(tool, ctx, *SEAM_ANCHOR)
        shown = shown_footprint(preview.last, size)
        tool.commit(ctx)
        result = doc.layers[0].pixels.copy()

        changed = changed_cells(before, result)
        faults = []
        if not changed_cells(before, expected)[:, :4].any():
            faults.append("nothing wraps onto the left: a hollow case")
        if not np.array_equal(result, expected):
            faults.append("differs from the torus")
        # A faint enough anti-aliased fringe can round to no change at all.
        landed = (changed & ~shown).any() if case == "rgba-aa" else (changed != shown).any()
        if landed:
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
            failures.append(f"{case}: {'; '.join(faults)}")
    assert not failures, "\n".join(failures)


# Control: `symmetry_union` ignoring the limit builds the floating text over
# every copy, the image's full width: red.
@pytest.mark.parametrize("case", sorted(TEXT_CASES))
def test_past_the_preview_window_floating_text_shows_its_own_copy_alone(case, monkeypatch):
    """The word across the right edge with wrap: at a limit its tiled window
    meets, the floating block is every copy; one pixel under, it is the
    block tiling off shows (the word alone, unclipped), while the commit
    still lands the torus oracle as one history item that one undo takes
    whole. What a press hit-tests is the word either way."""
    kind, antialias = TEXT_CASES[case]
    size = TEXT_TORUS_SIZE
    plane = make_tiled_doc(kind, size, tiles=3)
    plane_before = plane.layers[0].pixels.copy()
    plane_ctx, _, _, _ = context_for(plane)
    plane_tool = text_tool(antialias)
    place(plane_tool, plane_ctx, SEAM_ANCHOR[0] + size.w, SEAM_ANCHOR[1] + size.h)
    placed = plane_tool._block(plane_ctx).rect
    coverage = np.zeros((plane.size.h, plane.size.w), dtype=np.float32)
    coverage[placed.slices()] = plane_tool._coverage
    plane_tool.commit(plane_ctx)
    expected = fold_torus(plane.layers[0].pixels, plane_before, coverage, size)

    def floating(symmetry):
        doc = make_tiled_doc(kind, size)
        ctx, _, preview, _ = context_for(doc)
        ctx.symmetry = symmetry
        tool = text_tool(antialias)
        place(tool, ctx, *SEAM_ANCHOR)
        return doc, ctx, tool, preview.last

    _, plain_ctx, plain_tool, alone = floating(NO_SYMMETRY)
    word = plain_tool._block(plain_ctx).rect
    tiled = floating(TILE_BOTH)[3]
    assert tiled.rect != alone.rect, "the premise: the copies widen the window"
    for limit, shown in ((tiled.rect.area, tiled), (tiled.rect.area - 1, alone)):
        monkeypatch.setattr(geometry, "MAX_PREVIEW_WINDOW", limit)
        doc, ctx, tool, block = floating(TILE_BOTH)
        before = doc.layers[0].pixels.copy()
        assert block.rect == shown.rect, limit
        np.testing.assert_array_equal(block.mask, shown.mask)
        np.testing.assert_array_equal(block.pixels, shown.pixels)
        assert tool._block(ctx).rect == word, limit
        tool.commit(ctx)
        np.testing.assert_array_equal(doc.layers[0].pixels, expected, err_msg=str(limit))
        assert len(doc.history.undo_items()) == 1, limit
        doc.history.undo(doc)
        np.testing.assert_array_equal(doc.layers[0].pixels, before, err_msg=str(limit))


#: Not a multiple of 8 and wider than the word, so its four copies at
#: interval 20 never touch and the plain 8x8 lookup is out of phase between
#: neighbours.
BRICK_TEXT_SIZE = Size(80, 24)
TEXT_EVERY_20 = Symmetry(tile_horizontal=True, interval_horizontal=20)


# Control: stippling through the old mirror-only lookup (None here, so the
# plain document-anchored matrix) dithers each copy differently: red.
def test_tiled_copies_of_anti_aliased_text_dither_alike():
    """Indexed and anti-aliased at interval 20 on 80x24: every column of the
    result equals the one 20 to its right, the preview included, as one
    undo item. The precondition: the plain lookup does differ between two
    copies over some partly covered pixel, so this cannot pass hollow."""
    doc = make_symmetric_doc("indexed", BRICK_TEXT_SIZE)
    before = doc.layers[0].pixels.copy()
    ctx, _, preview, _ = context_for(doc)
    ctx.symmetry = TEXT_EVERY_20
    tool = text_tool(True)
    place(tool, ctx, *NEAR_ANCHOR)
    origin, coverage = tool._block(ctx).origin, tool._coverage
    assert coverage.shape[1] < 20 and ((coverage > 0) & (coverage < 1)).any()
    plain = stipple_mask(coverage, origin.x, origin.y)
    moved = stipple_mask(coverage, origin.x + 20, origin.y)
    assert not np.array_equal(plain, moved), "the premise: the plain lookup differs"
    shown = shown_footprint(preview.last, BRICK_TEXT_SIZE)
    tool.commit(ctx)

    changed = changed_cells(before, doc.layers[0].pixels)
    assert changed[:, origin.x : origin.x + coverage.shape[1]].any()
    np.testing.assert_array_equal(changed[:, :60], changed[:, 20:])
    np.testing.assert_array_equal(shown, changed)
    assert len(doc.history.undo_items()) == 1


# Control: `symmetry_union` ignoring the counts lands four copies: red.
@pytest.mark.parametrize("kind", sorted(DOC_MAKERS))
def test_text_with_copies_across_3_lands_three_times_and_not_a_fourth(kind):
    """The word at interval 20 on 80x24 with Copies across 3: the columns of
    each copy 20 and 40 along equal the word's own, nothing lands left of it
    or past the third, where a fourth would fit; previewed as it lands, as
    one undo item."""
    doc = make_plain_doc(kind, BRICK_TEXT_SIZE)
    before = doc.layers[0].pixels.copy()
    ctx, _, preview, _ = context_for(doc)
    ctx.symmetry = Symmetry(tile_horizontal=True, interval_horizontal=20, count_horizontal=3)
    tool = text_tool(False)
    place(tool, ctx, *NEAR_ANCHOR)
    word = tool._block(ctx).rect
    assert word.w < 20 and word.x + 60 < BRICK_TEXT_SIZE.w, "the premise: a fourth fits"
    shown = shown_footprint(preview.last, BRICK_TEXT_SIZE)
    tool.commit(ctx)
    changed = changed_cells(before, doc.layers[0].pixels)
    own = changed[:, word.x : word.right]
    assert own.any()
    for k in (1, 2):
        np.testing.assert_array_equal(changed[:, word.x + 20 * k : word.right + 20 * k], own)
    assert not changed[:, : word.x].any() and not changed[:, word.right + 40 :].any()
    np.testing.assert_array_equal(shown, changed)
    assert len(doc.history.undo_items()) == 1


# Control: the capped preview stippling through its untiled symmetry's lookup
# (the plain matrix here) dithers the word apart from what lands: red.
def test_a_capped_preview_dithers_the_word_as_it_lands(monkeypatch):
    """The same word one brick along at interval 20, every preview past the
    limit: the floating block is the word alone, and over the word's own
    columns it stipples exactly as the commit lands there (the copies never
    touch). The precondition: there the plain lookup differs from the
    lattice's, which reads the first brick's columns."""
    monkeypatch.setattr(geometry, "MAX_PREVIEW_WINDOW", -1)
    doc = make_symmetric_doc("indexed", BRICK_TEXT_SIZE)
    before = doc.layers[0].pixels.copy()
    ctx, _, preview, _ = context_for(doc)
    ctx.symmetry = TEXT_EVERY_20
    tool = text_tool(True)
    place(tool, ctx, NEAR_ANCHOR[0] + 20, NEAR_ANCHOR[1])
    word, coverage = tool._block(ctx).rect, tool._coverage
    plain = stipple_mask(coverage, word.x, word.y)
    assert not np.array_equal(plain, stipple_mask(coverage, word.x - 20, word.y)), "premise"
    assert preview.last.rect == word
    shown = shown_footprint(preview.last, BRICK_TEXT_SIZE)
    tool.commit(ctx)
    changed = changed_cells(before, doc.layers[0].pixels)
    assert changed[:, : word.x].any(), "the premise: the copies land at commit"
    np.testing.assert_array_equal(shown[:, word.x : word.right], changed[:, word.x : word.right])
    assert not shown[:, : word.x].any() and not shown[:, word.right :].any()


# ----------------------------------------------------------------------
# The standing hint, and its transparent-paint warning
# ----------------------------------------------------------------------


def _hinted(doc: Document):
    ctx = context_for(doc)[0]
    hints: list[str] = []
    ctx.show_hint = hints.append
    return ctx, hints


def test_floating_text_hints_how_to_land_it_and_withdraws_on_commit():
    ctx, hints = _hinted(make_indexed_doc())
    tool = TextTool()
    placed(tool, ctx, 5, 5)
    assert hints[-1] == FLOATING_HINT

    tool.commit(ctx)
    assert hints[-1] == ""


def test_typing_hints_the_typing_keys_from_the_press_and_placed_text_the_floating_ones():
    """Enter types a line while typing, so that hint names Ctrl+Return, the
    transparent warning too. Revert: drop `_hint`'s typing branch."""
    ctx, hints = _hinted(make_indexed_doc())
    tool = TextTool()
    tool.on_press(ctx, 5, 5)
    assert hints[-1] == TYPING_HINT
    type_text(tool, ctx, "Hi")
    assert hints[-1] == TYPING_HINT
    tool.stop_typing(ctx)
    assert hints[-1] == FLOATING_HINT
    assert tool.on_double_click(ctx, *_centre(ctx.show_floating_preview.last)) is True
    assert hints[-1] == TYPING_HINT

    ctx.palette_index = TRANSPARENT_INDEX
    tool.options_changed(ctx)
    assert hints[-1] == TRANSPARENT_TYPING_HINT


def test_typing_text_that_places_nothing_says_esc_stops_typing():
    """The first Esc only stops typing there. Revert: drop the no-ink entry
    from `_hint`'s typing map (it says Esc discards)."""
    ctx, hints = _hinted(make_rgba_doc())
    ctx.primary_color = PAINT_COLOR[:3] + (0,)
    tool = TextTool()
    tool.on_press(ctx, 5, 5)
    type_text(tool, ctx, "Hi")
    assert hints[-1] == TRANSPARENT_NO_INK_TYPING_HINT
    tool.stop_typing(ctx)
    assert hints[-1] == TRANSPARENT_NO_INK_HINT


def test_an_alpha_0_paint_index_warns_and_the_warning_follows_the_colour():
    """The paint index sits on the palette's *second* alpha-0 entry. Revert:
    test `palette.transparent_index` instead of the alpha array (red)."""
    second = TRANSPARENT_INDEX + 1
    entries = make_palette().entries.copy()
    entries[second, 3] = 0
    doc = make_indexed_doc()
    doc.palette = Palette(entries=entries, trns_length=len(entries))
    assert doc.palette.transparent_index == TRANSPARENT_INDEX
    ctx, hints = _hinted(doc)
    ctx.palette_index = second
    tool = TextTool()
    placed(tool, ctx, 5, 5)
    assert hints[-1] == TRANSPARENT_HINT

    ctx.palette_index = PAINT_INDEX
    tool.options_changed(ctx)
    assert hints[-1] == FLOATING_HINT


@pytest.mark.parametrize("antialias", [False, True])
@pytest.mark.parametrize(
    "blend, expected",
    [
        ("normal", TRANSPARENT_NO_INK_HINT),
        ("overwrite", TRANSPARENT_HINT),
        ("multiply", TRANSPARENT_NO_INK_HINT),
    ],
)
def test_an_alpha_0_primary_warns_by_what_landing_would_do(antialias, blend, expected):
    """Keyed on Blend, never Anti-alias: only Overwrite writes alpha-0 pixels
    (holes); every other mode composites over and lands nothing. Revert: key
    the hint on Anti-alias again (red)."""
    ctx, hints = _hinted(make_rgba_doc())
    ctx.primary_color = PAINT_COLOR[:3] + (0,)
    tool = TextTool()
    tool.set_option("rendering", "smooth" if antialias else "hard")
    tool.set_option("blend", blend)
    placed(tool, ctx, 5, 5)
    assert hints[-1] == expected

    ctx.primary_color = PAINT_COLOR
    tool.options_changed(ctx)
    assert hints[-1] == FLOATING_HINT


def test_changing_blend_while_live_re_hints():
    ctx, hints = _hinted(make_rgba_doc())
    ctx.primary_color = PAINT_COLOR[:3] + (0,)
    tool = TextTool()
    placed(tool, ctx, 5, 5)
    assert hints[-1] == TRANSPARENT_NO_INK_HINT

    tool.set_option("blend", "overwrite")
    tool.options_changed(ctx)
    assert hints[-1] == TRANSPARENT_HINT


def test_an_indexed_alpha_0_index_warns_of_holes_whatever_blend_is_stored():
    ctx, hints = _hinted(make_indexed_doc())
    ctx.palette_index = TRANSPARENT_INDEX
    tool = TextTool()
    tool.set_option("blend", "normal")
    placed(tool, ctx, 5, 5)
    assert hints[-1] == TRANSPARENT_HINT


# ----------------------------------------------------------------------
# Blend
# ----------------------------------------------------------------------


def _random_rgba_doc(seed: int = 3, *, opaque: bool = False) -> Document:
    rng = np.random.default_rng(seed)
    pixels = rng.integers(0, 256, size=(SIZE.h, SIZE.w, 4), dtype=np.uint8)
    if opaque:
        pixels[..., 3] = 255
    return Document(
        size=SIZE, kind=PixelKind.RGBA8, layers=[Layer(pixels=pixels, name="L0")]
    )


def _landed(tool: TextTool, doc: Document, colour, text: str = "Hb", at=(6, 8)):
    """Place and commit `text` in `colour`: `(before, after, coverage, rect)`,
    `coverage` the render placed at `rect` in document space."""
    ctx = context_for(doc)[0]
    ctx.primary_color = colour
    before = doc.layers[0].pixels.copy()
    place(tool, ctx, *at, text=text)
    origin = tool._origin()
    coverage = tool._coverage.copy()
    tool.commit(ctx)
    height, width = coverage.shape
    rect = Rect(origin.x, origin.y, width, height)
    assert Rect.from_size(SIZE).intersect(rect) == rect, "keep the fixture on-canvas"
    return before, doc.layers[0].pixels, coverage, rect


@pytest.mark.parametrize("antialias", [False, True])
def test_opaque_text_lands_the_same_bytes_as_before_blend_existed(antialias):
    """Default Blend, opaque colour, random backdrop: hard text is the colour
    verbatim at the mask, anti-aliased text is `composite_over` at the
    coverage, both computed here from the old formulas."""
    doc = _random_rgba_doc()
    tool = TextTool()
    tool.set_option("rendering", "smooth" if antialias else "hard")
    before, after, coverage, rect = _landed(tool, doc, PAINT_COLOR, text="Wg")
    region = before[rect.slices()]
    ink = coverage > 0
    want = before.copy()
    if antialias:
        assert ((coverage > 0) & (coverage < 1)).any()
        want[rect.slices()][ink] = composite_over(
            region[ink][None], PAINT_COLOR, coverage[ink][None]
        )[0]
    else:
        assert set(np.unique(coverage).tolist()) == {0.0, 1.0}
        want[rect.slices()][ink] = np.asarray(PAINT_COLOR, dtype=np.uint8)
    np.testing.assert_array_equal(after, want)


@pytest.mark.parametrize("alpha", [128, 0])
def test_hard_overwrite_text_writes_the_colour_itself_alpha_included(alpha):
    """Today's hard path, translucent and clear colours alike, under a hard
    selection: the colour verbatim at every inked pixel, one history item."""
    doc = _random_rgba_doc()
    # Splits "Hb", placed at x 6 and 22 pixels wide, down the middle.
    cut = 17
    doc.selection = Selection.from_rect(Rect(0, 0, cut, SIZE.h))
    colour = PAINT_COLOR[:3] + (alpha,)
    tool = TextTool()
    tool.set_option("blend", "overwrite")
    before, after, coverage, rect = _landed(tool, doc, colour)
    inked = np.zeros((SIZE.h, SIZE.w), dtype=bool)
    inked[rect.slices()] = coverage > 0
    inked[:, cut:] = False
    assert inked.any() and (~inked[rect.slices()] & (coverage > 0)).any()
    assert (after[inked] == np.asarray(colour, dtype=np.uint8)).all()
    np.testing.assert_array_equal(after[~inked], before[~inked])
    assert len(doc.history.undo_items()) == 1


def test_hard_normal_text_composites_a_translucent_colour():
    """Revert: restore the verbatim hard write (red)."""
    doc = _random_rgba_doc(opaque=True)
    colour = PAINT_COLOR[:3] + (128,)
    before, after, coverage, rect = _landed(TextTool(), doc, colour)
    ink = coverage > 0
    want = composite_over(before[rect.slices()][ink][None], colour, np.ones((1, ink.sum())))[0]
    np.testing.assert_array_equal(after[rect.slices()][ink], want)
    assert (after[rect.slices()][ink][:, 3] == 255).all()


@pytest.mark.parametrize("blend", ["normal", "multiply"])
@pytest.mark.parametrize("antialias", [False, True])
def test_clear_text_outside_overwrite_lands_nothing_and_records_nothing(blend, antialias):
    """Alpha-0 backdrop pixels holding nonzero RGB under the ink: a composite
    would zero that RGB and record an item. Revert: drop the short-circuit (red)."""
    doc = _random_rgba_doc()
    pixels = doc.layers[0].pixels
    pixels[::2, :, 3] = 0
    pixels[::2, :, :3] = np.maximum(pixels[::2, :, :3], 1)
    ctx, recorder, _, _ = context_for(doc)
    ctx.primary_color = PAINT_COLOR[:3] + (0,)
    before = pixels.copy()
    tool = TextTool()
    tool.set_option("blend", blend)
    tool.set_option("rendering", "smooth" if antialias else "hard")
    place(tool, ctx, 6, 8, text="Hb")
    revision = doc.layers[0].revision

    tool.commit(ctx)

    np.testing.assert_array_equal(doc.layers[0].pixels, before)
    assert not doc.history.can_undo
    assert doc.layers[0].revision == revision
    assert recorder.calls == []


@pytest.mark.parametrize("antialias", [False, True])
def test_a_multiply_commit_lands_the_blend_and_the_preview_shows_it(antialias):
    """Over an opaque, non-white backdrop, so Multiply and the scaled block
    cannot coincide. Revert: always show the scaled block (red)."""
    doc = _random_rgba_doc(opaque=True)
    doc.layers[0].pixels[..., :3] //= 2
    ctx, _, preview, _ = context_for(doc)
    tool = TextTool()
    tool.set_option("blend", "multiply")
    tool.set_option("rendering", "smooth" if antialias else "hard")
    before = doc.layers[0].pixels.copy()
    place(tool, ctx, 6, 8, text="Hb")
    shown = preview.last
    origin = tool._origin()
    coverage = tool._coverage.copy()
    rect = Rect(origin.x, origin.y, coverage.shape[1], coverage.shape[0])
    assert shown.rect == rect

    tool.commit(ctx)

    ink = coverage > 0
    after = doc.layers[0].pixels[rect.slices()][ink]
    want = composite_blend(
        before[rect.slices()][ink][None], PAINT_COLOR, coverage[ink][None], BlendMode.MULTIPLY
    )[0]
    np.testing.assert_array_equal(after, want)
    np.testing.assert_array_equal(shown.mask, ink)
    np.testing.assert_array_equal(shown.pixels[ink], after)
    assert (after != np.asarray(PAINT_COLOR, dtype=np.uint8)).any(axis=1).all()


def test_a_multiply_preview_off_the_canvas_keeps_the_scaled_colour():
    """The block's origin sits off the top-left: what lands is composited, the
    off-canvas ink keeps the colour, as nothing lands there anyway."""
    doc = _random_rgba_doc(opaque=True)
    ctx, _, preview, _ = context_for(doc)
    tool = TextTool()
    tool.set_option("blend", "multiply")
    place(tool, ctx, -3, -8, text="Hb")
    shown = preview.last
    assert shown.rect.x < 0 and shown.rect.y < 0
    rect = shown.rect
    local = Rect(-rect.x, -rect.y, rect.w + rect.x, rect.h + rect.y)
    outside = shown.mask.copy()
    outside[local.slices()] = False
    assert outside.any()
    assert (shown.pixels[outside][:, :3] == PAINT_COLOR[:3]).all()
    inside = shown.mask[local.slices()]
    assert (shown.pixels[local.slices()][inside][:, :3] != PAINT_COLOR[:3]).any()


@pytest.mark.parametrize("antialias", [False, True])
def test_a_mirrored_multiply_preview_shows_what_each_copy_lands(antialias):
    """Per part, as the scaled block is: the shown window's inked pixels equal
    the committed layer there, the mirrored copy's included."""
    doc = _random_rgba_doc(opaque=True)
    doc.layers[0].pixels[..., :3] //= 2
    ctx, _, preview, _ = context_for(doc)
    ctx.symmetry = H_ONLY
    tool = TextTool()
    tool.set_option("blend", "multiply")
    tool.set_option("rendering", "smooth" if antialias else "hard")
    place(tool, ctx, 6, 8, text="Hb")
    shown = preview.last
    assert shown.rect.w > SIZE.w // 2, "the window spans both copies"

    tool.commit(ctx)

    landed = doc.layers[0].pixels[shown.rect.slices()]
    np.testing.assert_array_equal(shown.pixels[shown.mask], landed[shown.mask])


def test_a_feathered_selection_softens_hard_text():
    """Each inked pixel lands `composite_over` at the selection's fraction,
    not the full colour. Revert: restore the verbatim hard write (red)."""
    doc = _random_rgba_doc(opaque=True)
    doc.selection = make_selection("feather", SIZE.w, SIZE.h)
    before, after, coverage, rect = _landed(TextTool(), doc, PAINT_COLOR)
    fraction = doc.selection.coverage_window(rect).astype(np.float32) / np.float32(255.0)
    ink = (coverage > 0) & (fraction > 0)
    partial = ink & (fraction < 1)
    assert partial.any(), "the fixture needs fractional coverage under the ink"
    want = composite_over(before[rect.slices()][ink][None], PAINT_COLOR, fraction[ink][None])[0]
    np.testing.assert_array_equal(after[rect.slices()][ink], want)
    assert (after[rect.slices()][partial] != np.asarray(PAINT_COLOR, dtype=np.uint8)).any()


def test_an_indexed_commit_ignores_a_stored_blend():
    results = []
    for blend in ("normal", "overwrite", "multiply"):
        doc = make_indexed_doc()
        ctx = context_for(doc)[0]
        tool = TextTool()
        tool.set_option("blend", blend)
        tool.set_option("rendering", "smooth")
        place(tool, ctx, 6, 8, text="Hb")
        tool.commit(ctx)
        assert tool.option("blend") == blend
        results.append(doc.layers[0].pixels.copy())
    assert all(np.array_equal(results[0], result) for result in results[1:])
    assert (results[0] == PAINT_INDEX).any()
