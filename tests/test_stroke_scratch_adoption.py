"""The large-canvas path through the scratch machinery: `StrokeTool` and
`BrushTool` above `scratch.py`'s `CLONE_THRESHOLD_BYTES` gate, where a stroke
opens a `TileScratch` instead of cloning the whole layer.

`test_tools.py` and `test_brush_tool.py` stay on small canvases, so every one
of their strokes exercises `CloneScratch`, which is designed to be
byte-identical to the pre-scratch whole-clone behaviour. Nothing there ever
reaches `TileScratch`, hence this separate module.
"""

from __future__ import annotations

import numpy as np
import pytest

from daubed.core.document import Document
from daubed.core.geometry import Rect, Size, Symmetry
from daubed.core.history.pixel_diff import PixelDiffItem
from daubed.core.history.scratch import CLONE_THRESHOLD_BYTES
from daubed.core.history.snapshot import SnapshotItem
from daubed.core.layer import Layer, PixelKind
from daubed.core.palette import Palette
from daubed.tools.base import ToolContext
from daubed.tools.brush import BrushTool
from daubed.tools.pencil import PencilTool

#: Comfortably above CLONE_THRESHOLD_BYTES (4 MiB) for both pixel kinds:
#: 2100x2100 index8 is ~4.4 MB and RGBA8 is ~17.6 MB.
LARGE_SIZE = Size(2100, 2100)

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


def make_large_indexed_doc() -> Document:
    layer = Layer(
        pixels=np.full((LARGE_SIZE.h, LARGE_SIZE.w), BACKGROUND_INDEX, dtype=np.uint8),
        name="L0",
    )
    return Document(
        size=LARGE_SIZE, kind=PixelKind.INDEX8, layers=[layer], palette=make_palette()
    )


def make_large_rgba_doc(fill=BACKGROUND_COLOR) -> Document:
    layer = Layer(
        pixels=np.full((LARGE_SIZE.h, LARGE_SIZE.w, 4), fill, dtype=np.uint8), name="L0"
    )
    return Document(size=LARGE_SIZE, kind=PixelKind.RGBA8, layers=[layer])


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
    )
    return ctx, recorder


def painted_value(doc: Document):
    return PAINT_INDEX if doc.kind is PixelKind.INDEX8 else PAINT_COLOR


DOC_MAKERS = {"indexed": make_large_indexed_doc, "rgba": make_large_rgba_doc}


def test_the_fixture_is_actually_above_the_clone_gate():
    """The premise every other test in this module rests on."""
    assert make_large_indexed_doc().layers[0].pixels.nbytes >= CLONE_THRESHOLD_BYTES
    assert make_large_rgba_doc().layers[0].pixels.nbytes >= CLONE_THRESHOLD_BYTES


# ----------------------------------------------------------------------
# 1. A small stroke on a large layer records a PixelDiffItem, not a snapshot
# ----------------------------------------------------------------------


@pytest.mark.parametrize("kind", sorted(DOC_MAKERS))
def test_a_small_stroke_on_a_large_layer_is_a_pixel_diff(kind):
    doc = DOC_MAKERS[kind]()
    ctx, _ = context_for(doc)
    tool = PencilTool()
    tool.on_press(ctx, 1000, 1000)
    tool.on_move(ctx, 1010, 1005)
    tool.on_release(ctx, 1010, 1005)

    items = doc.history.undo_items()
    assert len(items) == 1
    assert isinstance(items[0], PixelDiffItem)
    assert not isinstance(items[0], SnapshotItem)


# ----------------------------------------------------------------------
# 2. Undo/redo on that stroke restores pixels byte for byte
# ----------------------------------------------------------------------


@pytest.mark.parametrize("kind", sorted(DOC_MAKERS))
def test_undo_and_redo_restore_pixels_byte_for_byte_on_a_large_layer(kind):
    doc = DOC_MAKERS[kind]()
    before = doc.layers[0].pixels.copy()
    ctx, _ = context_for(doc)
    tool = PencilTool()
    tool.on_press(ctx, 1000, 1000)
    tool.on_move(ctx, 1010, 1005)
    tool.on_release(ctx, 1010, 1005)
    after = doc.layers[0].pixels.copy()
    assert not np.array_equal(before, after)

    doc.history.undo(doc)
    np.testing.assert_array_equal(doc.layers[0].pixels, before)
    doc.history.redo(doc)
    np.testing.assert_array_equal(doc.layers[0].pixels, after)


# ----------------------------------------------------------------------
# 3. Cancelling that stroke invalidates a narrow rect, not the whole canvas
# ----------------------------------------------------------------------


@pytest.mark.parametrize("kind", sorted(DOC_MAKERS))
def test_cancelling_a_stroke_invalidates_a_rect_proportional_to_the_dab(kind):
    """The payoff of the whole scratch adoption: a stroke cancel on a large canvas must
    not fall back to a document-sized invalidate. Verified by temporarily
    reverting `on_cancel` to `ctx.invalidate(ctx.document.rect, self._layer)`
    and confirming this specific test goes red.
    """
    doc = DOC_MAKERS[kind]()
    before = doc.layers[0].pixels.copy()
    ctx, recorder = context_for(doc)
    tool = PencilTool()
    tool.on_press(ctx, 1000, 1000)
    tool.on_move(ctx, 1010, 1005)
    tool.on_cancel(ctx)

    np.testing.assert_array_equal(doc.layers[0].pixels, before)
    assert not doc.history.can_undo

    # The cancel's own invalidate is the last call recorded, after the
    # press's and the move's. It must stay close to the dab's own size, not
    # balloon out to the whole document.
    last_rect = recorder.calls[-1][0]
    assert last_rect.w * last_rect.h < doc.rect.w * doc.rect.h // 4


# ----------------------------------------------------------------------
# 4. A brush stroke on a large layer still composites overlapping dabs
#    idempotently: `before` now comes from `scratch.window()`.
# ----------------------------------------------------------------------


def test_overlapping_dabs_on_a_large_layer_do_not_darken():
    doc = make_large_rgba_doc(fill=(0, 0, 0, 0))
    ctx, _ = context_for(doc)
    tool = BrushTool()
    tool.set_option("size", 13)
    tool.set_option("hardness", 30)
    tool.on_press(ctx, 1000, 1000)
    tool.on_move(ctx, 1000, 1020)
    tool.on_move(ctx, 1000, 1000)
    tool.on_release(ctx, 1000, 1000)
    crossing = doc.layers[0].pixels[1000, 1000]

    once_doc = make_large_rgba_doc(fill=(0, 0, 0, 0))
    once_ctx, _ = context_for(once_doc)
    once_tool = BrushTool()
    once_tool.set_option("size", 13)
    once_tool.set_option("hardness", 30)
    once_tool.on_press(once_ctx, 1000, 1000)
    once_tool.on_move(once_ctx, 1000, 1020)
    once_tool.on_release(once_ctx, 1000, 1020)

    assert np.array_equal(crossing, once_doc.layers[0].pixels[1000, 1000])


# ----------------------------------------------------------------------
# 5. A mirrored stroke notes every copy, not just the original: its twin
#    lands in tiles the original never touches.
# ----------------------------------------------------------------------

MIRROR_TOOLS = {
    "pencil": lambda: PencilTool(),
    "brush": lambda: _soft_brush(),
}


def _soft_brush() -> BrushTool:
    tool = BrushTool()
    tool.set_option("size", 13)
    tool.set_option("hardness", 30)
    return tool


@pytest.mark.parametrize("tool_name", sorted(MIRROR_TOOLS))
@pytest.mark.parametrize("kind", sorted(DOC_MAKERS))
def test_a_mirrored_stroke_undoes_and_cancels_both_halves_on_a_large_layer(
    kind, tool_name
):
    doc = DOC_MAKERS[kind]()
    before = doc.layers[0].pixels.copy()
    ctx, _ = context_for(doc)
    ctx.symmetry = Symmetry(horizontal=True)
    tool = MIRROR_TOOLS[tool_name]()
    tool.on_press(ctx, 100, 1000)
    tool.on_move(ctx, 110, 1005)
    tool.on_release(ctx, 110, 1005)
    after = doc.layers[0].pixels.copy()
    twin = LARGE_SIZE.w - 1 - 100
    assert not np.array_equal(after[1000, twin], before[1000, twin])
    assert np.array_equal(after, np.flip(after, axis=1))

    assert len(doc.history.undo_items()) == 1
    doc.history.undo(doc)
    np.testing.assert_array_equal(doc.layers[0].pixels, before)
    doc.history.redo(doc)
    np.testing.assert_array_equal(doc.layers[0].pixels, after)

    cancelled = DOC_MAKERS[kind]()
    ctx, _ = context_for(cancelled)
    ctx.symmetry = Symmetry(horizontal=True)
    tool = MIRROR_TOOLS[tool_name]()
    tool.on_press(ctx, 100, 1000)
    tool.on_move(ctx, 110, 1005)
    tool.on_cancel(ctx)
    np.testing.assert_array_equal(cancelled.layers[0].pixels, before)
    assert not cancelled.history.can_undo


# ----------------------------------------------------------------------
# 6. A tiled stroke notes its wrapped copies too: across the right edge
#    they land in tile column 0, which the stroke itself never reaches.
# ----------------------------------------------------------------------


@pytest.mark.parametrize("tool_name", sorted(MIRROR_TOOLS))
@pytest.mark.parametrize("kind", sorted(DOC_MAKERS))
def test_a_tiled_stroke_undoes_and_cancels_both_edges_on_a_large_layer(
    kind, tool_name
):
    """**Control: noting only the primary.** The stroke runs from two pixels
    inside the right edge out onto the ring, so its dabs sit in tile column 16
    and their wrapped copies in column 0: nothing but each copy's own note has
    captured that tile, and a small layer's whole clone would hide the miss."""
    w = LARGE_SIZE.w
    doc = DOC_MAKERS[kind]()
    before = doc.layers[0].pixels.copy()
    ctx, _ = context_for(doc)
    ctx.symmetry = Symmetry(tile_horizontal=True)
    tool = MIRROR_TOOLS[tool_name]()
    tool.on_press(ctx, w - 2, 1000)
    tool.on_move(ctx, w + 1, 1004)
    tool.on_release(ctx, w + 1, 1004)
    after = doc.layers[0].pixels.copy()
    rows = slice(990, 1015)
    assert not np.array_equal(after[rows, :2], before[rows, :2]), "nothing wrapped"
    assert not np.array_equal(after[rows, -2:], before[rows, -2:])

    assert len(doc.history.undo_items()) == 1
    doc.history.undo(doc)
    np.testing.assert_array_equal(doc.layers[0].pixels, before)
    doc.history.redo(doc)
    np.testing.assert_array_equal(doc.layers[0].pixels, after)

    cancelled = DOC_MAKERS[kind]()
    ctx, _ = context_for(cancelled)
    ctx.symmetry = Symmetry(tile_horizontal=True)
    tool = MIRROR_TOOLS[tool_name]()
    tool.on_press(ctx, w - 2, 1000)
    tool.on_move(ctx, w + 1, 1004)
    tool.on_cancel(ctx)
    np.testing.assert_array_equal(cancelled.layers[0].pixels, before)
    assert not cancelled.history.can_undo
