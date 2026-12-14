"""Frame View: one layer shown on its own, with onion-skin ghosts under it.

The painted canvas is checked against `reference_frame_view` below, a slow
float composite written from the rules directly (palette entries
premultiplied by hand, neighbours listed by hand) rather than from the
module under test. Keep it: a renderer defect shows up here and nowhere
else, since a wrong frame still paints something plausible.
"""

from __future__ import annotations

import numpy as np
import pytest
from PyQt5.QtCore import QRectF
from PyQt5.QtGui import QImage, QPainter
from PyQt5.QtWidgets import QStyleOptionGraphicsItem

from daubed.core.document import Document
from daubed.core.geometry import Rect, Size
from daubed.core.history import commands
from daubed.core.layer import FrameInfo, Layer, PixelKind, next_uid
from daubed.core.layer_tree import LayerGroup
from daubed.core.palette import Palette
from daubed.core.preview import TransformPreview
from daubed.io import gif_doc
from daubed.ops.palette_space import apply_rgb_transform, lut_transform
from daubed.render import frame_view
from daubed.render.compositor import DocumentCompositor
from daubed.render.frame_view import (
    FrameViewCache,
    OnionSkin,
    expand_layer,
    falloff,
    onion_neighbours,
)
from daubed.ui.canvas_widget import CanvasItem
from daubed.ui.layers_panel import MIN_FRAME_DELAY_MS

SIZE = Size(20, 16)
#: Not 0, so a blank assumed to be index 0 paints an opaque colour.
TRANSPARENT = 5
#: An opaque entry with the transparent entry's exact RGB.
DUPLICATE = 7


def make_palette() -> Palette:
    entries = np.array(
        [
            [200, 20, 20, 255],
            [20, 20, 200, 255],
            [20, 200, 20, 255],
            [220, 220, 20, 255],
            [20, 220, 220, 128],
            [90, 40, 160, 0],
            [120, 60, 30, 255],
            [90, 40, 160, 255],
        ],
        dtype=np.uint8,
    )
    return Palette(entries=entries, trns_length=8)


def indexed_frame(value: int, rect: Rect, name: str, *, visible=True) -> Layer:
    pixels = np.full((SIZE.h, SIZE.w), TRANSPARENT, dtype=np.uint8)
    pixels[rect.slices()] = value
    # A duplicate-RGB pixel in every frame, which must stay opaque.
    pixels[SIZE.h - 3, SIZE.w - 3] = DUPLICATE
    return Layer(pixels=pixels, name=name, visible=visible, frame=FrameInfo(100))


def indexed_animation() -> Document:
    """Five layers, one hidden in the middle: frames a, b, (hidden), c, d."""
    layers = [
        indexed_frame(0, Rect(2, 2, 8, 6), "a"),
        indexed_frame(1, Rect(4, 3, 8, 6), "b"),
        indexed_frame(6, Rect(1, 1, 5, 4), "hidden", visible=False),
        indexed_frame(3, Rect(6, 5, 8, 6), "c"),
        indexed_frame(4, Rect(8, 6, 8, 6), "d"),
    ]
    return Document(
        size=SIZE,
        kind=PixelKind.INDEX8,
        layers=layers,
        palette=make_palette(),
        loop_count=0,
    )


def rgba_frame(colour, rect: Rect, name: str, *, visible=True) -> Layer:
    pixels = np.zeros((SIZE.h, SIZE.w, 4), dtype=np.uint8)
    pixels[rect.slices()] = colour
    # A soft edge, so premultiplication is exercised.
    pixels[rect.y, rect.x : rect.x + rect.w, 3] = 90
    return Layer(pixels=pixels, name=name, visible=visible, opacity=0.4)


def rgba_animation() -> Document:
    layers = [
        rgba_frame((250, 30, 30, 255), Rect(2, 2, 8, 6), "a"),
        rgba_frame((30, 30, 250, 200), Rect(4, 3, 8, 6), "b"),
        rgba_frame((30, 250, 30, 255), Rect(1, 1, 5, 4), "hidden", visible=False),
        rgba_frame((240, 240, 30, 160), Rect(6, 5, 8, 6), "c"),
        rgba_frame((30, 240, 240, 255), Rect(8, 6, 8, 6), "d"),
    ]
    return Document(size=SIZE, kind=PixelKind.RGBA8, layers=layers, palette=None)


# ----------------------------------------------------------------------
# The slow reference
# ----------------------------------------------------------------------


def straight_rgba(doc: Document, index: int) -> np.ndarray:
    layer = doc.layers[index]
    if layer.kind is PixelKind.INDEX8:
        return doc.palette.entries[layer.pixels].astype(np.float64)
    return layer.pixels.astype(np.float64)


def reference_frame_view(doc: Document, backdrop: np.ndarray, draws) -> np.ndarray:
    """`draws` is `[(layer index, opacity), ...]` bottom first. Returns
    premultiplied `(h, w, 4)` float ARGB channels as `(a, r, g, b)`."""
    out = backdrop.astype(np.float64)
    for index, opacity in draws:
        rgba = straight_rgba(doc, index)
        alpha = rgba[..., 3] / 255.0
        src = np.empty_like(out)
        src[..., 0] = rgba[..., 3]
        for channel in range(3):
            src[..., channel + 1] = rgba[..., channel] * alpha
        src *= opacity
        out = src + out * (1.0 - src[..., :1] / 255.0)
    return out


def argb_channels(image: QImage) -> np.ndarray:
    """`(h, w, 4)` as `(a, r, g, b)`, read with one `constBits()`."""
    image = image.convertToFormat(QImage.Format_ARGB32_Premultiplied)
    ptr = image.constBits()
    ptr.setsize(image.sizeInBytes())
    words = np.frombuffer(ptr, dtype=np.uint32).reshape(
        image.height(), image.bytesPerLine() // 4
    )[:, : image.width()]
    return np.stack(
        [(words >> shift) & 0xFF for shift in (24, 16, 8, 0)], axis=-1
    ).astype(np.float64)


def paint(item: CanvasItem, size: Size = SIZE) -> QImage:
    image = QImage(size.w, size.h, QImage.Format_ARGB32_Premultiplied)
    image.fill(0)
    option = QStyleOptionGraphicsItem()
    option.exposedRect = QRectF(0.0, 0.0, float(size.w), float(size.h))
    painter = QPainter(image)
    item.paint(painter, option)
    painter.end()
    return image


def item_for(doc: Document, *, frame_view_on=True, onion=None) -> CanvasItem:
    item = CanvasItem(DocumentCompositor(doc))
    item.set_frame_view_enabled(frame_view_on)
    if onion is not None:
        item.set_onion_skin(onion)
    return item


def backdrop(kind: PixelKind) -> np.ndarray:
    """The checkerboard and outline alone: an all-transparent document."""
    if kind is PixelKind.INDEX8:
        doc = Document(
            size=SIZE,
            kind=kind,
            layers=[Layer(pixels=np.full((SIZE.h, SIZE.w), TRANSPARENT, np.uint8))],
            palette=make_palette(),
        )
    else:
        doc = Document(
            size=SIZE,
            kind=kind,
            layers=[Layer(pixels=np.zeros((SIZE.h, SIZE.w, 4), np.uint8))],
        )
    return argb_channels(paint(item_for(doc, frame_view_on=False)))


def interior(array: np.ndarray) -> np.ndarray:
    """Clear of the image's edge rows and columns. The extent outline frames
    the image from just outside now, so this is margin, not a necessity."""
    return array[1:-1, 1:-1]


def assert_matches_reference(doc, item, draws):
    got = argb_channels(paint(item))
    want = reference_frame_view(doc, backdrop(doc.kind), draws)
    # `setOpacity` works in 1/256 steps, so a ghost can round one or two off.
    difference = np.abs(interior(got) - np.rint(interior(want)))
    assert difference.max() <= 2, np.argwhere(difference > 2)[:5]


@pytest.fixture(autouse=True)
def _app(qapp):
    """Painting builds a QPixmap, which needs the application first."""
    return qapp


DOCS = pytest.mark.parametrize(
    "make_doc", [indexed_animation, rgba_animation], ids=["index8", "rgba8"]
)


# ----------------------------------------------------------------------
# Which layers are shown
# ----------------------------------------------------------------------


def test_neighbours_run_outward_from_the_active_frame_and_skip_hidden_layers():
    doc = indexed_animation()
    # Visible frames are layers 0, 1, 3, 4.
    assert onion_neighbours(doc, 3, 1, 1) == ([1], [4])
    assert onion_neighbours(doc, 3, 2, 2) == ([1, 0], [4])
    assert onion_neighbours(doc, 1, 1, 1) == ([0], [3])


def test_a_hidden_active_layer_sits_between_its_nearest_visible_neighbours():
    doc = indexed_animation()
    assert onion_neighbours(doc, 2, 1, 1) == ([1], [3])
    assert onion_neighbours(doc, 2, 3, 3) == ([1, 0], [3, 4])


def test_onion_stops_at_the_ends_unless_it_wraps():
    doc = indexed_animation()
    assert onion_neighbours(doc, 0, 2, 2) == ([], [1, 3])
    assert onion_neighbours(doc, 0, 1, 1, wrap=True) == ([4], [1])
    # Four frames around frame 0: each other frame once, never frame 0 itself.
    past, future = onion_neighbours(doc, 0, 5, 5, wrap=True)
    assert sorted(past + future) == [1, 3, 4]


def test_falloff_is_weaker_farther_out():
    assert falloff(0.35, 1, 1) == pytest.approx(0.175)
    assert falloff(0.6, 1, 2) > falloff(0.6, 2, 2) > 0


def test_expansion_honours_a_transparent_index_that_is_not_zero():
    doc = indexed_animation()
    expanded = expand_layer(doc.layers[0], doc.palette)
    assert expanded[0, 0] == 0
    assert expanded[3, 3] >> 24 == 255
    # Same RGB as the transparent entry, and still opaque.
    assert expanded[SIZE.h - 3, SIZE.w - 3] >> 24 == 255


# ----------------------------------------------------------------------
# The painted canvas against the reference
# ----------------------------------------------------------------------


@DOCS
def test_frame_view_paints_the_active_layer_alone_at_full_strength(make_doc):
    doc = make_doc()
    doc.active_index = 3
    # Layer opacity (0.4 on the truecolour fixture) is the stack's business.
    assert_matches_reference(doc, item_for(doc), [(3, 1.0)])


@DOCS
def test_onion_skin_draws_its_neighbours_faded_under_the_active_frame(make_doc):
    doc = make_doc()
    doc.active_index = 3
    onion = OnionSkin(enabled=True, before=2, after=1, opacity=0.6, tint=False)
    # Frames 0, 1, (2 hidden), 3, 4: farthest first, then nearer, then active.
    draws = [
        (0, 0.6 * (1 - 2 / 3)),
        (1, 0.6 * (1 - 1 / 3)),
        (4, 0.6 * (1 - 1 / 2)),
        (3, 1.0),
    ]
    assert_matches_reference(doc, item_for(doc, onion=onion), draws)


@DOCS
def test_a_hidden_active_layer_is_still_shown_with_visible_neighbours(make_doc):
    doc = make_doc()
    doc.active_index = 2
    onion = OnionSkin(enabled=True, before=1, after=1, opacity=0.5, tint=False)
    draws = [(1, 0.25), (3, 0.25), (2, 1.0)]
    assert_matches_reference(doc, item_for(doc, onion=onion), draws)


def test_frame_view_off_paints_the_composite():
    doc = indexed_animation()
    doc.active_index = 0
    on = argb_channels(paint(item_for(doc)))
    off = argb_channels(paint(item_for(doc, frame_view_on=False)))
    # Layer d's colour sits at (10, 12) in the composite and nowhere in a.
    assert not np.array_equal(on[10, 12], off[10, 12])


def test_the_tint_warms_the_past_and_cools_the_future():
    doc = rgba_animation()
    grey = (128, 128, 128, 255)
    for index in (1, 3, 4):
        doc.layers[index].pixels[...] = grey
        doc.layers[index].touch()
    doc.active_index = 3
    # The active frame is transparent in one corner, so the ghosts show.
    doc.layers[3].pixels[0:3, 0:3] = 0
    doc.layers[3].touch()
    onion = OnionSkin(enabled=True, before=1, after=0, opacity=0.9, tint=True)
    past = argb_channels(paint(item_for(doc, onion=onion)))[1, 1]
    onion = OnionSkin(enabled=True, before=0, after=1, opacity=0.9, tint=True)
    future = argb_channels(paint(item_for(doc, onion=onion)))[1, 1]
    assert past[1] > past[3] + 40
    assert future[3] > future[1] + 40


def paint_minified(item: CanvasItem) -> np.ndarray:
    image = QImage(SIZE.w // 2, SIZE.h // 2, QImage.Format_ARGB32_Premultiplied)
    image.fill(0)
    option = QStyleOptionGraphicsItem()
    option.exposedRect = QRectF(0.0, 0.0, float(SIZE.w), float(SIZE.h))
    painter = QPainter(image)
    painter.scale(0.5, 0.5)
    item.paint(painter, option)
    painter.end()
    return argb_channels(image)


def test_a_minified_frame_view_shows_the_frame_not_the_composite(qapp):
    doc = indexed_animation()
    doc.active_index = 0
    empty = indexed_animation()
    for layer in empty.layers:
        layer.pixels[...] = TRANSPARENT
    # Frames c and d cover document (12, 10); frame a is empty there.
    on = paint_minified(item_for(doc))[5, 6]
    off = paint_minified(item_for(doc, frame_view_on=False))[5, 6]
    bare = paint_minified(item_for(empty, frame_view_on=False))[5, 6]
    assert np.array_equal(on, bare)
    assert not np.array_equal(off, bare)


# ----------------------------------------------------------------------
# Staleness
# ----------------------------------------------------------------------


def test_a_palette_edit_recolours_a_cached_frame():
    doc = indexed_animation()
    doc.active_index = 0
    item = item_for(doc)
    before = argb_channels(paint(item))[4, 4]
    assert before[1] == 200
    entries = doc.palette.entries.copy()
    entries[0] = (10, 250, 10, 255)
    commands.set_palette(doc, Palette(entries=entries, trns_length=8))
    after = argb_channels(paint(item))[4, 4]
    assert (after[1], after[2]) == (10, 250)


def test_a_stroke_updates_only_its_own_rect_of_a_cached_frame(monkeypatch):
    doc = indexed_animation()
    doc.active_index = 0
    item = item_for(doc)
    paint(item)
    calls = []
    real = frame_view.expand_layer

    def counting(layer, palette):
        calls.append(layer.uid)
        return real(layer, palette)

    monkeypatch.setattr(frame_view, "expand_layer", counting)
    layer = doc.layers[0]
    layer.pixels[12:14, 14:16] = 1
    layer.touch()
    item.acknowledge_frame_change(Rect(14, 12, 2, 2), layer)
    got = argb_channels(paint(item))
    assert calls == []
    assert got[13, 15][3] == 200  # entry 1's blue


def test_a_stroke_with_the_onion_on_leaves_no_stale_ghost(monkeypatch):
    """Each paint equals a fresh item's: the stroke shows under the ghosts, and
    once the painted frame is itself a tinted ghost, the ghost shows it too."""
    doc = indexed_animation()
    onion = OnionSkin(enabled=True, before=1, after=1, tint=True)
    item = item_for(doc, onion=onion)

    def assert_fresh():
        want = argb_channels(paint(item_for(doc, onion=onion)))
        assert np.array_equal(argb_channels(paint(item)), want), doc.active_index

    # Layer 3 is a tinted ghost of frame 4 before it is painted on.
    for active in (3, 4, 3):
        doc.active_index = active
        assert_fresh()
    calls = []
    real = frame_view.expand_layer
    monkeypatch.setattr(
        frame_view,
        "expand_layer",
        lambda layer, palette: calls.append(layer.uid) or real(layer, palette),
    )
    layer = doc.layers[3]
    layer.pixels[4:12, 2:14] = 1
    layer.touch()
    item.acknowledge_frame_change(Rect(2, 4, 12, 8), layer)
    paint(item)
    assert layer.uid not in calls, "the narrow update is the path under test"

    for active in (3, 4, 1):
        doc.active_index = active
        assert_fresh()


def test_an_unacknowledged_change_before_a_stroke_re_expands_the_whole_frame():
    """The cache is only refreshed when a frame is shown, so a stroke's
    acknowledgement is honoured only if nothing moved before it."""
    doc = indexed_animation()
    doc.active_index = 0
    item = item_for(doc)
    paint(item)
    layer = doc.layers[0]
    # An edit nobody acknowledged, far from the stroke below.
    layer.pixels[1, 1] = 1
    layer.touch()
    layer.pixels[12:14, 14:16] = 1
    layer.touch()
    item.acknowledge_frame_change(Rect(14, 12, 2, 2), layer)
    got = argb_channels(paint(item))
    assert got[1, 1][3] == 200
    assert got[13, 15][3] == 200


def test_the_cache_holds_only_what_the_last_paint_showed():
    doc = indexed_animation()
    doc.active_index = 3
    item = item_for(
        doc, onion=OnionSkin(enabled=True, before=1, after=1, tint=False)
    )
    paint(item)
    cache = item._frame_cache
    assert {layer.uid for layer in doc.layers if layer.uid in cache} == {
        doc.layers[i].uid for i in (1, 3, 4)
    }
    item.set_onion_skin(OnionSkin(enabled=False))
    paint(item)
    assert len(cache) == 1 and doc.layers[3].uid in cache


# ----------------------------------------------------------------------
# An operation preview in Frame View previews the shown frame
# ----------------------------------------------------------------------


def _invert_spec(doc: Document) -> TransformPreview:
    return TransformPreview(
        layer_uid=doc.layers[doc.active_index].uid,
        transform=lut_transform(np.tile(np.arange(255, -1, -1, dtype=np.uint8), (3, 1))),
    )


def _applied(make_doc, active: int) -> Document:
    """The same animation with the invert applied for real: the oracle."""
    doc = make_doc()
    doc.active_index = active
    spec = _invert_spec(doc)
    apply_rgb_transform(doc, spec.transform, description="Invert")
    return doc


@DOCS
def test_a_preview_in_frame_view_paints_the_previewed_frame_alone(make_doc):
    """The shown frame, previewed, and nothing of the frame above it: the
    preview used to be the whole stack flattened, so Frame View stepped aside
    for it and every other frame came back while a dialog was open."""
    doc = make_doc()
    doc.active_index = 3
    item = item_for(doc)
    item.set_preview(_invert_spec(doc))
    got = argb_channels(paint(item))
    want = reference_frame_view(_applied(make_doc, 3), backdrop(doc.kind), [(3, 1.0)])
    difference = np.abs(interior(got) - np.rint(interior(want)))
    assert difference.max() <= 2, np.argwhere(difference > 2)[:5]


@DOCS
def test_the_onion_ghosts_stay_unpreviewed_under_a_previewed_frame(make_doc):
    """Ghosts are drawn from the frame cache as they are; only the shown frame
    is previewed. On an indexed image that means a palette adjustment leaves
    the ghosts in the old colours until it is applied."""
    doc = make_doc()
    doc.active_index = 3
    onion = OnionSkin(enabled=True, before=1, after=1, opacity=0.5, tint=False)
    item = item_for(doc, onion=onion)
    item.set_preview(_invert_spec(doc))
    got = argb_channels(paint(item))
    ghosts = reference_frame_view(make_doc(), backdrop(doc.kind), [(1, 0.25), (4, 0.25)])
    want = reference_frame_view(_applied(make_doc, 3), ghosts, [(3, 1.0)])
    difference = np.abs(interior(got) - np.rint(interior(want)))
    assert difference.max() <= 2, np.argwhere(difference > 2)[:5]


def test_a_minified_preview_in_frame_view_shows_the_previewed_frame(qapp):
    """Below 1:1 the preview is a whole-document proxy and stands in for the
    shown frame before the reduction. Read at the middle of frame c, which is
    previewed, and at a cell only frame d covers, which Frame View on c must
    leave empty whether or not a preview is up."""
    doc = indexed_animation()
    doc.active_index = 3
    item = item_for(doc)
    item.set_preview(_invert_spec(doc))
    got = paint_minified(item)
    oracle = paint_minified(item_for(_applied(indexed_animation, 3)))
    unpreviewed = paint_minified(item_for(indexed_animation()))
    empty = indexed_animation()
    for layer in empty.layers:
        layer.pixels[...] = TRANSPARENT
    bare = paint_minified(item_for(empty, frame_view_on=False))
    # Frame c spans document (6..13, 5..10); (10, 8) is its middle.
    assert np.array_equal(got[4, 5], oracle[4, 5])
    assert not np.array_equal(got[4, 5], unpreviewed[4, 5])
    # Only frame d reaches document (15, 11).
    assert np.array_equal(got[5, 7], bare[5, 7])


class _HeldExecutor:
    """Takes a build and never runs it, so whatever buffer the canvas already
    holds is all a paint has."""

    def __init__(self) -> None:
        self.submitted = []

    def submit(self, build, token, on_done) -> None:
        self.submitted.append(build)


def test_a_preview_built_without_frame_view_is_not_shown_over_a_frame():
    """A composite preview still in hand when Frame View turns on, its frame
    build not back yet: blitting it would paint every other frame over the
    shown one, so the shown frame goes up unpreviewed until the build lands."""
    doc = indexed_animation()
    doc.active_index = 3
    item = item_for(doc, frame_view_on=False)
    item.set_preview(_invert_spec(doc))
    paint(item)
    assert item._preview_buffer is not None, "a composite buffer was built"
    held = _HeldExecutor()
    item.set_preview_executor(held)
    item.set_frame_view_enabled(True)
    got = argb_channels(paint(item))
    assert held.submitted, "the frame build was asked for"
    want = reference_frame_view(doc, backdrop(doc.kind), [(3, 1.0)])
    difference = np.abs(interior(got) - np.rint(interior(want)))
    assert difference.max() <= 2, np.argwhere(difference > 2)[:5]


def test_frame_cache_key_ignores_the_palette_for_a_truecolour_layer():
    layer = rgba_animation().layers[0]
    assert FrameViewCache.key(layer, 1) == FrameViewCache.key(layer, 2)


# ----------------------------------------------------------------------
# In the window
# ----------------------------------------------------------------------


def open_in(window, doc):
    window._adopt_document(doc, None, append=True)


def test_frame_view_is_off_by_default_and_the_view_menu_toggles_it(window):
    assert window._frame_view_action.isChecked() is False
    assert window.canvas.frame_view_enabled is False
    window._actions["view-frames"].setChecked(True)
    assert window.canvas.frame_view_enabled is True


def test_opening_an_animation_turns_frame_view_on_and_switching_leaves_it(window):
    still = indexed_animation()
    still.loop_count = None
    for layer in still.layers:
        layer.frame = None
    open_in(window, still)
    assert window.canvas.frame_view_enabled is False
    open_in(window, indexed_animation())
    assert window.canvas.frame_view_enabled is True
    window.activate_document(0)
    assert window.canvas.frame_view_enabled is True
    window._frame_view_action.setChecked(False)
    window.activate_document(1)
    assert window.canvas.frame_view_enabled is False


def test_toggling_frame_view_records_nothing_and_hides_nothing(window, tmp_path):
    doc = indexed_animation()
    open_in(window, doc)
    before_gif = tmp_path / "before.gif"
    gif_doc.save(doc, before_gif)
    undo_before = list(doc.history.undo_items())
    visible_before = [layer.visible for layer in doc.layers]

    for checked in (False, True, False, True):
        window._frame_view_action.setChecked(checked)
        window.layers_panel.list.setCurrentRow(1)
        window.canvas.viewport().grab()

    assert list(doc.history.undo_items()) == undo_before
    assert [layer.visible for layer in doc.layers] == visible_before
    after_gif = tmp_path / "after.gif"
    gif_doc.save(doc, after_gif)
    assert after_gif.read_bytes() == before_gif.read_bytes()


def test_a_real_pencil_stroke_never_re_expands_the_whole_frame(window, monkeypatch):
    """The tool side of the acknowledgement: each segment touches once and
    names its layer, so the cache's one-revision-behind check holds."""
    doc = indexed_animation()
    open_in(window, doc)
    window.select_tool("pencil")
    doc.active_index = 0
    canvas = window.canvas
    canvas.viewport().grab()
    calls = []
    real = frame_view.expand_layer

    def counting(layer, palette):
        calls.append(layer.uid)
        return real(layer, palette)

    monkeypatch.setattr(frame_view, "expand_layer", counting)
    context = canvas.tool_context()
    tool = canvas.tool
    canvas._stroking = True
    revision = doc.layers[0].revision
    tool.on_press(context, 3, 12)
    canvas.viewport().grab()
    for x in range(4, 12):
        tool.on_move(context, x, 12)
        canvas.viewport().grab()
    assert doc.layers[0].revision > revision
    assert calls == []
    canvas._stroking = False
    tool.on_release(context, 11, 12)
    canvas.stroke_finished.emit()


def test_selecting_a_row_repaints_the_canvas(window, qapp, monkeypatch):
    open_in(window, indexed_animation())
    item = window.canvas._item
    updates = []
    real = item.update

    def counting(*args):
        updates.append(args)
        return real(*args)

    monkeypatch.setattr(item, "update", counting)
    window.layers_panel.list.setCurrentRow(0)
    assert updates


# ----------------------------------------------------------------------
# The frame row and frame stepping, through the window
# ----------------------------------------------------------------------


@pytest.mark.parametrize("command_id, expected", [("frame-next", 1), ("frame-prev", 4)])
def test_the_step_commands_repaint_the_canvas_and_move_the_row(
    window, monkeypatch, command_id, expected
):
    doc = indexed_animation()
    open_in(window, doc)
    window.layers_panel.list.setCurrentRow(window.layers_panel._row_for(0))
    item = window.canvas._item
    updates = []
    real = item.update

    def counting(*args):
        updates.append(args)
        return real(*args)

    monkeypatch.setattr(item, "update", counting)
    window._actions[command_id].trigger()
    assert doc.active_index == expected
    assert window.layers_panel.list.currentRow() == window.layers_panel._row_for(expected)
    assert updates


def test_the_step_keys_are_comma_and_period(window):
    from PyQt5.QtGui import QKeySequence

    assert window._actions["frame-prev"].shortcut() == QKeySequence(",")
    assert window._actions["frame-next"].shortcut() == QKeySequence(".")
    assert window._actions["view-onion-skin"].shortcut().isEmpty()


def test_comma_period_and_the_row_buttons_step_past_a_hidden_layer_and_wrap(window):
    """The keys through Qt's shortcut dispatch, which a direct trigger skips:
    a clash with another enabled action would leave both keys dead."""
    from PyQt5.QtCore import Qt
    from PyQt5.QtTest import QTest
    from PyQt5.QtWidgets import QApplication

    doc = indexed_animation()
    open_in(window, doc)
    panel = window.layers_panel
    panel.list.setCurrentRow(panel._row_for(1))
    window.show()
    QApplication.setActiveWindow(window)
    QTest.qWaitForWindowExposed(window)
    window.canvas.setFocus(Qt.OtherFocusReason)

    visited = []
    for key in (Qt.Key_Period, Qt.Key_Period, Qt.Key_Period, Qt.Key_Comma):
        QTest.keyClick(window.canvas, key)
        visited.append(doc.active_index)
    for button in (panel.frame_prev_button, panel.frame_next_button):
        button.click()
        visited.append(doc.active_index)
    # Layer 2 is hidden, so it is never a frame to land on.
    assert visited == [3, 4, 0, 4, 3, 4]


def test_the_frame_commands_need_frame_view_and_two_frames(window):
    actions = [window._actions[key] for key in ("frame-prev", "frame-next")]
    onion = window._actions["view-onion-skin"]
    assert not any(action.isEnabled() for action in actions + [onion])

    open_in(window, indexed_animation())
    assert window.canvas.frame_view_enabled
    assert all(action.isEnabled() for action in actions + [onion])

    window._frame_view_action.setChecked(False)
    assert not any(action.isEnabled() for action in actions + [onion])

    window._frame_view_action.setChecked(True)
    doc = window.document
    for index in (0, 1, 3):
        commands.set_layer_field(doc, index, "visible", False)
    window._after_layer_change()
    assert not any(action.isEnabled() for action in actions)
    assert onion.isEnabled()


def test_frame_view_shows_and_hides_the_frame_row(window):
    panel = window.layers_panel
    assert panel.frame_row.isHidden()
    open_in(window, indexed_animation())
    assert not panel.frame_row.isHidden()
    window._frame_view_action.setChecked(False)
    assert panel.frame_row.isHidden()


def test_the_onion_button_and_the_menu_are_one_state(window):
    open_in(window, indexed_animation())
    panel = window.layers_panel
    action = window._actions["view-onion-skin"]
    assert not window.canvas.onion_skin.enabled

    panel.onion_button.click()
    assert action.isChecked()
    assert window.canvas.onion_skin.enabled

    action.setChecked(False)
    assert not panel.onion_button.isChecked()
    assert not window.canvas.onion_skin.enabled


def test_undoing_a_delay_edit_puts_the_spin_back(window):
    doc = indexed_animation()
    open_in(window, doc)
    panel = window.layers_panel
    panel.list.setCurrentRow(panel._row_for(0))
    panel.frame_delay.setValue(340)
    panel.frame_delay.editingFinished.emit()
    assert doc.layers[0].frame == FrameInfo(340)
    assert window._actions["edit-undo"].text() == "&Undo Frame Delay"

    window.undo()
    assert doc.layers[0].frame == FrameInfo(100)
    assert panel.frame_delay.value() == 100
    assert list(doc.history.undo_items()) == []


# A save or close reached by shortcut or the window's close box never moves
# focus out of the spin, so `editingFinished` has not fired for a typed delay.


def _answer_every_loss_prompt(monkeypatch) -> list:
    """Say Save to any loss prompt a save reaches, and remember being asked."""
    from PyQt5.QtWidgets import QMessageBox

    asked = []

    def answer(*args, **kwargs):
        asked.append(args)
        return QMessageBox.Save

    monkeypatch.setattr(QMessageBox, "question", staticmethod(answer))
    return asked


def _open_daub_animation(window, tmp_path):
    from daubed.io import daub_doc

    path = tmp_path / "anim.daub"
    daub_doc.save(indexed_animation(), path)
    window.load_path(path)
    panel = window.layers_panel
    panel.list.setCurrentRow(panel._row_for(0))
    assert window.document.history.is_clean
    return path


def _type_a_delay(window, value: int) -> None:
    """Change the spin as typing does, with no `editingFinished` after it."""
    spin = window.layers_panel.frame_delay
    assert spin.value() != value
    spin.setValue(value)


@pytest.mark.parametrize("save", ["file-save", "file-save-all"])
def test_saving_writes_a_delay_still_typed_into_the_spin(
    window, tmp_path, monkeypatch, save
):
    from daubed.io import daub_doc

    _answer_every_loss_prompt(monkeypatch)
    path = _open_daub_animation(window, tmp_path)
    doc = window.document
    _type_a_delay(window, 310)

    window._actions[save].trigger()

    assert daub_doc.load(path).layers[0].frame == FrameInfo(310)
    # Recorded before the save marked the document clean, not after it.
    assert [item.description for item in doc.history.undo_items()] == ["Frame Delay"]
    assert doc.history.is_clean


def _type_then_ctrl_s(window, typed: str):
    """Keystrokes into the focused spin, then Ctrl+S with focus still there."""
    from PyQt5.QtCore import Qt
    from PyQt5.QtTest import QTest
    from PyQt5.QtWidgets import QApplication

    window.show()
    QApplication.setActiveWindow(window)
    QTest.qWaitForWindowExposed(window)
    spin = window.layers_panel.frame_delay
    spin.setFocus(Qt.OtherFocusReason)
    spin.selectAll()
    QTest.keyClicks(spin, typed)
    QTest.keyClick(spin, Qt.Key_S, Qt.ControlModifier)
    return spin


def test_a_typed_delay_is_saved_by_ctrl_s_pressed_inside_the_spin(
    window, tmp_path, monkeypatch
):
    from daubed.io import daub_doc

    _answer_every_loss_prompt(monkeypatch)
    path = _open_daub_animation(window, tmp_path)

    spin = _type_then_ctrl_s(window, "310")

    assert spin.hasFocus()
    assert daub_doc.load(path).layers[0].frame == FrameInfo(310)
    assert window.document.history.is_clean


def test_a_delay_typed_below_the_floor_shows_what_ctrl_s_saved(
    window, tmp_path, monkeypatch
):
    from daubed.io import daub_doc

    _answer_every_loss_prompt(monkeypatch)
    path = _open_daub_animation(window, tmp_path)

    spin = _type_then_ctrl_s(window, "5")

    saved = daub_doc.load(path).layers[0].frame.delay_ms
    # Clamped up to the floor, not snapped back to the stored delay.
    assert saved == MIN_FRAME_DELAY_MS
    assert spin.cleanText() == spin.textFromValue(saved)


def _close_tab(window, prompts_seen):
    window.close_document(0)
    return prompts_seen["single"].calls, len(window._docset) == 0


def _close_window(window, prompts_seen):
    closed = window.close()
    return prompts_seen["single"].calls, closed


def _close_group(window, prompts_seen):
    window.document_groups.add("Anim", paths=[window._path])
    window.close_group("Anim")
    return prompts_seen["many"].calls, len(window._docset) == 0


def _close_selected(window, prompts_seen):
    window._on_strip_select_requested([window._docset[0].uid], "toggle")
    window.close_selected_images()
    return prompts_seen["many"].calls, len(window._docset) == 0


@pytest.mark.parametrize(
    "close", [_close_tab, _close_window, _close_group, _close_selected],
    ids=["tab", "window", "group", "selected"],
)
def test_closing_asks_about_a_delay_still_typed_into_the_spin(
    window, tmp_path, prompt, discard_many_prompt, close
):
    """Asked on the prompt count, not the history: without the commit, the
    teardown still records the delay, but only after nothing asked."""
    from daubed.ui import prompts

    if close is _close_selected:
        window.new_file(Size(8, 8))
    _open_daub_animation(window, tmp_path)
    _type_a_delay(window, 310)
    prompt.answer = prompts.Decision.DISCARD
    discard_many_prompt.answer = prompts.Decision.DISCARD

    asked, closed = close(window, {"single": prompt, "many": discard_many_prompt})

    assert asked == 1
    assert closed


def _zero_delay_gif() -> bytes:
    from tests import gif_fixtures as fx

    palette = [(0, 0, 0), (255, 0, 0), (0, 255, 0), (0, 0, 255)]
    blocks = []
    for value in (1, 2):
        blocks.append(fx.graphic_control_extension(delay_cs=0))
        blocks.append(
            fx.image_block([[value] * 4 for _ in range(4)], color_count_for_code_size=4)
        )
    return fx.build_gif(4, 4, global_palette=palette, loop_count=0, blocks=blocks)


def test_a_zero_delay_shown_as_the_floor_saves_and_closes_unrecorded(
    window, tmp_path, monkeypatch, prompt
):
    """The spin's 10 ms floor shows a stored 0 as 10. Committing that untouched
    spin before a save or a close must record nothing and ask nothing."""
    _answer_every_loss_prompt(monkeypatch)
    path = tmp_path / "zero.gif"
    path.write_bytes(_zero_delay_gif())
    window.load_path(path)
    doc = window.document
    assert [layer.frame for layer in doc.layers] == [FrameInfo(0), FrameInfo(0)]
    panel = window.layers_panel
    for index in (1, 0):
        panel.list.setCurrentRow(panel._row_for(index))
        assert panel.frame_delay.value() == 10
    assert doc.history.is_clean

    window._actions["file-save"].trigger()

    assert list(doc.history.undo_items()) == []
    assert doc.history.is_clean
    assert [layer.frame for layer in gif_doc.load(path).layers] == [
        FrameInfo(0),
        FrameInfo(0),
    ]

    window.close_document(0)
    assert prompt.calls == 0
    assert list(doc.history.undo_items()) == []


# ----------------------------------------------------------------------
# Playback
# ----------------------------------------------------------------------
#
# The timer is never waited on: each test calls `_advance_playback` by hand
# and reads the interval the timer was armed with.


@DOCS
def test_a_playing_frame_is_shown_alone_with_the_onion_suppressed(make_doc):
    doc = make_doc()
    doc.active_index = 0
    item = item_for(doc, onion=OnionSkin(enabled=True, before=2, after=2))
    item.set_displayed_layer(3)
    assert_matches_reference(doc, item, [(3, 1.0)])


def test_while_playing_the_cache_keeps_every_frame(monkeypatch):
    """Playback walks every frame, so pruning to the one shown would
    re-expand each on every tick. A second loop expands nothing."""
    doc = indexed_animation()
    doc.active_index = 0
    item = item_for(doc)
    visible = [0, 1, 3, 4]
    for index in visible:
        item.set_displayed_layer(index)
        paint(item)
    cache = item._frame_cache
    assert {layer.uid for layer in doc.layers if layer.uid in cache} == {
        doc.layers[i].uid for i in visible
    }

    calls = []
    real = frame_view.expand_layer

    def counting(layer, palette):
        calls.append(layer.uid)
        return real(layer, palette)

    monkeypatch.setattr(frame_view, "expand_layer", counting)
    for index in visible:
        item.set_displayed_layer(index)
        paint(item)
    assert calls == []

    item.set_displayed_layer(None)
    paint(item)
    assert len(cache) == 1 and doc.layers[0].uid in cache


def delayed_animation() -> Document:
    """Frames 0, 1, 3, 4 (2 is hidden), with a 0 ms delay on layer 1 and no
    delay at all on layer 4. A loop count of 1, which playback ignores."""
    doc = indexed_animation()
    for index, delay in zip(range(5), (70, 0, 500, 130, None)):
        doc.layers[index].frame = None if delay is None else FrameInfo(delay)
    doc.loop_count = 1
    return doc


def play(window, doc, active: int = 0):
    open_in(window, doc)
    panel = window.layers_panel
    panel.list.setCurrentRow(panel._row_for(active))
    window._actions["frame-play"].trigger()
    assert window.is_playing


def assert_stopped(window) -> None:
    assert not window.is_playing
    assert window.canvas.displayed_layer is None
    assert not window._playback_timer.isActive()
    assert not window.layers_panel.play_button.isChecked()


def test_playback_walks_the_visible_frames_and_loops(window):
    doc = delayed_animation()
    play(window, doc)
    history = list(doc.history.undo_items())
    panel_row = window.layers_panel.list.currentRow()
    shown = [window.canvas.displayed_layer]
    for _ in range(5):
        window._advance_playback()
        shown.append(window.canvas.displayed_layer)
    assert shown == [0, 1, 3, 4, 0, 1]
    assert doc.active_index == 0
    assert window.layers_panel.list.currentRow() == panel_row
    assert list(doc.history.undo_items()) == history
    assert [layer.visible for layer in doc.layers] == [True, True, False, True, True]


def test_each_frame_waits_its_own_delay_with_a_floor(window):
    """70 ms as stored, 0 ms raised to the floor, no delay at all shown for
    the GIF default, 130 ms as stored."""
    from daubed.ui.main_window import MIN_PLAYBACK_DELAY_MS

    play(window, delayed_animation())
    intervals = [window._playback_timer.interval()]
    for _ in range(3):
        window._advance_playback()
        intervals.append(window._playback_timer.interval())
    assert intervals == [70, MIN_PLAYBACK_DELAY_MS, 130, gif_doc.DEFAULT_DELAY_MS]
    assert MIN_PLAYBACK_DELAY_MS == 20
    assert window._playback_timer.isActive()
    assert window._playback_timer.isSingleShot()


def test_playing_from_a_hidden_layer_starts_at_the_next_frame(window):
    play(window, delayed_animation(), active=2)
    assert window.canvas.displayed_layer == 3
    assert window.document.active_index == 2


def test_playback_skips_layers_hidden_only_by_a_group(window):
    doc = delayed_animation()
    hidden = LayerGroup(next_uid(), "Skipped", visible=False)
    doc.layer_groups = (hidden,)
    doc.layers[1].set_group(hidden.uid)
    doc.validate()

    play(window, doc, active=1)
    shown = [window.canvas.displayed_layer]
    for _ in range(3):
        window._advance_playback()
        shown.append(window.canvas.displayed_layer)
    assert shown == [3, 4, 0, 3]
    assert doc.active_index == 1 and doc.layers[1].visible


def test_stopping_shows_the_active_frame_again(window):
    play(window, delayed_animation())
    window._advance_playback()
    window._actions["frame-play"].trigger()
    assert_stopped(window)
    assert window.canvas._item._frame_view_layers() is not None
    assert window.document.active_index == 0


def test_opening_an_operation_dialog_stops_playback(window, monkeypatch):
    """A dialog previews the active layer, which is the frame shown once
    playback stops; left playing, the timer would keep stepping the canvas
    through other frames under the preview for as long as the dialog is up."""
    from PyQt5.QtWidgets import QDialog

    from daubed.ui.operation_dialog import OperationDialog

    playing_at_open = []

    def exec_(dialog):
        playing_at_open.append(window.is_playing)
        return QDialog.Rejected

    monkeypatch.setattr(OperationDialog, "exec_", exec_)
    play(window, delayed_animation())
    window._run_operation("brightness_contrast")
    assert playing_at_open == [False]
    assert_stopped(window)


def test_the_play_button_and_the_menu_are_one_state(window):
    open_in(window, delayed_animation())
    button = window.layers_panel.play_button
    button.click()
    assert window.is_playing and window.canvas.displayed_layer == 0
    window._actions["frame-play"].trigger()
    assert_stopped(window)


def test_a_canvas_click_stops_playback_and_paints_nothing(window):
    from PyQt5.QtCore import Qt
    from PyQt5.QtTest import QTest

    doc = delayed_animation()
    window.select_tool("pencil")
    play(window, doc)
    window._advance_playback()
    before = doc.layers[0].pixels.copy()
    viewport = window.canvas.viewport()
    centre = window.canvas.mapFromScene(10.0, 8.0)
    QTest.mousePress(viewport, Qt.LeftButton, Qt.NoModifier, centre)
    # On the press itself, not by way of the stroke a release would record.
    assert_stopped(window)
    QTest.mouseRelease(viewport, Qt.LeftButton, Qt.NoModifier, centre)
    assert list(doc.history.undo_items()) == []
    assert np.array_equal(doc.layers[0].pixels, before)


@pytest.mark.parametrize("selected", [False, True])
def test_escape_stops_playback_and_keeps_the_selection(window, selected):
    """With nothing selected a deselect records nothing, so only the stop
    itself can end playback; with a selection, Escape must not also drop it."""
    from PyQt5.QtCore import Qt
    from PyQt5.QtTest import QTest

    doc = delayed_animation()
    open_in(window, doc)
    if selected:
        window.select_all()
    history = list(doc.history.undo_items())
    window._actions["frame-play"].trigger()
    QTest.keyClick(window.canvas, Qt.Key_Escape)
    assert_stopped(window)
    assert list(doc.history.undo_items()) == history
    assert (doc.selection is not None) == selected


def test_escape_on_the_layers_list_stops_playback_too(window):
    """Stopping is not an edit, so the window's hook for an Escape no other
    widget wanted stops playback from outside the canvas as well.

    A bare key click, no focus or click on the list first: selecting a layer
    stops playback by itself, which would pass this for the wrong reason.

    Revert: drop the `cancel_on_escape` call from `MainWindow.keyPressEvent`.
    Still playing.
    """
    from PyQt5.QtCore import Qt
    from PyQt5.QtTest import QTest

    doc = delayed_animation()
    play(window, doc)
    history = list(doc.history.undo_items())
    panel_list = window.layers_panel.list
    assert window.is_playing

    QTest.keyClick(panel_list, Qt.Key_Escape)

    assert_stopped(window)
    assert list(doc.history.undo_items()) == history


def test_an_edit_stops_playback(window):
    doc = delayed_animation()
    play(window, doc)
    commands.set_layer_field(doc, 3, "name", "renamed")
    window._after_layer_change()
    assert_stopped(window)


def test_an_undo_stops_playback(window):
    doc = delayed_animation()
    open_in(window, doc)
    commands.set_layer_field(doc, 3, "name", "renamed")
    window._after_layer_change()
    window._actions["frame-play"].trigger()
    assert window.is_playing
    window.undo()
    assert_stopped(window)


def test_a_document_switch_stops_playback(window):
    open_in(window, delayed_animation())
    play(window, delayed_animation())
    window.activate_document(0)
    assert_stopped(window)


@pytest.mark.parametrize("others", [0, 1])
def test_closing_the_document_stops_playback(window, others):
    for _ in range(others):
        open_in(window, delayed_animation())
    play(window, delayed_animation())
    window.close_document(window._docset.active_index)
    assert_stopped(window)


def test_turning_frame_view_off_stops_playback_and_frees_the_frames(window):
    """No paint prunes the frame cache while Frame View is off, so the frames
    playback kept would otherwise stay in memory."""
    play(window, delayed_animation())
    for _ in range(4):
        window._advance_playback()
        window.canvas.viewport().grab()
    assert len(window.canvas._item._frame_cache) == 4
    window._frame_view_action.setChecked(False)
    assert_stopped(window)
    assert not window._actions["frame-play"].isEnabled()
    assert len(window.canvas._item._frame_cache) == 0


def test_picking_a_frame_stops_playback(window):
    play(window, delayed_animation())
    window._actions["frame-next"].trigger()
    assert_stopped(window)
    assert window.document.active_index == 1


def test_a_tool_switch_leaves_playback_running(window):
    """Tools stay put: switching one edits nothing and moves no frame."""
    play(window, delayed_animation())
    window.select_tool("brush")
    assert window.is_playing
    assert window.canvas.displayed_layer == 0


def test_play_needs_frame_view_and_two_frames(window):
    action = window._actions["frame-play"]
    assert not action.isEnabled()
    open_in(window, delayed_animation())
    assert action.isEnabled()
    doc = window.document
    for index in (0, 1, 3):
        commands.set_layer_field(doc, index, "visible", False)
    window._after_layer_change()
    assert not action.isEnabled()
    action.setChecked(True)
    assert_stopped(window)


def test_the_stored_onion_settings_reach_the_canvas(qapp, tmp_path):
    from PyQt5.QtCore import QSettings

    from daubed.ui.main_window import MainWindow
    from daubed.ui.settings import WindowSettings
    from tests.qt_teardown import dispose

    path = str(tmp_path / "config.ini")
    written = WindowSettings(QSettings(path, QSettings.IniFormat))
    written.onion_before = 3
    written.onion_after = 0
    written.onion_opacity = 60
    written.onion_tint = False
    written.onion_wrap = True
    written.flush()

    win = MainWindow(settings=WindowSettings(QSettings(path, QSettings.IniFormat)))
    try:
        assert win.canvas.onion_skin == OnionSkin(
            enabled=False, before=3, after=0, opacity=0.6, tint=False, wrap=True
        )
    finally:
        win.close()
        dispose(qapp, win)


# ----------------------------------------------------------------------
# The byte budget
# ----------------------------------------------------------------------
#
# Budgets here are counted in 20x16 frames, so nothing allocates more than
# a few kilobytes. The window's cache reads the module constant at each use,
# which is what lets a test patch it.

FRAME = SIZE.w * SIZE.h * 4


def cached(doc: Document, cache: FrameViewCache) -> set[int]:
    """The layer indices `cache` holds."""
    return {index for index, layer in enumerate(doc.layers) if layer.uid in cache}


def count_expansions(monkeypatch) -> list:
    """The uid of every layer `expand_layer` expands from now on."""
    calls = []
    real = frame_view.expand_layer

    def counting(layer, palette):
        calls.append(layer.uid)
        return real(layer, palette)

    monkeypatch.setattr(frame_view, "expand_layer", counting)
    return calls


def assert_accounted(cache: FrameViewCache) -> None:
    held = sum(entry.nbytes() for entry in cache._entries.values())
    assert cache.nbytes == held


def watch_the_cap(monkeypatch, cache: FrameViewCache, budget: int, shown_uid) -> list:
    """Check the cap after every fetch: over it only by the shown frame.

    Returns the list of breaches rather than raising, since the fetches run
    inside `paint()` with a painter active, and an exception unwinding
    through that takes the process down rather than failing the test.
    """
    breaches = []

    def checked(name):
        real = getattr(cache, name)

        def fetch(layer, *args, **kwargs):
            image = real(layer, *args, **kwargs)
            held = sum(entry.nbytes() for entry in cache._entries.values())
            shown = cache._entries.get(shown_uid())
            allowance = max(budget, 0 if shown is None else shown.nbytes())
            if cache.nbytes > allowance or held != cache.nbytes:
                breaches.append((name, cache.nbytes, held, allowance))
            return image

        monkeypatch.setattr(cache, name, fetch)

    checked("image")
    checked("ghost")
    return breaches


def test_playback_distances_run_forward_around_the_loop():
    doc = indexed_animation()
    # Visible frames are layers 0, 1, 3, 4; layer 2 is hidden.
    assert frame_view.playback_distances(doc, 3) == {3: 0, 4: 1, 0: 2, 1: 3}
    assert frame_view.playback_distances(doc, 0) == {0: 0, 1: 1, 3: 2, 4: 3}
    # From a hidden layer the first frame above it is one tick away.
    assert frame_view.playback_distances(doc, 2) == {2: 0, 3: 1, 4: 2, 0: 3, 1: 4}


def test_a_tinted_ghost_keeps_only_its_tinted_copy(monkeypatch):
    doc = indexed_animation()
    doc.active_index = 1
    item = item_for(doc, onion=OnionSkin(enabled=True, before=1, after=1, tint=True))
    paint(item)
    cache = item._frame_cache
    assert cached(doc, cache) == {0, 1, 3}
    assert cache.nbytes == 3 * FRAME
    assert cache._entries[doc.layers[3].uid].buffer is None
    assert_accounted(cache)

    calls = count_expansions(monkeypatch)
    # The old shown frame becomes a ghost and is tinted without expanding
    # again; the old ghost has no plain copy left, so it is expanded.
    doc.active_index = 3
    paint(item)
    assert cached(doc, cache) == {1, 3, 4}
    assert cache.nbytes == 3 * FRAME
    assert cache._entries[doc.layers[1].uid].buffer is None
    assert sorted(calls) == sorted([doc.layers[3].uid, doc.layers[4].uid])
    assert_accounted(cache)


def test_under_a_tight_budget_playback_evicts_the_frame_just_shown(monkeypatch):
    """Forward around the loop: the frame just shown is needed again only a
    whole loop later, so it goes first, and the frames ahead stay."""
    monkeypatch.setattr(frame_view, "FRAME_CACHE_BUDGET", 3 * FRAME)
    doc = indexed_animation()
    doc.active_index = 0
    item = item_for(doc)
    cache = item._frame_cache
    held = []
    for index in (0, 1, 3, 4, 0, 1, 3):
        item.set_displayed_layer(index)
        paint(item)
        held.append(cached(doc, cache))
        assert cache.nbytes <= 3 * FRAME
        assert_accounted(cache)
    assert held == [
        {0},
        {0, 1},
        {0, 1, 3},
        {0, 1, 4},
        {0, 1, 4},
        {0, 1, 4},
        {0, 3, 4},
    ]


@pytest.mark.parametrize("tint", [False, True], ids=["plain", "tinted"])
@pytest.mark.parametrize("budget_frames", [0.5, 1, 2, 3, 5])
def test_the_cap_holds_after_every_insert(monkeypatch, tint, budget_frames):
    budget = int(budget_frames * FRAME)
    monkeypatch.setattr(frame_view, "FRAME_CACHE_BUDGET", budget)
    doc = indexed_animation()
    item = item_for(
        doc, onion=OnionSkin(enabled=True, before=2, after=2, tint=tint, wrap=True)
    )
    cache = item._frame_cache

    def shown_uid():
        index = item.displayed_layer
        return doc.layers[doc.active_index if index is None else index].uid

    breaches = watch_the_cap(monkeypatch, cache, budget, shown_uid)
    for active in (0, 1, 2, 3, 4, 3, 1, 0):
        doc.active_index = active
        paint(item)
        assert breaches == [], active
    for index in (0, 1, 3, 4, 0):
        item.set_displayed_layer(index)
        paint(item)
        assert breaches == [], index


def test_the_shown_frame_survives_a_budget_smaller_than_itself(monkeypatch):
    monkeypatch.setattr(frame_view, "FRAME_CACHE_BUDGET", FRAME // 2)
    doc = indexed_animation()
    doc.active_index = 3
    item = item_for(doc, onion=OnionSkin(enabled=True, before=2, after=2, tint=True))
    cache = item._frame_cache
    paint(item)
    assert cached(doc, cache) == {3}
    assert cache.nbytes == FRAME
    assert cache._transient == []
    doc.active_index = 1
    paint(item)
    assert cached(doc, cache) == {1}
    # And during playback, where every frame is a candidate to keep.
    for index in (0, 1, 3):
        item.set_displayed_layer(index)
        paint(item)
        assert cached(doc, cache) == {index}


@pytest.mark.parametrize("tint", [False, True], ids=["plain", "tinted"])
def test_a_ghost_that_does_not_fit_is_skipped_without_being_expanded(
    monkeypatch, tint
):
    """Room for the shown frame and one ghost: the past side wins the tie
    at distance 1, and the rest are left out rather than expanded per paint."""
    monkeypatch.setattr(frame_view, "FRAME_CACHE_BUDGET", 2 * FRAME)
    doc = indexed_animation()
    doc.active_index = 3
    item = item_for(doc, onion=OnionSkin(enabled=True, before=2, after=2, tint=tint))
    cache = item._frame_cache
    calls = count_expansions(monkeypatch)
    paint(item)
    assert cached(doc, cache) == {1, 3}
    assert sorted(calls) == sorted([doc.layers[1].uid, doc.layers[3].uid])
    calls.clear()
    paint(item)
    assert calls == []
    assert len(item._frame_view_layers()) == 2
    cache.release()
    assert cache._transient == []


@pytest.mark.parametrize(
    "tint, budget_frames, kept",
    [
        # The shown frame, then the two nearest ghosts; the farthest misses.
        (False, 3, {3, 1, 4}),
        (True, 3, {3, 1, 4}),
        # Room for one plain ghost only: the past side wins the tie.
        (False, 2, {3, 1}),
    ],
)
def test_the_nearest_ghosts_are_the_ones_kept(monkeypatch, tint, budget_frames, kept):
    monkeypatch.setattr(frame_view, "FRAME_CACHE_BUDGET", budget_frames * FRAME)
    doc = indexed_animation()
    doc.active_index = 3
    item = item_for(doc, onion=OnionSkin(enabled=True, before=2, after=2, tint=tint))
    paint(item)
    assert cached(doc, item._frame_cache) == kept


@DOCS
@pytest.mark.parametrize("tint", [False, True], ids=["plain", "tinted"])
@pytest.mark.parametrize("budget_frames", [0.5, 1, 2, 3])
def test_a_capped_frame_view_draws_the_uncapped_layers_less_the_farthest_ghosts(
    make_doc, tint, budget_frames
):
    """What a budget keeps, rebuilds or retints looks the same as uncapped,
    and what it skips is only ever the farthest ghosts. Stepping through the
    frames so that what one paint kept, the next evicts or retints."""
    doc = make_doc()
    onion = OnionSkin(enabled=True, before=2, after=2, tint=tint, wrap=True)
    uncapped = item_for(doc, onion=onion)
    uncapped._frame_cache = FrameViewCache(budget=1 << 40)
    capped = item_for(doc, onion=onion)
    capped._frame_cache = FrameViewCache(budget=int(budget_frames * FRAME))

    def drawn(item):
        layers = [(argb_channels(image), opacity) for image, opacity in item._frame_view_layers()]
        item._frame_cache.release()
        return layers

    for active in (3, 4, 0, 1, 3, 2, 3):
        doc.active_index = active
        # Twice, so the second paint reads what the first one kept.
        for _ in range(2):
            want = drawn(uncapped)
            got = drawn(capped)
            assert np.array_equal(got[-1][0], want[-1][0]), active
            # `got` is `want` with some ghosts left out, in the same order.
            skipped = []
            position = 0
            for pixels, opacity in want:
                if position < len(got) and (
                    got[position][1] == opacity and np.array_equal(got[position][0], pixels)
                ):
                    position += 1
                else:
                    skipped.append(opacity)
            assert position == len(got), active
            kept = [opacity for _, opacity in got[:-1]]
            assert not kept or not skipped or max(skipped) <= min(kept), active
    for index in (0, 1, 3, 4, 0):
        capped.set_displayed_layer(index)
        uncapped.set_displayed_layer(index)
        want = argb_channels(paint(uncapped))
        assert np.array_equal(argb_channels(paint(capped)), want), index


def test_playback_under_a_tight_budget_shows_the_right_frame_each_tick(
    window, monkeypatch
):
    doc = delayed_animation()
    play(window, doc)
    cache = window.canvas._item._frame_cache
    loop = 8
    want = {}
    for _ in range(loop):
        window._advance_playback()
        want[window.canvas.displayed_layer] = window.canvas.viewport().grab().toImage()
    assert sorted(want) == [0, 1, 3, 4]

    budget = 2 * FRAME
    monkeypatch.setattr(frame_view, "FRAME_CACHE_BUDGET", budget)
    cache.clear()
    calls = []
    real = frame_view.expand_layer

    def counting(layer, palette):
        calls.append(layer.uid)
        return real(layer, palette)

    monkeypatch.setattr(frame_view, "expand_layer", counting)
    shown = []
    for _ in range(loop):
        window._advance_playback()
        index = window.canvas.displayed_layer
        shown.append(index)
        got = window.canvas.viewport().grab().toImage()
        assert got == want[index], index
        assert cache.nbytes <= budget
        assert doc.layers[index].uid in cache
    assert shown == [1, 3, 4, 0, 1, 3, 4, 0]
    # The cap bit: the second loop re-expanded frames an uncapped cache kept.
    assert len(calls) > 4


# ----------------------------------------------------------------------
# A display remap reaches Frame View too
# ----------------------------------------------------------------------


def _frame_remap() -> np.ndarray:
    """Frames a/b/c/d swap colours, 7 (the transparent entry's RGB twin)
    lands on the transparent index and the transparent index on an opaque
    one: each must keep its own coverage."""
    remap = np.arange(256, dtype=np.uint8)
    remap[[0, 1, 3, 4]] = [3, 4, 0, 1]
    remap[DUPLICATE] = TRANSPARENT
    remap[TRANSPARENT] = 2
    return remap


@pytest.mark.parametrize("onion", [None, OnionSkin(enabled=True, before=1, after=1)])
def test_frame_view_draws_its_frames_through_the_display_remap(qapp, onion):
    """A lit or cycled canvas must not show its frame, or its ghosts, in
    document colours. The oracle is the same animation over the palette the
    remap shows."""
    from daubed.core.palette_view import display_palette

    doc = indexed_animation()
    doc.active_index = 1
    remap = _frame_remap()
    shown = indexed_animation()
    shown.active_index = 1
    shown.palette = display_palette(doc.palette, remap)

    item = item_for(doc, onion=onion)
    item.set_display_remap(remap)
    got = argb_channels(paint(item))
    want = argb_channels(paint(item_for(shown, onion=onion)))
    np.testing.assert_array_equal(got, want)
    assert not np.array_equal(got, argb_channels(paint(item_for(doc, onion=onion))))
