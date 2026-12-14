"""Per-layer thumbnails: the render path and its revision-keyed cache.

The render is checked against a slow numpy reference: for each output pixel,
the premultiplied colour of the source pixel at the position the stride
samples. Where Qt's smooth filter is involved, the fixture makes each 2x2
block of samples one colour, so an exact expected value still exists; and the
pixels the stride skips hold noise, so a render that averaged the whole layer,
or sampled at the wrong phase, lands on the wrong colour.

Painted pixels are compared as raw uint32, never as `QColor`s.
"""

import gc

import numpy as np
import pytest

from daubed.core.document import Document
from daubed.core.geometry import Rect, Size
from daubed.core.history import commands
from daubed.core.layer import Layer, PixelKind
from daubed.core.palette import Palette
from daubed.render import layer_thumbnail
from daubed.render.buffers import pack_premultiplied
from daubed.render.layer_thumbnail import (
    LayerThumbnailCache,
    device_box,
    render_layer_thumbnail,
    sample_step,
    thumbnail_size,
)

#: Transparent, deliberately not 0: a zero-filled layer must not be
#: accidentally correct.
TRANSPARENT = 247
#: Opaque, with exactly the RGB of the transparent entry.
DUPLICATE = 12


def full_palette() -> Palette:
    rng = np.random.default_rng(7)
    entries = rng.integers(0, 256, (256, 4), dtype=np.uint8)
    entries[:, 3] = 255
    entries[TRANSPARENT] = (90, 60, 30, 0)
    entries[DUPLICATE] = (90, 60, 30, 255)
    palette = Palette(entries=entries, trns_length=256)
    assert palette.transparent_index == TRANSPARENT
    return palette


def pixels_of(image) -> np.ndarray:
    return np.array(
        [[image.pixel(x, y) for x in range(image.width())] for y in range(image.height())],
        dtype=np.uint32,
    )


def indexed_document(layers: int = 3, size: Size = Size(6, 4)) -> Document:
    rng = np.random.default_rng(layers)
    return Document(
        size=size,
        kind=PixelKind.INDEX8,
        layers=[
            Layer(
                pixels=rng.integers(0, 256, (size.h, size.w), dtype=np.uint8),
                name=f"L{n}",
            )
            for n in range(layers)
        ],
        palette=full_palette(),
    )


def rgba_document(layers: int = 2, size: Size = Size(6, 4)) -> Document:
    rng = np.random.default_rng(layers + 100)
    return Document(
        size=size,
        kind=PixelKind.RGBA8,
        layers=[
            Layer(
                pixels=rng.integers(0, 256, (size.h, size.w, 4), dtype=np.uint8),
                name=f"R{n}",
            )
            for n in range(layers)
        ],
    )


@pytest.fixture
def renders(monkeypatch):
    """Every `render_layer_thumbnail` call the cache makes, by layer uid."""
    calls = []
    real = layer_thumbnail.render_layer_thumbnail

    def counting(layer, palette, box):
        calls.append(layer.uid)
        return real(layer, palette, box)

    monkeypatch.setattr(layer_thumbnail, "render_layer_thumbnail", counting)
    return calls


# ----------------------------------------------------------------------
# Render path
# ----------------------------------------------------------------------


def test_sample_step_keeps_the_long_side_within_twice_the_box():
    assert sample_step(4, 3, 32) == 1
    assert sample_step(64, 10, 32) == 1
    assert sample_step(65, 10, 32) == 2
    assert sample_step(10, 5000, 32) == 79
    for side in (1, 63, 64, 65, 200, 1000, 5000):
        step = sample_step(side, 1, 32)
        assert len(range(0, side, step)) <= 64


@pytest.mark.parametrize("kind", [PixelKind.INDEX8, PixelKind.RGBA8])
def test_subsampled_render_matches_the_reference(qapp, kind):
    """256x192 at box 32: stride 4, a 64x48 sample, smoothed down to 32x24.

    Source pixel (8a + 4i, 8b + 4j) for i, j in {0, 1} carries block colour
    C[a, b]; every other source pixel is noise. Only a stride-4 nearest
    sample starting at offset 0 sees nothing but C.
    """
    rng = np.random.default_rng(3)
    palette = full_palette()
    if kind is PixelKind.INDEX8:
        blocks = rng.integers(0, 256, (24, 32), dtype=np.uint8)
        pixels = rng.integers(0, 256, (192, 256), dtype=np.uint8)
    else:
        blocks = rng.integers(0, 256, (24, 32, 4), dtype=np.uint8)
        pixels = rng.integers(0, 256, (192, 256, 4), dtype=np.uint8)
    for i in (0, 4):
        for j in (0, 4):
            pixels[i::8, j::8] = blocks

    image = render_layer_thumbnail(Layer(pixels=pixels), palette, 32)

    if kind is PixelKind.INDEX8:
        expected = palette.lut_premul[blocks]
    else:
        expected = pack_premultiplied(blocks)
    assert (image.width(), image.height()) == (32, 24)
    np.testing.assert_array_equal(pixels_of(image), expected)


@pytest.mark.parametrize("kind", [PixelKind.INDEX8, PixelKind.RGBA8])
def test_small_layer_scales_up_unfiltered(qapp, kind):
    """4x3 at box 32 is an exact 8x nearest upscale: output (x, y) is source
    (x // 8, y // 8)."""
    rng = np.random.default_rng(5)
    palette = full_palette()
    if kind is PixelKind.INDEX8:
        pixels = rng.integers(0, 256, (3, 4), dtype=np.uint8)
        pixels[0, 0] = TRANSPARENT
        pixels[0, 1] = DUPLICATE
        source = palette.lut_premul[pixels]
    else:
        pixels = rng.integers(0, 256, (3, 4, 4), dtype=np.uint8)
        source = pack_premultiplied(pixels)

    image = render_layer_thumbnail(Layer(pixels=pixels), palette, 32)

    assert (image.width(), image.height()) == (32, 24)
    expected = source[np.arange(24)[:, None] // 8, np.arange(32)[None, :] // 8]
    np.testing.assert_array_equal(pixels_of(image), expected)


def test_transparent_index_renders_transparent_and_its_rgb_duplicate_opaque(qapp):
    palette = full_palette()
    pixels = np.full((2, 2), DUPLICATE, dtype=np.uint8)
    pixels[:, 0] = TRANSPARENT

    image = render_layer_thumbnail(Layer(pixels=pixels), palette, 32)
    got = pixels_of(image)

    assert (got[:, :16] == 0).all()
    assert (got[:, 16:] == np.uint32(0xFF5A3C1E)).all()


def test_smooth_shrink_keeps_transparent_and_solid_regions_exact(qapp):
    """A non-integer shrink (300x200 to 32x21) still leaves a wholly
    transparent half at alpha 0 and a solid half at its exact colour, away
    from the seam."""
    palette = full_palette()
    pixels = np.full((200, 300), DUPLICATE, dtype=np.uint8)
    pixels[:, :150] = TRANSPARENT

    got = pixels_of(render_layer_thumbnail(Layer(pixels=pixels), palette, 32))

    assert got.shape == (21, 32)
    assert (got[:, :14] == 0).all()
    assert (got[:, 18:] == palette.lut_premul[DUPLICATE]).all()


def test_box_sized_layer_survives_its_source_buffer(qapp):
    """At exactly the box size the scale is the identity and Qt shares the
    source's memory; the returned image must not be a view of it."""
    rng = np.random.default_rng(11)
    pixels = rng.integers(0, 256, (32, 32, 4), dtype=np.uint8)
    image = render_layer_thumbnail(Layer(pixels=pixels), None, 32)
    gc.collect()
    churn = [np.full((32, 32), n, dtype=np.uint32) for n in range(64)]

    np.testing.assert_array_equal(pixels_of(image), pack_premultiplied(pixels))
    del churn


@pytest.mark.parametrize("field, value", [("visible", False), ("opacity", 0.0)])
def test_hidden_or_zero_opacity_layer_still_shows_its_content(qapp, field, value):
    rng = np.random.default_rng(13)
    pixels = rng.integers(1, 256, (3, 4, 4), dtype=np.uint8)
    shown = render_layer_thumbnail(Layer(pixels=pixels.copy()), None, 32)
    layer = Layer(pixels=pixels.copy())
    layer.set_field(field, value)

    got = pixels_of(render_layer_thumbnail(layer, None, 32))

    assert got.any()
    np.testing.assert_array_equal(got, pixels_of(shown))


def test_hidden_indexed_layer_still_shows_its_content(qapp):
    palette = full_palette()
    layer = Layer(pixels=np.full((3, 4), DUPLICATE, dtype=np.uint8), visible=False)
    got = pixels_of(render_layer_thumbnail(layer, palette, 32))
    assert (got == palette.lut_premul[DUPLICATE]).all()


def test_zero_box_is_refused(qapp):
    with pytest.raises(ValueError):
        render_layer_thumbnail(Layer(pixels=np.zeros((2, 2), np.uint8)), full_palette(), 0)


# ----------------------------------------------------------------------
# Cache
# ----------------------------------------------------------------------


def test_first_sync_renders_every_layer_and_the_second_none(qapp, renders):
    doc = indexed_document()
    cache = LayerThumbnailCache()
    cache.sync(doc.layers, doc.palette, 32)
    assert sorted(renders) == sorted(layer.uid for layer in doc.layers)
    renders.clear()
    cache.sync(doc.layers, doc.palette, 32)
    assert renders == []


def test_palette_edit_rerenders_every_indexed_thumbnail(qapp, renders):
    doc = indexed_document()
    for layer in doc.layers:
        layer.pixels[...] = DUPLICATE
    cache = LayerThumbnailCache()
    cache.sync(doc.layers, doc.palette, 32)
    renders.clear()

    new_colour = (1, 2, 3, 255)
    assert commands.set_palette(doc, doc.palette.with_entry(DUPLICATE, new_colour))
    thumbs = cache.sync(doc.layers, doc.palette, 32)

    assert sorted(renders) == sorted(layer.uid for layer in doc.layers)
    for layer in doc.layers:
        assert (pixels_of(thumbs[layer.uid]) == np.uint32(0xFF010203)).all()


def test_palette_edit_leaves_rgba_thumbnails_alone(qapp, renders):
    doc = rgba_document()
    cache = LayerThumbnailCache()
    cache.sync(doc.layers, full_palette(), 32)
    renders.clear()
    cache.sync(doc.layers, full_palette().with_entry(3, (1, 2, 3, 255)), 32)
    assert renders == []


def _stroke(doc: Document, index: int) -> None:
    layer = doc.layers[index]
    before = layer.clone_content()
    layer.pixels[1, 2] = DUPLICATE if layer.kind is PixelKind.INDEX8 else (9, 8, 7, 255)
    layer.touch()
    commands.record_snapshot(doc, before, index, description="Pencil")


def _diff_stroke(doc: Document, index: int) -> None:
    layer = doc.layers[index]
    bounds = Rect(2, 1, 2, 2)
    stored = layer.pixels[bounds.slices()].reshape(-1).copy()
    layer.pixels[bounds.slices()] = DUPLICATE
    layer.touch()
    commands.record_pixel_diff(doc, bounds, None, stored, index, description="Pencil")


@pytest.mark.parametrize("stroke", [_stroke, _diff_stroke], ids=["snapshot", "diff"])
def test_pixel_edit_undo_and_redo_each_rerender_exactly_one(qapp, renders, stroke):
    doc = indexed_document()
    target = doc.layers[1]
    cache = LayerThumbnailCache()
    cache.sync(doc.layers, doc.palette, 32)
    original = pixels_of(cache.thumbnail(target, doc.palette, 32))

    for step in (
        lambda: stroke(doc, 1),
        lambda: doc.history.undo(doc),
        lambda: doc.history.redo(doc),
    ):
        renders.clear()
        step()
        thumbs = cache.sync(doc.layers, doc.palette, 32)
        assert renders == [target.uid]
        np.testing.assert_array_equal(
            pixels_of(thumbs[target.uid]),
            pixels_of(render_layer_thumbnail(target, doc.palette, 32)),
        )

    doc.history.undo(doc)
    thumbs = cache.sync(doc.layers, doc.palette, 32)
    np.testing.assert_array_equal(pixels_of(thumbs[target.uid]), original)


def test_reorder_and_its_undo_rerender_nothing(qapp, renders):
    doc = indexed_document()
    cache = LayerThumbnailCache()
    cache.sync(doc.layers, doc.palette, 32)
    renders.clear()

    assert commands.move_layer(doc, 0, 2)
    cache.sync(doc.layers, doc.palette, 32)
    doc.history.undo(doc)
    cache.sync(doc.layers, doc.palette, 32)

    assert renders == []


def test_delete_then_undo_rerenders_only_the_deleted_layer(qapp, renders):
    """Syncing between the delete and its undo, as a panel rebuilt on every
    document change does, prunes the deleted layer; its undo re-inserts the
    same `Layer`, which then renders once. Every other layer hits."""
    doc = indexed_document()
    cache = LayerThumbnailCache()
    cache.sync(doc.layers, doc.palette, 32)
    renders.clear()

    removed = commands.remove_layer(doc, 1)
    cache.sync(doc.layers, doc.palette, 32)
    assert renders == []
    assert removed.uid not in cache

    doc.history.undo(doc)
    assert doc.layers[1] is removed
    cache.sync(doc.layers, doc.palette, 32)
    assert renders == [removed.uid]


def test_box_change_rerenders_every_layer(qapp, renders):
    doc = rgba_document(layers=3)
    cache = LayerThumbnailCache()
    cache.sync(doc.layers, doc.palette, 32)
    renders.clear()

    thumbs = cache.sync(doc.layers, doc.palette, 64)

    assert sorted(renders) == sorted(layer.uid for layer in doc.layers)
    assert all(image.width() == 64 for image in thumbs.values())


def test_switching_documents_prunes_the_previous_documents_entries(qapp):
    first, second = indexed_document(3), rgba_document(2)
    cache = LayerThumbnailCache()
    cache.sync(first.layers, first.palette, 32)
    assert len(cache) == 3

    cache.sync(second.layers, second.palette, 32)

    assert len(cache) == 2
    assert all(layer.uid not in cache for layer in first.layers)
    assert all(layer.uid in cache for layer in second.layers)


# ----------------------------------------------------------------------
# Device pixel ratio
# ----------------------------------------------------------------------


def test_device_box_rounds_the_way_qt_sizes_an_icon_request(qapp):
    """An icon is asked for `QSize * ratio`, which rounds half up: matching
    it is what spares the style a one-pixel rescale at a fractional ratio."""
    from PyQt5.QtCore import QSize

    assert device_box(32, 1.0) == 32
    assert device_box(32, 2.0) == 64
    assert device_box(32, 1.25) == 40
    assert device_box(64, 1.5) == 96
    assert device_box(35, 1.5) == 53  # Python's round() says 52
    for box in range(16, 65):
        for ratio in (1.0, 1.25, 1.5, 1.75, 2.0, 2.5, 3.0):
            assert device_box(box, ratio) == (QSize(box, box) * ratio).width()


@pytest.mark.parametrize("ratio, side", [(1.0, 32), (2.0, 64), (1.25, 40), (1.5, 48)])
def test_the_image_is_the_device_box_tagged_with_the_ratio(qapp, ratio, side):
    doc = rgba_document(layers=1, size=Size(200, 100))
    image = LayerThumbnailCache().thumbnail(doc.layers[0], None, 32, ratio=ratio)
    assert (image.width(), image.height()) == (side, side // 2)
    assert image.devicePixelRatio() == ratio


def test_a_ratio_change_rerenders_every_layer_both_ways(qapp, renders):
    doc = rgba_document(layers=3)
    uids = sorted(layer.uid for layer in doc.layers)
    cache = LayerThumbnailCache()
    cache.sync(doc.layers, doc.palette, 32, 1.0)
    renders.clear()

    thumbs = cache.sync(doc.layers, doc.palette, 32, 2.0)
    assert sorted(renders) == uids
    assert all(image.width() == 64 for image in thumbs.values())
    renders.clear()

    thumbs = cache.sync(doc.layers, doc.palette, 32, 1.0)
    assert sorted(renders) == uids
    assert all(image.width() == 32 for image in thumbs.values())
    renders.clear()

    cache.sync(doc.layers, doc.palette, 32, 1.0)
    assert renders == []


def test_a_high_ratio_render_still_samples_before_expanding(qapp, monkeypatch):
    """At 2x the samples are bounded by twice the device box, never the
    canvas: the ratio must not turn the render into full-resolution-then-scale."""
    expanded = []
    real = layer_thumbnail.pack_premultiplied

    def recording(sampled):
        expanded.append(sampled.shape[:2])
        return real(sampled)

    monkeypatch.setattr(layer_thumbnail, "pack_premultiplied", recording)
    doc = rgba_document(layers=1, size=Size(1000, 600))

    image = LayerThumbnailCache().thumbnail(doc.layers[0], None, 32, ratio=2.0)

    assert image.width() == 64
    (shape,) = expanded
    assert max(shape) <= 2 * 64


# ----------------------------------------------------------------------
# A sync held to a time budget
# ----------------------------------------------------------------------


class FakeClock:
    """Moves `step` seconds every time it is read, so any positive budget is
    spent after a known number of reads and a zero one immediately."""

    def __init__(self, step: float = 1.0) -> None:
        self.now = 0.0
        self.step = step

    def __call__(self) -> float:
        self.now += self.step
        return self.now


def test_a_zero_budget_renders_exactly_one_miss_and_the_rest_wait_in_order(
    qapp, renders
):
    doc = rgba_document(layers=4)
    order = [doc.layers[2], doc.layers[0], doc.layers[3], doc.layers[1]]
    cache = LayerThumbnailCache()

    images, pending = cache.sync_within(
        order, None, 32, budget_s=0.0, clock=FakeClock()
    )

    assert renders == [order[0].uid]
    assert list(images) == [order[0].uid]
    assert list(pending) == [layer.uid for layer in order[1:]]
    assert all(image is None for image in pending.values())


def test_no_minimum_and_no_budget_renders_nothing_but_returns_the_hits(qapp, renders):
    """The second pass of a turn whose budget is already spent."""
    doc = rgba_document(layers=3)
    cache = LayerThumbnailCache()
    cache.sync(doc.layers, None, 32)
    doc.layers[0].touch()
    renders.clear()

    images, pending = cache.sync_within(
        doc.layers, None, 32, budget_s=0.0, clock=FakeClock(), min_renders=0
    )

    assert renders == []
    assert set(images) == {doc.layers[1].uid, doc.layers[2].uid}
    assert list(pending) == [doc.layers[0].uid]
    assert pending[doc.layers[0].uid] is not None


def test_a_budget_stops_rendering_once_it_is_spent(qapp, renders):
    """Each clock read is one second: the start, then one read before each
    render after the first. A 1.5 s budget is spent at the third read."""
    doc = rgba_document(layers=5)
    cache = LayerThumbnailCache()

    images, pending = cache.sync_within(
        doc.layers, None, 32, budget_s=1.5, clock=FakeClock()
    )

    assert renders == [layer.uid for layer in doc.layers[:2]]
    assert list(pending) == [layer.uid for layer in doc.layers[2:]]


def test_hits_come_back_whatever_the_budget(qapp, renders):
    doc = rgba_document(layers=4)
    cache = LayerThumbnailCache()
    cache.sync(doc.layers, None, 32)
    doc.layers[1].touch()
    doc.layers[3].touch()
    renders.clear()

    images, pending = cache.sync_within(
        doc.layers, None, 32, budget_s=0.0, clock=FakeClock()
    )

    assert renders == [doc.layers[1].uid]
    assert set(images) == {doc.layers[n].uid for n in (0, 1, 2)}
    assert list(pending) == [doc.layers[3].uid]


def test_an_infinite_budget_renders_every_miss(qapp, renders):
    doc = rgba_document(layers=4)
    cache = LayerThumbnailCache()

    images, pending = cache.sync_within(doc.layers, None, 32, clock=FakeClock(1e9))

    assert sorted(renders) == sorted(layer.uid for layer in doc.layers)
    assert pending == {}
    assert set(images) == {layer.uid for layer in doc.layers}


def test_a_pending_layer_carries_its_previous_image(qapp, renders):
    """A palette edit misses every indexed layer, and the ones left pending
    hand back the picture they had, so a panel can keep showing it."""
    doc = indexed_document(3)
    cache = LayerThumbnailCache()
    before = cache.sync(doc.layers, doc.palette, 32)
    assert commands.set_palette(doc, doc.palette.with_entry(DUPLICATE, (1, 2, 3, 255)))
    renders.clear()

    images, pending = cache.sync_within(
        doc.layers, doc.palette, 32, budget_s=0.0, clock=FakeClock()
    )

    assert renders == [doc.layers[0].uid]
    assert images[doc.layers[0].uid].cacheKey() != before[doc.layers[0].uid].cacheKey()
    for layer in doc.layers[1:]:
        assert pending[layer.uid].cacheKey() == before[layer.uid].cacheKey()


def test_a_budgeted_sync_prunes_to_the_layers_passed_pending_ones_kept(qapp):
    first, second = indexed_document(3), rgba_document(3)
    cache = LayerThumbnailCache()
    cache.sync(first.layers, first.palette, 32)

    images, pending = cache.sync_within(
        second.layers, None, 32, budget_s=0.0, clock=FakeClock()
    )

    assert len(images) == 1 and len(pending) == 2
    assert all(layer.uid not in cache for layer in first.layers)
    assert sum(layer.uid in cache for layer in second.layers) == 1

    # A pending layer with an older entry keeps it until it is rendered.
    cache.sync(second.layers, None, 32)
    for layer in second.layers:
        layer.touch()
    cache.sync_within(second.layers, None, 32, budget_s=0.0, clock=FakeClock())
    assert len(cache) == 3


@pytest.mark.parametrize("box", [32, 64])
@pytest.mark.parametrize("ratio", [1.0, 1.5, 2.0])
@pytest.mark.parametrize(
    "width, height",
    [
        (300, 100),  # wide
        (100, 300),  # tall
        (200, 200),  # square
        (5, 3),  # smaller than the box, scaled up
        (257, 129),  # odd sides
        (1000, 1),  # so wide the short side would round to 0
        (1, 999),
    ],
)
def test_thumbnail_size_is_the_size_the_render_returns(qapp, box, ratio, width, height):
    layer = Layer(pixels=np.zeros((height, width, 4), dtype=np.uint8))
    side = device_box(box, ratio)

    image = render_layer_thumbnail(layer, None, side)

    assert thumbnail_size(width, height, side) == (image.width(), image.height())


def test_an_empty_layer_has_no_thumbnail_size():
    assert thumbnail_size(0, 10, 32) == (0, 0)
    assert thumbnail_size(10, 0, 32) == (0, 0)
