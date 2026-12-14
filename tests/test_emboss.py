"""Emboss: the relief's light direction, its exact flat areas, bilinear
sampling, the two styles and sources, and the indexed refusal.

Qt-free, like `daubed.ops` itself: every test builds a plain `Document` and
drives `apply`/`availability` or the kernel directly, never a window.

Verified by reverting the implementation and watching each control turn red,
not by reading it. The mutation each control catches is named beside it.
"""

from __future__ import annotations

import numpy as np
import pytest

from daubed.core.document import Document, save_flatten
from daubed.core.geometry import Rect, Size
from daubed.core.history.snapshot import SnapshotItem
from daubed.core.layer import BlendMode, Layer, PixelKind
from daubed.core.selection import Selection
from daubed.ops.emboss import (
    INDEXED_UNAVAILABLE_REASON,
    EmbossOperation,
    emboss_kernel,
    relief_offset,
)
from daubed.ops.kernel import EdgeBehaviour, tiled, unplaced
from tests.ops_fixtures import indexed_doc, rgba_doc


def _doc_from(*layers: np.ndarray) -> Document:
    height, width = layers[0].shape[:2]
    return Document(
        size=Size(width, height),
        kind=PixelKind.RGBA8,
        layers=[Layer(pixels=pixels.copy(), name=f"L{i}") for i, pixels in enumerate(layers)],
    )


def _flat(colour=(40, 90, 200), size=9) -> np.ndarray:
    pixels = np.zeros((size, size, 4), dtype=np.uint8)
    pixels[:, :, :3] = colour
    pixels[:, :, 3] = 255
    return pixels


def _raised_square() -> np.ndarray:
    """A light grey opaque square on a transparent ground. Not black, or the
    Brightness source reads height 0 everywhere and there is no relief."""
    pixels = np.zeros((16, 16, 4), dtype=np.uint8)
    pixels[4:12, 4:12] = (200, 200, 200, 255)
    return pixels


def _textured(seed=3, size=32, alpha=None) -> np.ndarray:
    """Opaque blocks of random colour, so every style has edges to shade."""
    rng = np.random.default_rng(seed)
    blocks = rng.integers(0, 256, size=(size // 4, size // 4, 3), dtype=np.uint8)
    pixels = np.zeros((size, size, 4), dtype=np.uint8)
    pixels[:, :, :3] = np.kron(blocks, np.ones((4, 4, 1), dtype=np.uint8))
    pixels[:, :, 3] = 255 if alpha is None else alpha
    return pixels


# ----------------------------------------------------------------------
# The relief itself
# ----------------------------------------------------------------------


def test_light_from_the_top_left_lights_the_top_left_edge():
    """**The positive control.** At 225 the light comes from the top left, so
    the raised square's top-left inner edge is lit and its bottom-right inner
    edge is in shadow, with a flat 128 in between. Revert: swap the sign of
    the relief (`toward - away`)."""
    doc = _doc_from(_raised_square())
    EmbossOperation().apply(doc, {"angle": 225, "height": 1, "amount": 100})
    grey = doc.layers[0].pixels[:, :, 0].astype(int)

    assert grey[4, 4:11].min() > 128, "top edge not lit"
    assert grey[4:11, 4].min() > 128, "left edge not lit"
    assert grey[11, 5:12].max() < 128, "bottom edge not shaded"
    assert grey[5:12, 11].max() < 128, "right edge not shaded"
    assert (grey[5:11, 5:11] == 128).all(), "the flat centre is not exactly 128"


def test_apply_honours_the_angle():
    """Light from the bottom right shades the square the other way round.
    Revert: have `_kernel` ignore `angle` and use `DEFAULT_ANGLE`."""
    doc = _doc_from(_raised_square())
    EmbossOperation().apply(doc, {"angle": 45, "height": 1, "amount": 100})
    grey = doc.layers[0].pixels[:, :, 0].astype(int)

    assert grey[11, 5:12].min() > 128, "bottom edge not lit"
    assert grey[4, 4:11].max() < 128, "top edge not shaded"


def test_apply_honours_the_silhouette_source():
    """An opaque square with a textured interior: Silhouette sees only the
    alpha edge, so the interior is exactly 128, where Brightness would shade
    the texture. Revert: have `_kernel` ignore `source`."""
    pixels = _textured(alpha=0)
    pixels[4:28, 4:28, 3] = 255
    doc = _doc_from(pixels)
    EmbossOperation().apply(doc, {"source": "silhouette", "height": 1})

    assert (doc.layers[0].pixels[6:26, 6:26, :3] == 128).all()


@pytest.mark.parametrize("height", [1, 3])
def test_a_flat_image_is_exactly_128_at_every_angle(height):
    """The lerp form returns `a` exactly when `a == b`, so both mirrored
    samples of a flat area agree to the bit and the relief is exactly 0.
    Revert: interpolate with the weighted sum `a * (1 - f) + b * f`; angles
    such as 9, 22, 40 and 77 then come out 127."""
    window = _flat()
    wrong = []
    for angle in range(360):
        out = emboss_kernel(angle, height, 1.0, "brightness", "grey")(window)
        if not (out[:, :, :3] == 128).all():
            wrong.append(angle)
    assert wrong == []


def test_the_relief_is_sampled_bilinearly_not_at_a_rounded_offset():
    """At height 1, angles 0 and 10 round to the same whole-pixel offset, so
    only bilinear sampling tells them apart on a diagonal edge. Revert: round
    the offset to whole pixels."""
    pixels = np.zeros((16, 16, 4), dtype=np.uint8)
    ys, xs = np.mgrid[0:16, 0:16]
    pixels[xs + ys >= 16, :3] = 220
    pixels[:, :, 3] = 255

    at_0 = emboss_kernel(0, 1, 1.0, "brightness", "grey")(pixels)
    at_10 = emboss_kernel(10, 1, 1.0, "brightness", "grey")(pixels)

    assert not np.array_equal(at_0, at_10)


def test_an_axis_angle_reads_whole_pixels_exactly():
    """At 90 the light comes from straight below, so the relief is exactly
    `(H[y - h] - H[y + h]) / 255`: the offset is snapped to a whole pixel and
    the zero-weight tap past it is never read."""
    rng = np.random.default_rng(11)
    pixels = np.zeros((12, 10, 4), dtype=np.uint8)
    pixels[:, :, 3] = rng.integers(1, 256, size=(12, 10), dtype=np.uint8)
    height = 2

    got = emboss_kernel(90, height, 1.0, "silhouette", "grey")(pixels)

    assert relief_offset(90, height) == (0.0, 2.0)
    field = pixels[:, :, 3].astype(np.float64)
    rows = np.arange(12)
    above = field[np.clip(rows - height, 0, 11)]
    below = field[np.clip(rows + height, 0, 11)]
    expected = np.floor(np.clip(0.5 + (above - below) / 255.0 / 2.0, 0, 1) * 255.0 + 0.5)
    np.testing.assert_array_equal(got[:, :, 0], expected.astype(np.uint8))


def test_at_100_percent_a_full_step_reaches_exactly_white():
    """A black-to-white step lit from the left lights both pixels beside it
    fully."""
    pixels = _flat((0, 0, 0), size=8)
    pixels[:, 4:, :3] = 255
    out = emboss_kernel(180, 1, 1.0, "brightness", "grey")(pixels)

    assert (out[:, 3:5, :3] == 255).all()


# ----------------------------------------------------------------------
# Shade
# ----------------------------------------------------------------------


def test_shade_is_the_exact_identity_on_a_flat_image():
    """`g` stays unrounded, and Hard Light at exactly 0.5 is the identity, so
    a flat image comes back byte-identical and records nothing. Revert: feed
    the grey rounded to 8 bits into the blend. At 128/255 Hard Light screens
    to `c + (255 - c) / 255`, which rounds up only for `c <= 127`, hence a
    fixture with channels at 40 and 90."""
    doc = _doc_from(_flat((40, 90, 200)))
    before = doc.layers[0].pixels.copy()

    assert EmbossOperation().apply(doc, {"style": "shade"}) is False

    np.testing.assert_array_equal(doc.layers[0].pixels, before)
    assert doc.history.undo_items() == ()


def test_shade_is_grey_relief_laid_over_the_image_in_hard_light():
    """Duplicate the layer, emboss the copy in Grey, set it to Hard Light and
    flatten: that is Shade, to within 1 level. The 1 is rounding `g` to 8 bits
    in the Grey layer: half a level in `Cs`, times Hard Light's slope in `Cs`
    of at most 2. Fully opaque, since partial alpha composited over its own
    copy changes alpha; and with relief, since on a flat area Overlay and
    Hard Light are both the identity at 0.5. Revert: blend with Overlay."""
    pixels = _textured()
    shade = _doc_from(pixels)
    EmbossOperation().apply(shade, {"style": "shade", "height": 2, "amount": 150})

    grey = _doc_from(pixels)
    EmbossOperation().apply(grey, {"style": "grey", "height": 2, "amount": 150})
    top = Layer(pixels=grey.layers[0].pixels.copy(), name="relief", blend_mode=BlendMode.HARD_LIGHT)
    stacked = Document(
        size=shade.size,
        kind=PixelKind.RGBA8,
        layers=[Layer(pixels=pixels.copy(), name="base"), top],
    )

    difference = np.abs(
        save_flatten(stacked).astype(int) - shade.layers[0].pixels.astype(int)
    )
    assert difference.max() <= 1


# ----------------------------------------------------------------------
# Sources and transparency
# ----------------------------------------------------------------------


def test_silhouette_ignores_interior_colour():
    """Shade's output depends on RGB by design, so this is Grey's claim."""
    alpha = np.zeros((32, 32), dtype=np.uint8)
    alpha[6:26, 8:24] = 255
    alpha[10:14, 10:14] = 128
    first, second = _textured(seed=1, alpha=alpha), _textured(seed=2, alpha=alpha)

    a = emboss_kernel(225, 2, 1.0, "silhouette", "grey")(first)
    b = emboss_kernel(225, 2, 1.0, "silhouette", "grey")(second)

    visible = alpha > 0
    np.testing.assert_array_equal(a[visible], b[visible])


@pytest.mark.parametrize("source", ["brightness", "silhouette"])
@pytest.mark.parametrize("style", ["grey", "shade"])
def test_hidden_rgb_under_alpha_zero_is_untouched_and_changes_nothing(source, style):
    """Two documents that differ only under alpha 0 emboss identically, and
    the hidden RGB itself survives. Revert: drop the `alpha > 0` guard on the
    write, or read luma without the alpha weight."""
    alpha = np.full((32, 32), 255, dtype=np.uint8)
    alpha[:, :8] = 0
    first, second = _textured(alpha=alpha), _textured(alpha=alpha)
    first[:, :8, :3] = 255
    second[:, :8, :3] = 0
    values = {"source": source, "style": style, "height": 3}

    doc_a, doc_b = _doc_from(first), _doc_from(second)
    EmbossOperation().apply(doc_a, values)
    EmbossOperation().apply(doc_b, values)

    np.testing.assert_array_equal(doc_a.layers[0].pixels[:, 8:], doc_b.layers[0].pixels[:, 8:])
    np.testing.assert_array_equal(doc_a.layers[0].pixels[:, :8], first[:, :8])
    np.testing.assert_array_equal(doc_b.layers[0].pixels[:, :8], second[:, :8])


@pytest.mark.parametrize("style", ["grey", "shade"])
def test_alpha_is_byte_identical_after_either_style(style):
    alpha = np.linspace(0, 255, 32).astype(np.uint8)[None, :].repeat(32, axis=0)
    pixels = _textured(alpha=alpha)
    doc = _doc_from(pixels)

    assert EmbossOperation().apply(doc, {"style": style, "height": 2}) is True

    np.testing.assert_array_equal(doc.layers[0].pixels[:, :, 3], alpha)


# ----------------------------------------------------------------------
# Availability
# ----------------------------------------------------------------------


def test_emboss_refuses_an_indexed_document_with_a_reason():
    """Revert: return `Availability(True)` unconditionally."""
    availability = EmbossOperation().availability(indexed_doc(w=16, h=16))

    assert availability.enabled is False
    assert availability.reason == INDEXED_UNAVAILABLE_REASON
    assert "palette" in availability.reason


def test_the_indexed_refusal_names_the_real_convert_to_truecolour_command():
    from daubed.ui.command_registry import by_id

    label = by_id()["palette-to-rgba"].label
    assert label == "Convert to Truecolour"
    assert f"Image > {label}" in INDEXED_UNAVAILABLE_REASON


@pytest.mark.parametrize("selected", [False, True])
def test_emboss_is_available_on_truecolour_with_and_without_a_selection(selected):
    doc = rgba_doc(w=16, h=16)
    if selected:
        doc.selection = Selection.from_rect(Rect(0, 0, 4, 4))

    assert EmbossOperation().availability(doc).enabled is True


# ----------------------------------------------------------------------
# Structure: tiling, selection, history, defaults
# ----------------------------------------------------------------------


def test_apply_routes_through_tiled_with_the_height_clamp_and_tile(monkeypatch):
    """Radius is the height, since no tap reaches further on either axis.
    Revert: pass a different radius, edge or tile."""
    import daubed.ops.emboss as emboss_module

    seen = {}
    real_tiled = emboss_module.tiled

    def spy(kernel, *, radius, edge, tile):
        seen.update(radius=radius, edge=edge, tile=tile)
        return real_tiled(kernel, radius=radius, edge=edge, tile=tile)

    monkeypatch.setattr(emboss_module, "tiled", spy)
    EmbossOperation().apply(rgba_doc(w=16, h=16), {"height": 5})

    assert seen == {"radius": 5, "edge": EdgeBehaviour.CLAMP, "tile": 256}


@pytest.mark.parametrize("angle", [0, 30, 225])
def test_tiled_output_is_bit_identical_to_untiled(angle):
    """Height 5 on 8-pixel tiles, so every halo crosses a tile edge.
    Revert: pad the kernel's own window with `EdgeBehaviour.TRANSPARENT`
    instead of CLAMP."""
    rng = np.random.default_rng(9)
    window = np.zeros((40, 40, 4), dtype=np.uint8)
    window[:, :, :3] = rng.integers(0, 256, size=(40, 40, 3), dtype=np.uint8)
    window[:, :, 3] = rng.integers(0, 256, size=(40, 40), dtype=np.uint8)

    kernel = emboss_kernel(angle, 5, 2.0, "brightness", "shade")
    direct = kernel(window)
    via_tiles = tiled(unplaced(kernel), radius=5, edge=EdgeBehaviour.CLAMP, tile=8)(
        window, Rect(0, 0, 40, 40)
    )

    np.testing.assert_array_equal(via_tiles, direct)


def test_a_selected_emboss_matches_the_same_region_of_an_unselected_one():
    """Revert: pass `radius=0` to `apply_kernel`."""
    pixels = _textured(seed=4)
    values = {"height": 3, "angle": 30, "amount": 200}

    whole = _doc_from(pixels)
    EmbossOperation().apply(whole, values)

    region = Rect(9, 7, 13, 11)
    selected = _doc_from(pixels)
    selected.selection = Selection.from_rect(region)
    EmbossOperation().apply(selected, values)

    after = selected.layers[0].pixels
    np.testing.assert_array_equal(after[region.slices()], whole.layers[0].pixels[region.slices()])
    outside = np.ones(pixels.shape[:2], dtype=bool)
    outside[region.slices()] = False
    np.testing.assert_array_equal(after[outside], pixels[outside])


def test_apply_records_exactly_one_snapshot_described_emboss():
    doc = _doc_from(_textured())
    layer = doc.layers[0]
    revision_before = layer.revision

    assert EmbossOperation().apply(doc, {"height": 2}) is True

    assert layer.revision == revision_before + 1
    items = doc.history.undo_items()
    assert len(items) == 1
    assert isinstance(items[0], SnapshotItem)
    assert items[0].description == "Emboss"


def test_apply_with_no_values_uses_the_schema_defaults():
    defaults = {option.name: option.default for option in EmbossOperation().options_schema()}
    implicit, explicit = _doc_from(_raised_square()), _doc_from(_raised_square())

    assert EmbossOperation().apply(implicit, {}) is True
    EmbossOperation().apply(explicit, defaults)

    np.testing.assert_array_equal(implicit.layers[0].pixels, explicit.layers[0].pixels)


def test_grey_at_amount_zero_is_a_real_edit_to_flat_128():
    doc = _doc_from(_textured())

    assert EmbossOperation().apply(doc, {"amount": 0}) is True

    assert (doc.layers[0].pixels[:, :, :3] == 128).all()


def test_shade_at_amount_zero_changes_nothing_and_records_no_history():
    doc = _doc_from(_textured())
    before = doc.layers[0].pixels.copy()

    assert EmbossOperation().apply(doc, {"style": "shade", "amount": 0}) is False

    np.testing.assert_array_equal(doc.layers[0].pixels, before)
    assert doc.history.undo_items() == ()
