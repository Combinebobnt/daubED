"""Glow: the blurred-and-brightened copy, and the two Spread modes.

Qt-free. `tests/test_blur.py` is run alongside this file on purpose: Glow
imports two of Blur's public functions, so a change that "fixes" one of them
for Glow has to stay green there.

Verified by reverting the implementation and watching each control turn red.
"""

from __future__ import annotations

import numpy as np
import pytest

from daubed.core.document import Document
from daubed.core.geometry import Rect, Size
from daubed.core.history.snapshot import SnapshotItem
from daubed.core.layer import Layer, PixelKind
from daubed.core.selection import Selection
from daubed.ops.blur import BlurOperation, gaussian_weights
from daubed.ops.brightness_contrast import BrightnessContrastOperation
from daubed.ops.glow import (
    INDEXED_UNAVAILABLE_REASON,
    GlowOperation,
    blurred_copy,
    glow_kernel,
)
from daubed.ops.kernel import EdgeBehaviour, tiled, unplaced
from tests.ops_fixtures import indexed_doc, rgba_doc


def _doc_from(pixels: np.ndarray) -> Document:
    height, width = pixels.shape[:2]
    return Document(
        size=Size(width, height),
        kind=PixelKind.RGBA8,
        layers=[Layer(pixels=pixels.copy(), name="L0")],
    )


def _opaque_noise(w: int = 32, h: int = 32, seed: int = 2) -> np.ndarray:
    rng = np.random.default_rng(seed)
    pixels = np.zeros((h, w, 4), dtype=np.uint8)
    pixels[:, :, :3] = rng.integers(0, 256, size=(h, w, 3), dtype=np.uint8)
    pixels[:, :, 3] = 255
    return pixels


def _sprite_on_transparency(w: int = 32, h: int = 32) -> np.ndarray:
    """A bright opaque block in the middle of a transparent margin."""
    pixels = np.zeros((h, w, 4), dtype=np.uint8)
    pixels[12:20, 12:20] = (250, 240, 200, 255)
    return pixels


# ----------------------------------------------------------------------
# blurred_copy: the oracle against a pair of shipped operations
# ----------------------------------------------------------------------


def test_blurred_copy_equals_brightness_contrast_then_blur():
    """Revert: blur before brightening, or brighten the original instead of
    the copy."""
    pixels = _opaque_noise()
    radius, brightness, contrast = 3, 20, 15

    got = blurred_copy(
        pixels, gaussian_weights(radius), brightness=brightness, contrast=contrast
    )

    staged = _doc_from(pixels)
    BrightnessContrastOperation().apply(
        staged, {"brightness": brightness, "contrast": contrast}
    )
    BlurOperation().apply(staged, {"radius": radius})

    np.testing.assert_array_equal(got, staged.layers[0].pixels)


def test_the_glow_source_keeps_the_original_alpha_before_blurring():
    """Brightness must not manufacture coverage. Revert: feed `adjust` all
    four channels, and a transparent pixel gains alpha before the blur.

    Contrast 0, not 100: `adjust(0, b, c)` is `(0 - 128) * (1 + c/100) + 128
    + b`, which at contrast 100 is `-28` and clips back to 0. The revert
    would then manufacture no alpha at all and this control could not fail,
    for a reason that has nothing to do with the code under test.
    """
    pixels = _sprite_on_transparency()
    got = blurred_copy(pixels, gaussian_weights(1), brightness=100, contrast=0)

    # Radius 1 with a wide transparent margin: the far corner cannot be
    # reached by the blur, so any alpha there came from the brighten.
    assert got[0, 0, 3] == 0


def test_no_colour_bleeds_out_of_a_transparent_neighbour():
    """Revert: drop `premultiplied_blur_kernel` for a bare
    `separable(weights)`."""
    pixels = np.zeros((16, 16, 4), dtype=np.uint8)
    pixels[:, :, 0] = 255  # red everywhere, but transparent
    pixels[6:10, 6:10] = (128, 128, 128, 255)  # an opaque grey block
    doc = _doc_from(pixels)

    GlowOperation().apply(doc, {"radius": 2, "brightness": 0, "contrast": 0})
    after = doc.layers[0].pixels

    core = after[7:9, 7:9]
    assert (core[:, :, 0].astype(np.int64) - core[:, :, 1].astype(np.int64)).max() <= 1


# ----------------------------------------------------------------------
# The composite
# ----------------------------------------------------------------------


def test_a_glow_never_darkens_a_fully_opaque_pixel():
    """Screen only ever lifts. Revert: swap `BlendMode.SCREEN` for
    `MULTIPLY`."""
    pixels = _opaque_noise()
    doc = _doc_from(pixels)
    GlowOperation().apply(doc, {"radius": 3})

    assert (doc.layers[0].pixels[:, :, :3] >= pixels[:, :, :3]).all()


def _mean_luma(pixels: np.ndarray) -> float:
    rgb = pixels[:, :, :3].astype(np.float64)
    return float((rgb @ np.array([0.299, 0.587, 0.114])).mean())


def test_brightness_and_contrast_at_minus_100_lift_less_than_the_defaults():
    """A dimmed copy screened back is a weaker glow, never a darkening: the
    mean added luminance falls below the default glow's but stays above 0."""
    pixels = _opaque_noise()
    results = {}
    for label, values in (
        ("default", {"radius": 3}),
        ("dimmed", {"radius": 3, "brightness": -100, "contrast": -100}),
    ):
        doc = _doc_from(pixels)
        GlowOperation().apply(doc, values)
        after = doc.layers[0].pixels
        assert (after[:, :, :3] >= pixels[:, :, :3]).all(), label
        results[label] = _mean_luma(after) - _mean_luma(pixels)

    assert 0 < results["dimmed"] < results["default"]


def test_the_default_glow_falls_off_with_distance_rather_than_brightening_flat():
    """A bright band on a dark opaque field, at the defaults. Measured: the
    dark pixel beside the band gains 112, one sixteen away gains 18, where a
    flat brighten would lift both alike. Revert: return the brightened copy
    from `blurred_copy` without blurring it."""
    pixels = np.zeros((9, 48, 4), dtype=np.uint8)
    pixels[:, :, :3] = 20
    pixels[:, :, 3] = 255
    pixels[:, 16:24, :3] = 240
    doc = _doc_from(pixels)

    assert GlowOperation().apply(doc, {}) is True

    gain = doc.layers[0].pixels[4, :, 0].astype(np.int64) - 20
    assert gain[24] > 4 * gain[40]
    assert (np.diff(gain[24:32]) <= 0).all()
    assert gain[24] > gain[28] > gain[32]


def _sprite_with_a_soft_edge(w: int = 32, h: int = 32) -> np.ndarray:
    """A bright block with a *partial*-alpha ring around it.

    Binary alpha is not enough to test the alpha write-back: where the
    original alpha is 0 the contained branch restores the whole pixel anyway,
    and where it is 255 the composite cannot raise it further, so on a
    hard-edged sprite dropping the alpha restore changes nothing. Only a
    partially transparent pixel can have its alpha lifted by the composite
    and so notice.
    """
    pixels = np.zeros((h, w, 4), dtype=np.uint8)
    pixels[11:21, 11:21] = (250, 240, 200, 128)
    pixels[13:19, 13:19] = (250, 240, 200, 255)
    return pixels


def test_contained_leaves_the_alpha_channel_byte_identical():
    """Revert: let the composited alpha through in the contained branch."""
    pixels = _sprite_with_a_soft_edge()
    doc = _doc_from(pixels)
    assert GlowOperation().apply(doc, {"radius": 4, "spread": False}) is True

    np.testing.assert_array_equal(doc.layers[0].pixels[:, :, 3], pixels[:, :, 3])


def test_the_soft_edge_fixture_really_would_have_its_alpha_lifted():
    """The guard that the control above can fail: with Spread on, the same
    partial-alpha ring does gain alpha, so "byte-identical" above is a real
    restriction rather than a property of the fixture."""
    pixels = _sprite_with_a_soft_edge()
    doc = _doc_from(pixels)
    GlowOperation().apply(doc, {"radius": 4, "spread": True})

    partial = (pixels[:, :, 3] > 0) & (pixels[:, :, 3] < 255)
    assert (doc.layers[0].pixels[:, :, 3][partial] > pixels[:, :, 3][partial]).any()


def _png_grab(data: bytes) -> tuple[int, int] | None:
    """The `grAb` offsets in a PNG, walked chunk by chunk here rather than
    read back through this project's own decoder."""
    import struct

    position = 8
    while position < len(data):
        (length,) = struct.unpack(">I", data[position : position + 4])
        kind = data[position + 4 : position + 8]
        if kind == b"grAb":
            return struct.unpack(">ii", data[position + 8 : position + 16])
        position += 12 + length
    return None


def test_a_contained_glow_survives_a_png_save_with_alpha_and_grab_intact(tmp_path):
    """Pixels read back by Pillow, `grAb` by a chunk walk. Reverts: let the
    composited alpha through in the contained branch, or have the PNG
    writer's `_apply_offsets` return the chunks it was given unchanged."""
    from PIL import Image

    from daubed.core.geometry import Point
    from daubed.io import png_doc

    pixels = _sprite_with_a_soft_edge()
    doc = _doc_from(pixels)
    doc.offsets = Point(-5, 30)
    assert GlowOperation().apply(doc, {}) is True
    glowed = np.array(doc.layers[0].pixels, copy=True)

    path = tmp_path / "glow.png"
    png_doc.save(doc, path)
    with Image.open(path) as image:
        assert image.mode == "RGBA"
        reloaded = np.asarray(image)

    np.testing.assert_array_equal(reloaded[:, :, 3], pixels[:, :, 3])
    visible = pixels[:, :, 3] > 0
    np.testing.assert_array_equal(reloaded[visible], glowed[visible])
    assert _png_grab(path.read_bytes()) == (-5, 30)


def test_contained_plants_no_hidden_halo_under_alpha_zero():
    """Revert: restore only the alpha and leave the composited RGB, which
    plants colour a later Set All Alpha to Max would reveal as a ghost."""
    pixels = _sprite_on_transparency()
    doc = _doc_from(pixels)
    GlowOperation().apply(doc, {"radius": 4, "spread": False})
    after = doc.layers[0].pixels

    invisible = pixels[:, :, 3] == 0
    np.testing.assert_array_equal(after[invisible], pixels[invisible])


def test_spread_grows_the_silhouette_into_the_transparent_margin():
    """Revert: force the original alpha back in the spread branch."""
    pixels = _sprite_on_transparency()
    doc = _doc_from(pixels)
    assert GlowOperation().apply(doc, {"radius": 4, "spread": True}) is True
    after = doc.layers[0].pixels

    grew = (after[:, :, 3] > 0) & (pixels[:, :, 3] == 0)
    assert grew.any(), "no halo reached past the silhouette"
    assert after[11, 15, 3] > 0, "a pixel just outside the block should have lit"


def test_contained_and_spread_agree_on_a_fully_opaque_document():
    """The cross-check the single composite path exists for. Revert: give
    either branch its own hand-rolled composite formula and the two disagree
    by a byte at .5 boundaries, because `flatten_rgba` rounds half to even
    while `separable` and `adjust` round half away from zero."""
    pixels = _opaque_noise()
    contained = _doc_from(pixels)
    spread = _doc_from(pixels)
    GlowOperation().apply(contained, {"radius": 3, "spread": False})
    GlowOperation().apply(spread, {"radius": 3, "spread": True})

    np.testing.assert_array_equal(
        contained.layers[0].pixels, spread.layers[0].pixels
    )


# ----------------------------------------------------------------------
# Options
# ----------------------------------------------------------------------


@pytest.mark.parametrize("option", ["brightness", "contrast"])
def test_each_option_changes_the_result(option):
    """Revert: ignore `values` and hardcode the defaults."""
    pixels = _opaque_noise()
    low = _doc_from(pixels)
    high = _doc_from(pixels)
    GlowOperation().apply(low, {"radius": 3, option: 0})
    GlowOperation().apply(high, {"radius": 3, option: 100})

    assert not np.array_equal(low.layers[0].pixels, high.layers[0].pixels)


def test_the_radius_changes_the_result():
    pixels = _opaque_noise()
    tight = _doc_from(pixels)
    wide = _doc_from(pixels)
    GlowOperation().apply(tight, {"radius": 1})
    GlowOperation().apply(wide, {"radius": 12})

    assert not np.array_equal(tight.layers[0].pixels, wide.layers[0].pixels)


def test_apply_with_no_values_uses_the_schema_defaults():
    assert GlowOperation().apply(rgba_doc(w=16, h=16), {}) is True


# ----------------------------------------------------------------------
# Seam, availability and history
# ----------------------------------------------------------------------


def test_tiled_output_is_bit_identical_to_the_kernel_called_directly():
    """Revert: change `tile`, or drop the `tiled` wrap."""
    pixels = _opaque_noise(w=40, h=40, seed=8)
    kernel = glow_kernel(
        gaussian_weights(2), brightness=10, contrast=10, spread=False
    )
    direct = kernel(pixels)
    via_tiles = tiled(
        unplaced(kernel), radius=2, edge=EdgeBehaviour.CLAMP, tile=8
    )(pixels, Rect(0, 0, 40, 40))

    np.testing.assert_array_equal(via_tiles, direct)


@pytest.mark.parametrize("workers", [1, 4, None])
def test_tiled_agrees_across_worker_counts(workers):
    pixels = _opaque_noise(w=40, h=40, seed=8)
    kernel = glow_kernel(
        gaussian_weights(2), brightness=10, contrast=10, spread=True
    )
    direct = kernel(pixels)
    wrapped = tiled(
        unplaced(kernel), radius=2, edge=EdgeBehaviour.CLAMP, tile=8, workers=workers
    )
    np.testing.assert_array_equal(wrapped(pixels, Rect(0, 0, 40, 40)), direct)


def test_apply_routes_through_tiled_with_the_radius_clamp_and_tile(monkeypatch):
    """Revert: pass a different edge or tile."""
    import daubed.ops.glow as glow_module

    seen = {}
    real_tiled = glow_module.tiled

    def spy(kernel, *, radius, edge, tile):
        seen.update(radius=radius, edge=edge, tile=tile)
        return real_tiled(kernel, radius=radius, edge=edge, tile=tile)

    monkeypatch.setattr(glow_module, "tiled", spy)
    GlowOperation().apply(rgba_doc(w=16, h=16), {"radius": 7})

    assert seen == {"radius": 7, "edge": EdgeBehaviour.CLAMP, "tile": 256}


def test_apply_records_exactly_one_snapshot_described_glow():
    """Revert: record before `touch()`, or record twice."""
    doc = _doc_from(_opaque_noise(w=16, h=16))
    layer = doc.layers[0]
    revision_before = layer.revision

    assert GlowOperation().apply(doc, {"radius": 2}) is True

    assert layer.revision == revision_before + 1
    items = doc.history.undo_items()
    assert len(items) == 1
    assert isinstance(items[0], SnapshotItem)
    assert items[0].description == "Glow"


def test_a_wholly_transparent_black_image_records_nothing():
    """**The fixture must carry RGB 0 as well as alpha 0.** A transparent
    window whose hidden RGB is non-zero legitimately changes, because the
    composite zeroes colour under zero alpha, so the operation correctly
    reports an edit and a test built on that fixture would fail against
    working code. Revert: remove `apply_kernel`'s no-op guard."""
    doc = _doc_from(np.zeros((16, 16, 4), dtype=np.uint8))

    assert GlowOperation().apply(doc, {"radius": 3}) is False
    assert doc.history.undo_items() == ()


def test_glow_refuses_an_indexed_document_with_a_reason():
    """Revert: drop the `document.palette is not None` branch."""
    availability = GlowOperation().availability(indexed_doc(w=16, h=16))

    assert availability.enabled is False
    assert availability.reason == INDEXED_UNAVAILABLE_REASON
    assert "palette" in availability.reason


@pytest.mark.parametrize("selected", [False, True])
def test_glow_is_available_on_truecolour_with_and_without_a_selection(selected):
    doc = rgba_doc(w=16, h=16)
    if selected:
        doc.selection = Selection.from_rect(Rect(0, 0, 4, 4))

    assert GlowOperation().availability(doc).enabled is True


def test_a_selected_glow_matches_the_same_region_of_an_unselected_one():
    """Revert: read from the write rect instead of the rect expanded by the
    radius, and the selection edge stops seeing its real neighbours."""
    pixels = _opaque_noise(w=32, h=32, seed=6)
    whole = _doc_from(pixels)
    GlowOperation().apply(whole, {"radius": 3})
    expected = whole.layers[0].pixels

    partial = _doc_from(pixels)
    partial.selection = Selection.from_rect(Rect(8, 10, 12, 9))
    GlowOperation().apply(partial, {"radius": 3})
    after = partial.layers[0].pixels

    inside = (slice(10, 19), slice(8, 20))
    np.testing.assert_array_equal(after[inside], expected[inside])

    untouched = np.ones(after.shape[:2], dtype=bool)
    untouched[inside] = False
    np.testing.assert_array_equal(after[untouched], pixels[untouched])
