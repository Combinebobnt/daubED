"""Colour to Transparency: a key colour made transparent, binary and exact.

Qt-free throughout, like `daubed.ops` itself.
"""

from __future__ import annotations

import numpy as np

from daubed.core.document import Document
from daubed.core.geometry import Rect, Size
from daubed.core.layer import Layer, PixelKind
from daubed.core.palette import Palette
from daubed.core.preview import preview_for, previewed_palette, previewed_window
from daubed.core.selection import Selection
from daubed.io import picture_doc, png_doc
from daubed.ops.colour_key import (
    KEY_COLOUR_INDEXED_REASON,
    KEY_INDEX_TRUECOLOUR_REASON,
    SELECTION_WITHOUT_TRANSPARENT_INDEX_REASON,
    TOLERANCE_INDEXED_REASON,
    ColourKeyOperation,
    key_mask,
    tolerance_to_limit,
)
from tests.ops_fixtures import half_feathered_selection

PINK = (255, 0, 255)


def _rgba(rows) -> Document:
    """A truecolour document from nested `(r, g, b, a)` rows."""
    pixels = np.array(rows, dtype=np.uint8)
    h, w = pixels.shape[:2]
    return Document(
        size=Size(w, h), kind=PixelKind.RGBA8, layers=[Layer(pixels=pixels, name="L0")]
    )


def _matches(pixel, key, limit) -> bool:
    return bool(key_mask(np.array([pixel], dtype=np.uint8), key, limit)[0])


# ----------------------------------------------------------------------
# The match
# ----------------------------------------------------------------------


def test_the_boundary_is_inclusive_on_every_channel():
    """Revert: `<` for `<=`, and the pixels exactly at the limit stop matching."""
    assert _matches((245, 0, 255), PINK, 10)
    assert _matches((255, 10, 245), PINK, 10)
    assert not _matches((244, 0, 255), PINK, 10)
    assert not _matches((255, 11, 255), PINK, 10)


def test_the_distance_is_the_largest_channel_difference():
    """Chebyshev: max 5 matches at limit 5, where Euclidean (8.66) and the
    sum of differences (15) would not."""
    assert _matches((250, 5, 250), PINK, 5)


def test_a_far_channel_cannot_wrap_round_to_near_in_either_order():
    """A `uint8` subtraction wraps in only one order, so both are pinned: a
    single case stays green under the revert whenever the subtraction
    happened to run the other way round."""
    assert not _matches((5, 0, 255), (255, 0, 255), 10)
    assert not _matches((255, 0, 255), (5, 0, 255), 10)


def test_the_key_colours_alpha_takes_no_part_in_the_match():
    assert _matches((255, 0, 255, 0), (255, 0, 255, 7), 0)


def test_tolerance_maps_zero_to_exact_and_a_hundred_to_everything():
    assert tolerance_to_limit(0) == 0
    assert tolerance_to_limit(100) == 255
    limits = [tolerance_to_limit(percent) for percent in range(101)]
    assert limits == sorted(limits)


# ----------------------------------------------------------------------
# Truecolour
# ----------------------------------------------------------------------


def _keyed_fixture() -> Document:
    """Keyed pixels at alpha 0, 128 and 255, and non-key pixels at the same
    three alphas, with distinct RGB under each so a stray RGB write shows."""
    return _rgba(
        [
            [(255, 0, 255, 255), (255, 0, 255, 128), (255, 0, 255, 0), (10, 20, 30, 255)],
            [(40, 50, 60, 128), (70, 80, 90, 0), (255, 0, 255, 255), (1, 2, 3, 200)],
        ]
    )


def test_keyed_pixels_go_to_zero_and_nothing_else_moves():
    """Never partial: output alpha is 0 or the pixel's own input alpha, and
    RGB is untouched everywhere. Revert: write `alpha // 2` for keyed
    pixels."""
    document = _keyed_fixture()
    before = np.array(document.layers[0].pixels, copy=True)
    keyed = key_mask(before, PINK, 0)

    assert ColourKeyOperation().apply(document, {}) is True

    after = document.layers[0].pixels
    assert (after[:, :, 3][keyed] == 0).all()
    np.testing.assert_array_equal(after[~keyed], before[~keyed])
    np.testing.assert_array_equal(after[:, :, :3], before[:, :, :3])
    assert set(np.unique(after[:, :, 3])) <= {0} | set(np.unique(before[:, :, 3]))


def test_a_feathered_selection_keys_its_half_covered_shape_and_mints_no_partial_alpha():
    """Blending alpha 0 through a feather's coverage would write partial alpha,
    the one thing this operation promises never to. The bottom row sits at
    coverage 64, outside the half-covered shape, and is left alone. Revert:
    select by `coverage_window(rect) > 0` instead of `window(rect)`."""
    pixels = np.zeros((4, 6, 4), dtype=np.uint8)
    pixels[:, :] = (255, 0, 255, 200)
    document = _rgba(pixels)
    document.selection = half_feathered_selection(Rect(0, 0, 6, 4))

    assert ColourKeyOperation().apply(document, {}) is True

    alpha = document.layers[0].pixels[:, :, 3]
    assert set(np.unique(alpha)) <= {0, 200}
    assert (alpha[:3] == 0).all()
    assert (alpha[3] == 200).all()


def test_a_selection_narrows_the_write():
    """Revert: drop the selection mask, and the keyed pixels outside the
    rectangle go transparent too."""
    pixels = np.zeros((4, 6, 4), dtype=np.uint8)
    pixels[:, :] = (255, 0, 255, 255)
    document = _rgba(pixels)
    rect = Rect(1, 1, 3, 2)
    document.selection = Selection.from_rect(rect)
    before = np.array(pixels, copy=True)

    assert ColourKeyOperation().apply(document, {}) is True

    after = document.layers[0].pixels
    inside = np.zeros((4, 6), dtype=bool)
    inside[rect.slices()] = True
    assert (after[:, :, 3][inside] == 0).all()
    np.testing.assert_array_equal(after[~inside], before[~inside])


def test_a_shaped_selection_narrows_the_write_inside_its_bounds():
    """A rectangle's own bounds already fence the write, so only a shaped
    selection shows the mask inside them doing its work. Revert: drop the
    selection mask."""
    pixels = np.zeros((4, 6, 4), dtype=np.uint8)
    pixels[:, :] = (255, 0, 255, 255)
    document = _rgba(pixels)
    shape = np.zeros((4, 6), dtype=bool)
    shape[0, 0] = shape[3, 5] = shape[1, 2] = True
    document.selection = Selection.from_mask(Rect(0, 0, 6, 4), shape)

    assert ColourKeyOperation().apply(document, {}) is True

    np.testing.assert_array_equal(document.layers[0].pixels[:, :, 3] == 0, shape)


def test_no_matching_pixel_records_nothing():
    """Revert: drop the unchanged guard, and an empty item lands in history."""
    document = _rgba([[(1, 2, 3, 255), (4, 5, 6, 0)]])

    assert ColourKeyOperation().apply(document, {}) is False
    assert document.history.undo_items() == ()


def test_a_keyed_pixel_already_transparent_is_no_change():
    document = _rgba([[(255, 0, 255, 0), (4, 5, 6, 255)]])

    assert ColourKeyOperation().apply(document, {}) is False


def test_tolerance_widens_the_match():
    document = _rgba([[(250, 4, 251, 255), (200, 0, 255, 255)]])

    assert ColourKeyOperation().apply(document, {"tolerance": 2}) is True

    assert list(document.layers[0].pixels[0, :, 3]) == [0, 255]


def _jpeg_damaged_sprite() -> tuple[Document, np.ndarray]:
    """A flat green square on magic pink, through a quality-75 JPEG, and the
    square's mask. The encoder's ringing speckles the pink near the square."""
    from io import BytesIO

    from PIL import Image

    rgb = np.empty((32, 32, 3), dtype=np.uint8)
    rgb[:] = PINK
    mask = np.zeros((32, 32), dtype=bool)
    mask[10:22, 10:22] = True
    rgb[mask] = (40, 120, 40)
    buffer = BytesIO()
    Image.fromarray(rgb).save(buffer, "JPEG", quality=75)
    decoded = np.asarray(Image.open(BytesIO(buffer.getvalue())).convert("RGB"))
    pixels = np.dstack([decoded, np.full((32, 32), 255, dtype=np.uint8)])
    return _rgba(pixels), mask


def test_raising_tolerance_clears_jpeg_speckle_and_the_result_converts_to_indexed():
    """Exact keying leaves the damaged pink opaque; some tolerance clears the
    background away from the square's edge without eating its core, and the
    keyed image then converts onto its own colours. Revert: have
    `tolerance_to_limit` answer 0 whatever the tolerance."""
    from daubed.core import convert
    from daubed.core.history import commands
    from daubed.ops.alpha_threshold import AlphaThresholdOperation

    _, mask = _jpeg_damaged_sprite()
    background = np.ones_like(mask)
    background[7:25, 7:25] = False
    core = np.zeros_like(mask)
    core[13:19, 13:19] = True

    exact, _ = _jpeg_damaged_sprite()
    ColourKeyOperation().apply(exact, {"tolerance": 0})
    assert (exact.layers[0].pixels[background, 3] == 255).any(), "no speckle to clear"

    cleared = None
    for tolerance in range(0, 101):
        document, _ = _jpeg_damaged_sprite()
        ColourKeyOperation().apply(document, {"tolerance": tolerance})
        if (document.layers[0].pixels[background, 3] == 0).all():
            cleared = document
            break
    assert cleared is not None, "no tolerance cleared the background"
    assert (cleared.layers[0].pixels[core, 3] == 255).all(), "the square's core was keyed"

    AlphaThresholdOperation().apply(cleared, {})
    steps = len(cleared.history.undo_items())
    commands.convert_to_indexed(cleared, convert.palette_from_colours(cleared))
    assert cleared.kind is PixelKind.INDEX8
    assert len(cleared.history.undo_items()) == steps + 1
    cleared.history.undo(cleared)
    assert cleared.kind is PixelKind.RGBA8


def test_the_key_colour_option_is_the_one_matched():
    document = _rgba([[(255, 0, 255, 255), (0, 255, 0, 255)]])

    ColourKeyOperation().apply(document, {"key_colour": (0, 255, 0, 255)})

    assert list(document.layers[0].pixels[0, :, 3]) == [255, 0]


def test_undo_restores_the_keyed_pixels_in_one_step():
    document = _keyed_fixture()
    before = np.array(document.layers[0].pixels, copy=True)
    ColourKeyOperation().apply(document, {})

    assert len(document.history.undo_items()) == 1
    document.history.undo(document)

    np.testing.assert_array_equal(document.layers[0].pixels, before)


def test_the_truecolour_preview_is_the_commit():
    document = _keyed_fixture()
    document.selection = Selection.from_rect(Rect(0, 0, 3, 2))
    preview = preview_for(ColourKeyOperation(), {}, document)
    shown = previewed_window(document, preview, document.rect)

    ColourKeyOperation().apply(document, {})

    np.testing.assert_array_equal(shown, document.layers[0].pixels)


# ----------------------------------------------------------------------
# Indexed
# ----------------------------------------------------------------------


def _palette(transparent: int | None) -> Palette:
    """Eight opaque entries, or seven and one fully transparent at
    `transparent`, which is never 0: a transparent index at 0 would make
    "wrote index 0" and "wrote the transparent index" indistinguishable."""
    entries = np.array(
        [[10 * i, 20 + i, 200 - i, 255] for i in range(8)], dtype=np.uint8
    )
    trns_length = None
    if transparent is not None:
        entries[transparent, 3] = 0
        trns_length = transparent + 1
    return Palette(entries=entries, trns_length=trns_length)


def _indexed(transparent: int | None, *, layers: int = 1) -> Document:
    pixels = np.array(
        [[7, 1, 7, 2, 7, 3], [0, 7, 6, 7, 1, 7], [7, 7, 2, 3, 7, 0], [1, 7, 7, 7, 4, 7]],
        dtype=np.uint8,
    )
    return Document(
        size=Size(6, 4),
        kind=PixelKind.INDEX8,
        layers=[Layer(pixels=pixels.copy(), name=f"L{i}") for i in range(layers)],
        palette=_palette(transparent),
    )


def test_keying_an_opaque_palette_survives_a_png_round_trip(tmp_path):
    """The common case: a fully opaque BMP or PCX palette, so no tRNS at all.
    Revert: build the palette with `trns_length` carried verbatim (None), and
    the new alpha vanishes at save."""
    document = _indexed(None)
    assert document.palette.trns_length is None

    assert ColourKeyOperation().apply(document, {"key_index": 7}) is True

    path = tmp_path / "keyed.png"
    png_doc.save(document, path)
    reloaded = png_doc.load(path)
    assert reloaded.palette.alphas[7] == 0
    assert (reloaded.palette.alphas[:7] == 255).all()


def test_the_palette_case_leaves_every_index_where_it_was():
    document = _indexed(None, layers=2)
    before = [np.array(layer.pixels, copy=True) for layer in document.layers]

    ColourKeyOperation().apply(document, {"key_index": 7})

    for layer, pixels in zip(document.layers, before):
        np.testing.assert_array_equal(layer.pixels, pixels)
    assert document.palette.transparent_indices == (7,)
    assert len(document.history.undo_items()) == 1


def test_an_existing_transparent_index_takes_the_key_pixels_and_no_second_one_is_minted():
    """A lump holds at most one transparent index. Revert: take the palette
    case unconditionally, and index 7 becomes a second transparent entry."""
    document = _indexed(5)
    palette_before = document.palette
    keyed = document.layers[0].pixels == 7

    assert ColourKeyOperation().apply(document, {"key_index": 7}) is True

    assert document.palette.transparent_indices == (5,)
    assert document.palette == palette_before
    pixels = document.layers[0].pixels
    assert (pixels[keyed] == 5).all()
    assert not (pixels == 7).any()


def test_keying_onto_an_existing_transparent_index_saves_as_a_doom_picture(tmp_path):
    """The Doom sprite case: the keyed pixels become the picture's gaps, with
    nothing lost. Revert: take the palette case unconditionally, and the
    save names two transparent entries collapsing into one gap."""
    document = _indexed(5)
    before = np.array(document.layers[0].pixels, copy=True)
    keyed = before == 7
    assert ColourKeyOperation().apply(document, {"key_index": 7}) is True

    assert picture_doc.refusal(document) is None
    assert picture_doc.losses(document) == ()
    path = tmp_path / "keyed.lmp"
    picture_doc.save(document, path)
    reloaded = picture_doc.load(path, transparent_index=5).layers[0].pixels

    assert (reloaded[keyed] == 5).all()
    np.testing.assert_array_equal(reloaded[~keyed], before[~keyed])


def test_the_pixel_case_changes_only_the_active_layer():
    document = _indexed(5, layers=2)
    document.active_index = 1
    below = np.array(document.layers[0].pixels, copy=True)

    ColourKeyOperation().apply(document, {"key_index": 7})

    np.testing.assert_array_equal(document.layers[0].pixels, below)
    assert not (document.layers[1].pixels == 7).any()


def test_the_pixel_case_honours_a_selection():
    document = _indexed(5)
    rect = Rect(0, 0, 3, 2)
    document.selection = Selection.from_rect(rect)
    before = np.array(document.layers[0].pixels, copy=True)

    assert ColourKeyOperation().availability(document).enabled is True
    assert ColourKeyOperation().apply(document, {"key_index": 7}) is True

    after = document.layers[0].pixels
    inside = np.zeros(after.shape, dtype=bool)
    inside[rect.slices()] = True
    np.testing.assert_array_equal(after[~inside], before[~inside])
    assert not (after[inside] == 7).any()


def test_the_palette_case_refuses_a_selection_with_its_reason():
    """Revert: answer `Availability(True)` unconditionally."""
    operation = ColourKeyOperation()
    document = _indexed(None)
    assert operation.availability(document).enabled is True

    document.selection = Selection.from_rect(Rect(0, 0, 2, 2))
    refused = operation.availability(document)

    assert refused.enabled is False
    assert refused.reason == SELECTION_WITHOUT_TRANSPARENT_INDEX_REASON


def test_a_locked_layer_refuses_the_pixel_rewrite_case():
    document = _indexed(5)
    document.active_layer.locked = True
    operation = ColourKeyOperation()
    assert operation.can_run(document, {"key_index": 7}).reason == "L0 is locked."


def test_a_locked_layer_allows_the_palette_case_since_it_writes_no_pixels():
    document = _indexed(None)
    document.active_layer.locked = True
    operation = ColourKeyOperation()
    assert operation.can_run(document, {"key_index": 7}).enabled is True
    assert operation.apply(document, {"key_index": 7}) is True
    assert document.palette.transparent_indices == (7,)


def test_a_truecolour_selection_is_never_refused():
    document = _keyed_fixture()
    document.selection = Selection.from_rect(Rect(0, 0, 2, 2))

    assert ColourKeyOperation().availability(document).enabled is True


def test_a_key_entry_already_transparent_is_a_no_op():
    document = _indexed(5)

    assert ColourKeyOperation().apply(document, {"key_index": 5}) is False
    assert document.history.undo_items() == ()


def test_a_key_index_past_the_palette_is_clamped_to_its_last_entry():
    document = _indexed(None)

    ColourKeyOperation().apply(document, {"key_index": 200})

    assert document.palette.transparent_indices == (7,)


def test_the_options_grey_by_document_kind():
    """Tolerance and the RGB key are greyed on indexed, the index key on
    truecolour, each with its reason. Revert: defer to the base
    `option_state` unconditionally."""
    operation = ColourKeyOperation()
    indexed = _indexed(None)
    truecolour = _keyed_fixture()

    for name, reason in (
        ("tolerance", TOLERANCE_INDEXED_REASON),
        ("key_colour", KEY_COLOUR_INDEXED_REASON),
    ):
        state = operation.option_state(name, indexed)
        assert (state.enabled, state.reason) == (False, reason), name
        assert operation.option_state(name, truecolour).enabled is True, name

    state = operation.option_state("key_index", truecolour)
    assert (state.enabled, state.reason) == (False, KEY_INDEX_TRUECOLOUR_REASON)
    assert operation.option_state("key_index", indexed).enabled is True
    for name in ("tolerance", "key_colour", "key_index"):
        assert operation.option_state(name, None).enabled is True, name


def test_the_palette_case_preview_makes_the_same_entry_transparent_as_the_commit():
    """Alpha column only, deliberately: the preview carries `trns_length`
    verbatim and the commit grows it to cover the new entry, so the two
    legitimately differ there and neither is to be made to match the other."""
    document = _indexed(None)
    operation = ColourKeyOperation()
    transform = operation.preview_alpha_transform({"key_index": 7}, document)
    shown = previewed_palette(document.palette, None, transform)

    operation.apply(document, {"key_index": 7})

    np.testing.assert_array_equal(shown.alphas, document.palette.alphas)


def test_only_the_palette_case_answers_the_alpha_hook():
    """Revert: return the transform on the pixel case too, and the preview
    shows the key entry turning transparent on every layer where the commit
    rewrites pixels on one."""
    operation = ColourKeyOperation()

    assert operation.preview_alpha_transform({"key_index": 7}, _indexed(None)) is not None
    assert operation.preview_alpha_transform({"key_index": 7}, _indexed(5)) is None
    assert operation.preview_alpha_transform({}, _keyed_fixture()) is None


def test_the_pixel_case_preview_is_the_commit():
    document = _indexed(5)
    document.selection = Selection.from_rect(Rect(1, 0, 4, 3))
    preview = preview_for(ColourKeyOperation(), {"key_index": 7}, document)
    shown = preview.render(document.rect)

    ColourKeyOperation().apply(document, {"key_index": 7})

    np.testing.assert_array_equal(shown, document.layers[0].pixels)
