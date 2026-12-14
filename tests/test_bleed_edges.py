"""Bleed Edges: Morphology Dilate's fill with alpha left alone.

The operation is invisible by construction (every pixel it writes keeps alpha
0), so every control here reads the stored RGB rather than anything a render
would show.
"""

from __future__ import annotations

import numpy as np

from daubed.core.document import Document
from daubed.core.geometry import Rect, Size
from daubed.core.layer import Layer, PixelKind
from daubed.core.selection import Selection
from daubed.ops.bleed_edges import (
    DEFAULT_DISTANCE,
    INDEXED_UNAVAILABLE_REASON,
    BleedEdgesOperation,
)
from tests.ops_fixtures import indexed_doc

#: The colour of the one opaque block, and the colour a correct bleed carries
#: outward from it.
BLOCK = (200, 40, 90)

#: What the transparent pixels hold before the bleed. Deliberately not zero
#: and deliberately not `BLOCK`: a zero fill would make "RGB changed" true of
#: any implementation that wrote anything at all, and matching `BLOCK` would
#: make it true of one that wrote nothing.
BACKDROP = (7, 9, 11)


def _sprite(*, w: int = 12, h: int = 10, block: Rect = Rect(4, 3, 4, 4)) -> Document:
    pixels = np.zeros((h, w, 4), dtype=np.uint8)
    pixels[:, :, :3] = BACKDROP
    pixels[:, :, 3] = 0
    pixels[block.y : block.y + block.h, block.x : block.x + block.w, :3] = BLOCK
    pixels[block.y : block.y + block.h, block.x : block.x + block.w, 3] = 255
    return Document(
        size=Size(w, h), kind=PixelKind.RGBA8, layers=[Layer(pixels=pixels, name="L0")]
    )


def _apply_untiled(document, *, distance: int) -> bool:
    """The same operation with `tiled` left off, as the reference the tiled
    run is compared against."""
    from daubed.ops.bleed_edges import bleed_kernel
    from daubed.ops.kernel import EdgeBehaviour, apply_kernel, unplaced

    return apply_kernel(
        document,
        unplaced(bleed_kernel(distance)),
        radius=distance,
        edge=EdgeBehaviour.CLAMP,
        description="Bleed Edges",
    )


def _alpha(document) -> np.ndarray:
    return document.layers[0].pixels[:, :, 3]


def _rgb(document) -> np.ndarray:
    return document.layers[0].pixels[:, :, :3]


def test_alpha_is_bit_identical_after_the_bleed():
    """The control that separates this from Morphology Dilate, and the one
    whose failure is invisible on screen: a bled pixel that went opaque looks
    exactly like the artwork growing, not like a defect."""
    document = _sprite()
    before = np.array(_alpha(document), copy=True)

    assert BleedEdgesOperation().apply(document, {"distance": 3}) is True

    assert np.array_equal(_alpha(document), before)
    assert _alpha(document).sum() == 255 * 16


def test_the_colour_carried_out_is_the_edge_colour():
    document = _sprite()

    BleedEdgesOperation().apply(document, {"distance": 3})

    rgb = _rgb(document)
    # One ring out from the block on every side, still transparent.
    assert tuple(rgb[2, 5]) == BLOCK
    assert tuple(rgb[7, 5]) == BLOCK
    assert tuple(rgb[5, 3]) == BLOCK
    assert tuple(rgb[5, 8]) == BLOCK


def test_pixels_further_out_than_the_distance_keep_their_own_colour():
    """`nearest_opaque_fill` only reaches inside its own window, so the
    distance is a real limit rather than a flood fill."""
    document = _sprite()

    BleedEdgesOperation().apply(document, {"distance": 1})

    rgb = _rgb(document)
    assert tuple(rgb[2, 5]) == BLOCK  # one out: reached
    assert tuple(rgb[1, 5]) == BACKDROP  # two out: not reached
    assert tuple(rgb[0, 0]) == BACKDROP


def test_set_all_alpha_to_max_reveals_the_bleed_out_to_the_distance_and_no_further():
    """What a user sees when checking the bleed: filling the holes shows the
    block grown by exactly the distance, the backdrop beyond it. Revert: drop
    the RGB write in `bleed_kernel`, so the reveal shows only the backdrop."""
    from daubed.ops.set_alpha_max import SetAlphaMaxOperation

    document = _sprite()
    BleedEdgesOperation().apply(document, {"distance": 2})
    SetAlphaMaxOperation().apply(document, {"include_transparent": True})

    pixels = document.layers[0].pixels
    assert (pixels[:, :, 3] == 255).all()
    grown = Rect(2, 1, 8, 8)
    assert (pixels[grown.slices()][:, :, :3] == BLOCK).all()
    outside = np.ones((10, 12), dtype=bool)
    outside[grown.slices()] = False
    assert (pixels[outside][:, :3] == BACKDROP).all()


def test_the_opaque_pixels_themselves_are_untouched():
    document = _sprite()
    block = Rect(4, 3, 4, 4)
    before = np.array(_rgb(document)[block.slices()], copy=True)

    BleedEdgesOperation().apply(document, {"distance": 3})

    assert np.array_equal(_rgb(document)[block.slices()], before)


def test_tiled_output_is_bit_identical_to_untiled():
    """The block position is measured, not guessed: `apply_kernel` reads the
    whole document expanded by the radius first, so the tile grid sits six
    pixels off the document's own coordinates and the boundary a bleed has to
    cross is not where it looks. A sweep of block positions from x=232 to 259
    against a shaved halo found exactly two runs that discriminate, 239 to 241
    and 253 to 255; every other position finds an opaque neighbour inside its
    own tile and stays green however narrow the halo is.
    """
    block = Rect(240, 10, 6, 20)
    tiled_doc = _sprite(w=600, h=40, block=block)
    untiled_doc = _sprite(w=600, h=40, block=block)

    BleedEdgesOperation().apply(tiled_doc, {"distance": 6})
    _apply_untiled(untiled_doc, distance=6)

    assert np.array_equal(tiled_doc.layers[0].pixels, untiled_doc.layers[0].pixels)
    # The claim above, stated directly rather than only through the equality:
    # the far end of the bleed really was filled.
    assert tuple(_rgb(tiled_doc)[20, 251]) == BLOCK
    assert tuple(_rgb(tiled_doc)[20, 252]) == BACKDROP


def test_a_selection_narrows_the_write():
    document = _sprite()
    rect = Rect(0, 0, 6, 10)
    document.selection = Selection.from_rect(rect)
    before = np.array(document.layers[0].pixels, copy=True)

    assert BleedEdgesOperation().apply(document, {"distance": 3}) is True

    after = document.layers[0].pixels
    assert not np.array_equal(after[:, :6], before[:, :6])
    assert np.array_equal(after[:, 6:], before[:, 6:])


def test_a_bleed_is_one_history_item_and_one_undo_restores_the_stored_rgb():
    """The on-screen check a user has, since the bleed itself is invisible:
    one History row, and undo puts the hidden RGB back byte for byte. Revert:
    take `apply_kernel`'s `before` snapshot after the write instead of ahead
    of it."""
    document = _sprite()
    before = np.array(document.layers[0].pixels, copy=True)

    assert BleedEdgesOperation().apply(document, {"distance": 3}) is True
    assert document.history.undo_description == "Bleed Edges"
    assert len(document.history.undo_items()) == 1

    document.history.undo(document)

    np.testing.assert_array_equal(document.layers[0].pixels, before)


def test_a_fully_transparent_layer_records_no_history_item():
    document = _sprite(block=Rect(0, 0, 0, 0))

    assert BleedEdgesOperation().apply(document, {"distance": 3}) is False
    assert document.history.undo_items() == ()


def test_a_fully_opaque_layer_records_no_history_item():
    document = _sprite()
    document.layers[0].pixels[:, :, 3] = 255

    assert BleedEdgesOperation().apply(document, {"distance": 3}) is False
    assert document.history.undo_items() == ()


def test_an_indexed_document_is_refused_with_a_reason():
    operation = BleedEdgesOperation()
    document = indexed_doc()

    refusal = operation.availability(document)

    assert refusal.enabled is False
    assert refusal.reason == INDEXED_UNAVAILABLE_REASON
    assert operation.apply(document, {"distance": DEFAULT_DISTANCE}) is False


def test_a_truecolour_document_with_a_selection_is_not_refused():
    document = _sprite()
    document.selection = Selection.from_rect(Rect(0, 0, 4, 4))

    assert BleedEdgesOperation().availability(document).enabled is True


def _revealed(document, *, distance: int) -> np.ndarray:
    """The active layer as Bleed Edges' preview shows it with the reveal on."""
    from daubed.core.preview import preview_for
    from daubed.ops.base import PREVIEW_REVEAL

    values = {"distance": distance, PREVIEW_REVEAL: True}
    spec = preview_for(BleedEdgesOperation(), values, document)
    return spec.render(Rect(0, 0, document.size.w, document.size.h))


def test_the_reveal_shows_the_reached_band_opaque_and_nothing_beyond():
    """Revert: drop the alpha write in `bleed_kernel`, and the band stays
    alpha 0, so the preview looks exactly like the untouched image."""
    document = _sprite()
    document.layers[0].pixels[0, 0] = (50, 60, 70, 128)  # partial, far away
    before = np.array(document.layers[0].pixels, copy=True)

    shown = _revealed(document, distance=1)

    band = np.zeros((10, 12), dtype=bool)
    band[2:8, 3:9] = True
    band[3:7, 4:8] = False
    # The partial pixel bleeds too: reached cells beside it, not the cell itself.
    band[0:2, 0:2] = True
    band[0, 0] = False
    assert (shown[band][:, 3] == 255).all()
    ring = np.zeros((10, 12), dtype=bool)
    ring[2:8, 3:9] = True
    ring[3:7, 4:8] = False
    assert (shown[ring][:, :3] == BLOCK).all()
    unreached = (before[:, :, 3] == 0) & ~band
    assert (shown[unreached] == before[unreached]).all()
    assert (shown[before[:, :, 3] != 0] == before[before[:, :, 3] != 0]).all()
    # The document itself is untouched by a preview.
    assert np.array_equal(document.layers[0].pixels, before)


def test_apply_ignores_the_reveal_key():
    """A stray reveal key reaching a commit must not make this Dilate.
    Revert: have `apply` pass the key through to `_kernel`."""
    from daubed.ops.base import PREVIEW_REVEAL

    plain, keyed = _sprite(), _sprite()
    BleedEdgesOperation().apply(plain, {"distance": 3})
    BleedEdgesOperation().apply(keyed, {"distance": 3, PREVIEW_REVEAL: True})

    assert np.array_equal(keyed.layers[0].pixels, plain.layers[0].pixels)
    assert _alpha(keyed).sum() == 255 * 16


def test_the_tiled_reveal_matches_the_untiled_one_across_a_seam():
    """The reveal runs through the same tiling as the commit; this block sits
    where a shaved tile halo shows (see the tiled-vs-untiled test above)."""
    from daubed.ops.bleed_edges import bleed_kernel
    from daubed.ops.kernel import EdgeBehaviour, kernel_preview, unplaced

    document = _sprite(w=600, h=40, block=Rect(240, 10, 6, 20))
    whole = Rect(0, 0, 600, 40)
    tiled_render = _revealed(document, distance=6)
    untiled = kernel_preview(
        document, unplaced(bleed_kernel(6, reveal=True)), radius=6, edge=EdgeBehaviour.CLAMP
    )(whole)

    assert np.array_equal(tiled_render, untiled)
    assert tiled_render[20, 251, 3] == 255 and tiled_render[20, 252, 3] == 0


def test_a_feathered_reveal_leaves_unselected_pixels_alone():
    from tests.ops_fixtures import half_feathered_selection

    document = _sprite()
    document.selection = half_feathered_selection(Rect(0, 0, 6, 10))
    before = np.array(document.layers[0].pixels, copy=True)

    shown = _revealed(document, distance=3)

    assert np.array_equal(shown[:, 6:], before[:, 6:])
    assert (shown[:, :6, 3] != before[:, :6, 3]).any()
