"""Applying a palette order for real: the permutation and the index rewrite.

The headline property is that the *picture* does not move. Everything else
here exists because some part of the file does move, and each of those parts
has a way of moving wrong that nothing on screen would show.
"""

from __future__ import annotations

import numpy as np
import pytest

from daubed.core import palette_reorder, palette_sort
from daubed.core.document import Document, save_flatten
from daubed.core.geometry import Size
from daubed.core.layer import BlendMode, Layer, PixelKind
from daubed.core.palette import Palette

SIZE = Size(6, 4)


def make_palette(n: int = 8, *, trns_length: int | None = None) -> Palette:
    """Eight entries spread across the colour wheel, transparent at index 5.

    Index 5 rather than 0 deliberately: a transparent index that is also the
    first entry cannot show a reorder moving one past the tRNS prefix.
    """
    entries = np.zeros((n, 4), dtype=np.uint8)
    for i in range(n):
        entries[i] = (i * 30, 255 - i * 20, i * 7, 255)
    entries[5, 3] = 0
    return Palette(entries=entries, trns_length=6 if trns_length is None else trns_length)


def make_doc(layers: int = 2, *, palette: Palette | None = None) -> Document:
    palette = palette if palette is not None else make_palette()
    rng = np.random.default_rng(17)
    stack = [
        Layer(
            pixels=rng.integers(0, len(palette), size=(SIZE.h, SIZE.w), dtype=np.uint8),
            name=f"L{i}",
        )
        for i in range(layers)
    ]
    return Document(
        size=SIZE,
        kind=PixelKind.INDEX8,
        layers=stack,
        palette=palette,
        save_bit_depth=8,
    )


def hue_order(document: Document) -> np.ndarray:
    return palette_sort.sort_order(document.palette, "hue")


# ----------------------------------------------------------------------
# The headline invariant
# ----------------------------------------------------------------------


def resolved(document: Document) -> bytes:
    """The flatten resolved through the palette: what a reader actually sees.

    `save_flatten` on an indexed document returns *indices*, which a reorder
    is defined to change, so comparing those would assert the opposite of the
    property under test. Resolving them through the palette is what "the image
    is unchanged" means for an indexed document.
    """
    return document.palette.lut_straight[save_flatten(document)].tobytes()


@pytest.mark.parametrize("mode", ("hue", "luminance", "saturation"))
def test_the_visible_image_is_byte_identical_while_the_indices_move(mode):
    """Both halves asserted at once: an identical picture alone would also
    pass if the reorder had done nothing at all."""
    doc = make_doc()
    before = resolved(doc)

    order = palette_sort.sort_order(doc.palette, mode)
    result = palette_reorder.reorder(doc, order)
    assert result is not None

    after = Document(
        size=doc.size,
        kind=doc.kind,
        layers=result.layers,
        palette=result.scalars.palette,
        save_bit_depth=result.scalars.save_bit_depth,
    )
    assert resolved(after) == before
    assert any(
        not np.array_equal(old.pixels, new.pixels)
        for old, new in zip(doc.layers, result.layers)
    )


# ----------------------------------------------------------------------
# The transparency table
# ----------------------------------------------------------------------


def test_a_transparent_entry_moved_past_the_prefix_keeps_its_alpha_and_its_slot():
    """The failure this whole module is careful about: reusing the old
    `trns_length` leaves the moved entry opaque in the file while it still
    reads transparent in memory."""
    palette = make_palette(trns_length=6)
    doc = make_doc(palette=palette)
    # Index 5 to the last position; everything else keeps its order.
    order = np.array([0, 1, 2, 3, 4, 6, 7, 5], dtype=np.intp)

    out = palette_reorder.permuted_palette(palette, order)
    assert out.entries[7, 3] == 0
    assert out.trns_length is not None and out.trns_length >= 8
    assert out.to_alpha_bytes()[7] == 0
    assert doc.palette.trns_length == 6  # the input is untouched


def test_a_fully_opaque_palette_keeps_no_transparency_table():
    """`with_entries`' rule rather than a second one. A permutation preserves
    the alpha multiset, so all-opaque afterwards means all-opaque before, and
    this is the answer that same palette already gets from an ordinary entry
    edit. An all-opaque tRNS table says nothing a missing one does not, so
    real files practically never reach this branch."""
    entries = np.zeros((4, 4), dtype=np.uint8)
    entries[:, 3] = 255
    entries[:, 0] = (10, 200, 90, 40)
    opaque = Palette(entries=entries, trns_length=4)

    out = palette_reorder.permuted_palette(opaque, np.array([3, 2, 1, 0]))
    assert out.trns_length is None

    never_had_one = Palette(entries=entries, trns_length=None)
    assert palette_reorder.permuted_palette(
        never_had_one, np.array([3, 2, 1, 0])
    ).trns_length is None


def test_the_transparency_table_never_narrows():
    """A transparent entry moving *down* must not shrink the prefix: trimming
    a file's tRNS is the helpful rewrite this program avoids."""
    palette = make_palette(trns_length=8)
    order = np.array([5, 0, 1, 2, 3, 4, 6, 7], dtype=np.intp)
    out = palette_reorder.permuted_palette(palette, order)
    assert out.entries[0, 3] == 0
    assert out.trns_length == 8


# ----------------------------------------------------------------------
# Indices the palette does not describe
# ----------------------------------------------------------------------


def test_an_index_past_the_end_of_a_short_palette_survives_unchanged():
    """A uint8 buffer may legally hold an index no PLTE entry describes, and
    `Palette` pads its display LUTs to 256 for exactly that reason. The index
    LUT is seeded with `np.arange` so such an index passes through; a
    zero-filled seed would collapse it onto entry 0."""
    palette = make_palette(n=8)
    pixels = np.array([[0, 200], [5, 255]], dtype=np.uint8)
    doc = Document(
        size=Size(2, 2),
        kind=PixelKind.INDEX8,
        layers=[Layer(pixels=pixels)],
        palette=palette,
    )
    result = palette_reorder.reorder(doc, hue_order(doc))
    assert result is not None

    out = result.layers[0].pixels
    assert out[0, 1] == 200
    assert out[1, 1] == 255
    # And still invisible: the padded LUT resolves both to alpha 0.
    assert result.scalars.palette.opaque_lut[200] is np.False_
    assert result.scalars.palette.opaque_lut[255] is np.False_


def test_the_index_lut_is_the_identity_past_the_palette():
    lut = palette_reorder.index_lut(np.array([2, 0, 1], dtype=np.intp))
    np.testing.assert_array_equal(lut[:3], np.array([1, 2, 0], dtype=np.uint8))
    np.testing.assert_array_equal(lut[3:], np.arange(3, 256, dtype=np.uint8))
    assert lut.dtype == np.uint8


# ----------------------------------------------------------------------
# The save bit depth cannot move
# ----------------------------------------------------------------------


@pytest.mark.parametrize("bit_depth", (1, 2, 4, 8))
def test_the_save_bit_depth_is_unchanged_at_every_depth(bit_depth):
    """`depth_for` needs `max_index < 2**depth` *and* `entries <= 2**depth`.
    A permutation moves neither: every used index is still at most N-1, and N
    already forced the depth. A property worth pinning rather than warning
    about."""
    count = 2**bit_depth
    entries = np.zeros((count, 4), dtype=np.uint8)
    for i in range(count):
        entries[i] = (i * 3 % 256, 255 - (i * 5 % 256), i * 11 % 256, 255)
    palette = Palette(entries=entries, trns_length=None)
    pixels = np.arange(count, dtype=np.uint8).reshape(1, count)
    doc = Document(
        size=Size(count, 1),
        kind=PixelKind.INDEX8,
        layers=[Layer(pixels=pixels)],
        palette=palette,
        save_bit_depth=bit_depth,
    )
    assert doc.required_bit_depth() == bit_depth

    result = palette_reorder.reorder(doc, hue_order(doc))
    if result is None:  # an already-sorted palette at this depth
        return
    assert result.scalars.save_bit_depth == bit_depth

    after = Document(
        size=doc.size,
        kind=doc.kind,
        layers=result.layers,
        palette=result.scalars.palette,
        save_bit_depth=result.scalars.save_bit_depth,
    )
    assert after.required_bit_depth() == bit_depth


# ----------------------------------------------------------------------
# The identity, and duplicate colours
# ----------------------------------------------------------------------


def test_an_already_ordered_palette_returns_none():
    doc = make_doc()
    assert palette_reorder.reorder(doc, np.arange(len(doc.palette))) is None


def test_duplicate_colours_keep_their_relative_order_so_a_no_op_is_detected():
    """`sort_order` breaks ties on the palette index, so byte-equal entries
    never swap. That is what makes "the palette came out byte-identical" mean
    "the permutation was the identity" rather than "two duplicates traded
    places", and it is why the identity return is also the duplicate guard."""
    entries = np.array(
        [[10, 10, 10, 255], [10, 10, 10, 255], [200, 30, 30, 255]], dtype=np.uint8
    )
    palette = Palette(entries=entries, trns_length=None)
    order = palette_sort.sort_order(palette, "luminance")
    np.testing.assert_array_equal(order, np.array([0, 1, 2]))

    doc = Document(
        size=Size(3, 1),
        kind=PixelKind.INDEX8,
        layers=[Layer(pixels=np.array([[0, 1, 2]], dtype=np.uint8))],
        palette=palette,
    )
    assert palette_reorder.reorder(doc, order) is None


# ----------------------------------------------------------------------
# Layer identity and immutability
# ----------------------------------------------------------------------


def test_replacement_layers_are_new_objects_keeping_their_uid_and_scalars():
    """New objects because `StructuralItem` restores which layers are in the
    list and never their contents; the same uid because a permutation changes
    no buffer shape, so a snapshot recorded against the layer still replays."""
    doc = make_doc(layers=2)
    doc.layers[1].visible = False
    doc.layers[1].locked = True
    doc.layers[1].opacity = 0.5
    doc.layers[1].blend_mode = BlendMode.MULTIPLY

    result = palette_reorder.reorder(doc, hue_order(doc))
    assert result is not None
    for old, new in zip(doc.layers, result.layers):
        assert new is not old
        assert new.pixels is not old.pixels
        assert new.uid == old.uid
        assert new.name == old.name
        assert new.visible == old.visible
        assert new.locked == old.locked
        assert new.opacity == old.opacity
        assert new.blend_mode == old.blend_mode


def test_the_source_document_is_not_mutated():
    doc = make_doc()
    palette_before = doc.palette
    pixels_before = [layer.pixels.copy() for layer in doc.layers]

    palette_reorder.reorder(doc, hue_order(doc))

    assert doc.palette is palette_before
    assert doc.palette.entries.flags.writeable is False
    for layer, before in zip(doc.layers, pixels_before):
        np.testing.assert_array_equal(layer.pixels, before)


# ----------------------------------------------------------------------
# Warnings, and the refusal
# ----------------------------------------------------------------------


def test_the_renumbering_warning_is_always_present_for_a_real_reorder():
    doc = make_doc()
    result = palette_reorder.reorder(doc, hue_order(doc))
    assert result is not None
    assert result.warnings
    assert palette_reorder.RENUMBERED_WARNING in result.warnings


def test_a_grown_transparency_table_is_reported():
    doc = make_doc(palette=make_palette(trns_length=6))
    order = np.array([0, 1, 2, 3, 4, 6, 7, 5], dtype=np.intp)
    result = palette_reorder.reorder(doc, order)
    assert result is not None
    assert any("grew from 6 to 8" in warning for warning in result.warnings)


def test_a_truecolour_document_is_refused():
    doc = Document(
        size=Size(1, 1),
        kind=PixelKind.RGBA8,
        layers=[Layer(pixels=np.zeros((1, 1, 4), dtype=np.uint8))],
        palette=None,
    )
    with pytest.raises(ValueError):
        palette_reorder.reorder(doc, np.array([1, 0], dtype=np.intp))


def test_an_order_of_the_wrong_length_is_refused():
    palette = make_palette()
    with pytest.raises(ValueError):
        palette_reorder.permuted_palette(palette, np.array([1, 0], dtype=np.intp))
