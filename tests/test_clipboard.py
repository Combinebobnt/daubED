"""Detached pixels: lifting, stamping, and adapting across document kinds.

Qt-free like the module it tests. The thing worth guarding hardest is the one
a running window would never show: that an indexed copy and paste inside one
document is an **index** copy, not a colour one. A palette with a duplicate
entry is what makes the difference visible at all, so the fixtures build one on
purpose rather than using a palette of distinct colours where both behaviours
agree.
"""

from __future__ import annotations

import numpy as np
import pytest

from daubed.core import clipboard
from daubed.core.convert import ConversionRefused
from daubed.core.document import Document
from daubed.core.geometry import Point, Rect, Size
from daubed.core.layer import Layer, PixelKind
from daubed.core.palette import Palette
from daubed.core.selection import Selection, pack_mask

SIZE = Size(8, 6)


def duplicate_palette() -> Palette:
    """A palette holding one colour at two indices, index 0 transparent.

    Both facts are load-bearing. The duplicate is what makes an index copy
    distinguishable from a colour copy: a round trip through RGBA cannot tell
    index 3 from index 1, and comes home as the lower of the two.
    """
    entries = np.zeros((5, 4), dtype=np.uint8)
    entries[0] = (0, 0, 0, 0)  # transparent
    entries[1] = (200, 30, 30, 255)
    entries[2] = (30, 200, 30, 255)
    entries[3] = (200, 30, 30, 255)  # the duplicate of index 1
    entries[4] = (30, 30, 200, 255)
    return Palette(entries=entries, trns_length=5)


def indexed_doc(palette: Palette | None = None) -> Document:
    palette = palette if palette is not None else duplicate_palette()
    pixels = np.zeros((SIZE.h, SIZE.w), dtype=np.uint8)
    pixels[1:4, 1:4] = 3  # the *higher* of the duplicate pair
    return Document(
        size=SIZE,
        kind=PixelKind.INDEX8,
        layers=[Layer(pixels=pixels, name="Base")],
        palette=palette,
    )


def rgba_doc() -> Document:
    pixels = np.zeros((SIZE.h, SIZE.w, 4), dtype=np.uint8)
    pixels[1:4, 1:4] = (200, 30, 30, 255)
    return Document(
        size=SIZE,
        kind=PixelKind.RGBA8,
        layers=[Layer(pixels=pixels, name="Base")],
    )


def select(doc: Document, rect: Rect) -> None:
    doc.selection = Selection.from_rect(rect)


# ----------------------------------------------------------------------
# Lifting
# ----------------------------------------------------------------------


def test_a_lift_takes_the_selected_pixels_and_leaves_the_layer_alone():
    doc = indexed_doc()
    select(doc, Rect(1, 1, 3, 3))
    before = doc.layers[0].pixels.copy()

    block = clipboard.lift(doc, doc.selection)

    assert block.size == Size(3, 3)
    assert block.origin == Point(1, 1)
    assert (block.pixels == 3).all()
    assert np.array_equal(doc.layers[0].pixels, before), "a lift must not erase"


def test_a_lift_carries_the_palette_its_indices_mean_something_in():
    doc = indexed_doc()
    select(doc, Rect(0, 0, 2, 2))
    assert clipboard.lift(doc, doc.selection).palette == doc.palette


def test_a_lift_clips_to_the_document_rather_than_refusing():
    """A selection cannot escape the document (`validate` forbids it), but
    the clip is what makes that true by construction here as well."""
    doc = indexed_doc()
    doc.selection = Selection.from_rect(Rect(6, 4, 2, 2))
    assert clipboard.lift(doc, doc.selection).size == Size(2, 2)


def test_lifting_nothing_refuses():
    doc = indexed_doc()
    with pytest.raises(ValueError):
        clipboard.lift(doc, None)


# ----------------------------------------------------------------------
# The empty value
# ----------------------------------------------------------------------


def test_the_empty_value_is_the_palettes_transparent_index_not_zero():
    """Zero and the transparent index coincide in plenty of palettes, which is
    exactly why this is asserted against one where they do not."""
    entries = np.zeros((4, 4), dtype=np.uint8)
    entries[0] = (10, 20, 30, 255)  # opaque index 0
    entries[1] = (0, 0, 0, 0)  # the transparent one
    entries[2] = (1, 2, 3, 255)
    entries[3] = (4, 5, 6, 255)
    doc = indexed_doc(Palette(entries=entries, trns_length=4))
    assert clipboard.empty_value(doc) == 1


def test_a_palette_with_no_transparent_index_has_no_empty_value():
    entries = np.zeros((4, 4), dtype=np.uint8)
    entries[:, 3] = 255
    entries[:, 0] = (1, 2, 3, 4)
    doc = indexed_doc(Palette(entries=entries))
    assert doc.can_add_blank_layer() is False
    with pytest.raises(ValueError):
        clipboard.empty_value(doc)


def test_a_truecolour_document_is_always_emptyable():
    assert clipboard.empty_value(rgba_doc()) == (0, 0, 0, 0)


# ----------------------------------------------------------------------
# Erasing and stamping
# ----------------------------------------------------------------------


def test_erase_fills_exactly_the_blocks_footprint():
    doc = indexed_doc()
    select(doc, Rect(1, 1, 3, 3))
    block = clipboard.lift(doc, doc.selection)

    rect = clipboard.erase(doc.layers[0], block, clipboard.empty_value(doc))

    assert rect == Rect(1, 1, 3, 3)
    assert (doc.layers[0].pixels[1:4, 1:4] == 0).all()
    assert doc.layers[0].pixels.sum() == 0, "nothing outside it moved"


def test_a_stamp_lands_where_the_block_says_it_is():
    doc = indexed_doc()
    select(doc, Rect(1, 1, 3, 3))
    block = clipboard.lift(doc, doc.selection).moved_to(Point(5, 3))

    rect = clipboard.stamp(doc.layers[0], block)

    assert rect == Rect(5, 3, 3, 3)
    assert (doc.layers[0].pixels[3:6, 5:8] == 3).all()


def test_a_stamp_clips_at_the_document_edge_rather_than_raising():
    """Dragging content half off the canvas is an ordinary gesture, and layers
    are document-sized, so something has to give."""
    doc = indexed_doc()
    select(doc, Rect(1, 1, 3, 3))
    block = clipboard.lift(doc, doc.selection).moved_to(Point(-1, -1))

    rect = clipboard.stamp(doc.layers[0], block)

    assert rect == Rect(0, 0, 2, 2)
    assert (doc.layers[0].pixels[0:2, 0:2] == 3).all()


def test_a_stamp_wholly_off_the_document_writes_nothing():
    doc = indexed_doc()
    select(doc, Rect(1, 1, 3, 3))
    block = clipboard.lift(doc, doc.selection).moved_to(Point(50, 50))
    before = doc.layers[0].pixels.copy()

    assert clipboard.stamp(doc.layers[0], block).is_empty
    assert np.array_equal(doc.layers[0].pixels, before)


def test_a_masked_block_only_writes_where_its_mask_says():
    doc = indexed_doc()
    mask = np.zeros((3, 3), dtype=bool)
    mask[0, 0] = True
    doc.selection = Selection(bounds=Rect(1, 1, 3, 3), packed=pack_mask(mask))
    block = clipboard.lift(doc, doc.selection)
    doc.layers[0].pixels[...] = 0

    clipboard.stamp(doc.layers[0], block)

    assert doc.layers[0].pixels[1, 1] == 3
    assert doc.layers[0].pixels.sum() == 3, "only the one masked pixel landed"


# ----------------------------------------------------------------------
# Adapting between kinds
# ----------------------------------------------------------------------


def test_an_indexed_copy_and_paste_in_one_document_keeps_the_higher_index():
    """**The founding rule, and the reason the native clipboard exists.**

    The lifted pixels are index 3, whose colour also lives at index 1. Any
    route through RGBA loses that (first match wins on the way back), so an
    unchanged 3 here is proof no colour matching happened, which comparing the
    rendered picture could never show.
    """
    doc = indexed_doc()
    select(doc, Rect(1, 1, 3, 3))
    board = clipboard.Clipboard()
    board.put(clipboard.lift(doc, doc.selection))

    pasted = board.take_for(doc)

    assert pasted.kind is PixelKind.INDEX8
    assert (pasted.pixels == 3).all()


def test_adapting_is_the_identity_when_nothing_needs_to_change():
    doc = indexed_doc()
    select(doc, Rect(1, 1, 3, 3))
    block = clipboard.lift(doc, doc.selection)
    assert clipboard.adapt(block, doc) is block


def test_an_indexed_block_expands_for_a_truecolour_document():
    source = indexed_doc()
    select(source, Rect(1, 1, 3, 3))
    block = clipboard.lift(source, source.selection)

    adapted = clipboard.adapt(block, rgba_doc())

    assert adapted.kind is PixelKind.RGBA8
    assert adapted.palette is None
    assert (adapted.pixels == (200, 30, 30, 255)).all()


def test_a_truecolour_block_reduces_exactly_for_an_indexed_document():
    source = rgba_doc()
    select(source, Rect(1, 1, 3, 3))
    block = clipboard.lift(source, source.selection)

    adapted = clipboard.adapt(block, indexed_doc())

    assert adapted.kind is PixelKind.INDEX8
    # Index 1, not 3: coming from colour there is no index identity to keep,
    # and first match wins. That is the loss this module exists to avoid on
    # the same-document path, stated out loud on the path where it is real.
    assert (adapted.pixels == 1).all()


def test_a_colour_the_palette_does_not_have_refuses_rather_than_guessing():
    source = rgba_doc()
    source.layers[0].pixels[1:4, 1:4] = (7, 7, 7, 255)
    select(source, Rect(1, 1, 3, 3))
    block = clipboard.lift(source, source.selection)

    with pytest.raises(ConversionRefused):
        clipboard.adapt(block, indexed_doc())


def transparent_at_five_palette(*, transparent: bool = True) -> Palette:
    """Index 0 opaque and the transparent entry at 5, so landing on index 0
    (what an unmatched colour maps to before the refusal) cannot pass for it.
    With `transparent=False` every entry is opaque: nowhere invisible exists."""
    entries = np.zeros((8, 4), dtype=np.uint8)
    entries[:, 0] = np.arange(8, dtype=np.uint8) * 30
    entries[:, 3] = 255
    if transparent:
        entries[5] = (0, 0, 0, 0)
    return Palette(entries=entries, trns_length=8)


def _erased_block() -> clipboard.PixelBlock:
    """A truecolour block like an Eraser leaves: an opaque entry's colour
    around an alpha-0 pixel whose RGB (7, 7, 7) no palette here holds."""
    source = rgba_doc()
    source.layers[0].pixels[1:4, 1:4] = (60, 0, 0, 255)  # entry 2's colour
    source.layers[0].pixels[2, 2] = (7, 7, 7, 0)
    select(source, Rect(1, 1, 3, 3))
    return clipboard.lift(source, source.selection)


def test_an_invisible_colour_the_palette_does_not_have_lands_on_the_transparent_entry():
    """An erased pixel keeps its RGB under alpha 0, as Convert to Indexed
    knows; pasting it lands on the transparent entry (5, not 0) instead of
    refusing, and the opaque pixels around it still match exactly.

    Revert: drop the `clear_invisible_to_transparent` call from `adapt`. The
    alpha-0 pixel matches no entry and the paste refuses.
    """
    target = indexed_doc(transparent_at_five_palette())

    adapted = clipboard.adapt(_erased_block(), target)

    expected = np.full((3, 3), 2, dtype=np.uint8)
    expected[1, 1] = 5
    np.testing.assert_array_equal(adapted.pixels, expected)


def test_an_indexed_blocks_transparent_pixel_lands_on_the_other_palettes_entry():
    """A block from a palette whose transparent entry (0, 0, 0, 0) at 0 the
    target lacks goes through the same RGBA path, so it lands on the
    target's transparent entry at 5 rather than refusing."""
    entries = np.zeros((4, 4), dtype=np.uint8)
    entries[1] = (60, 0, 0, 255)  # the target's entry 2 colour
    entries[:, 3][1:] = 255
    source = indexed_doc(Palette(entries=entries, trns_length=4))
    source.layers[0].pixels[1:4, 1:4] = 1
    source.layers[0].pixels[2, 2] = 0
    select(source, Rect(1, 1, 3, 3))
    block = clipboard.lift(source, source.selection)

    adapted = clipboard.adapt(block, indexed_doc(transparent_at_five_palette()))

    expected = np.full((3, 3), 2, dtype=np.uint8)
    expected[1, 1] = 5
    np.testing.assert_array_equal(adapted.pixels, expected)


def test_an_invisible_colour_still_refuses_with_no_transparent_entry():
    """Guard: a palette with nowhere invisible to put the pixel refuses the
    paste exactly as before, counting only the one unmatched pixel."""
    target = indexed_doc(transparent_at_five_palette(transparent=False))

    with pytest.raises(ConversionRefused) as caught:
        clipboard.adapt(_erased_block(), target)
    assert caught.value.pixel_count == 1


def test_a_block_from_a_different_palette_converts_rather_than_reindexing():
    """Two indexed documents whose palettes disagree is the case that would be
    silently wrong if the indices were copied straight across."""
    entries = np.zeros((5, 4), dtype=np.uint8)
    entries[0] = (0, 0, 0, 0)
    entries[1] = (30, 200, 30, 255)
    entries[2] = (200, 30, 30, 255)  # the source's index 3 colour, here at 2
    entries[3] = (30, 30, 200, 255)
    entries[4] = (9, 9, 9, 255)
    other = indexed_doc(Palette(entries=entries, trns_length=5))

    source = indexed_doc()
    select(source, Rect(1, 1, 3, 3))
    block = clipboard.lift(source, source.selection)

    adapted = clipboard.adapt(block, other)

    assert (adapted.pixels == 2).all()
    assert adapted.palette == other.palette


# ----------------------------------------------------------------------
# The block value type and the holder
# ----------------------------------------------------------------------


def test_moving_a_block_returns_a_new_one_over_the_same_pixels():
    """Frozen and value-immutable, like Selection and Palette, and sharing
    the pixel array is what lets the canvas skip re-converting per mouse-move."""
    doc = indexed_doc()
    select(doc, Rect(1, 1, 3, 3))
    block = clipboard.lift(doc, doc.selection)

    moved = block.moved_to(Point(4, 4))

    assert moved is not block
    assert moved.pixels is block.pixels
    assert block.origin == Point(1, 1), "the original did not move"


def test_covers_asks_the_mask_not_just_the_rectangle():
    pixels = np.zeros((2, 2), dtype=np.uint8)
    mask = np.array([[True, False], [False, False]])
    block = clipboard.PixelBlock(
        pixels=pixels,
        kind=PixelKind.INDEX8,
        origin=Point(0, 0),
        palette=duplicate_palette(),
        mask=mask,
    )
    assert block.covers(Point(0, 0)) is True
    assert block.covers(Point(1, 0)) is False
    assert block.covers(Point(9, 9)) is False


def test_an_indexed_block_without_a_palette_is_refused():
    with pytest.raises(ValueError):
        clipboard.PixelBlock(
            pixels=np.zeros((2, 2), dtype=np.uint8),
            kind=PixelKind.INDEX8,
            origin=Point(0, 0),
        )


def test_the_clipboard_keeps_what_it_holds_so_a_second_paste_works():
    doc = indexed_doc()
    select(doc, Rect(1, 1, 3, 3))
    board = clipboard.Clipboard()
    board.put(clipboard.lift(doc, doc.selection))

    board.take_for(doc)

    assert board.is_empty is False
    assert board.take_for(doc) is not None


def test_pasting_from_an_empty_clipboard_refuses():
    board = clipboard.Clipboard()
    with pytest.raises(clipboard.ClipboardEmpty):
        board.take_for(indexed_doc())


def _numbered_block(value: int, size: int = 2) -> clipboard.PixelBlock:
    """A truecolour block whose content is told apart by `value` alone."""
    pixels = np.zeros((size, size, 4), dtype=np.uint8)
    pixels[...] = (value % 256, value // 256, 0, 255)
    return clipboard.PixelBlock(pixels=pixels, kind=PixelKind.RGBA8, origin=Point(0, 0))


def _first_channel(board: clipboard.Clipboard) -> list[int]:
    return [int(entry.block.pixels[0, 0, 0]) for entry in board.entries]


def test_the_history_holds_each_copy_newest_first_and_block_is_the_newest():
    board = clipboard.Clipboard()
    for value in (1, 2, 3):
        board.put(_numbered_block(value))

    assert _first_channel(board) == [3, 2, 1]
    assert board.block is board.entries[0].block


def test_the_eleventh_copy_evicts_the_oldest():
    board = clipboard.Clipboard()
    for value in range(1, clipboard.MAX_ENTRIES + 2):
        board.put(_numbered_block(value))

    assert len(board.entries) == clipboard.MAX_ENTRIES
    assert _first_channel(board) == list(range(clipboard.MAX_ENTRIES + 1, 1, -1))


def test_the_byte_budget_evicts_the_oldest_first(monkeypatch):
    one = _numbered_block(1, size=4)
    monkeypatch.setattr(clipboard, "MAX_BYTES", 2 * one.nbytes)
    board = clipboard.Clipboard()
    for value in (1, 2, 3):
        board.put(_numbered_block(value, size=4))

    assert _first_channel(board) == [3, 2]


def test_one_block_larger_than_the_budget_is_still_held_alone(monkeypatch):
    """A Copy that works with one held block must not start failing on size.

    Revert: drop the `len > 1` exemption from `_evict`. The newest entry is
    evicted too and the history is empty after a successful put.
    """
    monkeypatch.setattr(clipboard, "MAX_BYTES", 8)
    board = clipboard.Clipboard()
    board.put(_numbered_block(1))
    board.put(_numbered_block(2, size=8))

    assert _first_channel(board) == [2]
    assert board.is_empty is False


def test_copying_held_content_again_promotes_it_rather_than_duplicating():
    """Revert: drop the `same_content` search from `put`. A fourth entry
    appears instead of the first moving to the front. Keeping the held
    block's own origin instead fails the origin assertion."""
    board = clipboard.Clipboard()
    first = board.put(_numbered_block(1))
    board.put(_numbered_block(2))
    board.put(_numbered_block(3))

    again = board.put(_numbered_block(1).moved_to(Point(5, 5)), verb="Cut", source="B")

    assert _first_channel(board) == [1, 3, 2]
    assert again.serial == first.serial
    assert (again.verb, again.source) == ("Cut", "B")
    assert first.block.origin != Point(5, 5)
    assert again.block.origin == Point(5, 5)
    assert board.block.origin == Point(5, 5)
    assert not again.block.pixels.flags.writeable


def test_the_same_indices_under_a_different_palette_are_two_entries():
    board = clipboard.Clipboard()
    pixels = np.full((2, 2), 3, dtype=np.uint8)
    other = transparent_at_five_palette()
    board.put(
        clipboard.PixelBlock(
            pixels=pixels, kind=PixelKind.INDEX8, origin=Point(0, 0), palette=duplicate_palette()
        )
    )
    board.put(
        clipboard.PixelBlock(
            pixels=pixels.copy(), kind=PixelKind.INDEX8, origin=Point(0, 0), palette=other
        )
    )

    assert len(board.entries) == 2


def test_promote_reorders_and_an_unknown_serial_raises():
    board = clipboard.Clipboard()
    first = board.put(_numbered_block(1))
    board.put(_numbered_block(2))
    board.put(_numbered_block(3))

    assert board.promote(first.serial) is board.entries[0]
    assert _first_channel(board) == [1, 3, 2]
    with pytest.raises(KeyError):
        board.promote(999)


def test_a_held_block_refuses_an_in_place_write():
    """Revert: make `_read_only` return the array unchanged. The write lands
    in the held block and no error is raised."""
    board = clipboard.Clipboard()
    mask = np.ones((2, 2), dtype=bool)
    block = clipboard.PixelBlock(
        pixels=np.zeros((2, 2, 4), dtype=np.uint8),
        kind=PixelKind.RGBA8,
        origin=Point(0, 0),
        mask=mask,
    )
    board.put(block)
    held = board.block

    with pytest.raises(ValueError):
        held.pixels[0, 0] = (1, 1, 1, 1)
    with pytest.raises(ValueError):
        held.mask[0, 0] = False


def test_a_held_entrys_indices_survive_put_promote_and_take_exactly():
    """Transparent index 5, not 0, and a duplicate of its colour at 6: the
    entry is an index copy end to end, so neither the pair nor the
    transparent index can collapse onto a colour match."""
    entries = transparent_at_five_palette().entries.copy()
    entries[6] = entries[5]  # 6 duplicates the transparent colour
    palette = Palette(entries=entries, trns_length=8)
    doc = indexed_doc(palette)
    doc.layers[0].pixels[1:4, 1:4] = np.array(
        [[5, 6, 2], [6, 5, 0], [2, 0, 6]], dtype=np.uint8
    )
    select(doc, Rect(1, 1, 3, 3))
    expected = doc.layers[0].pixels[1:4, 1:4].copy()
    board = clipboard.Clipboard()
    held = board.put(clipboard.lift(doc, doc.selection))
    board.put(_numbered_block(9))

    board.promote(held.serial)
    pasted = board.take_for(doc)

    assert pasted.kind is PixelKind.INDEX8
    np.testing.assert_array_equal(pasted.pixels, expected)


def test_a_landed_block_reports_the_selection_it_occupies():
    doc = indexed_doc()
    select(doc, Rect(1, 1, 3, 3))
    block = clipboard.lift(doc, doc.selection).moved_to(Point(4, 2))

    assert clipboard.selection_for(block, doc) == Selection.from_rect(
        Rect(4, 2, 3, 3)
    )


def test_a_block_dragged_off_the_document_selects_only_what_landed():
    doc = indexed_doc()
    select(doc, Rect(1, 1, 3, 3))
    block = clipboard.lift(doc, doc.selection).moved_to(Point(-2, 0))

    assert clipboard.selection_for(block, doc) == Selection.from_rect(
        Rect(0, 0, 1, 3)
    )


def test_a_block_entirely_off_the_document_selects_nothing():
    doc = indexed_doc()
    select(doc, Rect(1, 1, 3, 3))
    block = clipboard.lift(doc, doc.selection).moved_to(Point(99, 99))

    assert clipboard.selection_for(block, doc) is None


def test_a_landed_masked_block_normalises_the_selection_it_reports():
    """`selection_for` builds through `from_mask` rather than the constructor,
    which is what trims a landed piece's bounds to the cells that actually
    survived the clip. Without it the selection keeps rows the block no longer
    covers, and a raster that should have normalised back to a free rectangle
    goes on charging the history budget while comparing equal to it.
    """
    doc = indexed_doc()
    mask = np.zeros((3, 3), dtype=bool)
    mask[0, :] = True
    mask[:, 0] = True
    doc.selection = Selection(bounds=Rect(1, 1, 3, 3), packed=pack_mask(mask))
    block = clipboard.lift(doc, doc.selection)

    # Dragged left until only the column that was the L's short arm lands, so
    # the bottom two rows of the landed window are empty and get trimmed away.
    trimmed = clipboard.selection_for(block.moved_to(Point(-2, 0)), doc)
    assert trimmed == Selection.from_rect(Rect(0, 0, 1, 1))
    assert trimmed.packed is None

    # Dragged down until only the L's full top row lands, which fills its own
    # bounding box and so is a rectangle rather than a raster.
    landed = clipboard.selection_for(block.moved_to(Point(1, SIZE.h - 1)), doc)
    assert landed == Selection.from_rect(Rect(1, SIZE.h - 1, 3, 1))
    assert landed.packed is None
    assert landed.nbytes == 0


# ----------------------------------------------------------------------
# Erase Selection
# ----------------------------------------------------------------------


def test_erase_selection_writes_the_transparent_index_in_an_indexed_document():
    doc = indexed_doc()
    select(doc, Rect(1, 1, 2, 3))

    rect = clipboard.erase_selection(doc, doc.selection)

    assert rect == Rect(1, 1, 2, 3)
    pixels = doc.layers[0].pixels
    assert (pixels[1:4, 1:3] == doc.palette.transparent_index).all()
    assert (pixels[1:4, 3] == 3).all(), "outside the selection is untouched"


def test_erase_selection_zeroes_alpha_and_keeps_rgb_in_truecolour():
    """The Eraser's convention, not Cut's transparent black."""
    doc = rgba_doc()
    select(doc, Rect(1, 1, 3, 3))

    clipboard.erase_selection(doc, doc.selection)

    region = doc.layers[0].pixels[1:4, 1:4]
    assert (region[:, :, 3] == 0).all()
    assert (region[:, :, :3] == (200, 30, 30)).all()


def test_erase_selection_follows_a_masked_selection_not_its_bounds():
    doc = rgba_doc()
    mask = np.zeros((3, 3), dtype=bool)
    mask[1, :] = True
    mask[:, 1] = True
    doc.selection = Selection.from_mask(Rect(1, 1, 3, 3), mask)

    clipboard.erase_selection(doc, doc.selection)

    alpha = doc.layers[0].pixels[1:4, 1:4, 3]
    assert np.array_equal(alpha == 0, mask)


def test_erase_selection_refuses_a_palette_with_no_transparent_index():
    entries = np.array([[9, 9, 9, 255], [200, 30, 30, 255]], dtype=np.uint8)
    doc = indexed_doc(Palette(entries=entries))
    doc.layers[0].pixels[:] = 1
    select(doc, Rect(0, 0, 4, 4))
    before = doc.layers[0].pixels.copy()

    with pytest.raises(ValueError):
        clipboard.erase_selection(doc, doc.selection)
    assert np.array_equal(doc.layers[0].pixels, before)


def test_erase_selection_outside_the_document_writes_nothing():
    doc = rgba_doc()
    before = doc.layers[0].pixels.copy()

    rect = clipboard.erase_selection(doc, Selection.from_rect(Rect(20, 20, 3, 3)))

    assert rect.is_empty
    assert np.array_equal(doc.layers[0].pixels, before)
