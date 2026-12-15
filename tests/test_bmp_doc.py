"""The Document <-> BMP bridge: what survives a load, what a save writes, and
what `losses` promises about the difference.

The bridge is where a format's limits become a user-visible statement, so the
tests here are mostly about the *agreement* between the two: `losses(doc)` runs
without flattening and `document_to_bmp(doc)` runs with the flattened pixels in
hand, and they must never describe different files.
"""

from __future__ import annotations

import numpy as np
import pytest

from daubed.core.document import Document, SourceInfo
from daubed.core.geometry import Point, Size
from daubed.core.layer import Layer, PixelKind
from daubed.core.palette import Palette
from daubed.io import bmp_codec, bmp_doc
from daubed.io.bmp_doc import (
    METADATA_LOST,
    OFFSETS_LOST,
    PALETTE_ALPHA_LOST,
    TWO_BIT_WIDENED,
    document_to_bmp,
    losses,
)
from tests import past_end_fixtures as pef
from tests import timing_fixtures as tf

SIZE = Size(4, 3)


def make_palette(n: int = 16, transparent: int | None = 5) -> Palette:
    """An indexed palette whose transparent index is **not** 0.

    At 0 a `np.zeros` blank layer is accidentally correct, which hides the
    "writes index 0 over everything" class of bug entirely.
    """
    entries = np.zeros((n, 4), dtype=np.uint8)
    for i in range(n):
        entries[i] = (i * 11 % 256, (255 - i * 9) % 256, i * 5 % 256, 255)
    if transparent is not None:
        entries[transparent, 3] = 0
    return Palette(entries=entries, trns_length=n if transparent is not None else None)


def indexed_doc(bit_depth: int = 8, transparent: int | None = 5, n: int = 16):
    palette = make_palette(n, transparent)
    # Every value clamped to what the depth can hold: a fixture that overflows
    # its own bit depth gets promoted by `sync_save_bit_depth` on save, and the
    # test then reads the promotion as a codec that failed to keep the depth.
    top = min(n, 1 << bit_depth) - 1
    pixels = np.full((SIZE.h, SIZE.w), min(1, top), dtype=np.uint8)
    pixels[0, :] = min(2, top)
    pixels[1, 1] = top
    return Document(
        size=SIZE,
        kind=PixelKind.INDEX8,
        layers=[Layer(pixels=pixels, name="Background")],
        palette=palette,
        save_bit_depth=bit_depth,
    )


def rgba_doc(alpha: int = 255):
    pixels = np.zeros((SIZE.h, SIZE.w, 4), dtype=np.uint8)
    pixels[:, :, 0] = 200
    pixels[:, :, 1] = 100
    pixels[:, :, 3] = alpha
    return Document(
        size=SIZE,
        kind=PixelKind.RGBA8,
        layers=[Layer(pixels=pixels, name="Background")],
    )


def reload(doc: Document) -> Document:
    return bmp_doc.document_from_bmp(
        bmp_codec.decode(bmp_codec.encode(document_to_bmp(doc)))
    )


# ----------------------------------------------------------------------
# Load
# ----------------------------------------------------------------------


def test_a_loaded_bmp_carries_no_source_provenance_at_all():
    """`SourceInfo.color_type` and `bit_depth` are *PNG's* integers, read
    unguarded by `choose_color_type` and `document_to_png`. Any BMP value put
    there is an invented number in a field whose only consumers trust it as
    PNG's own."""
    doc = reload(indexed_doc())
    assert doc.source is None


def test_a_thirty_two_bit_bmp_that_is_opaque_still_exports_to_png_as_rgb():
    """**The case that settles `source=None` rather than merely supporting
    it.** Mapping a declared alpha channel to PNG colour type 6 would pin the
    document there forever (`choose_color_type`'s `source_type == 6` branch
    never narrows), so an opaque image would export as RGBA on every save for
    content that has none.
    """
    from daubed.core.document import choose_color_type, save_flatten

    opaque = np.zeros((2, 2, 4), dtype=np.uint8)
    opaque[:, :, 3] = 255
    img = bmp_codec.BmpImage(2, 2, 32, opaque, palette=None)

    doc = bmp_doc.document_from_bmp(img)

    assert choose_color_type(doc, save_flatten(doc)) == 2


@pytest.mark.parametrize("bit_depth", [1, 4, 8])
def test_an_indexed_bmp_keeps_its_indices_its_palette_and_its_depth(bit_depth):
    doc = reload(indexed_doc(bit_depth, n=1 << bit_depth, transparent=None))

    assert doc.kind is PixelKind.INDEX8
    assert doc.save_bit_depth == bit_depth
    assert len(doc.palette) == 1 << bit_depth


def test_a_palette_with_duplicate_colours_survives_as_indices():
    """The hazard this program exists for: real Doom palettes hold
    byte-identical duplicate entries, and the transparent index (usually 247, which
    repeats the black at index 0) can duplicate an opaque colour, so anything that
    resolved indices to colour and back would punch holes in an image by colour
    proximity alone."""
    entries = np.zeros((8, 4), dtype=np.uint8)
    entries[:, :3] = 70
    entries[:, 3] = 255
    entries[3] = (70, 70, 70, 255)  # a duplicate of every other entry's colour
    palette = Palette(entries=entries, trns_length=8)

    pixels = np.array([[0, 3, 5, 7], [7, 5, 3, 0], [3, 3, 0, 5]], dtype=np.uint8)
    doc = Document(
        size=SIZE,
        kind=PixelKind.INDEX8,
        layers=[Layer(pixels=pixels, name="Background")],
        palette=palette,
        save_bit_depth=8,
    )

    assert np.array_equal(reload(doc).layers[0].pixels, pixels)


def test_a_bmp_load_carries_the_codecs_warnings_onto_the_document():
    img = bmp_codec.BmpImage(
        1, 1, 8, np.zeros((1, 1), np.uint8), palette=b"\x00\x00\x00",
        warnings=[bmp_codec.RLE_WARNING],
    )
    assert bmp_codec.RLE_WARNING in bmp_doc.document_from_bmp(img).warnings


# ----------------------------------------------------------------------
# Save
# ----------------------------------------------------------------------


def test_an_opaque_truecolour_document_writes_twenty_four_bit():
    assert document_to_bmp(rgba_doc(alpha=255)).bit_depth == 24


def test_a_truecolour_document_with_alpha_writes_thirty_two_bit():
    assert document_to_bmp(rgba_doc(alpha=128)).bit_depth == 32


def test_a_two_bit_document_widens_to_four_because_bmp_has_no_two_bit_mode():
    doc = indexed_doc(bit_depth=2, n=4, transparent=None)
    assert document_to_bmp(doc).bit_depth == 4
    assert TWO_BIT_WIDENED in losses(doc)


def test_a_layer_stack_is_flattened_into_the_written_file():
    doc = indexed_doc(transparent=5)
    top = np.full((SIZE.h, SIZE.w), 5, dtype=np.uint8)
    top[2, :] = 9
    doc.layers.append(Layer(pixels=top, name="Top"))

    written = document_to_bmp(doc)

    assert (written.pixels[2, :] == 9).all()
    assert (written.pixels[0, :] == 2).all()


def test_saving_writes_the_file_atomically_through_the_shared_helper(tmp_path):
    """The same guarantee every format here gets: a save that fails leaves the
    previous file byte-for-byte untouched."""
    out = tmp_path / "sprite.bmp"
    out.write_bytes(b"previous contents")
    bmp_doc.save(indexed_doc(), out)

    assert bmp_doc.load(out).size == SIZE
    assert not list(tmp_path.glob(".*tmp"))


# ----------------------------------------------------------------------
# losses, and its agreement with what is really written
# ----------------------------------------------------------------------


def test_an_opaque_indexed_sprite_loses_nothing_and_says_so():
    """The negative control, and the reason `losses` is per-document rather
    than a per-format capability flag: a warning that fires on every save,
    including the majority where nothing is lost, is how a warning that
    matters gets trained away."""
    assert losses(indexed_doc(transparent=None)) == ()
    assert losses(rgba_doc()) == ()


def test_a_palette_with_a_transparent_index_reports_the_transparency_it_loses():
    assert PALETTE_ALPHA_LOST in losses(indexed_doc(transparent=5))


def test_partial_alpha_in_a_palette_counts_as_transparency_too():
    palette = make_palette(transparent=None)
    entries = palette.entries.copy()
    entries[7, 3] = 128
    doc = indexed_doc(transparent=None)
    doc.palette = Palette(entries=entries, trns_length=16)
    assert PALETTE_ALPHA_LOST in losses(doc)


def test_sprite_offsets_are_reported_because_bmp_has_no_slot_for_them():
    doc = indexed_doc(transparent=None)
    doc.offsets = Point(3, -7)
    assert OFFSETS_LOST in losses(doc)


def test_png_metadata_is_reported_by_name_but_grab_is_not_named_twice():
    """The offsets sentence already covers grAb, and naming one loss twice
    reads as two losses."""
    doc = indexed_doc(transparent=None)
    doc.offsets = Point(1, 2)
    doc.source = SourceInfo(
        color_type=3,
        bit_depth=8,
        ancillary=(("grAb", b"\x00" * 8), ("pHYs", b"\x00" * 9)),
    )

    reported = losses(doc)

    assert OFFSETS_LOST in reported
    assert METADATA_LOST.format(chunks="pHYs") in reported
    assert not any("grAb" in sentence for sentence in reported)


def test_losses_never_flattens_the_document(monkeypatch):
    """It runs on every save, and a document large enough to be worth warning
    about is not one worth flattening twice just to ask.

    Pinned by making a flatten *fail* rather than by counting calls: a counter
    only proves the count, while a raising stand-in proves nothing on the path
    reached it at all.
    """
    doc = indexed_doc()
    doc.layers.append(Layer(pixels=np.full((SIZE.h, SIZE.w), 5, np.uint8), name="Top"))

    def refuse(*args, **kwargs):
        raise AssertionError("losses() must not flatten")

    monkeypatch.setattr(bmp_doc, "save_flatten", refuse)
    assert PALETTE_ALPHA_LOST in losses(doc)


def test_the_plan_the_dialog_reads_is_the_plan_the_encoder_writes():
    """`losses()` and `document_to_bmp()` must read the same predicate, or the
    dialog will one day describe a file the encoder does not write."""
    for doc in (
        indexed_doc(transparent=5),
        indexed_doc(transparent=None),
        indexed_doc(bit_depth=2, n=4, transparent=None),
        rgba_doc(alpha=128),
    ):
        from daubed.core.document import save_flatten

        assert bmp_doc._write_plan(doc).drops == bmp_doc._write_plan(
            doc, save_flatten(doc)
        ).drops


# ----------------------------------------------------------------------
# The writeback into a source palette
# ----------------------------------------------------------------------


def opened_as_truecolour(transparent: int | None = None) -> Document:
    """A document the *program* converted on open, which the window promises
    will go back into its own palette on save."""
    palette = make_palette(transparent=transparent)
    indices = np.array([[0, 1, 2, 3], [4, 5, 6, 7], [8, 9, 10, 11]], dtype=np.uint8)
    rgba = palette.lut_straight[indices]
    doc = Document(
        size=SIZE,
        kind=PixelKind.RGBA8,
        layers=[Layer(pixels=np.ascontiguousarray(rgba), name="Background")],
        former_palette=palette,
        former_save_bit_depth=4,
    )
    doc.restore_indexed_on_save = True
    return doc


def test_a_document_opened_as_truecolour_saves_back_into_its_own_palette():
    """Only `png_doc` honoured `restore_indexed_on_save` before this. A codec
    that skipped it would make the window's own status line ("saving puts it
    back in its own palette unless off-palette colours are used") a lie for
    that format."""
    written = document_to_bmp(opened_as_truecolour())

    assert written.bit_depth == 4
    assert written.palette is not None
    assert written.pixels.ndim == 2


def test_a_document_that_has_outgrown_its_palette_goes_out_as_truecolour():
    """The other half of the same promise: refusing to write the file would be
    worse, and requantising the off-palette colour is what this program does
    not do."""
    doc = opened_as_truecolour()
    doc.layers[0].pixels[0, 0] = (1, 2, 3, 255)

    written = document_to_bmp(doc)

    assert written.bit_depth in (24, 32)
    assert written.palette is None


def test_the_writeback_is_computed_once_and_carried_in_the_plan():
    """Recomputing it in the caller means running the whole colour lookup
    twice, and a second computation is a second chance to disagree."""
    doc = opened_as_truecolour()
    from daubed.core.document import save_flatten

    plan = bmp_doc._write_plan(doc, save_flatten(doc))

    assert plan.indexed is True
    assert plan.indices is not None
    assert plan.indices.shape == (SIZE.h, SIZE.w)


def test_a_palette_a_document_will_be_written_back_into_reports_its_alpha():
    """`losses` has to answer from `former_palette`, not `doc.palette`, which
    is `None` while the document is truecolour. Reading the live palette would
    report nothing at all for exactly the documents the writeback exists for."""
    assert PALETTE_ALPHA_LOST in losses(opened_as_truecolour(transparent=5))


def test_the_write_plan_over_reports_rather_than_under_reports_at_its_one_seam():
    """**The one place `losses(doc)` and the real save can disagree**, asserted
    as intended behaviour rather than left as prose.

    `losses` must answer without flattening, so it cannot know whether the
    writeback into `former_palette` will succeed, and the palette's alpha is
    only really dropped if it does. Here the document has outgrown its palette,
    so the file actually goes out 32bpp with its alpha intact and the reported
    loss does not happen.

    Over-reporting a loss that does not occur is the safe direction of that
    error, and it matches what the window has already promised on the status
    bar. Under-reporting one that does occur is the silent rewrite this program
    exists to prevent.
    """
    doc = opened_as_truecolour(transparent=5)
    doc.layers[0].pixels[0, 0] = (1, 2, 3, 200)

    written = document_to_bmp(doc)

    assert written.bit_depth == 32, "the alpha survives, so nothing was lost"
    assert written.palette is None
    assert PALETTE_ALPHA_LOST in losses(doc), "and it is reported anyway"


def test_a_one_layer_animation_names_the_timing_a_bmp_drops(tmp_path):
    """A BMP has no frames, so one layer's delay or loop count is lost and
    said so, a one-frame APNG's as timing rather than as `acTL, fcTL`; a
    stack and a still GIF's loop 1 are not.

    Revert: drop the `still_timing_loss` append from `bmp_doc._write_plan`.
    The delay case comes back without it.
    """
    tf.check_still_timing(losses, tmp_path, names_source_chunks=True)


# ----------------------------------------------------------------------
# An index past the end of a short palette
# ----------------------------------------------------------------------


@pytest.mark.parametrize("armed", [False, True], ids=["indexed", "armed"])
@pytest.mark.parametrize("bit_depth, n, past", pef.COVERING_CASES)
def test_an_index_past_a_short_palette_gets_a_table_that_covers_it(bit_depth, n, past, armed):
    """The writer pads the table with black up to the highest index written,
    which is what the reader would pad it to, so the file reloads with no
    short-table warning and the same palette either way.

    Revert: drop the `ljust` from `document_to_bmp`. The warning returns.
    """
    pef.check_covering_table(reload, bmp_codec.SHORT_TABLE_WARNING, bit_depth, n, past, armed)


def test_a_table_with_no_index_past_its_end_is_written_as_it_was():
    doc = indexed_doc(n=40)
    doc.layers[0].pixels[1, 1] = 3

    written = document_to_bmp(doc)

    assert written.palette == make_palette(40).to_rgb_bytes()
