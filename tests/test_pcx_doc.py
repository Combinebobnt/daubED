"""The Document <-> PCX bridge: what survives a load, what a save writes, and
what `losses` promises about the difference.

Mirrors `tests/test_tga_doc.py`'s shape. The bridge is where a format's limits
become a user-visible statement, so the tests here are mostly about the
*agreement* between the two: `losses(doc)` runs without flattening and
`document_to_pcx(doc)` runs with the flattened pixels in hand, and they must
never describe different files.

PCX is an import/export door rather than a round-trip target, so what is
pinned here is that each thing the format cannot hold is *said*, not that
nothing is lost.
"""

from __future__ import annotations

import numpy as np
import pytest

from daubed.core.document import Document, SourceInfo, save_flatten
from daubed.core.geometry import Point, Size
from daubed.core.layer import Layer, PixelKind
from daubed.core.palette import Palette
from daubed.io import pcx_codec, pcx_doc
from daubed.io.pcx_doc import (
    ALPHA_LOST,
    DEPTH_WIDENED,
    METADATA_LOST,
    OFFSETS_LOST,
    PALETTE_ALPHA_LOST,
    PALETTE_PADDED,
    document_to_pcx,
    losses,
)
from tests import timing_fixtures as tf

SIZE = Size(5, 3)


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
    return pcx_doc.document_from_pcx(
        pcx_codec.decode(pcx_codec.encode(document_to_pcx(doc)))
    )


# ----------------------------------------------------------------------
# Load
# ----------------------------------------------------------------------


def test_a_loaded_pcx_carries_no_source_provenance_at_all():
    """`SourceInfo.color_type` and `bit_depth` are *PNG's* integers, read
    unguarded by `choose_color_type` and `document_to_png`. Any PCX value put
    there is an invented number in a field whose only consumers trust it as
    PNG's own."""
    assert reload(indexed_doc()).source is None


def test_an_eight_bit_pcx_keeps_its_indices_and_arrives_indexed():
    doc = reload(indexed_doc(transparent=None))

    assert doc.kind is PixelKind.INDEX8
    assert doc.save_bit_depth == 8
    assert np.array_equal(doc.layers[0].pixels, indexed_doc(transparent=None)
                          .layers[0].pixels)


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

    pixels = np.array(
        [[0, 3, 5, 7, 1], [7, 5, 3, 0, 2], [3, 3, 0, 5, 6]], dtype=np.uint8
    )
    doc = Document(
        size=SIZE,
        kind=PixelKind.INDEX8,
        layers=[Layer(pixels=pixels, name="Background")],
        palette=palette,
        save_bit_depth=8,
    )

    assert np.array_equal(reload(doc).layers[0].pixels, pixels)


def test_a_sub_eight_bit_file_keeps_its_depth_so_a_png_export_stays_narrow():
    """The one place this bridge deviates from `tga_doc`'s, which promotes
    every loaded document to 8. A 4-bit EGA file re-saved as PNG should still
    come out 4-bit, and saving it back to PCX reports the widening rather than
    having silently forgotten it."""
    from tests import pcx_fixtures as fx

    ega = [(i * 17, (255 - i * 17) % 256, (i * 3) % 256) for i in range(16)]
    doc = pcx_doc.document_from_pcx(
        pcx_codec.decode(fx.planar_pcx([[0, 1, 15], [15, 3, 0]], ega))
    )

    assert doc.save_bit_depth == 4
    assert len(doc.palette) == 16


def test_a_truecolour_pcx_arrives_opaque_because_the_format_has_no_alpha():
    img = pcx_codec.PcxImage(2, 1, 24, np.zeros((1, 2, 4), np.uint8), palette=None)
    img.pixels[:, :, 3] = 255
    doc = pcx_doc.document_from_pcx(img)

    assert doc.kind is PixelKind.RGBA8
    assert doc.palette is None
    assert (doc.layers[0].pixels[:, :, 3] == 255).all()


def test_a_pcx_load_carries_the_codecs_warnings_onto_the_document():
    img = pcx_codec.PcxImage(
        1,
        1,
        8,
        np.zeros((1, 1), np.uint8),
        palette=b"\x00\x00\x00",
        warnings=[pcx_codec.RLE_WARNING],
    )
    assert pcx_codec.RLE_WARNING in pcx_doc.document_from_pcx(img).warnings


def test_a_pcx_pillow_wrote_opens_in_the_window_indexed_with_its_warning_shown(
    window, tmp_path
):
    """Pillow as the outside writer. Its PCX is always RLE, so there is a load
    warning to see."""
    from PIL import Image

    indices = np.array([[0, 1, 2, 3, 9], [4, 5, 6, 7, 9], [7, 7, 1, 1, 9]], np.uint8)
    rgb = [c for i in range(256) for c in (i, 255 - i, (i * 7) % 256)]
    image = Image.fromarray(indices, mode="P")
    image.putpalette(rgb)
    path = tmp_path / "outside.pcx"
    image.save(path)

    assert window.load_path(path, report_errors=False) is True

    document = window.document
    assert document.kind is PixelKind.INDEX8
    assert np.array_equal(document.layers[0].pixels, indices)
    assert document.palette.entries[:, :3].flatten().tolist() == rgb
    assert window.status_message == pcx_codec.RLE_WARNING


# ----------------------------------------------------------------------
# Save
# ----------------------------------------------------------------------


def test_a_truecolour_document_writes_twenty_four_bit_whatever_its_alpha():
    """PCX has no 32-bit mode at all, so unlike BMP's and TGA's plans there is
    no depth for the pixels to settle."""
    assert document_to_pcx(rgba_doc(alpha=255)).bit_depth == 24
    assert document_to_pcx(rgba_doc(alpha=128)).bit_depth == 24


@pytest.mark.parametrize("bit_depth", [1, 2, 4])
def test_a_sub_eight_bit_document_widens_because_this_program_writes_eight(bit_depth):
    doc = indexed_doc(bit_depth=bit_depth, n=1 << bit_depth, transparent=None)

    assert document_to_pcx(doc).bit_depth == 8
    assert DEPTH_WIDENED.format(depth=bit_depth) in losses(doc)


def test_an_eight_bit_document_is_not_told_its_depth_widened():
    """The negative control for the sentence above: it fires on every save of
    every sub-8-bit document and on nothing else."""
    assert not any("saved as 8-bit" in sentence for sentence in losses(indexed_doc()))


def test_a_layer_stack_is_flattened_into_the_written_file():
    doc = indexed_doc(transparent=5)
    top = np.full((SIZE.h, SIZE.w), 5, dtype=np.uint8)
    top[2, :] = 9
    doc.layers.append(Layer(pixels=top, name="Top"))

    written = document_to_pcx(doc)

    assert (written.pixels[2, :] == 9).all()
    assert (written.pixels[0, :] == 2).all()


def test_saving_writes_the_file_atomically_through_the_shared_helper(tmp_path):
    """The same guarantee every format here gets: a save that fails leaves the
    previous file byte-for-byte untouched."""
    out = tmp_path / "sprite.pcx"
    out.write_bytes(b"previous contents")
    pcx_doc.save(indexed_doc(), out)

    assert pcx_doc.load(out).size == SIZE
    assert not list(tmp_path.glob(".*tmp"))


def test_a_saved_file_reloads_with_its_indices_intact(tmp_path):
    doc = indexed_doc(transparent=None)
    out = tmp_path / "sprite.pcx"
    pcx_doc.save(doc, out)

    assert np.array_equal(pcx_doc.load(out).layers[0].pixels, doc.layers[0].pixels)


def test_a_saved_palette_comes_back_padded_out_to_two_hundred_and_fifty_six(tmp_path):
    """The loss that keeps PCX out of the round-trip tier that BMP and TGA
    share: both of those carry the palette's own length and PCX has no field
    for it. Pinned rather than merely stated, because `losses` promises it."""
    doc = indexed_doc(transparent=None)
    out = tmp_path / "sprite.pcx"
    pcx_doc.save(doc, out)

    assert len(doc.palette) == 16
    assert len(pcx_doc.load(out).palette) == 256


# ----------------------------------------------------------------------
# losses, and its agreement with what is really written
# ----------------------------------------------------------------------


def test_an_opaque_full_palette_sprite_loses_nothing_and_says_so():
    """The negative control, and the reason `losses` is per-document rather
    than a per-format capability flag: a warning that fires on every save,
    including the ones where nothing is lost, is how a warning that matters
    gets trained away. A 256-colour opaque indexed sprite is exactly the
    Doom-palette case this codec exists for, and it loses nothing at all."""
    assert losses(indexed_doc(transparent=None, n=256)) == ()


def test_a_palette_with_a_transparent_index_reports_the_transparency_it_loses():
    assert PALETTE_ALPHA_LOST in losses(indexed_doc(transparent=5, n=256))


def test_partial_alpha_in_a_palette_counts_as_transparency_too():
    doc = indexed_doc(transparent=None, n=256)
    entries = doc.palette.entries.copy()
    entries[7, 3] = 128
    doc.palette = Palette(entries=entries, trns_length=256)

    assert PALETTE_ALPHA_LOST in losses(doc)


def test_a_short_palette_reports_the_padding_and_a_full_one_does_not():
    """Discriminating in both directions, which is the point of naming the
    entry count in the sentence: the 256-entry case is the common one and must
    stay silent."""
    assert PALETTE_PADDED.format(entries=16) in losses(indexed_doc(transparent=None))
    assert not any(
        "padded out" in sentence for sentence in losses(indexed_doc(n=256,
                                                                   transparent=None))
    )


def test_a_truecolour_document_is_told_the_format_has_no_alpha_channel():
    """Answered from the document's kind rather than from a pixel scan, the
    same way `webp_doc.losses` answers the index loss: finding out whether
    this particular image has any transparency means reading every pixel, and
    a scan is what this function must not do."""
    assert ALPHA_LOST in losses(rgba_doc(alpha=128))
    assert ALPHA_LOST in losses(rgba_doc(alpha=255))


def test_an_indexed_document_is_not_told_about_an_alpha_channel_it_never_had():
    """The negative control for the sentence above: an indexed document's
    transparency is the palette's, and it has its own sentence."""
    assert ALPHA_LOST not in losses(indexed_doc(transparent=5))


def test_sprite_offsets_are_reported_because_pcx_has_no_slot_for_them():
    doc = indexed_doc(transparent=None, n=256)
    doc.offsets = Point(3, -7)
    assert OFFSETS_LOST in losses(doc)


def test_png_metadata_is_reported_by_name_but_grab_is_not_named_twice():
    """The offsets sentence already covers grAb, and naming one loss twice
    reads as two losses."""
    doc = indexed_doc(transparent=None, n=256)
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


def test_the_window_names_these_losses_before_saving_and_pillow_reads_the_file(
    window, tmp_path, monkeypatch
):
    """The sentences reach the save prompt, and accepting it writes a file an
    outside reader sees as the same indices."""
    from PIL import Image
    from PyQt5.QtWidgets import QMessageBox

    doc = indexed_doc(transparent=5, n=16)
    doc.offsets = Point(3, -7)
    window._adopt_document(doc, None, append=True)
    shown = []

    def question(_parent, _title, text, *args, **kwargs):
        shown.append(text)
        return QMessageBox.Save

    monkeypatch.setattr(QMessageBox, "question", staticmethod(question))
    out = tmp_path / "sprite.pcx"

    assert window._write_to(out) is True

    assert len(shown) == 1
    assert pcx_doc.FORMAT_NAME in shown[0]
    assert OFFSETS_LOST in shown[0]
    assert PALETTE_ALPHA_LOST in shown[0]
    assert PALETTE_PADDED.format(entries=16) in shown[0]
    with Image.open(out) as outside:
        assert outside.mode == "P"
        assert np.array_equal(np.asarray(outside), doc.layers[0].pixels)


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

    monkeypatch.setattr(pcx_doc, "save_flatten", refuse)
    assert PALETTE_ALPHA_LOST in losses(doc)


def test_the_plan_the_dialog_reads_is_the_plan_the_encoder_writes():
    """`losses()` and `document_to_pcx()` must read the same predicate, or the
    dialog will one day describe a file the encoder does not write."""
    for doc in (
        indexed_doc(transparent=5),
        indexed_doc(transparent=None),
        indexed_doc(transparent=None, n=256),
        indexed_doc(bit_depth=4, n=16, transparent=None),
        rgba_doc(alpha=128),
    ):
        assert pcx_doc._write_plan(doc).drops == pcx_doc._write_plan(
            doc, save_flatten(doc)
        ).drops


# ----------------------------------------------------------------------
# The writeback into a source palette
# ----------------------------------------------------------------------


def opened_as_truecolour(transparent: int | None = None) -> Document:
    """A document the *program* converted on open, which the window promises
    will go back into its own palette on save."""
    palette = make_palette(transparent=transparent)
    indices = np.array(
        [[0, 1, 2, 3, 4], [4, 5, 6, 7, 8], [8, 9, 10, 11, 12]], dtype=np.uint8
    )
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
    """A codec that skipped `restore_indexed_on_save` would make the window's
    own status line ("saving puts it back in its own palette unless
    off-palette colours are used") a lie for that format."""
    written = document_to_pcx(opened_as_truecolour())

    assert written.bit_depth == 8
    assert written.palette is not None
    assert written.pixels.ndim == 2


def test_a_document_that_has_outgrown_its_palette_goes_out_as_truecolour():
    """The other half of the same promise: refusing to write the file would be
    worse, and requantising the off-palette colour is what this program does
    not do."""
    doc = opened_as_truecolour()
    doc.layers[0].pixels[0, 0] = (1, 2, 3, 255)

    written = document_to_pcx(doc)

    assert written.bit_depth == 24
    assert written.palette is None


def test_the_writeback_is_computed_once_and_carried_in_the_plan():
    """Recomputing it in the caller means running the whole colour lookup
    twice, and a second computation is a second chance to disagree."""
    plan = pcx_doc._write_plan(
        opened_as_truecolour(), save_flatten(opened_as_truecolour())
    )

    assert plan.indexed is True
    assert plan.indices is not None
    assert plan.indices.shape == (SIZE.h, SIZE.w)


def test_a_palette_a_document_will_be_written_back_into_reports_its_alpha():
    """`losses` has to answer from `former_palette`, not `doc.palette`, which
    is `None` while the document is truecolour. Reading the live palette would
    report nothing at all for exactly the documents the writeback exists for,
    and would report the alpha channel loss instead, which is not what that
    save does."""
    reported = losses(opened_as_truecolour(transparent=5))

    assert PALETTE_ALPHA_LOST in reported
    assert DEPTH_WIDENED.format(depth=4) in reported
    assert ALPHA_LOST not in reported


def test_a_one_layer_animation_names_the_timing_a_pcx_drops(tmp_path):
    """A PCX has no frames, so one layer's delay or loop count is lost and
    said so, a one-frame APNG's as timing rather than as `acTL, fcTL`; a
    stack and a still GIF's loop 1 are not.

    Revert: drop the `still_timing_loss` append from `pcx_doc._write_plan`.
    The delay case comes back without it.
    """
    tf.check_still_timing(losses, tmp_path, names_source_chunks=True)
