"""The Document <-> TGA bridge: what survives a load, what a save writes, and
what `losses` promises about the difference.

Mirrors `tests/test_bmp_doc.py`'s shape, because TGA sits in the same tier and
answers the same questions. The bridge is where a format's limits become a
user-visible statement, so the tests here are mostly about the *agreement*
between the two: `losses(doc)` runs without flattening and
`document_to_tga(doc)` runs with the flattened pixels in hand, and they must
never describe different files.
"""

from __future__ import annotations

import subprocess

import numpy as np
import pytest

from daubed.core.document import Document, SourceInfo, save_flatten
from daubed.core.geometry import Point, Size
from daubed.core.layer import Layer, PixelKind
from daubed.core.palette import Palette
from daubed.io import tga_codec, tga_doc
from daubed.io.tga_doc import (
    DEPTH_WIDENED,
    METADATA_LOST,
    OFFSETS_LOST,
    PALETTE_ALPHA_LOST,
    document_to_tga,
    losses,
)
from tests import codec_probes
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
    return tga_doc.document_from_tga(
        tga_codec.decode(tga_codec.encode(document_to_tga(doc)))
    )


# ----------------------------------------------------------------------
# Load
# ----------------------------------------------------------------------


def test_a_loaded_tga_carries_no_source_provenance_at_all():
    """`SourceInfo.color_type` and `bit_depth` are *PNG's* integers, read
    unguarded by `choose_color_type` and `document_to_png`. Any TGA value put
    there is an invented number in a field whose only consumers trust it as
    PNG's own."""
    assert reload(indexed_doc()).source is None


def test_a_thirty_two_bit_tga_that_is_opaque_still_exports_to_png_as_rgb():
    """The case that settles `source=None` rather than merely supporting it:
    mapping a declared alpha channel to PNG colour type 6 would pin the
    document there forever, so an opaque image would export as RGBA on every
    save for content that has none."""
    from daubed.core.document import choose_color_type

    opaque = np.zeros((2, 2, 4), dtype=np.uint8)
    opaque[:, :, 3] = 255
    doc = tga_doc.document_from_tga(tga_codec.TgaImage(2, 2, 32, opaque, palette=None))

    assert choose_color_type(doc, save_flatten(doc)) == 2


def test_a_colour_mapped_tga_keeps_its_indices_its_map_and_lands_at_eight_bit():
    """Eight is the only indexed depth the format has, so it is what a loaded
    document reports rather than whatever the document that wrote it had."""
    doc = reload(indexed_doc(transparent=None))

    assert doc.kind is PixelKind.INDEX8
    assert doc.save_bit_depth == 8
    assert len(doc.palette) == 16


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


def test_a_thirty_two_bit_colour_maps_alpha_arrives_as_palette_transparency():
    """The one fidelity TGA has over BMP on the way in. Pillow cannot open
    this file at all, so a transparent index in one reaches the document only
    through this codec."""
    img = tga_codec.TgaImage(
        2,
        1,
        8,
        np.array([[0, 1]], dtype=np.uint8),
        palette=bytes((255, 0, 0, 0, 255, 0)),
        palette_alphas=bytes((255, 0)),
    )
    doc = tga_doc.document_from_tga(img)

    assert doc.palette.transparent_indices == (1,)


def test_a_tga_load_carries_the_codecs_warnings_onto_the_document():
    img = tga_codec.TgaImage(
        1,
        1,
        8,
        np.zeros((1, 1), np.uint8),
        palette=b"\x00\x00\x00",
        warnings=[tga_codec.RLE_WARNING],
    )
    assert tga_codec.RLE_WARNING in tga_doc.document_from_tga(img).warnings


def test_a_tga_pillow_wrote_opens_in_the_window_indexed_with_its_warning_shown(
    window, tmp_path
):
    """Pillow as the outside writer, RLE so there is a load warning to see."""
    from PIL import Image

    indices = np.array([[0, 1, 2, 3], [4, 5, 6, 7], [7, 7, 1, 1]], dtype=np.uint8)
    rgb = [c for i in range(8) for c in (i * 30, 255 - i * 20, i * 7)]
    image = Image.fromarray(indices, mode="P")
    image.putpalette(rgb)
    path = tmp_path / "outside.tga"
    image.save(path, compression="tga_rle")

    assert window.load_path(path, report_errors=False) is True

    document = window.document
    assert document.kind is PixelKind.INDEX8
    assert np.array_equal(document.layers[0].pixels, indices)
    assert document.palette.entries[:8, :3].flatten().tolist() == rgb
    assert window.status_message == tga_codec.RLE_WARNING


# ImageMagick as a second outside writer and reader, defined only where it is
# installed rather than skipped, so the suite's skip count does not move.
CONVERT = codec_probes.imagemagick_convert()
HAVE_IMAGEMAGICK = CONVERT is not None

if HAVE_IMAGEMAGICK:

    @pytest.mark.parametrize(
        "options, image_type",
        [
            ([], 2),
            (["-compress", "RLE"], 10),
            (["-type", "Palette"], 1),
            (["-type", "Palette", "-compress", "RLE"], 9),
        ],
        ids=["truecolour", "truecolour-rle", "colour-mapped", "colour-mapped-rle"],
    )
    def test_a_top_left_tga_imagemagick_wrote_opens_as_imagemagick_reads_it(
        tmp_path, options, image_type
    ):
        """Top-left origin only: ImageMagick 6 reads its own bottom-left files
        upside down relative to both Pillow and this reader."""
        from PIL import Image

        rng = np.random.default_rng(4)
        rgba = rng.integers(0, 256, (5, 7, 4), dtype=np.uint8)
        rgba[..., 3] = rng.choice(np.array([0, 90, 255], dtype=np.uint8), (5, 7))
        rgba[0, :4] = rgba[0, 0]  # a run, so RLE writes a repeat packet
        source = tmp_path / "source.png"
        Image.fromarray(rgba, "RGBA").save(source)
        path = tmp_path / "outside.tga"
        subprocess.run(
            [CONVERT, str(source), *options, "-orient", "TopLeft", str(path)],
            capture_output=True,
            timeout=60,
            check=True,
        )
        header = path.read_bytes()[:18]
        assert header[2] == image_type
        assert header[17] & tga_codec.TOP_DOWN_BIT
        theirs = subprocess.run(
            [CONVERT, str(path), "-depth", "8", "rgba:-"],
            capture_output=True,
            timeout=60,
            check=True,
        ).stdout

        doc = tga_doc.load(path)

        pixels = doc.layers[0].pixels
        if doc.kind is PixelKind.INDEX8:
            pixels = doc.palette.entries[pixels]
        assert np.array_equal(pixels, np.frombuffer(theirs, np.uint8).reshape(5, 7, 4))


# ----------------------------------------------------------------------
# Save
# ----------------------------------------------------------------------


def test_an_opaque_truecolour_document_writes_twenty_four_bit():
    assert document_to_tga(rgba_doc(alpha=255)).bit_depth == 24


def test_a_truecolour_document_with_alpha_writes_thirty_two_bit():
    assert document_to_tga(rgba_doc(alpha=128)).bit_depth == 32


@pytest.mark.parametrize("bit_depth", [1, 2, 4])
def test_a_sub_eight_bit_document_widens_because_tga_has_no_such_mode(bit_depth):
    doc = indexed_doc(bit_depth=bit_depth, n=1 << bit_depth, transparent=None)

    assert document_to_tga(doc).bit_depth == 8
    assert DEPTH_WIDENED.format(depth=bit_depth) in losses(doc)


def test_an_eight_bit_document_is_not_told_its_depth_widened():
    """The negative control for the sentence above: it fires on every save of
    every sub-8-bit document and on nothing else."""
    assert not any("8-bit" in sentence for sentence in losses(indexed_doc()))


def test_the_palettes_alpha_stops_at_the_bridge_rather_than_at_the_encoder():
    """`encode` refuses an image carrying `palette_alphas`, so the bridge has
    to drop it. That refusal is the point: the decision to lose the alpha
    belongs where there is a sentence to show the user."""
    written = document_to_tga(indexed_doc(transparent=5))

    assert written.palette_alphas is None
    assert tga_codec.encode(written)


def test_a_layer_stack_is_flattened_into_the_written_file():
    doc = indexed_doc(transparent=5)
    top = np.full((SIZE.h, SIZE.w), 5, dtype=np.uint8)
    top[2, :] = 9
    doc.layers.append(Layer(pixels=top, name="Top"))

    written = document_to_tga(doc)

    assert (written.pixels[2, :] == 9).all()
    assert (written.pixels[0, :] == 2).all()


def test_saving_writes_the_file_atomically_through_the_shared_helper(tmp_path):
    """The same guarantee every format here gets: a save that fails leaves the
    previous file byte-for-byte untouched."""
    out = tmp_path / "sprite.tga"
    out.write_bytes(b"previous contents")
    tga_doc.save(indexed_doc(), out)

    assert tga_doc.load(out).size == SIZE
    assert not list(tmp_path.glob(".*tmp"))


def test_a_saved_file_reloads_with_its_indices_intact(tmp_path):
    doc = indexed_doc(transparent=None)
    out = tmp_path / "sprite.tga"
    tga_doc.save(doc, out)

    assert np.array_equal(tga_doc.load(out).layers[0].pixels, doc.layers[0].pixels)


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
    doc = indexed_doc(transparent=None)
    entries = doc.palette.entries.copy()
    entries[7, 3] = 128
    doc.palette = Palette(entries=entries, trns_length=16)

    assert PALETTE_ALPHA_LOST in losses(doc)


def test_sprite_offsets_are_reported_because_tga_has_no_slot_for_them():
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


def test_the_window_names_these_losses_before_saving_and_pillow_reads_the_file(
    window, tmp_path, monkeypatch
):
    """The sentences reach the save prompt, and accepting it writes a file an
    outside reader sees as the same indices."""
    from PIL import Image
    from PyQt5.QtWidgets import QMessageBox

    doc = indexed_doc(transparent=5)
    doc.offsets = Point(3, -7)
    window._adopt_document(doc, None, append=True)
    shown = []

    def question(_parent, _title, text, *args, **kwargs):
        shown.append(text)
        return QMessageBox.Save

    monkeypatch.setattr(QMessageBox, "question", staticmethod(question))
    out = tmp_path / "sprite.tga"

    assert window._write_to(out) is True

    assert len(shown) == 1
    assert tga_doc.FORMAT_NAME in shown[0]
    assert OFFSETS_LOST in shown[0]
    assert PALETTE_ALPHA_LOST in shown[0]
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

    monkeypatch.setattr(tga_doc, "save_flatten", refuse)
    assert PALETTE_ALPHA_LOST in losses(doc)


def test_the_plan_the_dialog_reads_is_the_plan_the_encoder_writes():
    """`losses()` and `document_to_tga()` must read the same predicate, or the
    dialog will one day describe a file the encoder does not write."""
    for doc in (
        indexed_doc(transparent=5),
        indexed_doc(transparent=None),
        indexed_doc(bit_depth=4, n=16, transparent=None),
        rgba_doc(alpha=128),
    ):
        assert tga_doc._write_plan(doc).drops == tga_doc._write_plan(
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
    """A codec that skipped `restore_indexed_on_save` would make the window's
    own status line ("saving puts it back in its own palette unless
    off-palette colours are used") a lie for that format."""
    written = document_to_tga(opened_as_truecolour())

    assert written.bit_depth == 8
    assert written.palette is not None
    assert written.pixels.ndim == 2


def test_a_document_that_has_outgrown_its_palette_goes_out_as_truecolour():
    """The other half of the same promise: refusing to write the file would be
    worse, and requantising the off-palette colour is what this program does
    not do."""
    doc = opened_as_truecolour()
    doc.layers[0].pixels[0, 0] = (1, 2, 3, 255)

    written = document_to_tga(doc)

    assert written.bit_depth in (24, 32)
    assert written.palette is None


def test_the_writeback_is_computed_once_and_carried_in_the_plan():
    """Recomputing it in the caller means running the whole colour lookup
    twice, and a second computation is a second chance to disagree."""
    plan = tga_doc._write_plan(opened_as_truecolour(), save_flatten(opened_as_truecolour()))

    assert plan.indexed is True
    assert plan.indices is not None
    assert plan.indices.shape == (SIZE.h, SIZE.w)


def test_a_palette_a_document_will_be_written_back_into_reports_its_alpha():
    """`losses` has to answer from `former_palette`, not `doc.palette`, which
    is `None` while the document is truecolour. Reading the live palette would
    report nothing at all for exactly the documents the writeback exists for."""
    reported = losses(opened_as_truecolour(transparent=5))

    assert PALETTE_ALPHA_LOST in reported
    assert DEPTH_WIDENED.format(depth=4) in reported


def test_a_one_layer_animation_names_the_timing_a_tga_drops(tmp_path):
    """A TGA has no frames, so one layer's delay or loop count is lost and
    said so, a one-frame APNG's as timing rather than as `acTL, fcTL`; a
    stack and a still GIF's loop 1 are not.

    Revert: drop the `still_timing_loss` append from `tga_doc._write_plan`.
    The delay case comes back without it.
    """
    tf.check_still_timing(losses, tmp_path, names_source_chunks=True)


# ----------------------------------------------------------------------
# An index past the end of a short palette
# ----------------------------------------------------------------------


@pytest.mark.parametrize("armed", [False, True], ids=["indexed", "armed"])
@pytest.mark.parametrize("bit_depth, n, past", pef.COVERING_CASES)
def test_an_index_past_a_short_palette_gets_a_map_that_covers_it(bit_depth, n, past, armed):
    """The writer pads the colour map with black up to the highest index
    written, which is what the reader would pad it to, so the file reloads
    with no short-map warning and the same palette either way. A 4-bit
    document is written at 8 bits here, so it reaches the short map too.

    Revert: drop the `ljust` from `document_to_tga`. The warning returns.
    """
    pef.check_covering_table(reload, tga_codec.SHORT_MAP_WARNING, bit_depth, n, past, armed)


def test_a_map_with_no_index_past_its_end_is_written_as_it_was():
    doc = indexed_doc(n=40)
    doc.layers[0].pixels[1, 1] = 3

    written = document_to_tga(doc)

    assert written.palette == make_palette(40).to_rgb_bytes()
