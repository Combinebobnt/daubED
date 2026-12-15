"""The Document <-> Doom picture bridge: what survives a load, what a save
writes, and what `losses` promises about the difference.

Mirrors `test_bmp_doc.py`'s shape and its `make_palette` reasoning: the
transparent index sits at 247, not 0, so a fixture accidentally correct
because `np.zeros` happens to be the transparent index cannot hide a real
bug here.
"""

from __future__ import annotations

import numpy as np
import pytest

from daubed.core.document import Document, SourceInfo, save_flatten
from daubed.core.geometry import Point, Size
from daubed.core.history import commands
from daubed.core.layer import Layer, PixelKind
from daubed.core.palette import Palette
from daubed.io import picture_doc
from daubed.io.doom_codec import (
    DEFAULT_TRANSPARENT_INDEX,
    MAX_DIMENSION,
    DoomLumpError,
    PictureImage,
    decode_picture,
    encode_picture,
)
from daubed.io.refusal import SaveRefusal
from tests import timing_fixtures as tf

SIZE = Size(4, 3)


def make_palette(n: int = 256, transparent: int | None = 247) -> Palette:
    """An indexed palette whose transparent index is 247, not 0.

    At 0 a `np.zeros` fixture is accidentally correct, which hides the
    "writes index 0 over everything" class of bug entirely.
    """
    entries = np.zeros((n, 4), dtype=np.uint8)
    for i in range(n):
        entries[i] = (i * 11 % 256, (255 - i * 9) % 256, i * 5 % 256, 255)
    if transparent is not None:
        entries[transparent, 3] = 0
    return Palette(entries=entries, trns_length=n if transparent is not None else None)


def indexed_doc(size: Size = SIZE, transparent: int | None = 247, n: int = 256, fill: int = 1):
    palette = make_palette(n, transparent)
    pixels = np.full((size.h, size.w), fill, dtype=np.uint8)
    return Document(
        size=size,
        kind=PixelKind.INDEX8,
        layers=[Layer(pixels=pixels, name="Background")],
        palette=palette,
        save_bit_depth=8,
    )


def rgba_doc(size: Size = SIZE):
    pixels = np.zeros((size.h, size.w, 4), dtype=np.uint8)
    return Document(
        size=size, kind=PixelKind.RGBA8, layers=[Layer(pixels=pixels, name="Background")]
    )


def reload_through_lump(doc: Document) -> Document:
    return picture_doc.document_from_picture(
        decode_picture(encode_picture(picture_doc.document_to_picture(doc)))
    )


GAPPY = np.array([[0, 1, 5, 4], [5, 0, 7, 8], [9, 10, 11, 5]], dtype=np.uint8)


def opened_as_truecolour(
    pixels: np.ndarray = GAPPY, palette: Palette | None = None
) -> Document:
    """An indexed picture put through the same conversion opening one as
    truecolour runs, so it is armed and remembers its indices. The transparent
    index is 5 and index 0 is an opaque colour in use, so a writeback that
    filled gaps with 0 or lost them to 0 cannot pass by accident."""
    h, w = pixels.shape
    doc = Document(
        size=Size(w, h),
        kind=PixelKind.INDEX8,
        layers=[Layer(pixels=pixels.copy(), name="Background")],
        palette=palette if palette is not None else make_palette(256, transparent=5),
        save_bit_depth=8,
        offsets=Point(-3, 17),
    )
    commands.convert_to_rgba(doc, restore_on_save=True)
    assert doc.kind is PixelKind.RGBA8 and doc.restore_indexed_on_save
    return doc


# ----------------------------------------------------------------------
# Round trip
# ----------------------------------------------------------------------


def test_round_trip_preserves_indices_and_gaps():
    """A gap in the source palette (alpha 0) becomes a post gap on write and
    comes back mapped onto `DEFAULT_TRANSPARENT_INDEX` on read: covered
    pixels keep their exact index, uncovered ones do not survive as whatever
    byte the decoder happened to leave in an untouched array."""
    pixels = np.array(
        [
            [1, 2, 247, 4],
            [5, 247, 7, 8],
            [9, 10, 11, 247],
        ],
        dtype=np.uint8,
    )
    doc = Document(
        size=SIZE,
        kind=PixelKind.INDEX8,
        layers=[Layer(pixels=pixels, name="Background")],
        palette=make_palette(256, transparent=247),
        save_bit_depth=8,
    )

    reloaded = reload_through_lump(doc)

    assert np.array_equal(reloaded.layers[0].pixels, pixels)
    assert reloaded.offsets == Point(0, 0)


@pytest.mark.parametrize("transparent", [5, 39, None])
def test_an_index_past_the_end_of_a_short_palette_is_written_as_a_gap(transparent):
    """Such an index displays as transparent (the LUTs are padded to 256), so
    the lump writes it as a post gap, the same as a transparent entry. Every
    other pixel keeps its exact index."""
    pixels = np.array([[1, 40, 2, 3], [45, 6, 39, 5], [7, 40, 0, 45]], dtype=np.uint8)
    doc = Document(
        size=SIZE,
        kind=PixelKind.INDEX8,
        layers=[Layer(pixels=pixels.copy(), name="Background")],
        palette=make_palette(40, transparent=transparent),
        save_bit_depth=8,
    )

    reloaded = reload_through_lump(doc).layers[0].pixels

    gap = pixels >= 40
    if transparent is not None:
        gap |= pixels == transparent
    assert np.array_equal(reloaded[gap], np.full(int(gap.sum()), DEFAULT_TRANSPARENT_INDEX))
    assert np.array_equal(reloaded[~gap], pixels[~gap])


def test_offsets_round_trip_through_the_picture_header():
    doc = indexed_doc(transparent=None)
    doc.offsets = Point(12, -34)

    reloaded = reload_through_lump(doc)

    assert reloaded.offsets == Point(12, -34)


# ----------------------------------------------------------------------
# Losses and refusals
# ----------------------------------------------------------------------


def test_an_opaque_indexed_sprite_loses_nothing():
    assert picture_doc.losses(indexed_doc(transparent=None)) == ()


def test_more_than_one_transparent_index_collapses_to_one_gap_and_loses_identity():
    """Both index 5 and index 247 are transparent; the write rule (alpha ==
    0 means a gap) cannot tell them apart, so both come back as the same
    reserved index and which one a pixel used is gone."""
    entries = make_palette(256, transparent=None).entries.copy()
    entries[5, 3] = 0
    entries[247, 3] = 0
    palette = Palette(entries=entries, trns_length=256)
    pixels = np.array([[5, 247]], dtype=np.uint8)
    doc = Document(
        size=Size(2, 1),
        kind=PixelKind.INDEX8,
        layers=[Layer(pixels=pixels, name="Background")],
        palette=palette,
        save_bit_depth=8,
    )

    assert picture_doc.MULTIPLE_TRANSPARENT_LOST in picture_doc.losses(doc)

    reloaded = reload_through_lump(doc)
    assert np.array_equal(
        reloaded.layers[0].pixels, np.array([[247, 247]], dtype=np.uint8)
    )


def test_partial_alpha_becomes_fully_opaque_not_a_gap():
    """0 < alpha < 255 is not zero, so decision 4's write rule (`alpha != 0`
    means covered) makes it opaque, never a gap."""
    entries = make_palette(256, transparent=None).entries.copy()
    entries[9, 3] = 128
    palette = Palette(entries=entries, trns_length=256)
    pixels = np.array([[9, 0]], dtype=np.uint8)
    doc = Document(
        size=Size(2, 1),
        kind=PixelKind.INDEX8,
        layers=[Layer(pixels=pixels, name="Background")],
        palette=palette,
        save_bit_depth=8,
    )

    assert picture_doc.PALETTE_PARTIAL_ALPHA_LOST in picture_doc.losses(doc)

    img = picture_doc.document_to_picture(doc)
    assert img.covered[0, 0]


def test_truecolour_document_is_refused_with_a_readable_message():
    doc = rgba_doc()
    assert picture_doc.refusal(doc) == picture_doc.TRUECOLOUR_REFUSED
    with pytest.raises(DoomLumpError, match="convert to indexed"):
        picture_doc.document_to_picture(doc)


def test_oversized_dimensions_are_refused():
    size = Size(MAX_DIMENSION + 1, 1)
    palette = make_palette(2, transparent=None)
    pixels = np.zeros((1, MAX_DIMENSION + 1), dtype=np.uint8)
    doc = Document(
        size=size,
        kind=PixelKind.INDEX8,
        layers=[Layer(pixels=pixels, name="Background")],
        palette=palette,
        save_bit_depth=1,
    )

    assert picture_doc.refusal(doc) == picture_doc.OVERSIZED_REFUSED
    with pytest.raises(DoomLumpError):
        picture_doc.document_to_picture(doc)


def test_offset_outside_int16_range_is_refused():
    doc = indexed_doc(transparent=None)
    doc.offsets = Point(40000, 0)

    assert picture_doc.refusal(doc) == picture_doc.OFFSET_REFUSED
    with pytest.raises(DoomLumpError, match="16-bit"):
        picture_doc.document_to_picture(doc)


def test_a_covered_pixel_genuinely_using_the_reserved_index_is_warned_about():
    img = PictureImage(
        width=2,
        height=1,
        left=0,
        top=0,
        indices=np.array([[1, DEFAULT_TRANSPARENT_INDEX]], dtype=np.uint8),
        covered=np.array([[True, True]], dtype=bool),
    )

    doc = picture_doc.document_from_picture(img)

    assert any(str(DEFAULT_TRANSPARENT_INDEX) in w for w in doc.warnings)
    assert doc.layers[0].pixels[0, 1] == DEFAULT_TRANSPARENT_INDEX


def test_png_metadata_is_reported_but_grab_is_not_named_since_offsets_survive():
    doc = indexed_doc(transparent=None)
    doc.source = SourceInfo(
        color_type=3,
        bit_depth=8,
        ancillary=(("grAb", b"\x00" * 8), ("pHYs", b"\x00" * 9)),
    )

    reported = picture_doc.losses(doc)

    assert picture_doc.METADATA_LOST.format(chunks="pHYs") in reported
    assert not any("grAb" in sentence for sentence in reported)


def test_losses_never_flattens_the_document(monkeypatch):
    doc = indexed_doc(transparent=247)
    armed = opened_as_truecolour()

    def refuse(*args, **kwargs):
        raise AssertionError("losses() must not flatten")

    monkeypatch.setattr(picture_doc, "save_flatten", refuse)
    monkeypatch.setattr(picture_doc, "writeback_to_source_palette", refuse)
    picture_doc.losses(doc)  # must not raise
    assert picture_doc.losses(armed) == ()


def test_the_plan_the_dialog_reads_is_the_plan_the_encoder_writes():
    for doc in (
        indexed_doc(transparent=247),
        indexed_doc(transparent=None),
        rgba_doc(),
        opened_as_truecolour(),
    ):
        plan_without_flat = picture_doc._write_plan(doc)
        if plan_without_flat.refusal is None:
            flat = save_flatten(doc)
            plan_with_flat = picture_doc._write_plan(doc, flat)
            assert plan_without_flat.drops == plan_with_flat.drops
            assert plan_without_flat.refusal == plan_with_flat.refusal


# ----------------------------------------------------------------------
# The writeback into a source palette
# ----------------------------------------------------------------------


def test_a_picture_opened_as_truecolour_saves_back_onto_its_own_indices():
    """Without this the window's own "saving puts it back in its own palette"
    note is a lie for a Doom picture."""
    img = picture_doc.document_to_picture(opened_as_truecolour())

    covered = GAPPY != 5
    assert np.array_equal(img.covered, covered)
    assert np.array_equal(img.indices[covered], GAPPY[covered])
    assert (img.left, img.top) == (-3, 17)

    reloaded = picture_doc.document_from_picture(
        decode_picture(encode_picture(img)), transparent_index=5
    )
    assert np.array_equal(reloaded.layers[0].pixels, GAPPY)
    assert reloaded.offsets == Point(-3, 17)


def test_a_duplicated_palette_colour_comes_back_on_the_index_it_left():
    """Index 200 is the same colour as index 3, all four channels, as in
    doom.wad's own palette. By colour alone the pixel would move to 3; the
    remembered indices are what bring it back to 200."""
    entries = make_palette(256, transparent=5).entries.copy()
    entries[200] = entries[3]
    palette = Palette(entries=entries, trns_length=256)
    pixels = np.array([[200, 3, 5, 200]], dtype=np.uint8)

    img = picture_doc.document_to_picture(opened_as_truecolour(pixels, palette))

    assert img.indices[0, [0, 1, 3]].tolist() == [200, 3, 200]
    assert img.covered[0].tolist() == [True, True, False, True]


def test_a_picture_that_has_outgrown_its_palette_is_refused_at_save(tmp_path):
    """A picture has no truecolour form to fall back to, unlike a BMP, so the
    save refuses rather than requantising, and the file on disk survives."""
    out = tmp_path / "sprite.lmp"
    out.write_bytes(b"the file that was here")
    doc = opened_as_truecolour()
    doc.layers[0].pixels[0, 0] = (1, 2, 3, 255)

    assert picture_doc.losses(doc) == ()
    with pytest.raises(DoomLumpError) as caught:
        picture_doc.save(doc, out)
    assert str(caught.value) == picture_doc.PALETTE_OUTGROWN_REFUSED
    assert isinstance(caught.value, SaveRefusal)
    assert picture_doc.refusal(doc) is None
    assert out.read_bytes() == b"the file that was here"


@pytest.mark.parametrize("transparent", [5, None], ids=["gap_entry", "no_gap_entry"])
def test_an_erased_pixel_saves_as_a_gap_whatever_rgb_it_kept(transparent):
    """The Eraser keeps RGB under alpha 0, a colour no palette entry holds,
    so an erased truecolour picture used to be refused as outgrown. A
    transparent pixel is a gap by the format's own rule, so it saves as one,
    with or without a transparent entry in the palette, and nothing is
    reported lost.

    Revert: drop the alpha-0 stand-in from `_write_plan`. The erased colour
    matches no entry and the save refuses as outgrown.
    """
    doc = opened_as_truecolour(palette=make_palette(256, transparent=transparent))
    doc.layers[0].pixels[0, 1] = (11, 246, 5, 0)

    assert picture_doc.losses(doc) == ()
    img = picture_doc.document_to_picture(doc)

    covered = GAPPY != 5 if transparent == 5 else np.ones(GAPPY.shape, dtype=bool)
    covered[0, 1] = False
    assert np.array_equal(img.covered, covered)
    assert np.array_equal(img.indices[covered], GAPPY[covered])


def test_a_truecolour_picture_with_its_writeback_disarmed_is_still_refused():
    """The flag decides, not the remembered palette: a document converted
    deliberately still carries one, and is promised a truecolour save."""
    doc = opened_as_truecolour()
    doc.restore_indexed_on_save = False

    assert picture_doc.refusal(doc) == picture_doc.TRUECOLOUR_REFUSED
    with pytest.raises(DoomLumpError, match="convert to indexed"):
        picture_doc.document_to_picture(doc)


def test_an_armed_picture_is_still_refused_when_oversized():
    pixels = np.zeros((1, MAX_DIMENSION + 1), dtype=np.uint8)
    doc = opened_as_truecolour(pixels)

    assert picture_doc.refusal(doc) == picture_doc.OVERSIZED_REFUSED
    with pytest.raises(DoomLumpError, match=str(MAX_DIMENSION)):
        picture_doc.document_to_picture(doc)


def test_an_armed_pictures_losses_read_the_palette_it_goes_back_into():
    """`doc.palette` is `None` while the document is truecolour, so reading
    it would report nothing for exactly the documents the writeback is for."""
    entries = make_palette(256, transparent=5).entries.copy()
    entries[9, 3] = 128
    entries[247, 3] = 0
    doc = opened_as_truecolour(palette=Palette(entries=entries, trns_length=256))

    reported = picture_doc.losses(doc)

    assert picture_doc.PALETTE_PARTIAL_ALPHA_LOST in reported
    assert picture_doc.MULTIPLE_TRANSPARENT_LOST in reported


# ----------------------------------------------------------------------
# File-level entry points
# ----------------------------------------------------------------------


def test_saving_and_loading_round_trips_through_a_real_file(tmp_path):
    out = tmp_path / "sprite.lmp"
    doc = indexed_doc(transparent=247)
    doc.offsets = Point(5, -2)

    picture_doc.save(doc, out)
    reloaded = picture_doc.load(out)

    assert np.array_equal(reloaded.layers[0].pixels, doc.layers[0].pixels)
    assert reloaded.offsets == Point(5, -2)
    assert not list(tmp_path.glob(".*tmp"))


def test_a_flat_shaped_file_opened_as_a_picture_gets_a_helpful_message(tmp_path):
    out = tmp_path / "floor.lmp"
    out.write_bytes(bytes(4096))  # a plain 64x64 flat's worth of zero bytes

    with pytest.raises(DoomLumpError, match="flat"):
        picture_doc.load(out)


# ----------------------------------------------------------------------
# A reserved index other than the default
# ----------------------------------------------------------------------


def _five_and_247_picture() -> PictureImage:
    """Covered pixels using both 5 and 247, plus two gaps: the fixture that
    tells "the reserved index is a parameter" apart from "it is still 247"."""
    return PictureImage(
        width=4,
        height=2,
        left=0,
        top=0,
        indices=np.array([[5, 247, 9, 0], [5, 5, 247, 0]], dtype=np.uint8),
        covered=np.array(
            [[True, True, True, False], [True, True, True, False]], dtype=bool
        ),
    )


def test_a_chosen_transparent_index_is_the_one_gaps_map_onto():
    doc = picture_doc.document_from_picture(
        _five_and_247_picture(), transparent_index=5
    )

    pixels = doc.layers[0].pixels
    assert pixels[0, 3] == 5 and pixels[1, 3] == 5
    assert doc.palette.transparent_indices == (5,)
    assert doc.palette.alphas[247] == 255
    assert doc.palette.alphas[5] == 0


def test_the_ambiguity_warning_counts_and_names_the_chosen_index():
    doc = picture_doc.document_from_picture(
        _five_and_247_picture(), transparent_index=5
    )

    assert doc.warnings == [
        picture_doc.AMBIGUOUS_INDEX_WARNING.format(count=3, index=5)
    ]
    assert "index 5," in doc.warnings[0]
    assert "247" not in doc.warnings[0]


def test_the_default_still_reserves_247_and_warns_about_it():
    doc = picture_doc.document_from_picture(_five_and_247_picture())

    assert doc.palette.transparent_indices == (DEFAULT_TRANSPARENT_INDEX,)
    assert doc.warnings == [
        picture_doc.AMBIGUOUS_INDEX_WARNING.format(count=2, index=247)
    ]


@pytest.mark.parametrize("index", [0, 255])
def test_both_ends_of_the_palette_are_valid_transparent_indices(index):
    doc = picture_doc.document_from_picture(
        _five_and_247_picture(), transparent_index=index
    )

    assert doc.palette.transparent_indices == (index,)
    assert doc.palette.trns_length == index + 1
    assert doc.layers[0].pixels[0, 3] == index


@pytest.mark.parametrize("index", [-1, 256, True, 5.0, "5"])
def test_an_out_of_range_transparent_index_is_refused_readably(index):
    """-1 would otherwise silently reserve entry 255 and 256 raises numpy's
    `IndexError`: two different wrong outcomes, neither one a sentence."""
    with pytest.raises(DoomLumpError, match="0 to 255"):
        picture_doc.document_from_picture(
            _five_and_247_picture(), transparent_index=index
        )


def test_load_threads_the_chosen_index_through_a_real_file(tmp_path):
    out = tmp_path / "sprite.lmp"
    doc = indexed_doc(transparent=247)
    doc.layers[0].pixels[0, 0] = 247  # a gap once written
    picture_doc.save(doc, out)

    reloaded = picture_doc.load(out, transparent_index=5)

    assert reloaded.palette.transparent_indices == (5,)
    assert reloaded.layers[0].pixels[0, 0] == 5
    assert reloaded.layers[0].pixels[0, 1] == 1


def test_load_refuses_a_bad_index_before_reading_the_file(tmp_path):
    with pytest.raises(DoomLumpError, match="0 to 255"):
        picture_doc.load(tmp_path / "missing.lmp", transparent_index=256)


def test_the_load_options_marker_names_the_keyword_load_accepts():
    import inspect

    params = inspect.signature(picture_doc.load).parameters
    for name in picture_doc.LOAD_OPTIONS:
        assert params[name].kind is inspect.Parameter.KEYWORD_ONLY


def test_a_one_layer_animation_names_the_timing_a_picture_drops(tmp_path):
    """A picture lump has no frames, so one layer's delay or loop count is
    lost and said so, a one-frame APNG's as timing rather than as `acTL,
    fcTL`; a stack and a still GIF's loop 1 are not.

    Revert: drop the `still_timing_loss` append from `picture_doc._write_plan`.
    The delay case comes back without it.
    """
    tf.check_still_timing(
        picture_doc.losses,
        tmp_path,
        names_source_chunks=True,
        indexed=True,
        refusal=picture_doc.refusal,
    )
