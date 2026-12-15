"""Document <-> PNG bridge tests.

Input fixtures are hand-built in tests/png_fixtures.py rather than produced by
our own encoder, so a decode bug cannot hide behind a matching encode bug.

Several cases here exist specifically because the corpus gate cannot reach
them: every corpus document is single-layer and none of the RGB files carry
sBIT, so colour type promotion, chunk invalidation, multi-layer save and the
"Document that never came from a file" path are fixture-tested only.
"""

from __future__ import annotations

import os
import struct
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from daubed.core.document import Document, SourceInfo
from daubed.core.geometry import Point, Size
from daubed.core.history import commands
from daubed.core.layer import Layer, PixelKind
from daubed.core.palette import Palette
from daubed.core.resolution import Resolution, ResolutionUnit
from daubed.io import png_chunks, png_codec, png_doc
from daubed.io.ext_chunks import build_grab
from daubed.io.png_doc import document_from_png, document_to_png, load, save
from tests import png_fixtures


def _pre_idat_order(data: bytes) -> list[str]:
    order = []
    for chunk in png_chunks.read_chunks(data):
        if chunk.type == "IDAT":
            break
        if chunk.type != "IHDR":
            order.append(chunk.type)
    return order


def _round_trip(data: bytes):
    """decode -> Document -> PngImage -> encode -> decode."""
    img1 = png_codec.decode(data)
    doc = document_from_png(img1)
    reencoded = png_codec.encode(document_to_png(doc))
    return img1, doc, reencoded, png_codec.decode(reencoded)


# ----------------------------------------------------------------------
# The four real-world sprite shapes
# ----------------------------------------------------------------------


def _fixture_for(color_type, bit_depth, seed=0):
    rng = np.random.default_rng(seed)
    h, w = 5, 7
    if color_type == 3:
        n_entries = 16 if bit_depth == 4 else 256
        max_index = (1 << bit_depth) - 1
        pixels = rng.integers(0, min(max_index + 1, n_entries), (h, w), dtype=np.uint8)
        palette = bytes(rng.integers(0, 256, size=n_entries * 3, dtype=np.uint8))
        trns = bytes(rng.integers(0, 256, size=n_entries, dtype=np.uint8))
        return png_fixtures.build_png(
            w, h, bit_depth, 3, pixels, palette=palette, trns=trns
        )
    channels = {2: 3, 6: 4}[color_type]
    pixels = rng.integers(0, 256, size=(h, w, channels), dtype=np.uint8)
    return png_fixtures.build_png(w, h, bit_depth, color_type, pixels)


@pytest.mark.parametrize(
    "color_type,bit_depth", [(3, 8), (6, 8), (2, 8), (3, 4)]
)
def test_every_corpus_shape_round_trips_through_a_document(color_type, bit_depth):
    data = _fixture_for(color_type, bit_depth)
    img1, doc, _reencoded, img2 = _round_trip(data)

    assert img2.color_type == img1.color_type
    assert img2.bit_depth == img1.bit_depth
    assert img2.palette == img1.palette
    assert img2.trns == img1.trns
    assert img2.chunk_order == img1.chunk_order
    assert np.array_equal(img2.pixels, img1.pixels)
    assert doc.size == Size(img1.width, img1.height)


def test_indexed_import_builds_an_indexed_document_with_the_palette():
    data = _fixture_for(3, 8)
    img = png_codec.decode(data)
    doc = document_from_png(img)

    assert doc.kind is PixelKind.INDEX8
    assert doc.palette is not None
    assert doc.palette.to_rgb_bytes() == img.palette
    assert doc.palette.to_alpha_bytes() == img.trns
    assert len(doc.layers) == 1
    assert np.array_equal(doc.layers[0].pixels, img.pixels)


def test_rgb_import_widens_to_rgba_in_memory_but_saves_back_as_rgb():
    """Indices are authoritative only for indexed documents; truecolour is
    held as RGBA internally, which must not change the file's colour type."""
    data = _fixture_for(2, 8)
    img1, doc, _re, img2 = _round_trip(data)

    assert doc.kind is PixelKind.RGBA8
    assert doc.layers[0].pixels.shape[2] == 4
    assert (doc.layers[0].pixels[:, :, 3] == 255).all()
    assert img2.color_type == 2
    assert img2.pixels.shape[2] == 3
    assert np.array_equal(img2.pixels, img1.pixels)


def test_short_palette_and_length_one_trns_survive_verbatim():
    """Real files often have a short PLTE or a length-1 tRNS; both are
    preserved rather than normalised to 256."""
    rng = np.random.default_rng(3)
    pixels = rng.integers(0, 5, size=(4, 4), dtype=np.uint8)
    palette = bytes(rng.integers(0, 256, size=15, dtype=np.uint8))  # 5 entries
    trns = bytes([0])  # length 1
    data = png_fixtures.build_png(4, 4, 8, 3, pixels, palette=palette, trns=trns)

    _img1, doc, _re, img2 = _round_trip(data)
    assert doc.palette is not None
    assert len(doc.palette) == 5
    assert doc.palette.trns_length == 1
    assert img2.palette == palette
    assert img2.trns == trns


def test_four_bit_indexed_stays_four_bit():
    data = _fixture_for(3, 4)
    _img1, doc, _re, img2 = _round_trip(data)
    assert doc.save_bit_depth == 4
    assert img2.bit_depth == 4


def test_grab_offsets_survive_and_reach_the_document():
    rng = np.random.default_rng(4)
    pixels = rng.integers(0, 256, size=(3, 3, 4), dtype=np.uint8)
    data = png_fixtures.build_png(
        3, 3, 8, 6, pixels, extra_chunks=(("before_plte", "grAb", build_grab(-7, 12)),)
    )
    _img1, doc, _re, img2 = _round_trip(data)
    assert doc.offsets == Point(-7, 12)
    assert img2.grab == (-7, 12)


def test_grab_with_a_bad_crc_still_loads_and_is_repaired_on_save():
    """Mirrors the real files Pillow refuses outright."""
    pixels = np.zeros((2, 2, 4), dtype=np.uint8)
    idat = png_chunks.read_chunks(png_fixtures.build_png(2, 2, 8, 6, pixels))[1]
    data = (
        png_fixtures.PNG_SIGNATURE
        + png_fixtures.raw_chunk("IHDR", png_fixtures.build_ihdr(2, 2, 8, 6))
        + png_fixtures.raw_chunk_bad_crc("grAb", build_grab(4, 5))
        + png_fixtures.raw_chunk("IDAT", idat.data)
        + png_fixtures.raw_chunk("IEND", b"")
    )

    _img1, doc, reencoded, img2 = _round_trip(data)
    assert doc.offsets == Point(4, 5)
    assert any("bad CRC" in w for w in doc.warnings)
    assert img2.grab == (4, 5)
    grab_chunk = [c for c in png_chunks.read_chunks(reencoded) if c.type == "grAb"][0]
    assert grab_chunk.crc_ok


def test_setting_offsets_inserts_a_grab_chunk_before_plte():
    data = _fixture_for(3, 8)
    doc = document_from_png(png_codec.decode(data))
    assert doc.offsets is None

    doc.offsets = Point(16, 32)
    reencoded = png_codec.encode(document_to_png(doc))
    order = _pre_idat_order(reencoded)

    assert "grAb" in order
    assert order.index("grAb") < order.index("PLTE")
    assert png_codec.decode(reencoded).grab == (16, 32)


def test_setting_offsets_lands_before_plte_even_with_other_chunks_present():
    """Regression: an earlier slot-rebuild indexed into a parallel ancillary
    list, which desynchronised as soon as anything was inserted partway
    through. With a bKGD present the new grAb landed after PLTE instead."""
    rng = np.random.default_rng(31)
    pixels = rng.integers(0, 16, size=(4, 4), dtype=np.uint8)
    palette = bytes(rng.integers(0, 256, size=48, dtype=np.uint8))
    data = png_fixtures.build_png(
        4,
        4,
        8,
        3,
        pixels,
        palette=palette,
        extra_chunks=(
            ("before_plte", "sRGB", bytes([0])),
            ("after_plte", "bKGD", bytes([0, 3])),
        ),
    )
    img1 = png_codec.decode(data)
    doc = document_from_png(img1)
    doc.offsets = Point(9, 9)
    reencoded = png_codec.encode(document_to_png(doc))

    order = _pre_idat_order(reencoded)
    assert order == ["sRGB", "grAb", "PLTE", "bKGD"]

    # Every payload still belongs to the chunk it was read from: the failure
    # mode this guards against swaps them rather than merely reordering.
    by_type = {c.type: c.data for c in png_chunks.read_chunks(reencoded)}
    assert by_type["sRGB"] == bytes([0])
    assert by_type["bKGD"] == bytes([0, 3])
    assert png_codec.decode(reencoded).grab == (9, 9)


def test_saving_repeatedly_does_not_accumulate_duplicate_warnings():
    """Saving doesn't consume the condition that produced the warning, so
    without a guard a long session piles up hundreds of identical entries.
    Every other test saves exactly once, so only this one can see it."""
    rng = np.random.default_rng(32)
    pixels = rng.integers(0, 256, size=(4, 4, 3), dtype=np.uint8)
    data = png_fixtures.build_png(4, 4, 8, 2, pixels)
    doc = document_from_png(png_codec.decode(data))
    doc.layers[0].pixels[0, 0, 3] = 128  # forces the ct2 -> ct6 promotion
    doc.layers[0].touch()

    for _ in range(5):
        document_to_png(doc)

    promotions = [w for w in doc.warnings if "colour type changed" in w]
    assert len(promotions) == 1


def test_clearing_offsets_removes_the_grab_chunk():
    rng = np.random.default_rng(5)
    pixels = rng.integers(0, 256, size=(3, 3, 4), dtype=np.uint8)
    data = png_fixtures.build_png(
        3, 3, 8, 6, pixels, extra_chunks=(("before_plte", "grAb", build_grab(1, 2)),)
    )
    doc = document_from_png(png_codec.decode(data))
    doc.offsets = None
    reencoded = png_codec.encode(document_to_png(doc))
    assert "grAb" not in _pre_idat_order(reencoded)


# ----------------------------------------------------------------------
# The two early save-path defects
# ----------------------------------------------------------------------


def test_a_document_with_no_source_info_saves_an_openable_indexed_png():
    """The empty-chunk_order defect: chunk reconstruction driven purely off a
    recorded order emitted an indexed PNG with *no PLTE at all*, which nothing
    can open. Reachable by any document not loaded from a file."""
    palette = Palette.from_rgb_bytes(bytes(range(48)), bytes([0] + [255] * 15))
    doc = Document(
        size=Size(4, 3),
        kind=PixelKind.INDEX8,
        layers=[Layer(pixels=np.arange(12, dtype=np.uint8).reshape(3, 4))],
        palette=palette,
    )
    assert doc.source is None

    reencoded = png_codec.encode(document_to_png(doc))
    order = _pre_idat_order(reencoded)
    assert order[0] == "PLTE"
    assert order[1] == "tRNS"

    redecoded = png_codec.decode(reencoded)  # must not raise
    assert redecoded.color_type == 3
    assert redecoded.palette == palette.to_rgb_bytes()
    assert np.array_equal(redecoded.pixels, doc.layers[0].pixels)


def test_a_new_indexed_document_with_no_trns_still_gets_a_plte():
    palette = Palette.from_rgb_bytes(bytes(range(48)))
    doc = Document(
        size=Size(2, 2),
        kind=PixelKind.INDEX8,
        layers=[Layer(pixels=np.zeros((2, 2), dtype=np.uint8))],
        palette=palette,
    )
    reencoded = png_codec.encode(document_to_png(doc))
    assert _pre_idat_order(reencoded) == ["PLTE"]


def test_an_rgb_save_emits_exactly_three_channels():
    """The second defect: encode() never checked channel count against colour
    type, so a mismatch died inside scanline filtering instead of at the seam
    that pairs an array with a colour type."""
    data = _fixture_for(2, 8)
    doc = document_from_png(png_codec.decode(data))
    img = document_to_png(doc)
    assert img.color_type == 2
    assert img.pixels.ndim == 3 and img.pixels.shape[2] == 3


def test_a_channel_count_mismatch_is_caught_at_the_seam(monkeypatch):
    """Today `validate()` catches a kind mismatch before this guard can fire,
    so the guard is reached by making the flatten return a wrongly-shaped
    array, which is exactly the future mistake it exists to catch, a code
    path pairing an array with a colour type it doesn't match.

    Without it the mismatch dies inside scanline filtering with a message
    about strides rather than about the file being saved.
    """
    doc = Document(
        size=Size(2, 2),
        kind=PixelKind.RGBA8,
        layers=[Layer(pixels=np.zeros((2, 2, 4), dtype=np.uint8))],
        source=SourceInfo(color_type=2, bit_depth=8),
    )
    doc.layers[0].pixels[:, :, 3] = 255

    # Two channels where the chosen colour type (RGB) needs three.
    monkeypatch.setattr(
        png_doc, "save_flatten", lambda *a, **k: np.zeros((2, 2, 2), dtype=np.uint8)
    )
    with pytest.raises(png_chunks.PngError, match="channels"):
        document_to_png(doc)


# ----------------------------------------------------------------------
# Colour type promotion: unreachable by the corpus
# ----------------------------------------------------------------------


def test_rgb_with_sbit_painted_with_alpha_promotes_to_rgba_and_drops_sbit():
    """The malformed-output guard the corpus cannot catch: sBIT is 3 bytes on
    indexed and 4 on RGBA, and a corpus round trip never changes a file's
    colour type, so only a fixture that paints reaches this."""
    rng = np.random.default_rng(6)
    pixels = rng.integers(0, 256, size=(4, 4, 3), dtype=np.uint8)
    data = png_fixtures.build_png(
        4,
        4,
        8,
        2,
        pixels,
        extra_chunks=(("before_plte", "sBIT", bytes([8, 8, 8])),),
    )
    doc = document_from_png(png_codec.decode(data))
    assert "sBIT" in [name for name, _ in doc.source.ancillary]

    # Paint a partially transparent pixel.
    doc.layers[0].pixels[0, 0, 3] = 128
    doc.layers[0].touch()

    reencoded = png_codec.encode(document_to_png(doc))
    redecoded = png_codec.decode(reencoded)  # must re-decode cleanly

    assert redecoded.color_type == 6
    assert "sBIT" not in _pre_idat_order(reencoded)
    assert any("colour type changed" in w for w in doc.warnings)
    assert redecoded.pixels[0, 0, 3] == 128


def test_an_untouched_rgb_file_with_sbit_keeps_both_its_colour_type_and_sbit():
    rng = np.random.default_rng(7)
    pixels = rng.integers(0, 256, size=(4, 4, 3), dtype=np.uint8)
    data = png_fixtures.build_png(
        4, 4, 8, 2, pixels, extra_chunks=(("before_plte", "sBIT", bytes([8, 8, 8])),)
    )
    _img1, doc, reencoded, img2 = _round_trip(data)
    assert img2.color_type == 2
    assert "sBIT" in _pre_idat_order(reencoded)
    assert not any("colour type changed" in w for w in doc.warnings)


# ----------------------------------------------------------------------
# Saving a document that was opened as truecolour from an indexed file
# ----------------------------------------------------------------------


def _opened_as_truecolour(data: bytes):
    """The document `load_path` builds with the truecolour-open preference on."""
    doc = document_from_png(png_codec.decode(data))
    commands.convert_to_rgba(doc, restore_on_save=True)
    return doc


def test_a_converted_document_writes_its_indexed_file_back():
    data = _fixture_for(3, 8)
    img1 = png_codec.decode(data)
    doc = _opened_as_truecolour(data)
    assert doc.kind is PixelKind.RGBA8

    img2 = png_codec.decode(png_codec.encode(document_to_png(doc)))
    assert img2.color_type == 3
    assert img2.palette == img1.palette
    assert img2.trns == img1.trns
    assert np.array_equal(img2.pixels, img1.pixels)


def test_a_converted_four_bit_document_saves_back_at_four_bit():
    """`validate()` pins a truecolour document to depth 8, so a save reading
    `doc.save_bit_depth` would widen a 4-bit sprite on the way out."""
    data = _fixture_for(3, 4)
    doc = _opened_as_truecolour(data)
    assert doc.save_bit_depth == 8

    img2 = png_codec.decode(png_codec.encode(document_to_png(doc)))
    assert img2.bit_depth == 4


def test_a_converted_document_keeps_sbit_and_its_chunk_order():
    """The dropped-chunk rules run off what is actually written. Read before
    the writeback is known, they see colour type 3 becoming 6 and depth 4
    becoming 8 (two changes that are not happening) and strip the chunks
    that depend on either."""
    rng = np.random.default_rng(11)
    pixels = rng.integers(0, 16, size=(4, 4), dtype=np.uint8)
    data = png_fixtures.build_png(
        4,
        4,
        4,
        3,
        pixels,
        palette=bytes(rng.integers(0, 256, size=48, dtype=np.uint8)),
        trns=bytes(rng.integers(0, 256, size=16, dtype=np.uint8)),
        extra_chunks=(("before_plte", "sBIT", bytes([4, 4, 4])),),
    )
    doc = _opened_as_truecolour(data)

    reencoded = png_codec.encode(document_to_png(doc))
    assert "sBIT" in _pre_idat_order(reencoded)
    assert _pre_idat_order(reencoded) == _pre_idat_order(data)


def test_a_converted_document_gains_no_colour_type_warning():
    """The save must not report a change it did not make, and must not mutate
    the document to do it."""
    doc = _opened_as_truecolour(_fixture_for(3, 8))
    document_to_png(doc)
    assert doc.warnings == []
    assert doc.kind is PixelKind.RGBA8
    assert doc.palette is None


# ----------------------------------------------------------------------
# INVALIDATED_BY["palette edit"]: bKGD/hIST name indices into the palette,
# so they go when the entry count changes or the indices are renumbered, and
# stay through a same-length recolour, which keeps every index.
# ----------------------------------------------------------------------


def _indexed_fixture_with_bkgd(seed: int = 40) -> bytes:
    rng = np.random.default_rng(seed)
    pixels = rng.integers(0, 16, size=(4, 4), dtype=np.uint8)
    palette = bytes(rng.integers(0, 256, size=48, dtype=np.uint8))
    return png_fixtures.build_png(
        4,
        4,
        8,
        3,
        pixels,
        palette=palette,
        extra_chunks=(("after_plte", "bKGD", bytes([0, 3])),),
    )


def test_trns_survives_a_palette_edit():
    """`INVALIDATED_BY["palette edit"]` also names `tRNS`, unlike `bKGD`/
    `hIST` it must never actually disappear: tRNS is a slot `_rebuild_slots`
    reconstructs as a literal marker (`entry in ("PLTE", "tRNS")`), never
    filtered against `dropped`, and `_insert_palette_slots` decides whether to
    keep it from the *live* palette's own alpha, not from this set. A palette
    edit changes what tRNS says, never whether it is written at all."""
    rng = np.random.default_rng(42)
    pixels = rng.integers(0, 16, size=(4, 4), dtype=np.uint8)
    palette = bytes(rng.integers(0, 256, size=48, dtype=np.uint8))
    trns = bytes([0, 255, 255, 255] + [255] * 12)
    data = png_fixtures.build_png(4, 4, 8, 3, pixels, palette=palette, trns=trns)

    doc = document_from_png(png_codec.decode(data))
    edited = doc.palette.with_entry(1, (9, 9, 9, 255))
    commands.set_palette(doc, edited)

    redecoded = png_codec.decode(png_codec.encode(document_to_png(doc)))
    assert redecoded.trns == edited.to_alpha_bytes()


def test_bkgd_survives_an_untouched_round_trip():
    """The regression case: a naive 'always drop bKGD on any save' would pass
    the test above and silently break every untouched file in the corpus
    carrying one."""
    doc = document_from_png(png_codec.decode(_indexed_fixture_with_bkgd()))

    reencoded = png_codec.encode(document_to_png(doc))
    assert "bKGD" in _pre_idat_order(reencoded)


def test_bkgd_survives_an_untouched_writeback_round_trip():
    """The writeback path (restore_indexed_on_save) saves through
    `writeback.palette`, not `doc.palette`, which is None while the document
    sits truecolour. Comparing `doc.palette` against `source.loaded_palette`
    directly would misread this untouched round trip as a palette edit and
    drop bKGD/hIST for a file nothing has touched."""
    doc = _opened_as_truecolour(_indexed_fixture_with_bkgd(seed=41))

    reencoded = png_codec.encode(document_to_png(doc))
    assert "bKGD" in _pre_idat_order(reencoded)


# ----------------------------------------------------------------------
# A chunk between PLTE and tRNS keeps its slot. The spec only orders tRNS
# after PLTE and before the image data, so a chunk it does not constrain can
# sit between them, and real sprite sets carry that order. tEXt rather than
# grAb, because grAb has its own rewrite path that could hide a slot bug.
# ----------------------------------------------------------------------

_TEXT = b"Comment\x00between"


def _between_fixture(between: tuple, after: tuple = (), seed: int = 90) -> bytes:
    rng = np.random.default_rng(seed)
    return png_fixtures.build_png(
        4,
        4,
        8,
        3,
        rng.integers(0, 16, size=(4, 4), dtype=np.uint8),
        palette=bytes(rng.integers(0, 256, size=48, dtype=np.uint8)),
        trns=bytes([0, 128, 255, 255]),
        extra_chunks=tuple(("between_plte_trns", t, d) for t, d in between)
        + tuple(("after_plte", t, d) for t, d in after),
    )


def test_an_untouched_round_trip_keeps_a_chunk_between_plte_and_trns():
    data = _between_fixture(between=(("tEXt", _TEXT),))
    assert _pre_idat_order(data) == ["PLTE", "tEXt", "tRNS"]

    _img1, _doc, reencoded, _img2 = _round_trip(data)
    assert _pre_idat_order(reencoded) == ["PLTE", "tEXt", "tRNS"]


def test_two_chunks_between_plte_and_trns_and_one_after_keep_their_order():
    """Catches a fix that keeps tRNS after the first chunk, or one that moves
    the chunks after tRNS together."""
    data = _between_fixture(
        between=(("tEXt", _TEXT), ("tIME", bytes([7, 234, 12, 15, 1, 2, 3]))),
        after=(("bKGD", bytes([3])),),
    )
    expected = ["PLTE", "tEXt", "tIME", "tRNS", "bKGD"]
    assert _pre_idat_order(data) == expected

    _img1, _doc, reencoded, _img2 = _round_trip(data)
    assert _pre_idat_order(reencoded) == expected


def test_a_palette_edit_that_drops_bkgd_from_between_keeps_trns_after_the_rest():
    """A longer palette renumbers nothing but changes the entry count, so bKGD
    goes. The edit keeps `trns_length` and a transparent entry, so tRNS is
    still written and has to land where it was, after tEXt."""
    data = _between_fixture(between=(("bKGD", bytes([3])), ("tEXt", _TEXT)))
    assert _pre_idat_order(data) == ["PLTE", "bKGD", "tEXt", "tRNS"]

    doc = document_from_png(png_codec.decode(data))
    loaded = doc.palette
    longer = np.vstack([loaded.entries, np.array([[1, 2, 3, 255]], dtype=np.uint8)])
    commands.set_palette(doc, Palette(entries=longer, trns_length=loaded.trns_length))
    assert doc.palette.trns_length == 4 and doc.palette.entries[0, 3] == 0

    order = _pre_idat_order(png_codec.encode(document_to_png(doc)))
    assert "bKGD" not in order  # the save took the drop path
    assert order == ["PLTE", "tEXt", "tRNS"]


def test_removing_every_alpha_drops_trns_and_keeps_the_chunk_after_plte():
    data = _between_fixture(between=(("tEXt", _TEXT),))
    doc = document_from_png(png_codec.decode(data))
    opaque = doc.palette.entries.copy()
    opaque[:, 3] = 255
    commands.set_palette(doc, Palette(entries=opaque))

    reencoded = png_codec.encode(document_to_png(doc))
    assert _pre_idat_order(reencoded) == ["PLTE", "tEXt"]


@pytest.mark.parametrize(
    "recorded",
    [
        ["tRNS", "PLTE", ("tEXt", _TEXT)],
        ["PLTE", ("tEXt", _TEXT), png_codec.IDAT_MARKER, "tRNS"],
        ["PLTE", "tRNS", ("tEXt", _TEXT), "tRNS"],
    ],
    ids=["trns-before-plte", "trns-after-idat", "two-trns"],
)
def test_a_recorded_trns_out_of_spec_order_is_repaired(recorded):
    """These orders reach the save only from a hand-written file or a `.daub`
    manifest, so the function is called directly."""
    slots = png_doc._insert_palette_slots(list(recorded), needs_plte=True, needs_trns=True)

    assert slots.count("tRNS") == 1
    assert slots.index("tRNS") == slots.index("PLTE") + 1


# ----------------------------------------------------------------------
# The exception carved out of that drop: a palette *reorder* is the one
# palette edit where bKGD and hIST have an exact answer, because a permutation
# preserves the colour multiset and the old-to-new index mapping is known.
# ----------------------------------------------------------------------


def _reorderable_fixture(seed: int = 50, *, hist: bool = True, bkgd_index: int = 3):
    """A well-formed indexed file carrying a one-byte bKGD and a full hIST.

    `_indexed_fixture_with_bkgd` deliberately carries the *two*-byte greyscale
    form on a colour-type-3 file, which is malformed and must be refused, so
    it cannot stand in here.
    """
    rng = np.random.default_rng(seed)
    pixels = rng.integers(0, 16, size=(4, 4), dtype=np.uint8)
    palette = bytes(rng.integers(0, 256, size=48, dtype=np.uint8))
    extra = [("after_plte", "bKGD", bytes([bkgd_index]))]
    if hist:
        counts = np.arange(100, 100 + 16, dtype=">u2").tobytes()
        extra.append(("after_plte", "hIST", counts))
    return png_fixtures.build_png(
        4, 4, 8, 3, pixels, palette=palette, extra_chunks=tuple(extra)
    )


def _sorted(doc, mode="hue"):
    from daubed.core import palette_sort

    order = palette_sort.sort_order(doc.palette, mode)
    assert commands.reorder_palette(doc, order) != (), "the fixture sorts to itself"
    return order


def _chunks_of(data: bytes) -> dict[str, bytes]:
    return {c.type: c.data for c in png_chunks.read_chunks(data)}


def test_a_reorder_remaps_bkgd_and_permutes_hist_instead_of_dropping_them():
    from daubed.core.palette_reorder import index_lut

    doc = document_from_png(png_codec.decode(_reorderable_fixture()))
    before_hist = np.frombuffer(dict(doc.source.ancillary)["hIST"], dtype=">u2")
    order = _sorted(doc)

    reencoded = png_codec.encode(document_to_png(doc))
    assert _pre_idat_order(reencoded) == ["PLTE", "bKGD", "hIST"]

    chunks = _chunks_of(reencoded)
    assert chunks["bKGD"] == bytes([int(index_lut(order)[3])])
    assert np.frombuffer(chunks["hIST"], dtype=">u2").tolist() == (
        before_hist[order].tolist()
    )


def test_a_reorder_followed_by_a_recolour_drops_both():
    """The carried order is now stale: it still describes the reorder, but the
    palette being written is no longer that permutation of the loaded one. The
    save path re-derives and compares rather than trusting the hint, so this
    falls back to the drop instead of writing a corrupt bKGD."""
    doc = document_from_png(png_codec.decode(_reorderable_fixture(seed=51)))
    _sorted(doc)
    commands.set_palette(doc, doc.palette.with_entry(1, (9, 9, 9, 255)))

    order_pre_idat = _pre_idat_order(png_codec.encode(document_to_png(doc)))
    assert "bKGD" not in order_pre_idat
    assert "hIST" not in order_pre_idat


def test_a_recolour_followed_by_a_reorder_drops_both():
    """The other ordering, and a different mechanism reaching the same answer:
    the composed order describes the recoloured palette, not the loaded one,
    so the comparison fails on the loaded side."""
    doc = document_from_png(png_codec.decode(_reorderable_fixture(seed=52)))
    commands.set_palette(doc, doc.palette.with_entry(1, (9, 9, 9, 255)))
    _sorted(doc)

    order_pre_idat = _pre_idat_order(png_codec.encode(document_to_png(doc)))
    assert "bKGD" not in order_pre_idat
    assert "hIST" not in order_pre_idat


def test_loading_a_longer_palette_drops_both_without_raising():
    """`permuted_palette` refuses an order whose length does not match the
    palette, so the length guard is what keeps this a drop rather than a raise
    inside the save path. The written palette can legitimately be a different
    length from the loaded one: attaching a 256-entry palette to a 16-entry
    document is a supported edit."""
    doc = document_from_png(png_codec.decode(_reorderable_fixture(seed=60)))
    _sorted(doc)
    commands.set_palette(doc, Palette(entries=np.full((256, 4), 255, dtype=np.uint8)))

    order_pre_idat = _pre_idat_order(png_codec.encode(document_to_png(doc)))
    assert "bKGD" not in order_pre_idat
    assert "hIST" not in order_pre_idat


def test_two_reorders_compose_rather_than_the_second_replacing_the_first():
    from daubed.core.palette_reorder import index_lut

    doc = document_from_png(png_codec.decode(_reorderable_fixture(seed=53)))
    _sorted(doc, "hue")
    _sorted(doc, "luminance")

    composed = doc.palette_order_since_load
    chunks = _chunks_of(png_codec.encode(document_to_png(doc)))
    assert chunks["bKGD"] == bytes([int(index_lut(composed)[3])])


def test_undoing_the_second_of_two_reorders_writes_the_first_ones_chunks():
    """What actually proves the hint survives undo. After undoing a *single*
    reorder the written and loaded palettes are equal, so the chunks come back
    verbatim whether or not the field round-tripped; only a second reorder
    leaves a state where the two orders differ."""
    from daubed.core.palette_reorder import index_lut

    doc = document_from_png(png_codec.decode(_reorderable_fixture(seed=54)))
    first = _sorted(doc, "hue")
    _sorted(doc, "luminance")
    doc.history.undo(doc)

    assert doc.palette_order_since_load == tuple(int(i) for i in first)
    chunks = _chunks_of(png_codec.encode(document_to_png(doc)))
    assert chunks["bKGD"] == bytes([int(index_lut(first)[3])])


def test_undoing_a_reorder_writes_the_file_back_byte_identical():
    original = _reorderable_fixture(seed=55)
    doc = document_from_png(png_codec.decode(original))
    _sorted(doc)
    doc.history.undo(doc)

    chunks = _chunks_of(png_codec.encode(document_to_png(doc)))
    assert chunks["bKGD"] == _chunks_of(original)["bKGD"]
    assert chunks["hIST"] == _chunks_of(original)["hIST"]


def test_a_bkgd_index_past_the_end_of_the_palette_survives_a_reorder():
    doc = document_from_png(
        png_codec.decode(_reorderable_fixture(seed=56, bkgd_index=200))
    )
    _sorted(doc)

    assert _chunks_of(png_codec.encode(document_to_png(doc)))["bKGD"] == bytes([200])


def test_a_malformed_hist_drops_while_a_valid_bkgd_is_still_remapped():
    from daubed.core.palette_reorder import index_lut

    rng = np.random.default_rng(57)
    pixels = rng.integers(0, 16, size=(4, 4), dtype=np.uint8)
    palette = bytes(rng.integers(0, 256, size=48, dtype=np.uint8))
    data = png_fixtures.build_png(
        4, 4, 8, 3, pixels,
        palette=palette,
        extra_chunks=(
            ("after_plte", "bKGD", bytes([3])),
            ("after_plte", "hIST", b"\x00\x0a"),  # one entry for sixteen
        ),
    )
    doc = document_from_png(png_codec.decode(data))
    order = _sorted(doc)

    reencoded = png_codec.encode(document_to_png(doc))
    assert "hIST" not in _pre_idat_order(reencoded)
    assert _chunks_of(reencoded)["bKGD"] == bytes([int(index_lut(order)[3])])


def test_a_writeback_save_of_an_untouched_file_keeps_both_verbatim():
    """The writeback path saves through `writeback.palette` while `doc.palette`
    is None. Asking `doc.palette` instead would read the reorder branch as a
    palette edit and drop both chunks from a file nothing has touched."""
    original = _reorderable_fixture(seed=58)
    doc = _opened_as_truecolour(original)

    chunks = _chunks_of(png_codec.encode(document_to_png(doc)))
    assert chunks["bKGD"] == _chunks_of(original)["bKGD"]
    assert chunks["hIST"] == _chunks_of(original)["hIST"]


# ----------------------------------------------------------------------
# A same-length recolour in place keeps every index, so bKGD and hIST pass
# through verbatim; an edit that renumbers the indices on a palette of the
# same length still drops them.
# ----------------------------------------------------------------------


def _assert_both_kept_verbatim(doc, original: bytes) -> None:
    chunks = _chunks_of(png_codec.encode(document_to_png(doc)))
    assert chunks.get("bKGD") == _chunks_of(original)["bKGD"]
    assert chunks.get("hIST") == _chunks_of(original)["hIST"]


def _assert_both_dropped(doc) -> None:
    order_pre_idat = _pre_idat_order(png_codec.encode(document_to_png(doc)))
    assert "bKGD" not in order_pre_idat
    assert "hIST" not in order_pre_idat


def _reversed_palette(doc) -> Palette:
    return Palette(entries=doc.palette.entries[::-1].copy())


@pytest.mark.parametrize("entries", [8, 32])
def test_attaching_a_palette_of_another_length_drops_both(entries):
    rng = np.random.default_rng(74)
    data = png_fixtures.build_png(
        4, 4, 8, 3, rng.integers(0, 8, size=(4, 4), dtype=np.uint8),
        palette=bytes(rng.integers(0, 256, size=48, dtype=np.uint8)),
        extra_chunks=(
            ("after_plte", "bKGD", bytes([3])),
            ("after_plte", "hIST", np.arange(16, dtype=">u2").tobytes()),
        ),
    )
    doc = document_from_png(png_codec.decode(data))
    assert {"bKGD", "hIST"} <= {name for name, _ in doc.source.ancillary}
    commands.set_palette(doc, Palette(entries=np.full((entries, 4), 255, dtype=np.uint8)))

    _assert_both_dropped(doc)


def test_an_in_place_recolour_keeps_bkgd_and_hist_verbatim():
    """The reported case: Recolour Entries, Convert to sRGB and an attached
    palette of the same length all rewrite entries and keep every index."""
    original = _reorderable_fixture(seed=70)
    doc = document_from_png(png_codec.decode(original))
    commands.set_palette(doc, doc.palette.with_entry(3, (9, 9, 9, 255)))

    assert doc.palette != doc.source.loaded_palette
    _assert_both_kept_verbatim(doc, original)


def test_a_same_length_remap_drops_both():
    """Every pixel moves to the nearest entry of the new palette, so index 3
    no longer names what it named in the file, even though the length held."""
    from daubed.core import palette_remap

    doc = document_from_png(png_codec.decode(_reorderable_fixture(seed=71)))
    commands.remap_palette(doc, palette_remap.remap(doc, _reversed_palette(doc)))

    assert len(doc.palette) == len(doc.source.loaded_palette)
    assert doc.palette_order_since_load is None
    _assert_both_dropped(doc)


def test_undoing_a_remap_lets_a_later_recolour_keep_both():
    from daubed.core import palette_remap

    original = _reorderable_fixture(seed=72)
    doc = document_from_png(png_codec.decode(original))
    commands.remap_palette(doc, palette_remap.remap(doc, _reversed_palette(doc)))
    doc.history.undo(doc)
    commands.set_palette(doc, doc.palette.with_entry(3, (9, 9, 9, 255)))

    _assert_both_kept_verbatim(doc, original)


def test_converting_back_to_indexed_on_a_same_length_palette_drops_both():
    doc = document_from_png(png_codec.decode(_reorderable_fixture(seed=73)))
    reversed_palette = _reversed_palette(doc)
    commands.convert_to_rgba(doc)
    commands.convert_to_indexed(doc, reversed_palette)

    assert doc.palette == reversed_palette
    _assert_both_dropped(doc)


def test_a_truecolour_file_converted_to_indexed_and_sorted_saves_without_crashing():
    """The release-blocker case. A colour-type-2 source has no PLTE, so
    `loaded_palette` is None, and re-deriving the permuted palette from it
    would raise inside the save path. Both chunks drop, since there is no
    loaded palette they could ever have been remapped against."""
    colours = np.array(
        [[10, 200, 30], [200, 10, 30], [30, 10, 200], [250, 250, 10]], dtype=np.uint8
    )
    pixels = colours[np.arange(16) % 4].reshape(4, 4, 3)
    data = png_fixtures.build_png(
        4, 4, 8, 2, pixels,
        extra_chunks=(("before_plte", "sRGB", bytes([0])),),
    )
    doc = document_from_png(png_codec.decode(data))
    assert doc.source.loaded_palette is None

    entries = np.zeros((4, 4), dtype=np.uint8)
    entries[:, :3] = colours
    entries[:, 3] = 255
    commands.convert_to_indexed(doc, Palette(entries=entries))
    _sorted(doc)

    reencoded = png_codec.encode(document_to_png(doc))
    assert png_codec.decode(reencoded).color_type == 3


def test_grab_survives_a_writeback_save():
    rng = np.random.default_rng(12)
    pixels = rng.integers(0, 4, size=(3, 3), dtype=np.uint8)
    data = png_fixtures.build_png(
        3,
        3,
        8,
        3,
        pixels,
        palette=bytes(rng.integers(0, 256, size=12, dtype=np.uint8)),
        trns=bytes([0, 255, 255, 255]),
        extra_chunks=(("before_plte", "grAb", build_grab(-7, 12)),),
    )
    doc = _opened_as_truecolour(data)
    img2 = png_codec.decode(png_codec.encode(document_to_png(doc)))
    assert img2.grab == (-7, 12)
    assert img2.color_type == 3


def test_an_off_palette_pixel_falls_back_to_truecolour_and_says_so():
    """The honest outcome once the content genuinely no longer fits: the file
    changes format, and the warning that says so is the whole reason the
    fallback is acceptable."""
    doc = _opened_as_truecolour(_fixture_for(3, 8))
    doc.layers[0].pixels[0, 0] = (1, 2, 3, 255)
    doc.layers[0].touch()

    img2 = png_codec.decode(png_codec.encode(document_to_png(doc)))
    assert img2.color_type in (2, 6)
    assert any("colour type changed" in w for w in doc.warnings)


def test_an_undone_conversion_saves_through_the_ordinary_indexed_path():
    """The flag stays set after an undo and must not matter: the guard is the
    document's kind, which the undo has already put back."""
    data = _fixture_for(3, 4)
    doc = _opened_as_truecolour(data)
    doc.history.undo(doc)

    assert doc.kind is PixelKind.INDEX8
    assert doc.restore_indexed_on_save is True
    img2 = png_codec.decode(png_codec.encode(document_to_png(doc)))
    assert img2.color_type == 3
    assert img2.bit_depth == 4


def test_a_second_save_does_not_keep_the_first_saves_colour_type_warning():
    """The condition is re-decided on every save, so the message has to be too.
    Paint off-palette, save as truecolour, undo, save again: the second file is
    genuinely indexed and must not be described as a colour type change."""
    doc = _opened_as_truecolour(_fixture_for(3, 8))
    doc.layers[0].pixels[0, 0] = (1, 2, 3, 255)
    doc.layers[0].touch()

    first = png_codec.decode(png_codec.encode(document_to_png(doc)))
    assert first.color_type in (2, 6)
    assert any("colour type changed" in w for w in doc.warnings)

    doc.history.undo(doc)
    second = png_codec.decode(png_codec.encode(document_to_png(doc)))
    assert second.color_type == 3
    assert not any("colour type changed" in w for w in doc.warnings)


def test_repeated_truecolour_saves_do_not_accumulate_the_warning():
    """The behaviour the old dedup existed for, kept: clearing before deciding
    covers it, because a message cannot pile up if it is removed each time."""
    doc = _opened_as_truecolour(_fixture_for(3, 8))
    doc.layers[0].pixels[0, 0] = (1, 2, 3, 255)
    doc.layers[0].touch()

    for _ in range(3):
        document_to_png(doc)
    assert sum("colour type changed" in w for w in doc.warnings) == 1


def test_a_load_time_warning_is_not_cleared_by_a_save():
    """Only the save's own colour-type message is re-stated. A warning about
    what the *file* lost on the way in stays true however often it is saved."""
    rng = np.random.default_rng(21)
    pixels = rng.integers(0, 256, size=(3, 3, 3), dtype=np.uint8)
    data = png_fixtures.build_png(3, 3, 8, 2, pixels, trns=bytes(6))
    doc = document_from_png(png_codec.decode(data))
    message = png_doc.TRNS_DROPPED_WARNING.format(color_type=2)
    assert message in doc.warnings
    # The save re-adds the tRNS message itself, so only a warning it never
    # states can show the filter kept it.
    doc.warnings.append("a load-time warning the save knows nothing about")

    document_to_png(doc)
    assert message in doc.warnings
    assert "a load-time warning the save knows nothing about" in doc.warnings


def test_an_explicitly_converted_document_saves_as_truecolour():
    """The command the derived-condition version of this feature would have
    broken: someone who chose Convert to Truecolour asked for a truecolour
    document and must be able to save one."""
    doc = document_from_png(png_codec.decode(_fixture_for(3, 8)))
    commands.convert_to_rgba(doc)  # no restore_on_save

    img2 = png_codec.decode(png_codec.encode(document_to_png(doc)))
    assert img2.color_type in (2, 6)


# ----------------------------------------------------------------------
# Multi-layer documents: also unreachable by the corpus
# ----------------------------------------------------------------------


def test_a_two_layer_indexed_document_saves_flattened():
    palette = Palette.from_rgb_bytes(bytes(range(48)), bytes([0] + [255] * 15))
    bottom = Layer(pixels=np.full((4, 4), 5, dtype=np.uint8))
    top = np.full((4, 4), 0, dtype=np.uint8)  # index 0 is transparent
    top[1, 1] = 9
    doc = Document(
        size=Size(4, 4),
        kind=PixelKind.INDEX8,
        layers=[bottom, Layer(pixels=top)],
        palette=palette,
    )

    redecoded = png_codec.decode(png_codec.encode(document_to_png(doc)))
    expected = np.full((4, 4), 5, dtype=np.uint8)
    expected[1, 1] = 9
    assert np.array_equal(redecoded.pixels, expected)


def test_a_two_layer_rgba_document_saves_flattened():
    bottom = np.zeros((3, 3, 4), dtype=np.uint8)
    bottom[:, :, :] = [10, 20, 30, 255]
    top = np.zeros((3, 3, 4), dtype=np.uint8)
    top[1, 1] = [200, 100, 50, 255]
    doc = Document(
        size=Size(3, 3),
        kind=PixelKind.RGBA8,
        layers=[Layer(pixels=bottom), Layer(pixels=top)],
    )
    redecoded = png_codec.decode(png_codec.encode(document_to_png(doc)))
    # No provenance and fully opaque content, so the narrowest type that holds
    # it is RGB: adding an alpha channel nothing uses would be a rewrite.
    assert redecoded.color_type == 2
    assert list(redecoded.pixels[1, 1]) == [200, 100, 50]
    assert list(redecoded.pixels[0, 0]) == [10, 20, 30]


def test_a_two_layer_rgba_document_with_alpha_saves_as_rgba():
    bottom = np.zeros((3, 3, 4), dtype=np.uint8)
    bottom[:, :, :] = [10, 20, 30, 255]
    top = np.zeros((3, 3, 4), dtype=np.uint8)
    top[1, 1] = [200, 100, 50, 255]
    bottom[0, 0, 3] = 0  # something genuinely transparent
    doc = Document(
        size=Size(3, 3),
        kind=PixelKind.RGBA8,
        layers=[Layer(pixels=bottom), Layer(pixels=top)],
    )
    redecoded = png_codec.decode(png_codec.encode(document_to_png(doc)))
    assert redecoded.color_type == 6
    assert list(redecoded.pixels[1, 1]) == [200, 100, 50, 255]
    assert redecoded.pixels[0, 0, 3] == 0


# ----------------------------------------------------------------------
# Grayscale: edited as RGBA, written back as greyscale while still grey
# ----------------------------------------------------------------------


def _grey_fixture(color_type, bit_depth, seed=8, **kwargs):
    rng = np.random.default_rng(seed)
    if color_type == 4:
        pixels = rng.integers(0, 256, size=(3, 4, 2), dtype=np.uint8)
    else:
        pixels = rng.integers(0, 1 << bit_depth, size=(3, 4), dtype=np.uint8)
    return png_fixtures.build_png(4, 3, bit_depth, color_type, pixels, **kwargs)


def _save_and_decode(doc):
    return png_codec.decode(png_codec.encode(document_to_png(doc)))


@pytest.mark.parametrize(
    "color_type,bit_depth", [(0, 1), (0, 2), (0, 4), (0, 8), (4, 8)]
)
def test_an_untouched_greyscale_file_round_trips_bit_exact(color_type, bit_depth):
    """A grayscale buffer is shaped exactly like an indexed one, so it must not
    be left to shape inference: that builds a palette-less indexed document and
    saves a file nothing can open. It is RGBA for editing, greyscale on disk."""
    img1 = png_codec.decode(_grey_fixture(color_type, bit_depth))
    doc = document_from_png(img1)
    assert doc.kind is PixelKind.RGBA8
    assert doc.palette is None
    assert not doc.warnings

    img2 = _save_and_decode(doc)
    assert (img2.color_type, img2.bit_depth) == (color_type, bit_depth)
    assert np.array_equal(img2.pixels, img1.pixels)
    assert not any(w.startswith(png_doc.COLOUR_TYPE_CHANGED_PREFIX) for w in doc.warnings)


def test_a_4_bit_greyscale_file_keeps_its_depth_sbit_and_bkgd_when_every_level_fits():
    """Levels 0..255 in steps of 17 all have an exact 4-bit sample, so painting
    one changes neither the depth nor the depth-relative chunks."""
    sbit, bkgd = bytes([4]), bytes([0, 9])
    doc = document_from_png(
        png_codec.decode(
            _grey_fixture(
                0,
                4,
                extra_chunks=(("before_plte", "sBIT", sbit), ("before_plte", "bKGD", bkgd)),
            )
        )
    )
    doc.layers[0].pixels[0, 0] = (170, 170, 170, 255)  # level 10
    doc.layers[0].touch()

    img2 = _save_and_decode(doc)
    assert (img2.color_type, img2.bit_depth) == (0, 4)
    assert img2.pixels[0, 0] == 10
    carried = {c.type: c.data for c in img2.ancillary}
    assert carried["sBIT"] == sbit
    assert carried["bKGD"] == bkgd


def test_a_grey_level_a_4_bit_file_cannot_hold_promotes_to_8_bit_greyscale():
    """Promoted, never widened to RGB. Its bKGD is a sample at the old depth,
    so it goes with sBIT rather than being carried across meaning something
    else."""
    img1 = png_codec.decode(
        _grey_fixture(
            0,
            4,
            extra_chunks=(
                ("before_plte", "sBIT", bytes([4])),
                ("before_plte", "bKGD", bytes([0, 9])),
            ),
        )
    )
    doc = document_from_png(img1)
    doc.layers[0].pixels[0, 0] = (100, 100, 100, 255)  # not a multiple of 17
    doc.layers[0].touch()

    img2 = _save_and_decode(doc)
    assert (img2.color_type, img2.bit_depth) == (0, 8)
    expected = img1.pixels.astype(np.uint16) * 17
    expected[0, 0] = 100
    assert np.array_equal(img2.pixels, expected)
    order = [c.type for c in img2.ancillary]
    assert "sBIT" not in order
    assert "bKGD" not in order


def test_a_greyscale_file_painted_with_partial_alpha_saves_as_grey_alpha():
    doc = document_from_png(png_codec.decode(_grey_fixture(0, 8)))
    doc.layers[0].pixels[0, 0, 3] = 128
    doc.layers[0].touch()

    img2 = _save_and_decode(doc)
    assert img2.color_type == 4
    assert img2.pixels[0, 0, 1] == 128
    assert any(w.startswith(png_doc.COLOUR_TYPE_CHANGED_PREFIX) for w in doc.warnings)


def test_a_greyscale_file_painted_with_colour_saves_as_rgb_and_says_so():
    doc = document_from_png(png_codec.decode(_grey_fixture(0, 8)))
    doc.layers[0].pixels[0, 0] = (200, 10, 10, 255)
    doc.layers[0].touch()

    img2 = _save_and_decode(doc)
    assert img2.color_type == 2
    assert list(img2.pixels[0, 0]) == [200, 10, 10]
    assert any(w.startswith(png_doc.COLOUR_TYPE_CHANGED_PREFIX) for w in doc.warnings)


def test_a_greyscale_trns_is_still_dropped_and_said_so_on_save():
    """Import made those pixels opaque, so writing the tRNS back would bring
    back transparency the editor never showed."""
    doc = document_from_png(png_codec.decode(_grey_fixture(0, 8, trns=bytes(2))))
    message = png_doc.TRNS_DROPPED_WARNING.format(color_type=0)
    doc.warnings.clear()

    png = document_to_png(doc)
    img2 = png_codec.decode(png_codec.encode(png))
    assert img2.color_type == 0
    assert img2.trns is None
    assert "tRNS" not in png.chunk_order
    assert message in doc.warnings


def test_sub_8_bit_grayscale_is_scaled_to_the_full_range_not_left_near_black():
    pixels = np.array([[0, 5, 10, 15]], dtype=np.uint8)  # 4-bit, full range
    data = png_fixtures.build_png(4, 1, 4, 0, pixels)
    doc = document_from_png(png_codec.decode(data))
    assert doc.layers[0].pixels[0, 0, 0] == 0
    assert doc.layers[0].pixels[0, 3, 0] == 255


# ----------------------------------------------------------------------
# load / save, including atomicity
# ----------------------------------------------------------------------


def test_load_and_save_round_trip_on_disk(tmp_path):
    data = _fixture_for(3, 8)
    src = tmp_path / "in.png"
    src.write_bytes(data)

    doc = load(src)
    assert doc.source is not None and doc.source.path == str(src)

    out = tmp_path / "out.png"
    save(doc, out)
    reloaded = load(out)
    assert np.array_equal(reloaded.layers[0].pixels, doc.layers[0].pixels)
    assert reloaded.palette == doc.palette


def test_save_overwrites_an_existing_file_and_leaves_no_temp_files(tmp_path):
    target = tmp_path / "out.png"
    target.write_bytes(b"previous contents, not a PNG")

    doc = document_from_png(png_codec.decode(_fixture_for(6, 8)))
    save(doc, target)

    assert png_codec.decode(target.read_bytes()).color_type == 6
    assert list(tmp_path.iterdir()) == [target]


def test_a_failed_replace_leaves_the_original_intact_with_no_stray_temp_file(
    tmp_path, monkeypatch
):
    """The save-reliability requirement: a crash mid-save must never truncate
    the user's existing file."""
    target = tmp_path / "out.png"
    original = _fixture_for(3, 8)
    target.write_bytes(original)

    doc = document_from_png(png_codec.decode(_fixture_for(6, 8)))

    def boom(src, dst):
        raise OSError("simulated failure during rename")

    monkeypatch.setattr(os, "replace", boom)
    with pytest.raises(OSError, match="simulated failure"):
        save(doc, target)

    assert target.read_bytes() == original
    assert list(tmp_path.iterdir()) == [target]


def test_save_accepts_a_str_path(tmp_path):
    doc = document_from_png(png_codec.decode(_fixture_for(2, 8)))
    out = str(tmp_path / "out.png")
    save(doc, out)
    assert Path(out).exists()


# ----------------------------------------------------------------------
# Property test
# ----------------------------------------------------------------------


@given(
    color_type_bit_depth=st.sampled_from([(3, 8), (6, 8), (2, 8), (3, 4)]),
    seed=st.integers(min_value=0, max_value=2**31 - 1),
)
@settings(max_examples=30, deadline=None)
def test_property_document_png_document_is_structurally_stable(
    color_type_bit_depth, seed
):
    color_type, bit_depth = color_type_bit_depth
    data = _fixture_for(color_type, bit_depth, seed=seed)

    doc1 = document_from_png(png_codec.decode(data))
    reencoded = png_codec.encode(document_to_png(doc1))
    doc2 = document_from_png(png_codec.decode(reencoded))

    assert doc2.kind is doc1.kind
    assert doc2.size == doc1.size
    assert doc2.palette == doc1.palette
    assert doc2.save_bit_depth == doc1.save_bit_depth
    assert doc2.offsets == doc1.offsets
    assert np.array_equal(doc2.layers[0].pixels, doc1.layers[0].pixels)
    assert doc2.source.chunk_order == doc1.source.chunk_order


# ----------------------------------------------------------------------
# APNG save guard: a document whose source carries acTL/fcTL/fdAT (any file
# opened from an APNG does, a one-frame one included) must not silently
# re-emit them into a plain PNG, which produces a corrupt file.
# ----------------------------------------------------------------------


def _apng_like_fixture(seed: int = 90) -> bytes:
    """The ancillary chunks of a 2-frame APNG, filed the way the PNG codec's
    own decode reads them: acTL/fcTL/fdAT have no decoder there (`load` hands
    such a file to `apng_doc` first), so decode() accumulates them into
    ancillary/chunk_order exactly like any other chunk it does not recognise.
    Payloads are not spec-accurate frame data (frame composition is
    `apng_doc`'s job); only the chunk types need to be present for this one.
    """
    rng = np.random.default_rng(seed)
    pixels = rng.integers(0, 256, size=(4, 4, 3), dtype=np.uint8)
    act_l = struct.pack(">II", 2, 0)  # num_frames=2, num_plays=0 (loop forever)
    fc_tl_0 = struct.pack(">IIIIIHHBB", 0, 4, 4, 0, 0, 1, 10, 0, 0)
    fc_tl_1 = struct.pack(">IIIIIHHBB", 2, 4, 4, 0, 0, 1, 10, 0, 0)
    fd_at_1 = struct.pack(">I", 1) + b"\x00" * 8
    return png_fixtures.build_png(
        4,
        4,
        8,
        2,
        pixels,
        extra_chunks=(
            ("before_plte", "acTL", act_l),
            ("before_plte", "fcTL", fc_tl_0),
            ("before_plte", "fcTL", fc_tl_1),
            ("before_plte", "fdAT", fd_at_1),
        ),
    )


def test_saving_an_apng_like_document_to_png_drops_the_animation_chunks():
    doc = document_from_png(png_codec.decode(_apng_like_fixture()))
    assert {"acTL", "fcTL", "fdAT"} <= {n for n, _ in doc.source.ancillary}

    reencoded = png_codec.encode(document_to_png(doc))
    # The intersection, not `== []`: this fixture happens to carry nothing
    # else pre-IDAT, but the real assertion is about the animation chunks
    # specifically, not about the fixture being otherwise bare.
    assert not ({"acTL", "fcTL", "fdAT"} & set(_pre_idat_order(reencoded)))


def test_saving_an_apng_like_document_to_png_warns_what_was_dropped():
    doc = document_from_png(png_codec.decode(_apng_like_fixture()))
    document_to_png(doc)
    assert any(
        "acTL" in w and "fcTL" in w and "fdAT" in w and "animation" in w
        for w in doc.warnings
    )


def test_losses_reports_animation_chunks_for_a_single_layer_apng_like_document():
    """The condition has to be "carries animation chunks", not "more than one
    layer": this fixture, like every document in this program's model today,
    has exactly one layer, and a layer-count gate would let it report clean."""
    doc = document_from_png(png_codec.decode(_apng_like_fixture()))
    assert len(doc.layers) == 1

    result = png_doc.losses(doc)
    assert result != ()
    assert any("acTL" in loss for loss in result)


def test_losses_is_empty_for_an_ordinary_png_with_no_animation_chunks():
    doc = document_from_png(png_codec.decode(_fixture_for(3, 8)))
    assert png_doc.losses(doc) == ()


def _rgb_doc_with_layers(*alphas: int) -> Document:
    """An RGB PNG's document, one visible layer per entry, each carrying that
    alpha at one pixel and 255 everywhere else."""
    doc = document_from_png(png_codec.decode(_fixture_for(2, 8)))
    base = doc.layers[0]
    doc.layers = []
    for alpha in alphas:
        pixels = base.pixels.copy()
        pixels[0, 0, 3] = alpha
        doc.layers.append(Layer(pixels=pixels, name=f"a{alpha}"))
    return doc


def test_losses_name_the_rgba_promotion_only_when_a_visible_layer_has_alpha():
    """Guard for the opaque case, plus the per-layer scan's edges: a hidden
    layer's alpha is not saved, and partial alpha counts like zero."""
    assert png_doc.losses(_rgb_doc_with_layers(255)) == ()
    assert png_doc.losses(_rgb_doc_with_layers(255, 128)) == (
        png_doc.RGB_GAINS_ALPHA_WARNING,
    )

    hidden = _rgb_doc_with_layers(255, 0)
    hidden.layers[1].visible = False
    assert png_doc.losses(hidden) == ()


def test_losses_name_the_rgba_promotion_for_an_opaque_layer_below_full_opacity():
    """The flatten bakes layer opacity into alpha, so an opaque layer at 50 %
    on an RGB source saves as RGBA even though no pixel's own alpha moved.

    Revert: drop the `layer.opacity < 1.0 or` clause from
    `png_doc._gains_alpha_warning`. The losses come back empty.
    """
    doc = _rgb_doc_with_layers(255)
    doc.layers[0].opacity = 0.5
    assert document_to_png(doc).color_type == 6
    assert png_doc.losses(doc) == (png_doc.RGB_GAINS_ALPHA_WARNING,)


def test_losses_do_not_name_an_rgba_promotion_for_full_or_hidden_opacity():
    """Guard: an opaque layer at full opacity stays RGB, and a hidden layer's
    opacity is not saved, so neither has a change to name."""
    full = _rgb_doc_with_layers(255)
    full.layers[0].opacity = 1.0
    assert png_doc.losses(full) == ()

    hidden = _rgb_doc_with_layers(255, 255)
    hidden.layers[1].opacity = 0.5
    hidden.layers[1].visible = False
    assert document_to_png(hidden).color_type == 2
    assert png_doc.losses(hidden) == ()


def test_losses_do_not_name_an_rgba_promotion_for_an_rgba_source():
    """Guard: an RGBA file with transparent pixels stays RGBA, so there is
    no change to name."""
    doc = document_from_png(png_codec.decode(_fixture_for(6, 8)))
    doc.layers[0].pixels[0, 0, 3] = 0
    assert png_doc.losses(doc) == ()


def test_the_alpha_sentence_names_partly_transparent_pixels_too():
    """A layer at 50 % gives partly transparent pixels, not transparent ones,
    so each sentence names both."""
    for sentence in png_doc.GAINS_ALPHA_WARNINGS.values():
        assert "transparent or partly transparent pixels" in sentence
    assert "RGBA" in png_doc.RGB_GAINS_ALPHA_WARNING


def _gif_origin(tmp_path, frames: int) -> Document:
    """A document opened from a GIF of `frames` frames, each with a delay,
    plus a loop count. A GIF load keeps no `source`, so no chunk says it was
    ever an animation."""
    from daubed.core.layer import FrameInfo
    from daubed.io import gif_doc

    entries = np.array(
        [[10, 10, 10, 255], [200, 20, 20, 255], [0, 0, 0, 0]], dtype=np.uint8
    )
    layers = [
        Layer(
            pixels=np.full((2, 3), i % 2, dtype=np.uint8),
            name=f"Frame {i + 1}",
            frame=FrameInfo(delay_ms=70),
        )
        for i in range(frames)
    ]
    built = Document(
        size=Size(3, 2),
        kind=PixelKind.INDEX8,
        layers=layers,
        palette=Palette(entries=entries, trns_length=3),
        loop_count=3,
    )
    path = tmp_path / "clip.gif"
    gif_doc.save(built, path)
    doc = gif_doc.load(path)
    assert len(doc.layers) == frames and doc.source is None
    assert doc.layers[0].frame is not None and doc.loop_count is not None
    return doc


def test_losses_name_the_animation_data_a_one_frame_gif_loses(tmp_path):
    """A one-frame GIF's delay and loop count have no place in a still PNG,
    and it carries no animation chunk for the chunk sentence to name.

    Revert: drop the `elif ... ANIMATION_DATA_LOST` branch from
    `png_doc.losses`. The losses come back empty.
    """
    doc = _gif_origin(tmp_path, 1)
    drops = png_doc.losses(doc)
    assert drops == (png_doc.ANIMATION_DATA_LOST,)
    assert not any(d.startswith("this file carries animation chunks") for d in drops)


def test_losses_leave_a_stack_and_a_still_without_the_animation_data_sentence(tmp_path):
    """Guard: a stack of frames saved to PNG is the window's flatten warning
    to describe, and a still with no delay or loop count has nothing to
    lose."""
    assert png_doc.ANIMATION_DATA_LOST not in png_doc.losses(_gif_origin(tmp_path, 2))
    still = document_from_png(png_codec.decode(_fixture_for(3, 8)))
    assert png_doc.losses(still) == ()


def test_a_plain_still_gif_names_no_animation_data(tmp_path):
    """A still GIF with no loop block and no delay still loads with loop 1 and
    delay 0, which a still image already means, so neither PNG nor a WebP
    still has anything to name.

    Revert: test `is_animation` alone in `still_drops_timing`. Both go red.
    """
    from PIL import Image

    from daubed.core.frames import is_animation
    from daubed.io import gif_doc, webp_doc

    path = tmp_path / "still.gif"
    Image.new("P", (3, 2), 1).save(path)
    doc = gif_doc.load(path)
    assert is_animation(doc)
    assert png_doc.ANIMATION_DATA_LOST not in png_doc.losses(doc)
    assert png_doc.ANIMATION_DATA_LOST not in webp_doc.losses(doc, animated=False)


def _grey_doc(color_type: int, bit_depth: int = 8) -> Document:
    """A greyscale PNG, with a grey+alpha twin for the guard."""
    rng = np.random.default_rng(11)
    shape = (5, 7) if color_type == 0 else (5, 7, 2)
    pixels = rng.integers(0, 1 << bit_depth, size=shape, dtype=np.uint8)
    if color_type == 4:
        pixels[:, :, 1] = 255
    data = png_fixtures.build_png(7, 5, bit_depth, color_type, pixels)
    doc = document_from_png(png_codec.decode(data))
    assert doc.source.color_type == color_type
    return doc


@pytest.mark.parametrize("bit_depth", [8, 4])
def test_losses_name_the_alpha_gain_on_a_greyscale_source(bit_depth):
    """A type 0 source gaining alpha, or a layer below full opacity, saves as
    type 4, which was said nowhere before the save.

    Revert: drop the `0: GREY_GAINS_ALPHA_WARNING` entry from
    `png_doc.GAINS_ALPHA_WARNINGS`. The losses come back empty.
    """
    doc = _grey_doc(0, bit_depth)
    assert png_doc.losses(doc) == ()

    doc.layers[0].pixels[0, 0, 3] = 0
    assert document_to_png(doc).color_type == 4
    assert png_doc.losses(doc) == (png_doc.GREY_GAINS_ALPHA_WARNING,)

    faded = _grey_doc(0, bit_depth)
    faded.layers[0].opacity = 0.5
    assert document_to_png(faded).color_type == 4
    assert png_doc.losses(faded) == (png_doc.GREY_GAINS_ALPHA_WARNING,)


def test_losses_do_not_name_an_alpha_gain_for_a_grey_alpha_source():
    """Guard: a type 4 source already has alpha, so there is no change to
    name, as for RGBA."""
    doc = _grey_doc(4)
    doc.layers[0].pixels[0, 0, 3] = 0
    assert document_to_png(doc).color_type == 4
    assert png_doc.losses(doc) == ()


# ----------------------------------------------------------------------
# Physical resolution: a typed view over a pHYs chunk kept verbatim
# ----------------------------------------------------------------------


def _phys_fixture(payload: bytes, *, color_type: int = 3, bit_depth: int = 8) -> bytes:
    """A PNG carrying a pHYs chunk with exactly `payload` as its data."""
    rng = np.random.default_rng(7)
    h, w = 5, 7
    pixels = rng.integers(0, 16, size=(h, w), dtype=np.uint8)
    palette = bytes(rng.integers(0, 256, size=16 * 3, dtype=np.uint8))
    return png_fixtures.build_png(
        w,
        h,
        bit_depth,
        color_type,
        pixels,
        palette=palette,
        extra_chunks=(("before_plte", "pHYs", payload),),
    )


def test_a_phys_chunk_becomes_a_typed_resolution_on_load():
    data = _phys_fixture(struct.pack(">IIB", 2835, 2835, 1))
    doc = document_from_png(png_codec.decode(data))
    assert doc.resolution == Resolution(
        x=Fraction(2835), y=Fraction(2835), unit=ResolutionUnit.METRE
    )


def test_the_field_is_authoritative_at_save_time_not_the_stored_payload():
    """The primary control. Asserting that pHYs is still *present* after a
    round trip would pass with this whole change reverted, because the
    verbatim ancillary entry carries it; the assertion has to be on the
    payload agreeing with the field."""
    data = _phys_fixture(struct.pack(">IIB", 2835, 2835, 1))
    doc = document_from_png(png_codec.decode(data))

    doc.resolution = Resolution(
        x=Fraction(11811), y=Fraction(5906), unit=ResolutionUnit.METRE
    )
    reencoded = png_codec.encode(document_to_png(doc))

    assert _chunks_of(reencoded)["pHYs"] == struct.pack(">IIB", 11811, 5906, 1)
    assert png_codec.decode(reencoded).phys == doc.resolution


def test_clearing_the_resolution_removes_the_phys_chunk():
    data = _phys_fixture(struct.pack(">IIB", 2835, 2835, 1))
    doc = document_from_png(png_codec.decode(data))
    doc.resolution = None

    reencoded = png_codec.encode(document_to_png(doc))
    assert "pHYs" not in _pre_idat_order(reencoded)


def test_an_unknown_unit_with_non_square_pixels_round_trips_exactly():
    """Both legal cases in one fixture: unit 0 means "aspect ratio, no
    physical size", and x != y means non-square pixels. No corpus file is
    either, so this is necessarily synthetic."""
    data = _phys_fixture(struct.pack(">IIB", 400, 300, 0))
    doc = document_from_png(png_codec.decode(data))
    assert doc.resolution == Resolution(
        x=Fraction(400), y=Fraction(300), unit=ResolutionUnit.UNKNOWN
    )

    reencoded = png_codec.encode(document_to_png(doc))
    assert _chunks_of(reencoded)["pHYs"] == struct.pack(">IIB", 400, 300, 0)


@pytest.mark.parametrize(
    "payload, why",
    [
        (struct.pack(">II", 2835, 2835), "an 8-byte payload"),
        (struct.pack(">IIB", 2835, 2835, 7), "unit 7"),
    ],
)
def test_a_malformed_phys_warns_and_drops_rather_than_failing_the_load(payload, why):
    """The control that matters is that the file still *opens*. A
    `parse_grab`-style raise would refuse a file every other viewer opens,
    which is a worse bug than losing the metadata."""
    doc = document_from_png(png_codec.decode(_phys_fixture(payload)))

    assert doc.resolution is None
    assert any("pHYs" in w for w in doc.warnings), why

    reencoded = png_codec.encode(document_to_png(doc))
    assert "pHYs" not in _pre_idat_order(reencoded)


@pytest.mark.parametrize(
    "resolution",
    [
        Resolution(x=Fraction(96), y=Fraction(96), unit=ResolutionUnit.INCH),
        Resolution(x=Fraction(2835, 2), y=Fraction(2835), unit=ResolutionUnit.METRE),
    ],
)
def test_the_writer_refuses_what_phys_cannot_hold(resolution):
    """Refusing beats rounding: writing a physical size the document does not
    claim is the unrequested rewrite this program exists to prevent."""
    data = _phys_fixture(struct.pack(">IIB", 2835, 2835, 1))
    doc = document_from_png(png_codec.decode(data))
    doc.resolution = resolution

    with pytest.raises(png_chunks.PngError):
        png_codec.encode(document_to_png(doc))


def test_a_chunk_stripped_from_ancillary_leaves_the_later_slots_in_place():
    """An edit that strips a chunk from `ancillary` (Scale drops `pHYs`)
    leaves the recorded order alone, so the slot rebuild has to pair by name.
    Paired by position, `bKGD` slid into the stripped `pHYs` slot, ahead of
    `PLTE`, which the PNG spec forbids.

    Revert: pair each order entry with the next payload whatever its name.
    """
    source = SourceInfo(
        color_type=3,
        bit_depth=8,
        chunk_order=("pHYs", "tEXt", "PLTE", "tRNS", "bKGD", "tEXt"),
        ancillary=(("tEXt", b"one"), ("bKGD", b"\x02"), ("tEXt", b"two")),
    )
    assert png_doc._rebuild_slots(source, set()) == [
        ("tEXt", b"one"),
        "PLTE",
        "tRNS",
        ("bKGD", b"\x02"),
        ("tEXt", b"two"),
    ]


def test_a_scaled_file_keeps_its_chunks_after_plte_where_they_were(tmp_path):
    """End to end through the real Scale command, a PNG save and a re-read:
    `pHYs, PLTE, bKGD` scaled loses `pHYs` and must save as `PLTE, bKGD`.

    Revert: pair by position in `_rebuild_slots`; the file comes back
    `bKGD, PLTE`.
    """
    from daubed.core import geom_ops

    rng = np.random.default_rng(3)
    pixels = rng.integers(0, 16, size=(4, 6), dtype=np.uint8)
    palette = bytes(rng.integers(0, 256, size=16 * 3, dtype=np.uint8))
    data = png_fixtures.build_png(
        6,
        4,
        8,
        3,
        pixels,
        palette=palette,
        extra_chunks=(
            ("before_plte", "pHYs", struct.pack(">IIB", 2835, 2835, 1)),
            ("after_plte", "bKGD", b"\x02"),
        ),
    )
    src = tmp_path / "in.png"
    src.write_bytes(data)
    doc = load(src)
    assert _pre_idat_order(data) == ["pHYs", "PLTE", "bKGD"]

    commands.apply_geometry(
        doc,
        geom_ops.scaled(doc, Size(12, 8)),
        description="Resize Image",
        invalidates=("resize",),
    )
    out = tmp_path / "out.png"
    save(doc, out)

    assert _pre_idat_order(out.read_bytes()) == ["PLTE", "bKGD"]
    assert _chunks_of(out.read_bytes())["bKGD"] == b"\x02"


def test_a_greyscale_source_saved_back_as_greyscale_still_warns_its_trns_is_lost():
    """The tRNS warning's condition moved out of the truecolour branch into a
    shared helper as "not colour type 3"; greyscale is the leg that needs it."""
    pixels = np.full((2, 2, 4), 90, dtype=np.uint8)
    pixels[:, :, 3] = 255
    doc = Document(
        size=Size(2, 2),
        kind=PixelKind.RGBA8,
        layers=[Layer(pixels=pixels)],
        source=SourceInfo(color_type=0, bit_depth=8, chunk_order=("tRNS",)),
    )
    assert document_to_png(doc).color_type == 0
    assert png_doc.TRNS_DROPPED_WARNING.format(color_type=0) in doc.warnings


# ----------------------------------------------------------------------
# Chunks after the image data
# ----------------------------------------------------------------------

_AFTER_TEXT = b"Comment\x00after the pixels"
_FOUR_COLOURS = np.array(
    [[10, 200, 30], [200, 10, 30], [30, 10, 200], [250, 250, 10]], dtype=np.uint8
)


def _around_idat(data: bytes) -> tuple[list[str], list[str]]:
    """Chunk types before the first IDAT and after the last, IHDR/IEND left out."""
    types = [c.type for c in png_chunks.read_chunks(data)]
    first, last = types.index("IDAT"), len(types) - 1 - types[::-1].index("IDAT")
    return types[1:first], types[last + 1 : -1]


def _rgb_with_text_after(*extra) -> bytes:
    pixels = _FOUR_COLOURS[np.arange(16) % 4].reshape(4, 4, 3)
    return png_fixtures.build_png(
        4, 4, 8, 2, pixels, extra_chunks=(*extra, ("after_idat", "tEXt", _AFTER_TEXT))
    )


def test_a_document_round_trip_keeps_chunks_after_idat():
    data = _rgb_with_text_after(("before_plte", "sRGB", bytes([0])))
    _, _, reencoded, redecoded = _round_trip(data)
    assert redecoded.chunk_order == ["sRGB", "IDAT", "tEXt"]
    assert _around_idat(reencoded) == (["sRGB"], ["tEXt"])
    assert _chunks_of(reencoded)["tEXt"] == _AFTER_TEXT


def _set_offsets(doc):
    doc.offsets = Point(3, -4)


def _set_resolution(doc):
    doc.resolution = Resolution(x=Fraction(2835), y=Fraction(2835), unit=ResolutionUnit.METRE)


def _set_profile(doc):
    from daubed.core.color_profile import ColorProfile

    doc.color_profile = ColorProfile(gamma=55556)


def _to_indexed(doc):
    entries = np.zeros((4, 4), dtype=np.uint8)
    entries[:, :3] = _FOUR_COLOURS
    entries[:, 3] = 255
    commands.convert_to_indexed(doc, Palette(entries=entries))


@pytest.mark.parametrize(
    "edit, added",
    [
        (_set_offsets, {"grAb"}),
        (_set_resolution, {"pHYs"}),
        (_set_profile, {"gAMA"}),
        (_to_indexed, {"PLTE"}),
    ],
    ids=["offsets", "resolution", "profile", "indexed"],
)
def test_a_chunk_added_to_a_file_with_chunks_after_idat_lands_before_it(edit, added):
    doc = document_from_png(png_codec.decode(_rgb_with_text_after()))
    edit(doc)
    before, after = _around_idat(png_codec.encode(document_to_png(doc)))
    assert added <= set(before)
    assert after == ["tEXt"]


def test_a_kept_bkgd_after_idat_is_not_the_anchor_for_a_new_phys():
    data = _rgb_with_text_after(("after_idat", "bKGD", bytes(6)))
    doc = document_from_png(png_codec.decode(data))
    assert doc.source.chunk_order == ("IDAT", "bKGD", "tEXt")
    _set_resolution(doc)
    assert _around_idat(png_codec.encode(document_to_png(doc))) == (
        ["pHYs"],
        ["bKGD", "tEXt"],
    )


def test_a_payload_the_order_does_not_account_for_lands_before_idat():
    import dataclasses

    doc = document_from_png(png_codec.decode(_rgb_with_text_after()))
    doc.source = dataclasses.replace(
        doc.source, ancillary=(*doc.source.ancillary, ("zTXt", b"k\x00\x00x"))
    )
    assert _around_idat(png_codec.encode(document_to_png(doc))) == (["zTXt"], ["tEXt"])


def test_an_edit_dropping_every_chunk_after_idat_leaves_no_bare_marker():
    data = png_fixtures.build_png(
        4,
        4,
        8,
        2,
        _FOUR_COLOURS[np.arange(16) % 4].reshape(4, 4, 3),
        extra_chunks=(("after_idat", "pHYs", struct.pack(">IIB", 2835, 2835, 1)),),
    )
    doc = document_from_png(png_codec.decode(data))
    doc.resolution = None
    assert document_to_png(doc).chunk_order == []
