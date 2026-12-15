"""Pixel-level codec tests.

Two kinds of check, deliberately kept separate:
- Round-trip via our own encode()/decode(): covers the shapes real
  sprites actually carry.
- Fixtures built independently in tests/png_fixtures.py (bypassing our own
  encoder), so decode() isn't tested purely tautologically against its own
  encode() output.

Corpus round-trip fidelity (the codec gate) lives in test_png_corpus.py.
"""

from __future__ import annotations

import zlib

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from daubed.io import png_chunks, png_codec
from daubed.io.ext_chunks import build_grab
from tests import png_fixtures

# (color_type, allowed bit depths) for every shape the codec owns natively.
SHAPES = [
    (0, 1),
    (0, 2),
    (0, 4),
    (0, 8),  # grayscale
    (2, 8),  # RGB
    (3, 1),
    (3, 2),
    (3, 4),
    (3, 8),  # indexed
    (4, 8),  # grayscale + alpha
    (6, 8),  # RGBA
]


def _random_pixels(rng, height, width, color_type, bit_depth):
    channels = {0: 1, 2: 3, 3: 1, 4: 2, 6: 4}[color_type]
    max_val = (1 << bit_depth) - 1 if color_type in (0, 3) else 255
    shape = (height, width) if channels == 1 else (height, width, channels)
    return rng.integers(0, max_val + 1, size=shape, dtype=np.uint8)


def _make_image(color_type, bit_depth, height=5, width=7, seed=0):
    rng = np.random.default_rng(seed)
    pixels = _random_pixels(rng, height, width, color_type, bit_depth)
    palette = (
        bytes(rng.integers(0, 256, size=48, dtype=np.uint8))
        if color_type == 3
        else None
    )
    return png_codec.PngImage(
        width=width,
        height=height,
        bit_depth=bit_depth,
        color_type=color_type,
        pixels=pixels,
        palette=palette,
        trns=None,
        ancillary=[],
        chunk_order=["PLTE"] if palette else [],
    )


@pytest.mark.parametrize("color_type,bit_depth", SHAPES)
def test_round_trip_every_supported_shape(color_type, bit_depth):
    img = _make_image(color_type, bit_depth)
    data = png_codec.encode(img)
    decoded = png_codec.decode(data)
    assert np.array_equal(decoded.pixels, img.pixels)
    assert decoded.bit_depth == bit_depth
    assert decoded.color_type == color_type
    assert decoded.palette == img.palette
    assert not decoded.normalized


def test_odd_width_4bit_pads_correctly():
    # width=5 at 4 bits/pixel packs into 3 bytes/row (20 bits + 4 padding bits).
    pixels = np.array(
        [[1, 2, 3, 4, 5], [15, 14, 13, 12, 11], [0, 0, 15, 0, 0]], dtype=np.uint8
    )
    palette = bytes(range(48))
    data = png_fixtures.build_png(5, 3, 4, 3, pixels, palette=palette)
    decoded = png_codec.decode(data)
    assert decoded.pixels.shape == (3, 5)
    assert np.array_equal(decoded.pixels, pixels)


def test_filtering_keeps_the_previous_raw_row_across_bands(monkeypatch):
    # Two rows per band and an odd tail. Sub wins (tied with Paeth) on
    # the first row; all other rows should choose Up even at a band seam.
    monkeypatch.setattr(png_codec, "_FILTER_BAND_BYTES", 14)
    row = [129, 127, 129, 127, 129, 127, 129]
    # Keep this source strided so the encoder must accept non-contiguous views.
    pixels = np.repeat(np.array([row] * 5, dtype=np.uint8), 2, axis=1)[:, ::2]
    compressed = png_codec.encode_pixels(pixels, 7, 5, 8, 0)
    first = bytes([1, 129, 254, 2, 254, 2, 254, 2])
    up = bytes([2, 0, 0, 0, 0, 0, 0, 0])
    assert compressed == zlib.compress(first + 4 * up, level=9)


def test_multi_idat_split_decodes_correctly():
    pixels = np.random.default_rng(1).integers(0, 256, size=(6, 6, 4), dtype=np.uint8)
    data = png_fixtures.build_png(6, 6, 8, 6, pixels, split_idat=5)
    decoded = png_codec.decode(data)
    assert np.array_equal(decoded.pixels, pixels)


def test_short_palette_and_trns_preserved_verbatim():
    pixels = np.random.default_rng(2).integers(0, 10, size=(4, 4), dtype=np.uint8)
    palette = bytes(range(30))  # 10 entries, not 256
    trns = bytes([255, 128, 0])  # 3 entries, not 256
    data = png_fixtures.build_png(4, 4, 8, 3, pixels, palette=palette, trns=trns)
    decoded = png_codec.decode(data)
    assert decoded.palette == palette
    assert decoded.trns == trns
    reencoded = png_codec.encode(decoded)
    redecoded = png_codec.decode(reencoded)
    assert redecoded.palette == palette
    assert redecoded.trns == trns


def test_iccp_and_ancillary_chunk_order_preserved():
    pixels = np.random.default_rng(3).integers(0, 256, size=(3, 3, 3), dtype=np.uint8)
    grab_chunk = ("before_plte", "grAb", build_grab(-10, 20))
    iccp_chunk = ("before_plte", "iCCP", b"profile\x00\x00fakeprofiledata")
    phys_chunk = ("before_plte", "pHYs", b"\x00\x00\x0bd\x00\x00\x0bd\x01")
    data = png_fixtures.build_png(
        3, 3, 8, 2, pixels, extra_chunks=(grab_chunk, iccp_chunk, phys_chunk)
    )
    decoded = png_codec.decode(data)
    assert decoded.grab == (-10, 20)
    assert [c.type for c in decoded.ancillary] == ["grAb", "iCCP", "pHYs"]
    assert decoded.chunk_order == ["grAb", "iCCP", "pHYs"]

    reencoded = png_codec.encode(decoded)
    redecoded_chunks = png_chunks.read_chunks(reencoded)
    order = [c.type for c in redecoded_chunks if c.type not in ("IHDR", "IDAT", "IEND")]
    assert order == ["grAb", "iCCP", "pHYs"]


def test_bad_ancillary_crc_is_accepted_and_repaired_on_reencode():
    """Mirrors the real files this project was built to open: each
    carries a corrupt CRC on its grAb chunk from an upstream tool, and
    Pillow refuses them outright because of exactly this defect."""
    pixels = np.zeros((2, 2, 4), dtype=np.uint8)
    ihdr = png_fixtures.build_ihdr(2, 2, 8, 6)
    idat_body = png_fixtures.build_png(2, 2, 8, 6, pixels)
    idat_chunk = png_chunks.read_chunks(idat_body)[1]  # the IDAT chunk
    data = (
        png_fixtures.PNG_SIGNATURE
        + png_fixtures.raw_chunk("IHDR", ihdr)
        + png_fixtures.raw_chunk_bad_crc("grAb", build_grab(1, 2))
        + png_fixtures.raw_chunk("IDAT", idat_chunk.data)
        + png_fixtures.raw_chunk("IEND", b"")
    )

    decoded = png_codec.decode(data)
    assert decoded.grab == (1, 2)
    assert any("bad CRC" in w for w in decoded.warnings)

    reencoded = png_codec.encode(decoded)
    reencoded_chunks = png_chunks.read_chunks(reencoded)
    reencoded_grab = [c for c in reencoded_chunks if c.type == "grAb"][0]
    assert reencoded_grab.crc_ok


def test_4bit_index_out_of_range_raises_instead_of_masking():
    pixels = np.array([[0, 15, 16, 3]], dtype=np.uint8)  # 16 is out of range for 4-bit
    palette = bytes(range(48))
    img = png_codec.PngImage(
        width=4,
        height=1,
        bit_depth=4,
        color_type=3,
        pixels=pixels,
        palette=palette,
        trns=None,
        ancillary=[],
        chunk_order=["PLTE"],
    )
    with pytest.raises(png_chunks.PngError, match="exceeds"):
        png_codec.encode(img)


def test_indexed_without_palette_raises():
    pixels = np.zeros((2, 2), dtype=np.uint8)
    img = png_codec.PngImage(
        width=2,
        height=2,
        bit_depth=8,
        color_type=3,
        pixels=pixels,
        palette=None,
        trns=None,
        ancillary=[],
        chunk_order=[],
    )
    with pytest.raises(png_chunks.PngError, match="palette"):
        png_codec.encode(img)


def test_sub_average_paeth_unfilter_matches_hand_computed_bytes():
    """Direct check of decode's serial unfilter path against hand-computed
    filtered bytes, independent of this codec's own encoder, unlike the
    round-trip tests above."""
    from daubed.io.png_codec import _unfilter_scanlines

    orig = [5, 50, 100]  # bpp=1, single row, zero previous row
    bpp = 1

    sub_filtered = [(5 - 0) & 0xFF, (50 - 5) & 0xFF, (100 - 50) & 0xFF]
    raw = bytes([1] + sub_filtered)
    assert list(_unfilter_scanlines(raw, height=1, stride=3, bpp=bpp)) == orig

    avg_filtered = [
        (5 - (0 + 0) // 2) & 0xFF,
        (50 - (5 + 0) // 2) & 0xFF,
        (100 - (50 + 0) // 2) & 0xFF,
    ]
    raw = bytes([3] + avg_filtered)
    assert list(_unfilter_scanlines(raw, height=1, stride=3, bpp=bpp)) == orig

    # Paeth with an all-zero previous row: b=c=0 always, so predictor==a.
    paeth_filtered = [(5 - 0) & 0xFF, (50 - 5) & 0xFF, (100 - 50) & 0xFF]
    raw = bytes([4] + paeth_filtered)
    assert list(_unfilter_scanlines(raw, height=1, stride=3, bpp=bpp)) == orig


def test_interlaced_input_falls_back_to_pillow_and_is_flagged_normalized():
    pixels = (
        (np.arange(8 * 8 * 4, dtype=np.uint32) % 256).astype(np.uint8).reshape(8, 8, 4)
    )
    data = png_fixtures.build_interlaced_rgba(pixels)
    decoded = png_codec.decode(data)
    assert decoded.normalized
    assert np.array_equal(decoded.pixels, pixels)
    assert any("interlaced" in w for w in decoded.warnings)


@pytest.mark.parametrize("bit_depth", [1, 2, 4, 8])
@pytest.mark.parametrize("trns", [None, b"\x00\xff", b"\x80\x00"])
def test_interlaced_indexed_input_keeps_plte_and_trns_through_a_save(
    bit_depth, trns
):
    """The fallback once recorded only the colour chunks in `chunk_order`, so
    encode() wrote colour type 3 with no PLTE and the saved file would not
    open. `00 ff` is the tRNS Pillow folds to a bare index, losing its length.
    """
    count = min(4, 1 << bit_depth)
    pixels = (np.arange(64, dtype=np.uint8).reshape(8, 8) * 7 % count).astype(np.uint8)
    palette = bytes(range(3 * count))
    gama = (100000).to_bytes(4, "big")
    data = png_fixtures.build_interlaced(
        pixels, bit_depth, 3, before_palette=(("gAMA", gama),), palette=palette, trns=trns
    )

    decoded = png_codec.decode(data)
    assert decoded.normalized
    assert decoded.bit_depth == 8
    expected_order = ["gAMA", "PLTE"] + (["tRNS"] if trns is not None else [])
    assert decoded.chunk_order == expected_order
    assert decoded.palette == palette
    assert decoded.trns == trns

    saved = png_codec.decode(png_codec.encode(decoded))
    assert not saved.normalized
    assert saved.chunk_order == expected_order
    assert saved.palette == palette
    assert saved.trns == trns
    assert np.array_equal(saved.pixels, pixels)


def test_interlaced_indexed_input_with_no_plte_is_refused_as_a_non_interlaced_one_is():
    """Pillow opens this with an empty palette; the native path refuses the
    same file non-interlaced, and both now say the same thing."""
    pixels = np.zeros((8, 8), dtype=np.uint8)
    for interlaced in (True, False):
        data = (
            png_fixtures.build_interlaced(pixels, 8, 3)
            if interlaced
            else png_fixtures.build_png(8, 8, 8, 3, pixels)
        )
        with pytest.raises(png_chunks.PngError, match="requires a PLTE chunk"):
            png_codec.decode(data)


def test_16bit_input_falls_back_to_pillow_and_normalizes_to_8bit():
    from PIL import Image

    arr16 = (np.arange(16, dtype=np.uint16) * 4000).reshape(4, 4)
    img16 = Image.fromarray(arr16)
    import io as std_io

    buf = std_io.BytesIO()
    img16.save(buf, format="PNG")
    # IHDR's bit depth byte, so a fixture that came out 8-bit cannot pass silently.
    assert buf.getvalue()[24] == 16
    decoded = png_codec.decode(buf.getvalue())
    assert decoded.normalized
    assert decoded.bit_depth == 8
    assert any("16-bit" in w for w in decoded.warnings)


@given(
    color_type_bit_depth=st.sampled_from(SHAPES),
    height=st.integers(min_value=1, max_value=12),
    width=st.integers(min_value=1, max_value=12),
    seed=st.integers(min_value=0, max_value=2**31 - 1),
)
@settings(max_examples=40, deadline=None)
def test_encode_decode_property_random_images(
    color_type_bit_depth, height, width, seed
):
    color_type, bit_depth = color_type_bit_depth
    rng = np.random.default_rng(seed)
    pixels = _random_pixels(rng, height, width, color_type, bit_depth)
    palette = (
        bytes(rng.integers(0, 256, size=48, dtype=np.uint8))
        if color_type == 3
        else None
    )
    img = png_codec.PngImage(
        width=width,
        height=height,
        bit_depth=bit_depth,
        color_type=color_type,
        pixels=pixels,
        palette=palette,
        trns=None,
        ancillary=[],
        chunk_order=["PLTE"] if palette else [],
    )
    decoded = png_codec.decode(png_codec.encode(img))
    assert np.array_equal(decoded.pixels, pixels)


# ---- chunks after the image data ----

TEXT_AFTER = ("after_idat", "tEXt", b"Comment\x00after the pixels")
TIME_AFTER = ("after_idat", "tIME", b"\x07\xea\x0c\x0f\x0c\x00\x00")


def _types(data: bytes) -> list[str]:
    return [c.type for c in png_chunks.read_chunks(data)]


def _rgb(seed: int = 0) -> np.ndarray:
    return np.random.default_rng(seed).integers(0, 256, size=(3, 3, 3), dtype=np.uint8)


def _plte_moved_after_idat(*after: png_chunks.Chunk) -> bytes:
    """An indexed file whose PLTE sits after IDAT, which libpng refuses."""
    pixels = np.array([[0, 1], [1, 0]], dtype=np.uint8)
    data = png_fixtures.build_png(2, 2, 8, 3, pixels, palette=bytes(range(6)))
    chunks = png_chunks.read_chunks(data)
    plte = next(c for c in chunks if c.type == "PLTE")
    rest = [c for c in chunks if c.type not in ("PLTE", "IEND")]
    return png_chunks.write_chunks(
        rest + [plte, *after, png_chunks.Chunk("IEND", b"", True)]
    )


def test_chunks_after_idat_stay_after_it():
    data = png_fixtures.build_png(3, 3, 8, 2, _rgb(), extra_chunks=(TEXT_AFTER, TIME_AFTER))
    decoded = png_codec.decode(data)
    assert decoded.chunk_order == ["IDAT", "tEXt", "tIME"]
    assert _types(png_codec.encode(decoded)) == ["IHDR", "IDAT", "tEXt", "tIME", "IEND"]


def test_one_chunk_type_before_and_after_idat_keeps_one_each_side():
    before = ("before_plte", "tEXt", b"Title\x00before")
    data = png_fixtures.build_png(3, 3, 8, 2, _rgb(), extra_chunks=(before, TEXT_AFTER))
    decoded = png_codec.decode(data)
    assert decoded.chunk_order == ["tEXt", "IDAT", "tEXt"]
    texts = [c for c in png_chunks.read_chunks(png_codec.encode(decoded)) if c.type != "IHDR"]
    assert [(c.type, c.data) for c in texts[:3]] == [
        ("tEXt", b"Title\x00before"),
        ("IDAT", texts[1].data),
        ("tEXt", TEXT_AFTER[2]),
    ]


def test_split_idat_then_text_writes_text_after_the_single_idat():
    data = png_fixtures.build_png(
        3, 3, 8, 2, _rgb(), extra_chunks=(TEXT_AFTER,), split_idat=3
    )
    assert _types(data).count("IDAT") == 3
    decoded = png_codec.decode(data)
    assert _types(png_codec.encode(decoded)) == ["IHDR", "IDAT", "tEXt", "IEND"]


def test_plte_after_idat_alone_is_written_before_it_with_no_marker():
    decoded = png_codec.decode(_plte_moved_after_idat())
    assert decoded.chunk_order == ["PLTE"]
    assert _types(png_codec.encode(decoded)) == ["IHDR", "PLTE", "IDAT", "IEND"]


def test_plte_after_idat_goes_ahead_of_the_marker_and_text_stays_after():
    text = png_chunks.Chunk("tEXt", TEXT_AFTER[2], True)
    decoded = png_codec.decode(_plte_moved_after_idat(text))
    assert decoded.chunk_order == ["PLTE", "IDAT", "tEXt"]
    assert _types(png_codec.encode(decoded)) == ["IHDR", "PLTE", "IDAT", "tEXt", "IEND"]


def test_trns_read_after_the_marker_is_recorded_ahead_of_it():
    order: list[str] = []
    png_codec.record_chunk_position(order, "tEXt", after_image=True)
    png_codec.record_chunk_position(order, "tRNS", after_image=True)
    assert order == ["tRNS", "IDAT", "tEXt"]


def test_a_malformed_phys_alone_after_idat_leaves_no_marker():
    bad_phys = ("after_idat", "pHYs", b"\x00")
    decoded = png_codec.decode(
        png_fixtures.build_png(3, 3, 8, 2, _rgb(), extra_chunks=(bad_phys,))
    )
    assert any("pHYs chunk dropped" in w for w in decoded.warnings)
    assert decoded.chunk_order == []


def test_two_idat_markers_refuse_to_encode():
    img = png_codec.PngImage(
        width=1,
        height=1,
        bit_depth=8,
        color_type=2,
        pixels=np.zeros((1, 1, 3), dtype=np.uint8),
        palette=None,
        trns=None,
        ancillary=[png_chunks.Chunk("tEXt", b"a\x00b", True)],
        chunk_order=["IDAT", "tEXt", "IDAT"],
    )
    with pytest.raises(png_chunks.PngError, match="more than one IDAT"):
        png_codec.encode(img)
