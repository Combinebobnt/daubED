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
    assert compressed == zlib.compress(first + 4 * up, level=png_codec.ZLIB_LEVEL)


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
    """Direct check of decode's unfilter against hand-computed filtered
    bytes, independent of this codec's own encoder, unlike the round-trip
    tests above."""
    from daubed.io.png_codec import _unfilter_scanlines

    orig = [5, 50, 100]  # bpp=1, single row, zero previous row
    bpp = 1

    sub_filtered = [(5 - 0) & 0xFF, (50 - 5) & 0xFF, (100 - 50) & 0xFF]
    raw = bytes([1] + sub_filtered)
    got = _unfilter_scanlines(raw, height=1, stride=3, bpp=bpp)
    assert got.ravel().tolist() == orig

    avg_filtered = [
        (5 - (0 + 0) // 2) & 0xFF,
        (50 - (5 + 0) // 2) & 0xFF,
        (100 - (50 + 0) // 2) & 0xFF,
    ]
    raw = bytes([3] + avg_filtered)
    got = _unfilter_scanlines(raw, height=1, stride=3, bpp=bpp)
    assert got.ravel().tolist() == orig

    # Paeth with an all-zero previous row: b=c=0 always, so predictor==a.
    paeth_filtered = [(5 - 0) & 0xFF, (50 - 5) & 0xFF, (100 - 50) & 0xFF]
    raw = bytes([4] + paeth_filtered)
    got = _unfilter_scanlines(raw, height=1, stride=3, bpp=bpp)
    assert got.ravel().tolist() == orig


# The unfilter has two paths: an anti-diagonal wavefront for bands with
# enough Average/Paeth work, and a row-at-a-time path below that.
# min_bytes_per_step=0 forces the wavefront on every band; the default lets
# small inputs take the row path. The decoding checks below run both.
BOTH_PATHS = pytest.mark.parametrize(
    "path_kw", [{"min_bytes_per_step": 0}, {}], ids=["wavefront", "default"]
)


def _filtered_rows(rng, height, stride, filters):
    arr = rng.integers(0, 256, size=(height, stride + 1), dtype=np.uint8)
    arr[:, 0] = filters
    return arr.tobytes()


def _assert_unfilter_matches_reference(raw, height, stride, bpp, **kw):
    got = png_codec._unfilter_scanlines(raw, height, stride, bpp, **kw)
    assert got.shape == (height, stride)
    assert got.tobytes() == png_fixtures.reference_unfilter(raw, height, stride, bpp)


@given(
    bpp=st.sampled_from([1, 2, 3, 4, 6, 8]),
    width=st.integers(min_value=1, max_value=40),
    height=st.integers(min_value=1, max_value=40),
    band_rows=st.integers(min_value=1, max_value=8),
    min_bytes_per_step=st.sampled_from([4, 16, None]),
    seed=st.integers(min_value=0, max_value=2**31 - 1),
)
@settings(max_examples=150, deadline=None)
def test_unfilter_matches_the_slow_reference_on_random_rows(
    bpp, width, height, band_rows, min_bytes_per_step, seed
):
    """Once all wavefront, then at a threshold that at 4 or 16 puts wavefront
    and row-path bands side by side in one image (the shipped default cannot
    at these sizes)."""
    rng = np.random.default_rng(seed)
    stride = width * bpp
    raw = _filtered_rows(rng, height, stride, rng.integers(0, 5, size=height))
    _assert_unfilter_matches_reference(
        raw, height, stride, bpp, band_rows=band_rows, min_bytes_per_step=0
    )
    _assert_unfilter_matches_reference(
        raw, height, stride, bpp,
        band_rows=band_rows, min_bytes_per_step=min_bytes_per_step,
    )


def test_unfilter_across_the_shipped_band_seam_matches_the_reference():
    """1100 Paeth rows span two shipped-size bands, so the second band is
    seeded from the first one's last row. 40 px RGBA is past the default
    threshold, so the default run takes the wavefront for both bands too."""
    height, stride, bpp = 1100, 40 * 4, 4
    band = png_codec._UNFILTER_BAND_ROWS
    assert band < height
    # Both bands clear the shipped threshold, so the default run is a wavefront run too.
    for rows in (band, height - band):
        assert rows * stride >= png_codec._WAVEFRONT_MIN_BYTES_PER_STEP * (rows + 40)
    raw = _filtered_rows(np.random.default_rng(560), height, stride, 4)
    _assert_unfilter_matches_reference(raw, height, stride, bpp)
    _assert_unfilter_matches_reference(raw, height, stride, bpp, min_bytes_per_step=0)


def _mixed_filters(height, sequential_rows):
    """Sub and Up rows everywhere except Average/Paeth at `sequential_rows`."""
    filters = np.array([1, 2] * height, dtype=np.uint8)[:height]
    for r in sequential_rows:
        filters[r] = 3 + r % 2
    return filters


@BOTH_PATHS
@pytest.mark.parametrize(
    "case",
    [
        # Average/Paeth at the very top and bottom: the span is the whole image.
        dict(height=12, width=9, bpp=3, rows=[0, 11]),
        # Nonzero Sub/Up rows before the span seed its first band.
        dict(height=12, width=9, bpp=4, rows=[5, 6, 7]),
        # band_rows=2 cuts the span 2..8 so that rows 6..7 hold no Average/Paeth row.
        dict(height=10, width=7, bpp=2, rows=[2, 5, 8], band_rows=2),
        dict(height=9, width=1, bpp=4, rows=[1, 4, 8]),
        dict(height=1, width=13, bpp=3, rows=[0]),
        dict(height=1, width=5000, bpp=1, rows=[0]),
        dict(height=5000, width=2, bpp=4, rows=[1, 2500, 4998]),
    ],
    ids=["span-edges", "seed-row", "band-without-sequential", "width-1", "height-1",
         "strip-1x5000", "strip-5000x2"],
)
def test_unfilter_edge_shapes_match_the_reference(case, path_kw):
    height, width, bpp = case["height"], case["width"], case["bpp"]
    stride = width * bpp
    raw = _filtered_rows(
        np.random.default_rng(height * 31 + width),
        height, stride, _mixed_filters(height, case["rows"]),
    )
    kw = dict(path_kw)
    if "band_rows" in case:
        kw["band_rows"] = case["band_rows"]
    _assert_unfilter_matches_reference(raw, height, stride, bpp, **kw)


@BOTH_PATHS
@pytest.mark.parametrize(
    "above, filtered, expected",
    [
        # Second pixel sees a=0, b=3, c=1: pa=2, pb=pc=1, so the b-before-c
        # tie predicts b=3, and 3 + 7 = 10.
        ([1, 3], [255, 7], [0, 10]),
        # Second pixel sees a=0, b=15, c=10: pa=pc=5, pb=10, so the
        # a-before-c tie predicts a=0, and 0 + 7 = 7.
        ([10, 15], [246, 7], [0, 7]),
    ],
    ids=["b-beats-c", "a-beats-c"],
)
def test_paeth_ties_break_a_then_b_then_c(above, filtered, expected, path_kw):
    """In each case the first pixel decodes to 0 so that it is the second
    pixel's a. Only a tie between candidates of different value can show in
    the output, which these two are."""
    raw = bytes([0, *above, 4, *filtered])
    got = png_codec._unfilter_scanlines(raw, height=2, stride=2, bpp=1, **path_kw)
    assert got.tolist() == [above, expected]


def test_unfilter_names_the_first_bad_filter_byte_and_its_scanline():
    filters = np.zeros(10, dtype=np.uint8)
    filters[7] = 5
    filters[9] = 6
    raw = _filtered_rows(np.random.default_rng(0), 10, 4, filters)
    with pytest.raises(png_chunks.UnsupportedPngError, match="filter type 5 at scanline 7"):
        png_codec._unfilter_scanlines(raw, 10, 4, 1)


def test_unfilter_reports_truncated_pixel_data():
    with pytest.raises(png_chunks.PngError, match="truncated at scanline 1"):
        png_codec._unfilter_scanlines(bytes(7), 2, 4, 1)


@pytest.mark.parametrize("filters", [0, [0, 1, 2, 3, 4, 4, 3]], ids=["all-none", "mixed"])
def test_decoded_pixels_are_writable(filters):
    """The unfilter result becomes the document's pixels, so it must be an
    owned, writable array even when every row is None and the data needed no
    arithmetic at all."""
    height, width = 7, 5
    raw = _filtered_rows(np.random.default_rng(1), height, width * 4, filters)
    data = (
        png_fixtures.PNG_SIGNATURE
        + png_fixtures.raw_chunk("IHDR", png_fixtures.build_ihdr(width, height, 8, 6))
        + png_fixtures.raw_chunk("IDAT", zlib.compress(raw))
        + png_fixtures.raw_chunk("IEND", b"")
    )
    pixels = png_codec.decode(data).pixels
    assert pixels.flags.writeable
    pixels[0, 0, 0] ^= 0xFF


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
