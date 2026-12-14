"""Byte-level TIFF codec tests: `decode` against hand-built fixtures, `encode`
against a `struct` parse of what it wrote, and both against each other.

The fixtures come from `tests/tiff_fixtures.py`, which shares nothing with the
codec or with Pillow, so a decoder that agrees with them is not merely agreeing
with the encoder. Where Pillow appears here it is an outside reader of our
bytes, never the source of an expected value.
"""

from __future__ import annotations

import io
import os
import struct

import numpy as np
import pytest
import tiff_fixtures as fx

from daubed.io import tiff_codec
from daubed.io.tiff_codec import TiffError, TiffImage, decode, encode

RED, GREEN, BLUE = (255, 0, 0), (0, 255, 0), (0, 0, 255)


def indexed_image(rows, depth, palette):
    pixels = np.array(rows, dtype=np.uint8)
    flat = bytes(v for entry in palette for v in entry)
    return TiffImage(
        width=pixels.shape[1],
        height=pixels.shape[0],
        bit_depth=depth,
        pixels=pixels,
        palette=flat,
    )


def rgba_image(rows, depth=32):
    pixels = np.array(rows, dtype=np.uint8)
    return TiffImage(
        width=pixels.shape[1],
        height=pixels.shape[0],
        bit_depth=depth,
        pixels=pixels,
        palette=None,
    )


# ----------------------------------------------------------------------
# decode: indexed
# ----------------------------------------------------------------------


def four_bit_file(highest=12):
    entries = [RED, GREEN, BLUE] + [(9, 9, 9)] * 13
    return fx.simple(
        [[0, 1, 2, highest], [3, 4, 5, 6]],
        bits=4,
        photometric=fx.PALETTE,
        cmap=fx.colormap(entries, 4),
    )


def test_a_four_bit_palette_file_reads_at_four_bits_with_sixteen_entries():
    img = decode(four_bit_file())
    assert img.bit_depth == 4
    assert img.palette is not None and len(img.palette) == 16 * 3
    assert img.pixels.tolist() == [[0, 1, 2, 12], [3, 4, 5, 6]]


def test_bit_depth_comes_from_the_declared_tag_not_the_highest_index_used():
    # Highest index is 12, which fits a 4-bit file but would also be what a
    # scan-based recovery promotes to some other depth; 1 fits any.
    assert decode(four_bit_file(highest=1)).bit_depth == 4


def test_a_colormap_is_read_as_planes_of_red_then_green_then_blue():
    entries = [RED, GREEN, BLUE, (10, 20, 30)]
    file = fx.simple(
        [[0, 1, 2, 3]], bits=2, photometric=fx.PALETTE, cmap=fx.colormap(entries, 2)
    )
    palette = decode(file).palette
    assert palette == bytes([255, 0, 0, 0, 255, 0, 0, 0, 255, 10, 20, 30])


def test_colormap_values_are_narrowed_from_16_bits_by_257():
    file = fx.simple(
        [[0, 1]],
        bits=1,
        photometric=fx.PALETTE,
        cmap=fx.colormap([(1, 128, 254), (255, 255, 255)], 1),
    )
    assert decode(file).palette == bytes([1, 128, 254, 255, 255, 255])


def test_a_one_bit_palette_file_is_indexed_not_bilevel():
    file = fx.simple(
        [[0, 1, 1, 0]],
        bits=1,
        photometric=fx.PALETTE,
        cmap=fx.colormap([(1, 2, 3), (200, 2, 3)], 1),
    )
    img = decode(file)
    assert (img.bit_depth, img.palette) == (1, bytes([1, 2, 3, 200, 2, 3]))
    assert img.pixels.tolist() == [[0, 1, 1, 0]]


@pytest.mark.parametrize("compression", [fx.NONE, fx.DEFLATE, fx.PACKBITS])
@pytest.mark.parametrize("big_endian", [False, True])
def test_every_common_compression_and_byte_order_reads_the_same_pixels(
    compression, big_endian
):
    rows = [[(x * 7 + y * 3) % 200 for x in range(9)] for y in range(5)]
    entries = [(i, 255 - i, i // 2) for i in range(256)]
    file = fx.simple(
        rows,
        photometric=fx.PALETTE,
        cmap=fx.colormap(entries, 8),
        compression=compression,
        big_endian=big_endian,
    )
    assert decode(file).pixels.tolist() == rows


def test_a_palette_with_duplicate_colours_and_a_transparent_index_at_5_keeps_indices():
    entries = [(9, 9, 9), (9, 9, 9), (0, 0, 0), (0, 0, 0), (5, 5, 5), (0, 0, 0)]
    rows = [[5, 0, 1, 2, 3, 4, 5]]
    file = fx.simple(
        rows, bits=4, photometric=fx.PALETTE, cmap=fx.colormap(entries, 4)
    )
    assert decode(file).pixels.tolist() == rows


# ----------------------------------------------------------------------
# decode: truecolour and everything converted
# ----------------------------------------------------------------------


def test_rgb_reads_opaque():
    img = decode(fx.simple([[(1, 2, 3), (4, 5, 6)]], samples=3, photometric=fx.RGB))
    assert img.bit_depth == 24 and img.palette is None
    assert img.pixels.tolist() == [[[1, 2, 3, 255], [4, 5, 6, 255]]]
    assert not img.normalized


def test_rgba_keeps_alpha_verbatim():
    img = decode(
        fx.simple(
            [[(1, 2, 3, 4), (5, 6, 7, 0)]],
            samples=4,
            photometric=fx.RGB,
            extra_samples=(2,),
        )
    )
    assert img.bit_depth == 32
    assert img.pixels.tolist() == [[[1, 2, 3, 4], [5, 6, 7, 0]]]


def test_grayscale_widens_to_rgba_and_says_so():
    img = decode(fx.simple([[0, 128, 255]]))
    assert img.pixels[0, :, 0].tolist() == [0, 128, 255]
    assert (img.pixels[..., 3] == 255).all()
    assert img.normalized and img.warnings


def test_white_is_zero_grayscale_is_inverted():
    img = decode(fx.simple([[0, 255]], photometric=fx.WHITE_IS_ZERO))
    assert img.pixels[0, :, 0].tolist() == [255, 0]


def test_a_palette_file_with_no_bits_per_sample_tag_reads_as_one_bit():
    # BitsPerSample defaults to 1, and Pillow omits defaulted tags.
    file = fx.simple(
        [[0, 1, 1, 0, 1, 0, 0, 1, 1]],
        bits=1,
        photometric=fx.PALETTE,
        cmap=fx.colormap([(1, 2, 3), (4, 5, 6)], 1),
        omit=(258,),
    )
    img = decode(file)
    assert img.bit_depth == 1 and len(img.palette) == 6
    assert img.pixels.tolist() == [[0, 1, 1, 0, 1, 0, 0, 1, 1]]


def test_a_bilevel_file_with_no_bits_per_sample_tag_reads_as_one_bit():
    # Width 9 is not a multiple of 8, so reading this as 8-bit garbles it.
    row = [0, 1, 1, 0, 1, 0, 0, 1, 1]
    img = decode(fx.simple([row], bits=1, omit=(258,)))
    assert img.width == 9
    assert img.pixels[0, :, 0].tolist() == [255 * v for v in row]


def test_a_16_bit_grayscale_file_is_scaled_not_clipped_to_white():
    # Two distinct high values: a single-value image passes either way.
    img = decode(fx.simple([[60000, 300, 32768]], bits=16))
    assert img.pixels[0, :, 0].tolist() == [234, 1, 128]


def test_a_big_endian_16_bit_file_scales_the_same_way():
    img = decode(fx.simple([[60000, 300]], bits=16, big_endian=True))
    assert img.pixels[0, :, 0].tolist() == [234, 1]


def test_a_white_is_zero_16_bit_file_is_inverted():
    img = decode(fx.simple([[60000, 300]], bits=16, photometric=fx.WHITE_IS_ZERO))
    assert img.pixels[0, :, 0].tolist() == [(65535 - 60000) >> 8, (65535 - 300) >> 8]


def test_cmyk_and_palette_with_alpha_convert_and_warn():
    cmyk = decode(fx.simple([[(1, 2, 3, 4)]], samples=4, photometric=fx.CMYK))
    assert cmyk.normalized and cmyk.warnings
    pa = decode(
        fx.simple(
            [[(1, 200)]],
            samples=2,
            photometric=fx.PALETTE,
            cmap=fx.colormap([(1, 2, 3), (4, 5, 6)], 8),
            extra_samples=(2,),
        )
    )
    assert pa.palette is None and pa.pixels[0, 0].tolist() == [4, 5, 6, 200]


def test_a_multi_strip_image_matches_its_single_strip_twin():
    # Asymmetric on both axes: a symmetric image hides a strip-boundary bug.
    rows = [[(x * 5 + y * y) % 251 for x in range(7)] for y in range(11)]
    entries = [(i, i, i) for i in range(256)]
    kw = dict(photometric=fx.PALETTE, cmap=fx.colormap(entries, 8), compression=fx.DEFLATE)
    single = decode(fx.simple(rows, **kw)).pixels
    striped = decode(fx.simple(rows, rows_per_strip=3, **kw)).pixels
    assert single.tolist() == striped.tolist() == rows


def test_a_multi_page_file_loads_its_first_page_and_says_so():
    file = fx.build([fx.page([[1, 2]]), fx.page([[200, 201]])])
    img = decode(file)
    assert img.pixels[0, :, 0].tolist() == [1, 2]
    assert any("2 pages" in w for w in img.warnings)


def test_resolution_is_dropped_with_a_warning():
    file = fx.simple([[1]], extra_tags=((282, fx.RATIONAL, ((72, 1),)),))
    assert any("resolution" in w for w in decode(file).warnings)


# ----------------------------------------------------------------------
# decode: refusals
# ----------------------------------------------------------------------


def test_floating_point_samples_are_refused_by_name():
    file = fx.simple([[0]], bits=32, sample_format=(3,))
    with pytest.raises(TiffError, match="'F'"):
        decode(file)


@pytest.mark.parametrize("data", [b"", b"II*\x00garbage", b"not a tiff at all"])
def test_input_pillow_cannot_read_raises_tiff_error_not_a_pillow_exception(data):
    with pytest.raises(TiffError):
        decode(data)


def test_a_png_is_not_mistaken_for_a_tiff():
    from PIL import Image

    buf = io.BytesIO()
    Image.new("RGB", (2, 2)).save(buf, "PNG")
    with pytest.raises(TiffError, match="not a TIFF"):
        decode(buf.getvalue())


# ----------------------------------------------------------------------
# peek_page_count
# ----------------------------------------------------------------------

peek = tiff_codec.peek_page_count


def pages_file(count: int, *, big_endian: bool = False) -> bytes:
    return fx.build([fx.page([[i, i + 1]]) for i in range(count)], big_endian=big_endian)


def on_disk(tmp_path, data: bytes, name: str = "target.tif"):
    path = tmp_path / name
    path.write_bytes(data)
    return path


def bigtiff_chain(count: int, order: str) -> bytes:
    """A BigTIFF header and `count` IFDs of zeroed 20-byte entries, page `i`
    holding `i + 1` of them, so a walk skipping 12 bytes per entry lands on
    the wrong link. The walk reads no entry, so none needs to mean anything."""
    out = bytearray((b"II" if order == "<" else b"MM") + struct.pack(order + "HHHQ", 43, 8, 0, 16))
    for i in range(count):
        entries = i + 1
        end = len(out) + 8 + 20 * entries + 8
        out += struct.pack(order + "Q", entries) + bytes(20 * entries)
        out += struct.pack(order + "Q", end if i + 1 < count else 0)
    return bytes(out)


def ifd_offsets(data: bytes) -> list[int]:
    """Where each IFD of a little-endian classic file starts, in chain order."""
    (at,) = struct.unpack_from("<I", data, 4)
    found = []
    while at:
        found.append(at)
        (count,) = struct.unpack_from("<H", data, at)
        (at,) = struct.unpack_from("<I", data, at + 2 + 12 * count)
    return found


def link_of(data: bytes, ifd: int) -> int:
    """Where the next-IFD offset of the little-endian IFD at `ifd` sits."""
    (count,) = struct.unpack_from("<H", data, ifd)
    return ifd + 2 + 12 * count


@pytest.mark.parametrize("count", [1, 2, 3])
def test_peek_counts_a_classic_little_endian_files_pages(tmp_path, count):
    assert peek(on_disk(tmp_path, pages_file(count))) == count


def test_peek_counts_a_big_endian_files_pages(tmp_path):
    assert peek(on_disk(tmp_path, pages_file(3, big_endian=True))) == 3


@pytest.mark.parametrize("order", ["<", ">"])
def test_peek_counts_a_bigtiffs_pages(tmp_path, order):
    """Big-endian is the order that tells an 8-byte link from a 4-byte one:
    read little-endian, the low half of a small offset is the whole of it."""
    assert peek(on_disk(tmp_path, bigtiff_chain(3, order))) == 3


def bigtiff_header(offset_size: int = 8, reserved: int = 0) -> bytes:
    return b"II" + struct.pack("<HHHQ", 43, offset_size, reserved, 16)


@pytest.mark.parametrize(
    "case",
    [
        "missing",
        "directory",
        "png",
        "empty",
        "header only",
        "first IFD past EOF",
        "BigTIFF with 4-byte offsets",
        "BigTIFF reserved word set",
        "BigTIFF header cut short",
    ],
)
def test_peek_gives_none_for_anything_with_no_page_it_could_count(tmp_path, case):
    """Two of the BigTIFF headers carry a real chain after them, so only the
    header check stands between them and a count."""
    from PIL import Image

    png = io.BytesIO()
    Image.new("RGB", (2, 2)).save(png, "PNG")
    chain = bigtiff_chain(3, "<")[16:]
    paths = {
        "missing": lambda: tmp_path / "missing.tif",
        "directory": lambda: tmp_path,
        "png": lambda: on_disk(tmp_path, png.getvalue()),
        "empty": lambda: on_disk(tmp_path, b""),
        "header only": lambda: on_disk(tmp_path, b"II\x2a\x00"),
        "first IFD past EOF": lambda: on_disk(tmp_path, b"II\x2a\x00" + struct.pack("<I", 4096)),
        "BigTIFF with 4-byte offsets": lambda: on_disk(tmp_path, bigtiff_header(4) + chain),
        "BigTIFF reserved word set": lambda: on_disk(tmp_path, bigtiff_header(8, 1) + chain),
        "BigTIFF header cut short": lambda: on_disk(tmp_path, bigtiff_header()[:12]),
    }
    assert peek(paths[case]()) is None


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="no named pipes")
def test_peek_never_opens_a_named_pipe(tmp_path, monkeypatch):
    """Opening a FIFO with no writer blocks forever, on the GUI thread."""
    path = tmp_path / "target.tif"
    os.mkfifo(path)

    def refuse(*_a, **_k):
        raise AssertionError("opened a named pipe")

    monkeypatch.setattr(tiff_codec, "open", refuse, raising=False)
    assert peek(path) is None


def test_a_chain_that_loops_back_counts_each_page_once(tmp_path):
    data = bytearray(pages_file(2))
    first, second = ifd_offsets(bytes(data))
    struct.pack_into("<I", data, link_of(bytes(data), second), first)
    assert peek(on_disk(tmp_path, bytes(data))) == 2


def test_a_chain_cut_short_inside_a_page_keeps_the_pages_before_it(tmp_path):
    data = pages_file(3)
    third = ifd_offsets(data)[2]
    assert peek(on_disk(tmp_path, data[: third + 6])) == 2


def test_a_link_past_the_end_of_the_file_ends_the_chain_there(tmp_path):
    data = bytearray(pages_file(2))
    second = ifd_offsets(bytes(data))[1]
    struct.pack_into("<I", data, link_of(bytes(data), second), len(data) + 64)
    assert peek(on_disk(tmp_path, bytes(data))) == 2


def test_peek_never_reads_a_payload_so_garbage_strips_still_count(tmp_path):
    data = bytearray(pages_file(3))
    first = ifd_offsets(bytes(data))[0]
    data[8:first] = b"\xff" * (first - 8)
    assert peek(on_disk(tmp_path, bytes(data))) == 3


def test_peek_stops_at_the_cap(tmp_path, monkeypatch):
    monkeypatch.setattr(tiff_codec, "MAX_PEEK_PAGES", 3)
    assert peek(on_disk(tmp_path, pages_file(5))) == 3


@pytest.mark.parametrize("source", ["little-endian", "big-endian", "pillow"])
def test_peek_agrees_with_the_count_the_open_warning_names(tmp_path, source):
    """Two readers count pages, Pillow's `n_frames` for the open warning and
    the walk for the save prompt, so the two must say the same number."""
    from PIL import Image

    if source == "pillow":
        frames = [Image.new("RGB", (3, 2), (i * 40, 0, 0)) for i in range(4)]
        buf = io.BytesIO()
        frames[0].save(buf, "TIFF", save_all=True, append_images=frames[1:])
        data = buf.getvalue()
    else:
        data = pages_file(3, big_endian=source == "big-endian")
    path = on_disk(tmp_path, data)

    count = peek(path)
    with Image.open(path) as im:
        assert count == im.n_frames
    assert f"this TIFF has {count} pages; only the first was opened" in decode(data).warnings


def damaged_chain(shape: str) -> bytes:
    """A 2-page file whose chain breaks after page 2, or after page 1 for
    "first link past EOF"."""
    data = bytearray(pages_file(2))
    first, second = ifd_offsets(bytes(data))
    link = link_of(bytes(data), second)
    if shape == "zero-entry IFD":
        struct.pack_into("<I", data, link, len(data))
        data += struct.pack("<HI", 0, 0)
    else:
        targets = {
            "link past EOF": (link, len(data) + 64),
            "link a few bytes before EOF": (link, len(data) - 4),
            "link misaligned into another IFD": (link, first + 2),
            "first link past EOF": (link_of(bytes(data), first), len(data) + 64),
        }
        at, value = targets[shape]
        struct.pack_into("<I", data, at, value)
    return bytes(data)


def test_a_damaged_page_chain_still_opens_page_one_and_says_where_it_broke():
    """Pillow's `n_frames` raises a bare `TypeError` on each of these, and
    leaves the image on a later page, so merely catching it opens page 2's
    pixels as page 1."""
    shapes = {
        "link past EOF": 2,
        "link a few bytes before EOF": 2,
        "zero-entry IFD": 2,
        "link misaligned into another IFD": 2,
        "first link past EOF": 1,
    }
    failures = []
    for shape, intact in shapes.items():
        try:
            img = decode(damaged_chain(shape))
        except Exception as exc:
            failures.append(f"{shape}: {type(exc).__name__}: {exc}")
            continue
        note = (
            f"this TIFF's page list is damaged after page {intact}; "
            "only the first page was opened"
        )
        if img.pixels[0, :, 0].tolist() != [0, 1] or note not in img.warnings:
            failures.append(f"{shape}: {img.pixels[0, :, 0].tolist()} {img.warnings}")
    assert not failures, "\n".join(failures)


def test_four_bit_in_four_bit_out_with_a_sixteen_entry_colormap():
    entries = [RED, GREEN, BLUE] + [(9, 9, 9)] * 13
    img = indexed_image([[0, 1, 2, 12], [3, 4, 5, 6]], 4, entries)
    tags = fx.read_tags(encode(img))
    assert tags[258] == (4,)
    assert len(tags[320]) == 3 * 16
    assert tags[262] == (3,)


def test_a_short_palette_is_padded_to_the_size_the_spec_demands():
    img = indexed_image([[0, 1, 2]], 4, [RED, GREEN, BLUE])
    tags = fx.read_tags(encode(img))
    assert len(tags[320]) == 48
    back = decode(encode(img))
    assert back.palette[:9] == bytes(RED + GREEN + BLUE)
    assert back.palette[9:] == bytes(39)


def test_colormap_values_are_written_scaled_by_257_so_white_is_65535():
    img = indexed_image([[0, 1]], 1, [(0, 0, 0), (255, 255, 255)])
    cmap = fx.read_tags(encode(img))[320]
    assert max(cmap) == 65535
    assert cmap == (0, 65535, 0, 65535, 0, 65535)


def test_colormap_is_planar_not_interleaved():
    img = indexed_image([[0, 1]], 1, [(1, 2, 3), (4, 5, 6)])
    cmap = fx.read_tags(encode(img))[320]
    assert cmap == (257, 4 * 257, 2 * 257, 5 * 257, 3 * 257, 6 * 257)


def test_the_writer_emits_a_classic_little_endian_deflate_file_with_one_ifd():
    data = encode(indexed_image([[0]], 8, [RED]))
    assert data[:4] == b"II\x2a\x00"
    tags = fx.read_tags(data)
    assert tags[259] == (tiff_codec.COMPRESSION_DEFLATE,)
    assert tags[284] == (1,) and tags[339] == (1,)


@pytest.mark.parametrize("depth", [1, 4, 8])
@pytest.mark.parametrize("width", [1, 3, 8, 9, 17])
def test_indexed_round_trip_at_awkward_widths(depth, width):
    limit = 1 << depth
    rows = [[(x * 3 + y * 5) % limit for x in range(width)] for y in range(4)]
    entries = [((i * 37) % 256, (i * 11) % 256, i % 256) for i in range(limit)]
    back = decode(encode(indexed_image(rows, depth, entries)))
    assert back.bit_depth == depth
    assert back.pixels.tolist() == rows
    assert back.palette == bytes(v for e in entries for v in e)


def test_a_palette_with_duplicate_colours_round_trips_as_indices():
    entries = [(7, 7, 7)] * 3 + [(0, 0, 0)] * 3
    rows = [[5, 0, 1, 2, 3, 4]]
    back = decode(encode(indexed_image(rows, 4, entries)))
    assert back.pixels.tolist() == rows


def test_rgba_round_trip_keeps_alpha_and_declares_it():
    rng = np.random.default_rng(1)
    rows = rng.integers(0, 256, size=(6, 5, 4), dtype=np.uint8)
    data = encode(rgba_image(rows))
    assert fx.read_tags(data)[338] == (2,)
    back = decode(data)
    assert back.bit_depth == 32 and back.pixels.tolist() == rows.tolist()


def test_rgb_round_trip_writes_three_samples_and_no_extra_samples_tag():
    rows = np.full((3, 4, 4), 255, dtype=np.uint8)
    rows[..., 0] = np.arange(4, dtype=np.uint8) * 60
    data = encode(rgba_image(rows, depth=24))
    tags = fx.read_tags(data)
    assert tags[258] == (8, 8, 8) and 338 not in tags
    assert decode(data).pixels.tolist() == rows.tolist()


def test_a_large_image_is_written_as_several_strips_that_decode_intact():
    rng = np.random.default_rng(2)
    rows = rng.integers(0, 256, size=(300, 200, 4), dtype=np.uint8)
    data = encode(rgba_image(rows))
    tags = fx.read_tags(data)
    assert len(tags[273]) > 1
    assert len(tags[273]) == len(tags[279])
    assert decode(data).pixels.tolist() == rows.tolist()


def test_our_output_is_readable_by_pillow_as_an_outside_reader():
    from PIL import Image

    entries = [RED, GREEN, BLUE] + [(9, 9, 9)] * 13
    rows = [[0, 1, 2, 12], [3, 4, 5, 6]]
    im = Image.open(io.BytesIO(encode(indexed_image(rows, 4, entries))))
    im.load()
    assert im.mode == "P" and np.array(im).tolist() == rows
    assert im.getpalette()[:9] == [255, 0, 0, 0, 255, 0, 0, 0, 255]


@pytest.mark.parametrize(
    "img, message",
    [
        (indexed_image([[0]], 2, [RED]), "2-bit"),
        (indexed_image([[16]], 4, [RED]), "does not fit"),
        (indexed_image([[0]], 1, [RED, GREEN, BLUE]), "do not fit"),
    ],
)
def test_encode_refuses_what_it_cannot_write_by_name(img, message):
    with pytest.raises(TiffError, match=message):
        encode(img)


def test_encode_refuses_indexed_without_a_palette_and_mismatched_shapes():
    bad = indexed_image([[0]], 8, [RED])
    bad.palette = None
    with pytest.raises(TiffError, match="colour table"):
        encode(bad)
    wrong = indexed_image([[0, 0]], 8, [RED])
    wrong.width = 5
    with pytest.raises(TiffError, match="declares"):
        encode(wrong)
