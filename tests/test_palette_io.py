"""Palette interchange: reading a palette out of a WAD's PLAYPAL lump, a raw
`.pal`/`.lmp`, JASC `.pal` text, GIMP `.gpl`, Adobe `.act`, Paint.NET `.txt`
or another PNG's own PLTE/tRNS, and writing one back out.

Headless: this module is Qt-free and stays that way (`io/` as a whole is
covered by the headless-import test), so these tests build files by hand
rather than driving any dialog.
"""

from __future__ import annotations

import pathlib
import struct

import numpy as np
import pytest

from daubed.core.palette import LUT_SIZE, Palette
from daubed.io import palette_io
from daubed.io.palette_io import (
    BLOCK_SIZE,
    PaletteReadError,
    PaletteWriteError,
    read_palettes,
    resolve_save_target,
    save_losses,
    write_palette,
)
from tests import png_fixtures


def _rgb_block(seed: int) -> bytes:
    rng = np.random.default_rng(seed)
    return bytes(rng.integers(0, 256, size=BLOCK_SIZE, dtype=np.uint8))


def _build_wad(lumps: dict[str, bytes], *, magic: bytes = b"IWAD") -> bytes:
    """A minimal WAD: header, lump data back-to-back, then the directory."""
    body = bytearray()
    offsets: list[tuple[str, int, int]] = []
    for name, data in lumps.items():
        offsets.append((name, len(body) + WAD_HEADER_SIZE, len(data)))
        body += data

    directory = bytearray()
    for name, file_pos, size in offsets:
        directory += struct.pack("<II8s", file_pos, size, name.encode("ascii"))

    dir_offset = WAD_HEADER_SIZE + len(body)
    header = struct.pack("<4sII", magic, len(lumps), dir_offset)
    return header + bytes(body) + bytes(directory)


WAD_HEADER_SIZE = 12


def test_a_synthetic_wad_round_trips_to_a_palette_set(tmp_path):
    playpal = _rgb_block(1) + _rgb_block(2)
    data = _build_wad({"PLAYPAL": playpal, "TEXTURE1": b"\x00" * 4})
    path = tmp_path / "test.wad"
    path.write_bytes(data)

    result = read_palettes(path)

    assert result.source == "PLAYPAL"
    assert len(result.palettes) == 2
    assert result.block_labels[0] == "0 - base"
    np.testing.assert_array_equal(
        result.palettes[0].to_rgb_bytes(), _rgb_block(1)
    )
    np.testing.assert_array_equal(
        result.palettes[1].to_rgb_bytes(), _rgb_block(2)
    )


def test_a_wad_with_no_playpal_refuses_by_name(tmp_path):
    data = _build_wad({"TEXTURE1": b"\x00" * 4})
    path = tmp_path / "no_playpal.wad"
    path.write_bytes(data)

    with pytest.raises(PaletteReadError, match="no PLAYPAL"):
        read_palettes(path)


def test_a_wad_with_a_truncated_directory_refuses_rather_than_reading_past_the_end(
    tmp_path,
):
    data = _build_wad({"PLAYPAL": _rgb_block(3)})
    # Claim ten lumps when the file only carries the bytes for one.
    truncated = data[:WAD_HEADER_SIZE] + struct.pack("<4sII", b"IWAD", 10, 12)[4:]
    path = tmp_path / "truncated.wad"
    path.write_bytes(truncated)

    with pytest.raises(PaletteReadError, match="past end of file"):
        read_palettes(path)


def test_never_writes_the_wad_file(tmp_path):
    data = _build_wad({"PLAYPAL": _rgb_block(4)})
    path = tmp_path / "readonly.wad"
    path.write_bytes(data)
    before_bytes = path.read_bytes()
    before_mtime = path.stat().st_mtime_ns

    read_palettes(path)

    assert path.read_bytes() == before_bytes
    assert path.stat().st_mtime_ns == before_mtime


@pytest.mark.parametrize("suffix", [".pal", ".lmp", ".playpal"])
def test_a_multi_block_raw_palette_file_yields_every_block_in_order(tmp_path, suffix):
    data = _rgb_block(5) + _rgb_block(6) + _rgb_block(7)
    path = tmp_path / f"palette{suffix}"
    path.write_bytes(data)

    result = read_palettes(path)

    assert len(result.palettes) == 3
    np.testing.assert_array_equal(result.palettes[0].to_rgb_bytes(), _rgb_block(5))
    np.testing.assert_array_equal(result.palettes[2].to_rgb_bytes(), _rgb_block(7))


def test_a_767_byte_raw_palette_refuses(tmp_path):
    path = tmp_path / "short.pal"
    path.write_bytes(_rgb_block(8)[:-1])

    with pytest.raises(PaletteReadError):
        read_palettes(path)


def test_a_1000_byte_raw_palette_refuses(tmp_path):
    path = tmp_path / "odd.pal"
    path.write_bytes(_rgb_block(9) + b"\x00" * 232)  # 1000 bytes total

    with pytest.raises(PaletteReadError):
        read_palettes(path)


def test_a_png_yields_its_own_plte_and_trns_as_one_block(tmp_path):
    rgb = bytes([10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120])  # 4 entries
    trns = bytes([0, 255, 255, 255])
    data = png_fixtures.build_png(
        2, 2, 8, 3, np.zeros((2, 2), dtype=np.uint8), palette=rgb, trns=trns
    )
    path = tmp_path / "sprite.png"
    path.write_bytes(data)

    result = read_palettes(path)

    assert len(result.palettes) == 1
    assert result.palettes[0].to_rgb_bytes() == rgb
    assert result.palettes[0].to_alpha_bytes() == trns


def test_a_png_with_no_plte_refuses(tmp_path):
    data = png_fixtures.build_png(2, 2, 8, 2, np.zeros((2, 2, 3), dtype=np.uint8))
    path = tmp_path / "truecolour.png"
    path.write_bytes(data)

    with pytest.raises(PaletteReadError):
        read_palettes(path)


def _indexed_png(palette: bytes, trns: bytes | None = None) -> bytes:
    return png_fixtures.build_png(
        2, 2, 8, 3, np.zeros((2, 2), dtype=np.uint8), palette=palette, trns=trns
    )


def _png_with_bad_plte_crc() -> bytes:
    return (
        png_fixtures.PNG_SIGNATURE
        + png_fixtures.raw_chunk("IHDR", png_fixtures.build_ihdr(2, 2, 8, 3))
        + png_fixtures.raw_chunk_bad_crc("PLTE", bytes(12))
        + png_fixtures.raw_chunk("IEND", b"")
    )


#: Each a PNG a palette cannot be read from, by container or by chunk content.
MALFORMED_PALETTE_PNGS = {
    "bad-signature": lambda: b"\x89PNX" + _indexed_png(bytes(12))[4:],
    "bad-critical-crc": _png_with_bad_plte_crc,
    "plte-not-a-multiple-of-3": lambda: _indexed_png(bytes(10)),
    "empty-plte": lambda: _indexed_png(b""),
    "plte-over-256-entries": lambda: _indexed_png(bytes(3 * 257)),
    "trns-longer-than-plte": lambda: _indexed_png(bytes(12), bytes(5)),
}


# Control: reverted by removing `_read_png`'s two translations; the container
# cases raise `PngError` and the chunk cases `ValueError`, and this goes red.
@pytest.mark.parametrize("case", sorted(MALFORMED_PALETTE_PNGS))
def test_a_malformed_png_refuses_as_a_palette_read_error(tmp_path, case):
    path = tmp_path / "bad.png"
    path.write_bytes(MALFORMED_PALETTE_PNGS[case]())

    with pytest.raises(PaletteReadError, match="bad.png"):
        read_palettes(path)


def test_palette_filter_string_names_every_format():
    filter_string = palette_io.palette_filter_string()
    assert ".wad" in filter_string
    assert ".pal" in filter_string
    assert ".png" in filter_string
    assert ".txt" in filter_string
    assert "All files" in filter_string


def _paintnet_line(alpha: int, red: int, green: int, blue: int) -> str:
    return f"{alpha:02x}{red:02x}{green:02x}{blue:02x}"


def _paintnet_rows(count: int, seed: int) -> np.ndarray:
    """`count` rows of (alpha, red, green, blue) uint8, deterministic."""
    rng = np.random.default_rng(seed)
    return rng.integers(0, 256, size=(count, 4), dtype=np.uint8)


def test_a_96_entry_paintnet_txt_round_trips_every_colour(tmp_path):
    rows = _paintnet_rows(96, 10)
    text = "\n".join(_paintnet_line(*row) for row in rows)
    path = tmp_path / "palette.txt"
    path.write_text(text)

    result = read_palettes(path)

    assert len(result.palettes) == 1
    palette = result.palettes[0]
    assert len(palette) == LUT_SIZE
    for i, (alpha, red, green, blue) in enumerate(rows):
        assert tuple(int(v) for v in palette.entries[i]) == (
            int(red),
            int(green),
            int(blue),
            int(alpha),
        )


def test_paintnet_txt_skips_comment_lines(tmp_path):
    text = "\n".join(
        [
            "; a leading comment",
            _paintnet_line(255, 10, 20, 30),
            "; a comment between colours",
            _paintnet_line(200, 40, 50, 60),
            "; a trailing comment",
        ]
    )
    path = tmp_path / "palette.txt"
    path.write_text(text)

    result = read_palettes(path)

    entries = result.palettes[0].entries
    assert tuple(int(v) for v in entries[0]) == (10, 20, 30, 255)
    assert tuple(int(v) for v in entries[1]) == (40, 50, 60, 200)
    # The comment lines produced no colours, so index 2 is padding, not the
    # 3rd comment's non-existent colour.
    assert tuple(int(v) for v in entries[2]) == (255, 255, 255, 255)


@pytest.mark.parametrize("pad", [True, False])
def test_paintnet_txt_written_by_paintnet_with_a_bom_and_crlf_reads(tmp_path, pad):
    """Paint.NET's own files start with a UTF-8 byte-order mark and a comment;
    the mark used to glue onto that comment and refuse line 1."""
    text = "; paint.net Palette File\r\n" + _paintnet_line(255, 10, 20, 30) + "\r\n"
    path = tmp_path / "palette.txt"
    path.write_bytes(b"\xef\xbb\xbf" + text.encode("ascii"))

    entries = read_palettes(path, pad_paintnet=pad).palettes[0].entries

    assert tuple(int(v) for v in entries[0]) == (10, 20, 30, 255)
    assert len(entries) == (256 if pad else 1)


def test_paintnet_txt_skips_blank_lines(tmp_path):
    text = "\n".join(
        [
            "",
            _paintnet_line(255, 1, 2, 3),
            "   ",
            _paintnet_line(255, 4, 5, 6),
            "",
        ]
    )
    path = tmp_path / "palette.txt"
    path.write_text(text)

    result = read_palettes(path)

    entries = result.palettes[0].entries
    assert tuple(int(v) for v in entries[0]) == (1, 2, 3, 255)
    assert tuple(int(v) for v in entries[1]) == (4, 5, 6, 255)
    assert tuple(int(v) for v in entries[2]) == (255, 255, 255, 255)


def test_a_short_paintnet_txt_is_padded_with_opaque_white(tmp_path):
    rows = _paintnet_rows(96, 11)
    text = "\n".join(_paintnet_line(*row) for row in rows)
    path = tmp_path / "palette.txt"
    path.write_text(text)

    result = read_palettes(path)

    entries = result.palettes[0].entries
    assert len(result.palettes[0]) == LUT_SIZE
    for i in range(96, LUT_SIZE):
        assert tuple(int(v) for v in entries[i]) == (255, 255, 255, 255)


def test_a_long_paintnet_txt_is_truncated_to_256_without_error(tmp_path):
    """300 colours, with comments and blanks interleaved through the first
    256 so more than 256 physical lines are needed to gather 256 colours.
    That discriminates "stop after 256 colours" from a naive "keep the first
    256 lines", which would silently swallow some noise lines as if they
    were colours or miscount where the 256th real colour falls.
    """
    rows = _paintnet_rows(300, 12)
    lines: list[str] = []
    for i in range(256):
        if i % 8 == 0:
            lines.append(f"; comment before colour {i}")
        if i % 13 == 0:
            lines.append("")
        lines.append(_paintnet_line(*rows[i]))
    # More than 256 physical lines were needed just to reach 256 colours.
    assert len(lines) > 256
    # The remaining 44 colours (and their own noise) must be dropped, not
    # read as an error and not appended past the 256th entry.
    for i in range(256, 300):
        lines.append(_paintnet_line(*rows[i]))
    path = tmp_path / "palette.txt"
    path.write_text("\n".join(lines))

    result = read_palettes(path)

    entries = result.palettes[0].entries
    assert len(result.palettes[0]) == LUT_SIZE
    for i in range(LUT_SIZE):
        alpha, red, green, blue = rows[i]
        assert tuple(int(v) for v in entries[i]) == (
            int(red),
            int(green),
            int(blue),
            int(alpha),
        )


def test_an_unpadded_paintnet_read_keeps_the_files_own_colours_exactly(tmp_path):
    """No synthetic white, while a real trailing white survives; RGB hidden
    under alpha 0 survives; one RGB at two alphas stays two entries."""
    path = tmp_path / "short.txt"
    path.write_text(
        "; favourites\n"
        "FF102030\n"
        "\n"
        "00ABCDEF\n"
        "80102030\n"
        "; a trailing comment\n"
        "ffffffff\n"
    )

    palette = read_palettes(path, pad_paintnet=False).palettes[0]

    assert [tuple(int(v) for v in row) for row in palette.entries] == [
        (0x10, 0x20, 0x30, 255),
        (0xAB, 0xCD, 0xEF, 0),
        (0x10, 0x20, 0x30, 0x80),
        (255, 255, 255, 255),
    ]
    assert palette.trns_length == 3


def test_an_unpadded_paintnet_read_of_one_colour_adds_nothing(tmp_path):
    path = tmp_path / "one.txt"
    path.write_text("ff010203\n")

    assert len(read_palettes(path, pad_paintnet=False).palettes[0]) == 1
    assert len(read_palettes(path).palettes[0]) == LUT_SIZE


def test_an_unpadded_paintnet_read_accepts_exactly_256_colours(tmp_path):
    rows = _paintnet_rows(256, 13)
    path = tmp_path / "full.txt"
    path.write_text("\n".join(_paintnet_line(*row) for row in rows))

    assert len(read_palettes(path, pad_paintnet=False).palettes[0]) == 256


@pytest.mark.parametrize(
    ("tail", "match"), [("ff000000", "more than the 256"), ("nonsense", "line 258")]
)
def test_an_unpadded_paintnet_read_refuses_rather_than_truncating(tmp_path, tail, match):
    """The padded read drops everything past 256 colours, a malformed line
    included. Read unpadded, a 257th colour or a broken tail refuses."""
    rows = _paintnet_rows(256, 14)
    path = tmp_path / "long.txt"
    path.write_text("; header\n" + "\n".join(_paintnet_line(*row) for row in rows) + f"\n{tail}\n")

    with pytest.raises(PaletteReadError, match=match):
        read_palettes(path, pad_paintnet=False)
    assert len(read_palettes(path).palettes[0]) == LUT_SIZE


def test_the_unpadded_flag_leaves_every_other_format_alone(tmp_path):
    path = tmp_path / "p.gpl"
    path.write_text(_gpl_text([(1, 2, 3), (4, 5, 6)]))
    assert read_palettes(path, pad_paintnet=False) == read_palettes(path)


def test_a_malformed_paintnet_txt_line_refuses(tmp_path):
    text = "\n".join(
        [
            _paintnet_line(255, 1, 2, 3),
            "not a hex colour",
            _paintnet_line(255, 4, 5, 6),
        ]
    )
    path = tmp_path / "palette.txt"
    path.write_text(text)

    with pytest.raises(PaletteReadError, match="line 2"):
        read_palettes(path)


def test_a_crlf_uppercase_paintnet_txt_reads_the_same_as_lf_lowercase(tmp_path):
    """Paint.NET itself is a Windows app: real files are plausibly CRLF and
    uppercase hex, not the LF/lowercase every other fixture here happens to
    use. Written with `write_bytes` so the `\\r\\n` actually survives (a
    text-mode write would normalise it away on this platform)."""
    rows = _paintnet_rows(96, 14)
    text = "\r\n".join(_paintnet_line(*row).upper() for row in rows)
    path = tmp_path / "palette.txt"
    path.write_bytes(text.encode("ascii"))

    result = read_palettes(path)

    entries = result.palettes[0].entries
    for i, (alpha, red, green, blue) in enumerate(rows):
        assert tuple(int(v) for v in entries[i]) == (
            int(red),
            int(green),
            int(blue),
            int(alpha),
        )


def test_a_paintnet_txt_with_no_colour_lines_refuses(tmp_path):
    text = "\n".join([";  just a comment", "", "   ", "; another comment"])
    path = tmp_path / "palette.txt"
    path.write_text(text)

    with pytest.raises(PaletteReadError, match="no colour lines"):
        read_palettes(path)


def test_never_writes_the_paintnet_txt_file(tmp_path):
    rows = _paintnet_rows(96, 13)
    text = "\n".join(_paintnet_line(*row) for row in rows)
    path = tmp_path / "palette.txt"
    path.write_text(text)
    before_bytes = path.read_bytes()
    before_mtime = path.stat().st_mtime_ns

    read_palettes(path)

    assert path.read_bytes() == before_bytes
    assert path.stat().st_mtime_ns == before_mtime


# The two `.lmp` meanings: a raw palette here, a Doom picture lump in
# `io/formats.py`. These pin that the tables stay independent.


def test_the_palette_table_claims_lmp():
    claimed = {ext for _label, exts in palette_io.PALETTE_FORMATS for ext in exts}
    assert ".lmp" in claimed


def test_the_palette_table_does_not_consult_the_picture_codec_table():
    """A picture codec claiming `.lmp` must not take it away from palettes.
    Checked at the import graph, since a delegation is what would break it."""
    source = pathlib.Path(palette_io.__file__).read_text()
    assert "from daubed.io import formats" not in source
    assert "from daubed.io.formats" not in source
    assert "import daubed.io.formats" not in source


def test_a_lmp_palette_still_reads_when_a_picture_codec_claims_the_extension(
    tmp_path, monkeypatch
):
    from daubed.io import formats

    monkeypatch.setitem(formats.CODECS, ".lmp", object())
    path = tmp_path / "PLAYPAL.lmp"
    path.write_bytes(_rgb_block(1))

    result = read_palettes(path)

    assert len(result.palettes) == 1


# ----------------------------------------------------------------------
# GIMP `.gpl`
# ----------------------------------------------------------------------


def _gpl_text(rows, *, header=("Name: Test", "Columns: 4", "#")) -> str:
    lines = ["GIMP Palette", *header]
    lines += [f"{r:3d} {g:3d} {b:3d}\tColour {i}" for i, (r, g, b) in enumerate(rows)]
    return "\n".join(lines) + "\n"


def _rgb_rows(count: int, seed: int) -> list[tuple[int, int, int]]:
    rng = np.random.default_rng(seed)
    return [tuple(int(v) for v in row) for row in rng.integers(0, 256, (count, 3))]


def test_a_gpl_keeps_its_own_length_and_every_colour(tmp_path):
    rows = _rgb_rows(20, 30)
    path = tmp_path / "palette.gpl"
    path.write_text(_gpl_text(rows))

    palette = read_palettes(path).palettes[0]

    assert len(palette) == 20
    np.testing.assert_array_equal(palette.entries[:, :3], np.array(rows))
    assert np.all(palette.alphas == 255)
    assert palette.trns_length is None


def test_a_gpl_skips_comments_blank_lines_and_names_with_spaces(tmp_path):
    text = (
        "GIMP Palette\nName: Mixed\n# a comment\n\n"
        "  1   2   3\tA name with spaces\n# another\n4 5 6\n"
    )
    path = tmp_path / "mixed.gpl"
    path.write_text(text)

    palette = read_palettes(path).palettes[0]

    np.testing.assert_array_equal(palette.entries[:, :3], [[1, 2, 3], [4, 5, 6]])


@pytest.mark.parametrize(
    ("text", "match"),
    [
        ("JASC-PAL\n1 2 3\n", "not a GIMP palette"),
        ("", "not a GIMP palette"),
        ("GIMP Palette\n1 2 256\n", "outside 0 to 255"),
        ("GIMP Palette\n1 -2 3\n", "outside 0 to 255"),
        ("GIMP Palette\n1 two 3\n", "three whole numbers"),
        ("GIMP Palette\n1 2.5 3\n", "three whole numbers"),
        ("GIMP Palette\n1 2\n", "expected red, green and blue"),
        ("GIMP Palette\nName: Empty\n# nothing\n", "no colours"),
        ("GIMP Palette\n" + "1 2 3\n" * 257, "257 colours"),
    ],
)
def test_a_malformed_gpl_refuses_with_a_sentence(tmp_path, text, match):
    path = tmp_path / "bad.gpl"
    path.write_text(text)
    with pytest.raises(PaletteReadError, match=match):
        read_palettes(path)


def test_a_gpl_that_is_not_utf8_refuses(tmp_path):
    path = tmp_path / "bad.gpl"
    path.write_bytes(b"GIMP Palette\n\xff\xfe 1 2 3\n")
    with pytest.raises(PaletteReadError, match="UTF-8"):
        read_palettes(path)


def test_exactly_256_gpl_colours_is_accepted(tmp_path):
    path = tmp_path / "full.gpl"
    path.write_text(_gpl_text(_rgb_rows(256, 31)))
    assert len(read_palettes(path).palettes[0]) == 256


# ----------------------------------------------------------------------
# Adobe `.act`
# ----------------------------------------------------------------------


def _act(rgb: bytes, trailer: tuple[int, int] | None = None) -> bytes:
    data = rgb.ljust(BLOCK_SIZE, b"\x00")
    if trailer is not None:
        data += struct.pack(">HH", *trailer)
    return data


def test_a_bare_768_byte_act_is_256_opaque_colours(tmp_path):
    path = tmp_path / "table.act"
    path.write_bytes(_rgb_block(40))

    palette = read_palettes(path).palettes[0]

    assert len(palette) == 256
    assert palette.to_rgb_bytes() == _rgb_block(40)
    assert np.all(palette.alphas == 255)


def test_an_act_trailer_count_truncates_the_table(tmp_path):
    path = tmp_path / "short.act"
    path.write_bytes(_act(_rgb_block(41), (16, 0xFFFF)))

    palette = read_palettes(path).palettes[0]

    assert len(palette) == 16
    assert palette.to_rgb_bytes() == _rgb_block(41)[: 16 * 3]
    assert palette.transparent_indices == ()


def test_an_act_trailer_transparent_index_arrives_with_alpha_zero(tmp_path):
    path = tmp_path / "transparent.act"
    path.write_bytes(_act(_rgb_block(42), (32, 5)))

    palette = read_palettes(path).palettes[0]

    assert palette.transparent_indices == (5,)
    assert int(np.count_nonzero(palette.alphas == 255)) == 31
    assert palette.trns_length == 6


@pytest.mark.parametrize(
    ("data", "match"),
    [
        (b"\x00" * 700, "not an Adobe colour table"),
        (b"\x00" * 773, "not an Adobe colour table"),
        (b"", "not an Adobe colour table"),
        (_act(b"", (0, 0xFFFF)), "no colours"),
        (_act(b"", (257, 0xFFFF)), "257 colours"),
        (_act(b"", (16, 16)), "transparent index 16 is past"),
    ],
)
def test_a_malformed_act_refuses_with_a_sentence(tmp_path, data, match):
    path = tmp_path / "bad.act"
    path.write_bytes(data)
    with pytest.raises(PaletteReadError, match=match):
        read_palettes(path)


# ----------------------------------------------------------------------
# JASC `.pal` text, sniffed from a `.pal` that is otherwise raw
# ----------------------------------------------------------------------


def _jasc_text(rows, count=None) -> str:
    count = len(rows) if count is None else count
    lines = ["JASC-PAL", "0100", str(count)] + [f"{r} {g} {b}" for r, g, b in rows]
    return "\r\n".join(lines) + "\r\n"


def test_a_jasc_pal_is_read_as_text_not_raw_bytes(tmp_path):
    """The sniff: a `.pal` starting `JASC-PAL` is text, whose byte length is
    not a multiple of 768, so the raw reader would refuse it outright."""
    rows = _rgb_rows(16, 50)
    data = _jasc_text(rows).encode("ascii")
    assert len(data) % BLOCK_SIZE != 0
    path = tmp_path / "jasc.pal"
    path.write_bytes(data)

    palette = read_palettes(path).palettes[0]

    assert len(palette) == 16
    np.testing.assert_array_equal(palette.entries[:, :3], np.array(rows))
    assert np.all(palette.alphas == 255)


def test_a_jasc_pal_with_a_byte_order_mark_and_lf_endings_reads(tmp_path):
    rows = _rgb_rows(4, 51)
    path = tmp_path / "bom.pal"
    path.write_bytes(b"\xef\xbb\xbf" + _jasc_text(rows).replace("\r\n", "\n").encode())

    palette = read_palettes(path).palettes[0]

    np.testing.assert_array_equal(palette.entries[:, :3], np.array(rows))


def test_a_raw_pal_is_still_raw_beside_the_jasc_sniff(tmp_path):
    path = tmp_path / "raw.pal"
    path.write_bytes(_rgb_block(52))
    assert read_palettes(path).palettes[0].to_rgb_bytes() == _rgb_block(52)


@pytest.mark.parametrize(
    ("text", "match"),
    [
        ("JASC-PAL\r\n0100\r\n", "header is incomplete"),
        ("JASC-PALX\r\n0100\r\n1\r\n1 2 3\r\n", "not a JASC palette"),
        ("JASC-PAL\r\n0200\r\n1\r\n1 2 3\r\n", "version '0200'"),
        ("JASC-PAL\r\n0100\r\nmany\r\n1 2 3\r\n", "expected the colour count"),
        ("JASC-PAL\r\n0100\r\n-1\r\n1 2 3\r\n", "expected the colour count"),
        ("JASC-PAL\r\n0100\r\n0\r\n", "no colours"),
        ("JASC-PAL\r\n0100\r\n257\r\n" + "1 2 3\r\n" * 257, "257 colours"),
        ("JASC-PAL\r\n0100\r\n3\r\n1 2 3\r\n", "promises 3 colours"),
        (
            "JASC-PAL\r\n0100\r\n1\r\n1 2 3\r\n4 5 6\r\n",
            "promises 1 colour but the file has 2 colour lines",
        ),
        ("JASC-PAL\r\n0100\r\n1\r\n1 2 300\r\n", "outside 0 to 255"),
        ("JASC-PAL\r\n0100\r\n1\r\n1 2 3 4\r\n", "expected red, green and blue"),
        ("JASC-PAL\r\n0100\r\n1\r\n1 x 3\r\n", "three whole numbers"),
    ],
)
def test_a_malformed_jasc_pal_refuses_with_a_sentence(tmp_path, text, match):
    path = tmp_path / "bad.pal"
    path.write_text(text, newline="")
    with pytest.raises(PaletteReadError, match=match):
        read_palettes(path)


def test_the_load_filter_names_the_new_formats():
    filter_string = palette_io.palette_filter_string()
    assert "*.gpl" in filter_string
    assert "*.act" in filter_string
    assert "JASC" in filter_string


def _build_dat(first: list[int], *, tail: bytes = b"\x20\x00" + bytes(64)) -> bytes:
    """A PALETTE.DAT whose colour table starts with `first`, the rest 0."""
    return bytes(first) + bytes(BLOCK_SIZE - len(first)) + tail


def test_a_build_palette_widens_six_bit_values_to_full_range(tmp_path):
    path = tmp_path / "PALETTE.DAT"
    path.write_bytes(_build_dat([63, 0, 32]))

    palette = read_palettes(path).palettes[0]

    assert len(palette) == 256
    assert palette.to_rgb_bytes()[:3] == bytes([255, 0, 130])
    assert np.all(palette.alphas == 255)


def test_a_build_palette_ignores_the_shade_tables_after_its_colour_table(tmp_path):
    path = tmp_path / "palette.dat"
    path.write_bytes(_build_dat([1, 2, 3], tail=bytes(range(256)) * 40))
    assert read_palettes(path).palettes[0].to_rgb_bytes()[:3] == bytes([4, 8, 12])


@pytest.mark.parametrize(
    ("data", "match"),
    [
        (_build_dat([0] * 17 + [200]), "byte 17 is 200, above the 6-bit maximum 63"),
        (bytes(700), "700 bytes, shorter than the 768-byte"),
    ],
)
def test_a_file_that_is_not_a_build_palette_refuses(tmp_path, data, match):
    path = tmp_path / "other.dat"
    path.write_bytes(data)
    with pytest.raises(PaletteReadError, match=match):
        read_palettes(path)


def test_build_palettes_are_offered_for_loading_but_not_saving():
    assert "Build palettes (*.dat)" in palette_io.palette_filter_string()
    assert ".dat" not in palette_io.palette_save_filter_string()


# ----------------------------------------------------------------------
# Writing
# ----------------------------------------------------------------------

TRANSPARENT = 5


def _export_palette(count: int = 32, *, seed: int = 60) -> Palette:
    """`count` opaque random colours with index 5 (not 0) fully transparent."""
    rng = np.random.default_rng(seed)
    entries = np.full((count, 4), 255, dtype=np.uint8)
    entries[:, :3] = rng.integers(0, 256, (count, 3))
    entries[TRANSPARENT, 3] = 0
    return Palette(entries=entries, trns_length=TRANSPARENT + 1)


@pytest.mark.parametrize(
    ("fmt", "suffix"),
    [("raw", ".pal"), ("raw", ".lmp"), ("jasc", ".pal"), ("gpl", ".gpl"),
     ("act", ".act"), ("paintnet", ".txt")],
)
def test_every_writer_round_trips_the_rgb_through_its_reader(tmp_path, fmt, suffix):
    palette = _export_palette()
    path = tmp_path / f"out{suffix}"

    write_palette(path, palette, fmt, name="sprite")
    back = read_palettes(path).palettes[0]

    np.testing.assert_array_equal(back.entries[:32, :3], palette.entries[:, :3])


def test_raw_export_is_exactly_768_bytes_padded_with_black(tmp_path):
    palette = _export_palette(32)
    path = tmp_path / "out.pal"

    write_palette(path, palette, "raw")

    data = path.read_bytes()
    assert len(data) == BLOCK_SIZE
    assert data[: 32 * 3] == palette.to_rgb_bytes()
    assert data[32 * 3 :] == b"\x00" * (BLOCK_SIZE - 32 * 3)


def test_act_export_keeps_the_transparent_index_and_the_count(tmp_path):
    palette = _export_palette(32)
    path = tmp_path / "out.act"

    losses = write_palette(path, palette, "act")

    data = path.read_bytes()
    assert len(data) == BLOCK_SIZE + 4
    assert struct.unpack(">HH", data[BLOCK_SIZE:]) == (32, TRANSPARENT)
    back = read_palettes(path).palettes[0]
    np.testing.assert_array_equal(back.entries, palette.entries)
    assert losses == ()


def test_act_export_of_an_opaque_palette_writes_no_transparent_index(tmp_path):
    entries = np.full((256, 4), 255, dtype=np.uint8)
    path = tmp_path / "out.act"
    write_palette(path, Palette(entries=entries), "act")
    assert struct.unpack(">HH", path.read_bytes()[BLOCK_SIZE:]) == (256, 0xFFFF)


def test_paintnet_export_keeps_every_alpha(tmp_path):
    palette = _export_palette(32)
    entries = palette.entries.copy()
    entries[7, 3] = 128
    palette = Palette(entries=entries, trns_length=8)
    path = tmp_path / "out.txt"

    losses = write_palette(path, palette, "paintnet")

    back = read_palettes(path).palettes[0]
    np.testing.assert_array_equal(back.entries[:32], palette.entries)
    assert losses == ()


def test_gpl_export_names_the_palette(tmp_path):
    path = tmp_path / "out.gpl"
    write_palette(path, _export_palette(), "gpl", name="imp\nsprite")
    lines = path.read_text().splitlines()
    assert lines[0] == "GIMP Palette"
    assert lines[1] == "Name: imp sprite"


def test_jasc_export_writes_its_own_length_with_crlf(tmp_path):
    path = tmp_path / "out.pal"
    write_palette(path, _export_palette(32), "jasc")
    data = path.read_bytes()
    assert data.startswith(b"JASC-PAL\r\n0100\r\n32\r\n")
    assert len(read_palettes(path).palettes[0]) == 32


@pytest.mark.parametrize("fmt", ["raw", "jasc", "gpl"])
def test_formats_without_alpha_report_the_transparent_entry(fmt):
    losses = save_losses(_export_palette(256), fmt)
    assert losses == ("1 transparent entry saved as opaque colour.",)


@pytest.mark.parametrize("fmt", ["raw", "jasc", "gpl", "act"])
def test_partial_alpha_is_reported_where_the_format_cannot_hold_it(fmt):
    entries = np.full((256, 4), 255, dtype=np.uint8)
    entries[3, 3] = 100
    entries[4, 3] = 200
    losses = save_losses(Palette(entries=entries, trns_length=5), fmt)
    assert "2 partly transparent entries saved as opaque colour." in losses


def test_act_reports_the_transparent_entries_past_the_first():
    palette = _export_palette(256)
    entries = palette.entries.copy()
    entries[9, 3] = 0
    entries[200, 3] = 0
    losses = save_losses(Palette(entries=entries, trns_length=201), "act")
    assert losses == (
        "Only index 5 stays transparent; 2 other transparent entries saved as "
        "opaque colour.",
    )


def test_raw_reports_padding_a_short_palette():
    entries = np.full((16, 4), 255, dtype=np.uint8)
    losses = save_losses(Palette(entries=entries), "raw")
    assert losses == ("Padded from 16 to 256 entries with black.",)


@pytest.mark.parametrize("fmt", ["raw", "jasc", "gpl", "act", "paintnet"])
def test_an_opaque_256_entry_palette_loses_nothing_anywhere(fmt):
    entries = np.full((256, 4), 255, dtype=np.uint8)
    assert save_losses(Palette(entries=entries), fmt) == ()


def test_paintnet_keeps_everything_a_palette_can_carry():
    entries = np.full((16, 4), 255, dtype=np.uint8)
    entries[1, 3] = 0
    entries[2, 3] = 0
    entries[3, 3] = 90
    assert save_losses(Palette(entries=entries, trns_length=4), "paintnet") == ()


def _filter(label: str) -> str:
    return next(
        entry
        for entry in palette_io.palette_save_filter_string().split(";;")
        if entry.startswith(label)
    )


@pytest.mark.parametrize(
    ("name", "label", "expected_name", "expected_fmt"),
    [
        ("out.pal", "", "out.pal", "raw"),
        ("out.pal", "Raw palettes", "out.pal", "raw"),
        ("out.pal", "JASC palettes", "out.pal", "jasc"),
        ("out", "JASC palettes", "out.pal", "jasc"),
        ("out", "GIMP palettes", "out.gpl", "gpl"),
        ("out.PAL", "JASC palettes", "out.PAL", "jasc"),
        # A typed extension outranks a filter that does not name it.
        ("out.pal", "GIMP palettes", "out.pal", "raw"),
        ("out.act", "JASC palettes", "out.act", "act"),
        ("out.lmp", "", "out.lmp", "raw"),
        ("out.txt", "", "out.txt", "paintnet"),
    ],
)
def test_the_save_target_follows_the_filter_then_the_extension(
    tmp_path, name, label, expected_name, expected_fmt
):
    selected = _filter(label) if label else ""
    path, fmt = resolve_save_target(tmp_path / name, selected)
    assert (path.name, fmt) == (expected_name, expected_fmt)


@pytest.mark.parametrize("name", ["out.xyz", "out", "out.png"])
def test_an_unknown_save_extension_is_refused_not_guessed(tmp_path, name):
    with pytest.raises(PaletteWriteError, match="cannot save a palette as"):
        resolve_save_target(tmp_path / name, "")


def test_the_save_filter_offers_raw_and_jasc_separately_under_pal():
    entries = palette_io.palette_save_filter_string().split(";;")
    assert len(entries) == len(set(entries)) == len(palette_io.PALETTE_SAVE_FORMATS)
    pal_entries = [entry for entry in entries if "*.pal" in entry]
    assert len(pal_entries) == 2


def test_a_formats_own_filter_entry_is_one_the_save_filter_offers_and_resolves(tmp_path):
    entry = palette_io.save_filter_entry("paintnet")
    assert entry == "Paint.NET palettes (*.txt)"
    assert entry in palette_io.palette_save_filter_string().split(";;")
    assert resolve_save_target(tmp_path / "favourites", entry) == (
        tmp_path / "favourites.txt",
        "paintnet",
    )
    with pytest.raises(PaletteWriteError):
        palette_io.save_filter_entry("bmp")


def test_a_failed_palette_write_leaves_the_existing_file_untouched(
    tmp_path, monkeypatch
):
    path = tmp_path / "out.gpl"
    path.write_bytes(b"previous contents")

    def die(*_args):
        raise OSError("disk full")

    monkeypatch.setattr(palette_io.atomic.os, "replace", die)
    with pytest.raises(OSError):
        write_palette(path, _export_palette(), "gpl")

    assert path.read_bytes() == b"previous contents"
    assert [p.name for p in tmp_path.iterdir()] == ["out.gpl"]
