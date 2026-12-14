"""Colormap reading: WAD lumps, pk3 members and raw lumps, read-only.

Headless (`io/` is Qt-free), so every source is built by hand in `tmp_path`.
"""

from __future__ import annotations

import zipfile

import numpy as np
import pytest

from daubed.io import wad_dir
from daubed.io.colormap_io import (
    ColormapReadError,
    read_colormaps,
    row_labels,
    table_from_bytes,
)
from tests.test_palette_io import _build_wad, _rgb_block


def _rows(count: int, seed: int) -> bytes:
    rng = np.random.default_rng(seed)
    return bytes(rng.integers(0, 256, size=count * 256, dtype=np.uint8))


def _unchanged(path, read):
    """Run `read(path)` and assert the file's bytes and mtime survive it."""
    before_bytes = path.read_bytes()
    before_mtime = path.stat().st_mtime_ns
    result = read(path)
    assert path.read_bytes() == before_bytes
    assert path.stat().st_mtime_ns == before_mtime
    return result


def test_a_wad_yields_colormap_fogmap_and_the_boom_range_in_order(tmp_path):
    lumps = {
        "PLAYPAL": _rgb_block(1) + _rgb_block(2),
        "COLORMAP": _rows(34, 1),
        "FOGMAP": _rows(34, 2),
        "C_START": b"",
        "WATERMAP": _rows(2, 3),
        "LAVAMAP": _rows(3, 4),
        "C_END": b"",
        "TEXTURE1": b"\x00" * 4,
    }
    path = tmp_path / "maps.wad"
    path.write_bytes(_build_wad(lumps, magic=b"PWAD"))

    result = _unchanged(path, read_colormaps)

    assert result.labels == ("COLORMAP", "FOGMAP", "WATERMAP", "LAVAMAP")
    assert [len(table.rows) for table in result.tables] == [34, 34, 2, 3]
    assert result.tables[0].rows.tobytes() == lumps["COLORMAP"]
    assert result.tables[2].rows.tobytes() == lumps["WATERMAP"]
    assert result.playpal is not None
    assert result.playpal.to_rgb_bytes() == _rgb_block(1), "block 0 only"


def test_a_wad_without_a_playpal_has_none(tmp_path):
    path = tmp_path / "bare.wad"
    path.write_bytes(_build_wad({"COLORMAP": _rows(34, 5)}))
    assert read_colormaps(path).playpal is None


def test_a_wad_with_no_colormap_refuses_by_name(tmp_path):
    path = tmp_path / "none.wad"
    path.write_bytes(_build_wad({"PLAYPAL": _rgb_block(1)}))
    with pytest.raises(ColormapReadError, match="no colormap found"):
        read_colormaps(path)


def test_a_file_that_is_not_a_wad_refuses(tmp_path):
    path = tmp_path / "fake.wad"
    path.write_bytes(b"NOPE" + b"\x00" * 20)
    with pytest.raises(ColormapReadError, match="not a WAD"):
        read_colormaps(path)


def test_a_pk3_yields_root_maps_and_the_colormaps_directory(tmp_path):
    path = tmp_path / "mod.pk3"
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("COLORMAP.lmp", _rows(34, 6))
        archive.writestr("fogmap.cmp", _rows(34, 7))
        archive.writestr("ColorMaps/Red.lmp", _rows(2, 8))
        archive.writestr("colormaps/sub/blue", _rows(1, 9))
        archive.writestr("sprites/colormap.lmp", _rows(34, 10))
        archive.writestr("PLAYPAL.lmp", _rgb_block(3))

    result = _unchanged(path, read_colormaps)

    assert sorted(result.labels) == sorted(
        ["COLORMAP.lmp", "fogmap.cmp", "ColorMaps/Red.lmp", "colormaps/sub/blue"]
    ), "a colormap outside the root and colormaps/ is not one"
    assert result.playpal is not None
    assert result.playpal.to_rgb_bytes() == _rgb_block(3)


def test_a_broken_pk3_refuses(tmp_path):
    path = tmp_path / "broken.pk3"
    path.write_bytes(b"not a zip at all")
    with pytest.raises(ColormapReadError, match="not a readable pk3"):
        read_colormaps(path)


def test_a_raw_doom_colormap_is_34_labelled_rows(tmp_path):
    path = tmp_path / "COLORMAP.lmp"
    path.write_bytes(_rows(34, 11))
    result = _unchanged(path, read_colormaps)
    (table,) = result.tables
    assert table.rows.shape == (34, 256)
    assert table.row_labels[0] == "0 - full bright"
    assert table.row_labels[32] == "32 - invulnerability"
    assert table.row_labels[33] == "33 - unused"


@pytest.mark.parametrize("extension", [".lmp", ".cmp", ".colormap"])
def test_a_two_row_lump_is_accepted_with_plain_labels(tmp_path, extension):
    """Any positive multiple of 256 bytes, not only Doom's 8704."""
    path = tmp_path / f"short{extension}"
    path.write_bytes(_rows(2, 12))
    (table,) = _unchanged(path, read_colormaps).tables
    assert table.rows.shape == (2, 256)
    assert table.row_labels == ("0", "1")


@pytest.mark.parametrize("size", [300, 0])
def test_a_length_that_is_not_whole_rows_refuses_in_words(tmp_path, size):
    path = tmp_path / "odd.lmp"
    path.write_bytes(b"\x01" * size)
    with pytest.raises(ColormapReadError, match="one row per light level"):
        _unchanged(path, read_colormaps)


def test_an_unknown_extension_refuses(tmp_path):
    path = tmp_path / "colormap.txt"
    path.write_bytes(_rows(34, 1))
    with pytest.raises(ColormapReadError, match="not a WAD, pk3"):
        read_colormaps(path)


def test_a_table_is_read_only():
    table = table_from_bytes(_rows(1, 1), "X")
    with pytest.raises(ValueError):
        table.rows[0, 0] = 1


def test_row_labels_assume_doom_only_at_34_rows():
    assert row_labels(33)[0] == "0"
    assert row_labels(35)[32] == "32"


def test_the_wad_directory_reads_marker_ranges_and_first_matches():
    data = _build_wad(
        {"A": b"1", "C_START": b"", "B": b"22", "C": b"333", "C_END": b"", "D": b"4"}
    )
    assert wad_dir.lump(data, "A") == b"1"
    assert wad_dir.lump(data, "MISSING") is None
    assert wad_dir.between(data, "C_START", "C_END") == [("B", b"22"), ("C", b"333")]
    assert wad_dir.between(data, "X_START", "X_END") == []


def test_the_wad_directory_refuses_a_lump_past_the_end():
    data = bytearray(_build_wad({"COLORMAP": _rows(1, 1)}))
    # Grow the one directory entry's size field past the file.
    dir_offset = int.from_bytes(data[8:12], "little")
    data[dir_offset + 4 : dir_offset + 8] = (10**6).to_bytes(4, "little")
    with pytest.raises(wad_dir.WadFormatError, match="COLORMAP lump runs past"):
        wad_dir.lump(bytes(data), "COLORMAP")
