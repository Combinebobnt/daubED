"""Assign Color Profile and Convert to sRGB: the two recorded edits of a
document's colour profile, each one undo step that moves the tag and the PNG
colour chunks together.

The fixture profiles are `tests/icc_fixture.py`'s. Every indexed fixture here
puts the transparent index at 5 rather than 0, so a step that wrote index 0
over anything would show.
"""

from __future__ import annotations

import struct
import zlib
from pathlib import Path

import numpy as np
import pytest

from daubed.core import color_profile as cp
from daubed.core.color_profile import ColorProfile
from daubed.core.document import Document, SourceInfo
from daubed.core.geometry import Size
from daubed.core.history import commands
from daubed.core.layer import Layer, PixelKind
from daubed.core.palette import Palette
from daubed.io import daub_doc, png_chunks, png_codec, png_doc
from tests import icc_fixture, png_fixtures

P3_ICC = icc_fixture.p3_profile()
SRGB_ICC = icc_fixture.srgb_profile()
P3_IICP = b"Display P3\x00\x00" + zlib.compress(P3_ICC)
GAMMA_18 = struct.pack(">I", 55556)

TRANSPARENT = 5
#: Eight entries: 2 and 3 are P3 reds a gamut clip merges into sRGB
#: (255, 0, 0); 1 and 6 are the same colour; 5 is the transparent one.
INDEXED_ENTRIES = np.array(
    [
        (10, 20, 30, 255),
        (200, 120, 80, 255),
        (240, 0, 0, 255),
        (250, 0, 0, 255),
        (0, 0, 200, 255),
        (40, 50, 60, 0),
        (200, 120, 80, 255),
        (90, 200, 90, 255),
    ],
    dtype=np.uint8,
)
INDICES = np.array(
    [[0, 1, 2, 3], [4, 5, 6, 7], [5, 5, 6, 1], [7, 2, 3, 5]], dtype=np.uint8
)


def pre_idat(path) -> list[str]:
    order = []
    for chunk in png_chunks.read_chunks(Path(path).read_bytes()):
        if chunk.type == "IDAT":
            break
        if chunk.type != "IHDR":
            order.append(chunk.type)
    return order


def indexed_p3_png(tmp_path, *, name="in.png") -> Path:
    """An indexed P3 file ordered `iCCP, PLTE, tRNS, bKGD`."""
    path = tmp_path / name
    path.write_bytes(
        png_fixtures.build_png(
            4,
            4,
            8,
            3,
            INDICES,
            palette=INDEXED_ENTRIES[:, :3].tobytes(),
            trns=INDEXED_ENTRIES[: TRANSPARENT + 1, 3].tobytes(),
            extra_chunks=(
                ("before_plte", "iCCP", P3_IICP),
                ("after_plte", "bKGD", b"\x04"),
            ),
        )
    )
    return path


def rgba_p3_png(tmp_path) -> Path:
    pixels = np.zeros((2, 2, 4), dtype=np.uint8)
    pixels[...] = (200, 120, 80, 77)
    pixels[1, 1] = (30, 200, 40, 255)
    path = tmp_path / "rgba.png"
    path.write_bytes(
        png_fixtures.build_png(
            2, 2, 8, 6, pixels, extra_chunks=(("before_plte", "iCCP", P3_IICP),)
        )
    )
    return path


def colour_chunks(document: Document) -> list[str]:
    return [n for n, _ in document.source.ancillary if n in cp.COLOR_CHUNK_TYPES]


# ----------------------------------------------------------------------
# Assign
# ----------------------------------------------------------------------


def test_assign_moves_the_tag_and_the_chunks_and_undo_redo_restore_both(tmp_path):
    """Revert: drop the chunk strip from `_profile_scalars`; the `iCCP`
    survives in `source.ancillary` under an untagged document."""
    document = png_doc.load(indexed_p3_png(tmp_path))
    tagged = document.color_profile
    assert tagged.description == "Display P3"
    chunks_before = document.source.ancillary

    assert commands.assign_color_profile(document, None) is True
    assert document.color_profile is None
    assert colour_chunks(document) == []
    assert ("bKGD", b"\x04") in document.source.ancillary
    assert document.history.undo_description == "Assign Color Profile"

    document.history.undo(document)
    assert document.color_profile == tagged
    assert document.source.ancillary == chunks_before

    document.history.redo(document)
    assert document.color_profile is None
    assert colour_chunks(document) == []


def test_assign_changes_no_pixel_and_no_palette(tmp_path):
    document = png_doc.load(indexed_p3_png(tmp_path))
    layer, palette = document.layers[0], document.palette
    commands.assign_color_profile(document, cp.SRGB_TAG)
    assert document.layers[0] is layer
    assert document.palette is palette
    assert np.array_equal(layer.pixels, INDICES)


def test_assigning_the_profile_already_there_records_nothing(tmp_path):
    document = png_doc.load(indexed_p3_png(tmp_path))
    assert commands.assign_color_profile(document, document.color_profile) is False
    assert not document.history.can_undo


def test_assign_untagged_then_daub_save_and_reopen_stays_untagged(tmp_path):
    document = png_doc.load(indexed_p3_png(tmp_path))
    commands.assign_color_profile(document, None)
    path = tmp_path / "doc.daub"
    daub_doc.save(document, path)

    back = daub_doc.load(path)
    assert back.color_profile is None
    assert [n for n, _ in back.source.ancillary if n in cp.COLOR_CHUNK_TYPES] == []
    assert not any("tagged" in w for w in back.warnings)


def test_an_assigned_profile_saves_in_place_of_the_old_chunks(tmp_path):
    """The colour chunk version of the slot-pairing defect: `iCCP, PLTE,
    tRNS, bKGD` assigned sRGB must save `sRGB` ahead of `PLTE` and keep
    `bKGD` after `tRNS`."""
    document = png_doc.load(indexed_p3_png(tmp_path))
    commands.assign_color_profile(document, cp.SRGB_TAG)
    out = tmp_path / "out.png"
    png_doc.save(document, out)
    assert pre_idat(out) == ["sRGB", "PLTE", "tRNS", "bKGD"]
    assert png_doc.load(out).color_profile == cp.SRGB_TAG


def test_assign_works_on_a_document_with_no_source():
    """A JPEG or a new image keeps no `source`; the tag alone moves."""
    document = Document(
        size=Size(2, 2),
        kind=PixelKind.RGBA8,
        layers=[Layer(pixels=np.zeros((2, 2, 4), dtype=np.uint8))],
    )
    p3 = ColorProfile(icc=P3_ICC)
    assert commands.assign_color_profile(document, p3)
    assert document.color_profile == p3 and document.source is None
    document.history.undo(document)
    assert document.color_profile is None


# ----------------------------------------------------------------------
# Convert, truecolour
# ----------------------------------------------------------------------


def test_convert_moves_a_p3_colour_to_its_srgb_value_with_alpha_untouched(tmp_path):
    """(200, 120, 80) in Display P3 is (213, 115, 70) in sRGB, measured
    through LittleCMS 2.19. Revert: skip the transform in `convert_to_srgb`
    (hand `to_srgb` an untagged profile); the pixel stays (200, 120, 80)."""
    document = png_doc.load(rgba_p3_png(tmp_path))
    before = document.layers[0].pixels.copy()

    result = commands.convert_to_srgb(document)

    pixels = document.layers[0].pixels
    assert np.abs(pixels[0, 0, :3].astype(int) - (213, 115, 70)).max() <= 1
    assert np.array_equal(pixels[:, :, 3], before[:, :, 3])
    assert document.color_profile is None
    assert colour_chunks(document) == []
    assert result == cp.SrgbConversion(indexed=False, collisions=0)
    assert result.message == "Converted to sRGB."
    assert document.history.undo_description == "Convert to sRGB"


def test_convert_undo_restores_pixels_profile_and_chunks(tmp_path):
    document = png_doc.load(rgba_p3_png(tmp_path))
    before = document.layers[0].pixels.copy()
    tagged, chunks = document.color_profile, document.source.ancillary

    commands.convert_to_srgb(document)
    document.history.undo(document)

    assert np.array_equal(document.layers[0].pixels, before)
    assert document.color_profile == tagged
    assert document.source.ancillary == chunks

    document.history.redo(document)
    assert document.color_profile is None
    assert not np.array_equal(document.layers[0].pixels, before)


def test_convert_of_a_save_back_armed_document_still_saves_back_as_indexed(tmp_path):
    """An indexed P3 file opened as truecolour, converted, then saved: every
    pixel comes back on the index it came in on, including index 6, whose
    colour index 1 duplicates, and the transparent index 5.

    Revert either half and it goes red: leave `former_palette` unconverted and
    no converted pixel finds its entry, so the file saves truecolour; leave
    `former_indices` keyed by the old layers' uids and index 6 comes back as
    1, and index 3, which the clip merged with 2, as 2.
    """
    document = png_doc.load(indexed_p3_png(tmp_path))
    commands.convert_to_rgba(document, restore_on_save=True)
    document.history.clear()
    former = document.former_palette

    result = commands.convert_to_srgb(document)

    out = tmp_path / "out.png"
    png_doc.save(document, out)
    written = png_codec.decode(out.read_bytes())
    assert written.color_type == 3
    assert np.array_equal(written.pixels, INDICES)
    converted = cp.palette_to_srgb(former, ColorProfile(icc=P3_ICC))
    assert written.palette == converted.entries[:, :3].tobytes()
    assert png_doc.load(out).color_profile is None
    # Entries 2 and 3 merged, yet index 3 still came back as 3 above.
    assert result.indexed is False and result.collisions == 2
    assert result.message == (
        "Converted to sRGB; 2 remembered palette entries that differed now share a colour."
    )

    document.history.undo(document)
    assert document.former_palette is former


def test_convert_refuses_an_untagged_or_chunk_only_image_and_records_nothing():
    document = Document(
        size=Size(2, 2),
        kind=PixelKind.RGBA8,
        layers=[Layer(pixels=np.zeros((2, 2, 4), dtype=np.uint8))],
    )
    with pytest.raises(cp.ProfileConversionRefused, match="untagged"):
        commands.convert_to_srgb(document)
    document.color_profile = ColorProfile(gamma=55556)
    with pytest.raises(cp.ProfileConversionRefused) as refused:
        commands.convert_to_srgb(document)
    assert str(refused.value) == cp.CANNOT_CONVERT_CHUNKS_ONLY
    assert not document.history.can_undo


# ----------------------------------------------------------------------
# Convert, indexed
# ----------------------------------------------------------------------


def test_convert_of_an_indexed_image_rewrites_entries_never_indices(tmp_path):
    """Revert: skip the transform in `convert_to_srgb`; the palette comes
    back unchanged and nothing collides."""
    document = png_doc.load(indexed_p3_png(tmp_path))
    old_palette = document.palette
    layer = document.layers[0]

    result = commands.convert_to_srgb(document)

    assert document.layers[0] is layer
    assert np.array_equal(layer.pixels, INDICES)
    assert document.palette != old_palette
    assert np.abs(
        document.palette.entries[1, :3].astype(int) - (213, 115, 70)
    ).max() <= 1
    assert np.array_equal(document.palette.entries[:, 3], INDEXED_ENTRIES[:, 3])
    assert document.palette.entries[TRANSPARENT, 3] == 0
    assert document.palette.trns_length == old_palette.trns_length
    assert result == cp.SrgbConversion(indexed=True, collisions=2)
    assert result.message == (
        "Converted the palette to sRGB; 2 palette entries that differed now share a colour."
    )
    assert document.color_profile is None
    assert colour_chunks(document) == []


def test_convert_of_an_indexed_image_undoes_palette_profile_and_chunks(tmp_path):
    document = png_doc.load(indexed_p3_png(tmp_path))
    palette, tagged = document.palette, document.color_profile
    chunks = document.source.ancillary

    commands.convert_to_srgb(document)
    document.history.undo(document)

    assert document.palette is palette
    assert document.color_profile == tagged
    assert document.source.ancillary == chunks
    assert np.array_equal(document.layers[0].pixels, INDICES)


def test_an_indexed_convert_saves_its_indices_unchanged(tmp_path):
    document = png_doc.load(indexed_p3_png(tmp_path))
    commands.convert_to_srgb(document)
    out = tmp_path / "out.png"
    png_doc.save(document, out)
    written = png_codec.decode(out.read_bytes())
    assert written.color_type == 3
    assert np.array_equal(written.pixels, INDICES)
    assert "iCCP" not in pre_idat(out)


@pytest.mark.parametrize("save_back", [False, True], ids=["indexed", "save-back-armed"])
def test_a_convert_keeps_bkgd_since_every_index_still_names_its_entry(save_back, tmp_path):
    """The converted palette differs from the loaded one but keeps its length
    and every index, so the file's bKGD index still holds."""
    document = png_doc.load(indexed_p3_png(tmp_path))
    if save_back:
        commands.convert_to_rgba(document, restore_on_save=True)
    commands.convert_to_srgb(document)
    out = tmp_path / "out.png"
    png_doc.save(document, out)
    assert pre_idat(out) == ["PLTE", "tRNS", "bKGD"]
    chunks = {c.type: c.data for c in png_chunks.read_chunks(out.read_bytes())}
    assert chunks["bKGD"] == b"\x04"


# ----------------------------------------------------------------------
# What the dialog reads
# ----------------------------------------------------------------------


@pytest.mark.parametrize(
    "profile, text",
    [
        (None, "Untagged (shown as sRGB)"),
        (cp.SRGB_TAG, "sRGB"),
        (ColorProfile(icc=P3_ICC), f"Display P3 (embedded profile, {len(P3_ICC)} bytes)"),
        (ColorProfile(gamma=45455), "Gamma 2.2 only"),
        (ColorProfile(gamma=55556, chrm=bytes(32)), "Gamma 1.8 with custom primaries"),
        (ColorProfile(iccp_payload=b"broken\x00\x00xx"), "Unreadable profile"),
    ],
)
def test_the_tag_text_names_each_kind_of_tag(profile, text):
    assert cp.tag_text(profile) == text


@pytest.mark.parametrize(
    "profile, reason",
    [
        (None, cp.NOTHING_TO_CONVERT_UNTAGGED),
        (cp.SRGB_TAG, cp.NOTHING_TO_CONVERT_SRGB),
        (ColorProfile(icc=SRGB_ICC), cp.NOTHING_TO_CONVERT_SRGB),
        (ColorProfile(gamma=45455), cp.NOTHING_TO_CONVERT_SRGB),
        (ColorProfile(gamma=55556), cp.CANNOT_CONVERT_CHUNKS_ONLY),
        (ColorProfile(iccp_payload=b"broken\x00\x00xx"), cp.CANNOT_CONVERT_UNREADABLE),
        (ColorProfile(icc=P3_ICC), None),
    ],
)
def test_convert_is_offered_only_for_a_readable_non_srgb_icc_tag(profile, reason):
    assert cp.convert_unavailable(profile) == reason


def test_an_icc_file_must_be_a_readable_rgb_profile():
    assert cp.profile_from_icc_file(P3_ICC) == ColorProfile(icc=P3_ICC)
    with pytest.raises(cp.ProfileFileRefused, match="CMYK, not RGB"):
        cp.profile_from_icc_file(icc_fixture.header_only_profile(b"CMYK"))
    with pytest.raises(cp.ProfileFileRefused) as refused:
        cp.profile_from_icc_file(b"not a profile at all" * 10)
    assert str(refused.value) == cp.ICC_FILE_NOT_A_PROFILE
    with pytest.raises(cp.ProfileFileRefused) as refused:
        cp.profile_from_icc_file(icc_fixture.header_only_profile(b"RGB "))
    assert str(refused.value) == cp.ICC_FILE_UNREADABLE


def test_collisions_count_entries_a_clip_merged_and_not_ones_already_equal():
    before = Palette(entries=INDEXED_ENTRIES)
    after_entries = INDEXED_ENTRIES.copy()
    after_entries[3] = after_entries[2]
    assert cp.palette_collisions(before, Palette(entries=after_entries)) == 2
    assert cp.palette_collisions(before, before) == 0


def test_a_source_info_without_colour_chunks_is_left_alone():
    """Assign on a PNG that never had a colour chunk strips nothing else."""
    document = Document(
        size=Size(2, 2),
        kind=PixelKind.RGBA8,
        layers=[Layer(pixels=np.zeros((2, 2, 4), dtype=np.uint8))],
        source=SourceInfo(
            color_type=6, bit_depth=8, chunk_order=("tEXt",), ancillary=(("tEXt", b"x"),)
        ),
    )
    commands.assign_color_profile(document, cp.SRGB_TAG)
    assert document.source.ancillary == (("tEXt", b"x"),)
