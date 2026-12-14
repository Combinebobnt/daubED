"""Colour profiles on the way out: the document's field is what a save
writes, as `resolution` is, and a writer that cannot hold it says one
sentence about it, once.

The fixture profiles are `tests/icc_fixture.py`'s; the corpus-gated checks
live with the other corpus gates in `tests/test_png_corpus.py`.
"""

from __future__ import annotations

import re
import zlib
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from daubed.core import color_profile as cp
from daubed.core.color_profile import ColorProfile, profile_from_png_chunks
from daubed.core.document import Document, SourceInfo
from daubed.core.geometry import Size
from daubed.core.layer import FrameInfo, Layer, PixelKind
from daubed.core.palette import Palette
from daubed.io import (
    apng_doc,
    avif_doc,
    bmp_doc,
    cur_doc,
    daub_doc,
    flat_doc,
    formats,
    gif_doc,
    ico_doc,
    jpeg_doc,
    miptex_doc,
    ora_doc,
    pcx_doc,
    picture_doc,
    png_chunks,
    png_doc,
    tga_doc,
    tiff_doc,
    webp_doc,
    webp_riff,
)
from tests import icc_fixture, png_fixtures

SRGB_ICC = icc_fixture.srgb_profile()
P3_ICC = icc_fixture.p3_profile()
GREY_ICC = icc_fixture.grey_profile()
GREY_18_ICC = icc_fixture.grey_profile(para=(1.8, 1.0, 0.0, 1.0, 0.0), description="Grey 1.8")
CMYK_ICC = icc_fixture.header_only_profile(b"CMYK")
P3_WARNING = cp.TAGGED_WARNING.format(description="Display P3")
P3_LOST = cp.PROFILE_LOST.format(description="Display P3")
GAMMA_22 = bytes((0, 0, 177, 143))  # 45455
GAMMA_18 = (55556).to_bytes(4, "big")


def iccp(icc: bytes, name: bytes = b"Display P3") -> bytes:
    return name + b"\x00\x00" + zlib.compress(icc)


def rgba_doc(profile: ColorProfile | None, *, layers: int = 1) -> Document:
    return Document(
        size=Size(4, 4),
        kind=PixelKind.RGBA8,
        layers=[
            Layer(
                pixels=np.full((4, 4, 4), 90 + 60 * i, dtype=np.uint8),
                frame=FrameInfo(delay_ms=40) if layers > 1 else None,
            )
            for i in range(layers)
        ],
        color_profile=profile,
    )


def written_chunks(path) -> list[tuple[str, bytes]]:
    return [
        (c.type, c.data)
        for c in png_chunks.read_chunks(Path(path).read_bytes())
        if c.type not in ("IHDR", "IDAT", "IEND")
    ]


def png_file(tmp_path, *chunks: tuple[str, bytes], color_type: int = 2, name="in.png"):
    channels = {0: 1, 2: 3}[color_type]
    shape = (2, 2) if channels == 1 else (2, 2, 3)
    path = tmp_path / name
    path.write_bytes(
        png_fixtures.build_png(
            2, 2, 8, color_type, np.full(shape, 100, dtype=np.uint8),
            extra_chunks=tuple(("before_plte", t, d) for t, d in chunks),
        )
    )
    return path


# ----------------------------------------------------------------------
# Formats that embed an ICC profile
# ----------------------------------------------------------------------


ICC_WRITERS = [
    ("a.jpg", jpeg_doc, {}),
    ("a.webp", webp_doc, {"lossless": True}),
    ("lossy.webp", webp_doc, {"lossless": False}),
    ("a.avif", avif_doc, {}),
    ("a.tif", tiff_doc, {}),
]


@pytest.mark.parametrize("name, codec, options", ICC_WRITERS)
def test_an_embedded_profile_survives_a_save(tmp_path, name, codec, options):
    """Control: drop the `icc_profile=` from `jpeg_doc.save` and the JPEG
    case reopens untagged."""
    path = tmp_path / name
    codec.save(rgba_doc(ColorProfile(icc=P3_ICC)), path, **options)
    back = codec.load(path)
    assert back.color_profile == ColorProfile(icc=P3_ICC)
    assert P3_WARNING in back.warnings


@pytest.mark.parametrize("name, codec, options", ICC_WRITERS)
def test_an_untagged_document_saves_untagged(tmp_path, name, codec, options):
    path = tmp_path / name
    codec.save(rgba_doc(None), path, **options)
    assert codec.load(path).color_profile is None


@pytest.mark.parametrize("name, codec, options", ICC_WRITERS)
def test_a_png_profile_is_embedded_from_its_iccp(tmp_path, name, codec, options):
    """A P3 PNG exported to an embedding format keeps its profile there."""
    doc = png_doc.load(png_file(tmp_path, ("iCCP", iccp(P3_ICC))))
    path = tmp_path / name
    codec.save(doc, path, **options)
    assert codec.load(path).color_profile == ColorProfile(icc=P3_ICC)


def test_an_indexed_tiff_carries_its_profile(tmp_path):
    palette = Palette.from_rgb_bytes(bytes(range(48)))
    doc = Document(
        size=Size(4, 4),
        kind=PixelKind.INDEX8,
        layers=[Layer(pixels=np.arange(16, dtype=np.uint8).reshape(4, 4))],
        palette=palette,
        save_bit_depth=4,
        color_profile=ColorProfile(icc=P3_ICC),
    )
    path = tmp_path / "indexed.tif"
    tiff_doc.save(doc, path)
    back = tiff_doc.load(path)
    assert back.kind is PixelKind.INDEX8
    assert back.color_profile == ColorProfile(icc=P3_ICC)
    with Image.open(path) as img:
        assert img.info.get("icc_profile") == P3_ICC


def test_an_animated_webp_carries_its_profile_in_an_iccp_chunk(tmp_path):
    path = tmp_path / "anim.webp"
    webp_doc.save(rgba_doc(ColorProfile(icc=P3_ICC), layers=2), path)
    data = path.read_bytes()
    assert webp_riff.is_animated(data)
    fourccs = [fourcc for fourcc, _ in webp_riff.chunks(data)]
    assert fourccs[:3] == [b"VP8X", b"ICCP", b"ANIM"]
    assert next(webp_riff.chunks(data))[1][0] & webp_riff.VP8X_ICC
    with Image.open(path) as img:
        assert img.info.get("icc_profile") == P3_ICC
        assert img.n_frames == 2
    back = webp_doc.load(path)
    assert len(back.layers) == 2
    assert back.color_profile == ColorProfile(icc=P3_ICC)


def test_an_untagged_animated_webp_sets_no_icc_flag(tmp_path):
    path = tmp_path / "anim.webp"
    webp_doc.save(rgba_doc(None, layers=2), path)
    data = path.read_bytes()
    assert not next(webp_riff.chunks(data))[1][0] & webp_riff.VP8X_ICC
    assert webp_riff.icc_profile(data) is None


def test_a_greyscale_profile_is_not_embedded_in_rgb_samples(tmp_path):
    """JPEG, WebP, AVIF and TIFF all write RGB here, which a one-channel
    profile does not describe."""
    assert cp.embeddable_icc(ColorProfile(icc=GREY_ICC)) is None
    path = tmp_path / "grey.jpg"
    jpeg_doc.save(rgba_doc(ColorProfile(icc=GREY_ICC)), path)
    assert jpeg_doc.load(path).color_profile is None


# ----------------------------------------------------------------------
# PNG: the field is authoritative, the chunks keep their slots
# ----------------------------------------------------------------------


def test_an_unchanged_profile_writes_every_colour_chunk_verbatim(tmp_path):
    """A duplicate `gAMA` and a malformed `sRGB` are not part of the profile
    and still come back exactly where they were."""
    chunks = [
        ("iCCP", iccp(P3_ICC)),
        ("sRGB", b"\x00\x00"),  # malformed: two bytes
        ("gAMA", GAMMA_22),
        ("gAMA", GAMMA_18),
        ("tEXt", b"k\x00v"),
    ]
    doc = png_doc.load(png_file(tmp_path, *chunks))
    out = tmp_path / "out.png"
    png_doc.save(doc, out)
    assert written_chunks(out) == chunks


def test_a_profile_from_a_jpeg_is_written_as_an_iccp_ahead_of_the_palette(tmp_path):
    palette = Palette.from_rgb_bytes(bytes(range(12)))
    doc = Document(
        size=Size(2, 2),
        kind=PixelKind.INDEX8,
        layers=[Layer(pixels=np.array([[0, 1], [2, 3]], dtype=np.uint8))],
        palette=palette,
        save_bit_depth=8,
        color_profile=ColorProfile(icc=P3_ICC),
    )
    out = tmp_path / "out.png"
    png_doc.save(doc, out)
    chunks = written_chunks(out)
    assert [name for name, _ in chunks] == ["iCCP", "PLTE"]
    assert chunks[0][1] == iccp(P3_ICC, cp.DEFAULT_ICCP_NAME.encode())
    back = png_doc.load(out)
    assert back.color_profile.icc == P3_ICC
    assert back.color_profile.icc_name == cp.DEFAULT_ICCP_NAME


def test_a_changed_profile_rewrites_in_place_and_removes_what_it_lacks(tmp_path):
    doc = png_doc.load(
        png_file(tmp_path, ("tEXt", b"a\x00b"), ("iCCP", iccp(P3_ICC)), ("gAMA", GAMMA_22))
    )
    doc.color_profile = ColorProfile(gamma=55556)
    out = tmp_path / "out.png"
    png_doc.save(doc, out)
    assert written_chunks(out) == [("tEXt", b"a\x00b"), ("gAMA", GAMMA_18)]


def test_an_untagged_field_removes_every_colour_chunk(tmp_path):
    doc = png_doc.load(
        png_file(tmp_path, ("sRGB", b"\x00"), ("gAMA", GAMMA_22), ("tEXt", b"a\x00b"))
    )
    doc.color_profile = None
    out = tmp_path / "out.png"
    png_doc.save(doc, out)
    assert written_chunks(out) == [("tEXt", b"a\x00b")]


def test_a_profile_assigned_over_stripped_chunks_is_inserted(tmp_path):
    """The old chunks gone from the source, both payloads and recorded
    order, and a new profile in the field: the new chunks go in ahead of
    everything the palette constrains."""
    doc = png_doc.load(png_file(tmp_path, ("tEXt", b"a\x00b"), ("iCCP", iccp(P3_ICC))))
    doc.source.ancillary = tuple(
        (n, d) for n, d in doc.source.ancillary if n not in cp.COLOR_CHUNK_TYPES
    )
    doc.source.chunk_order = tuple(n for n in doc.source.chunk_order if n != "iCCP")
    doc.color_profile = ColorProfile(srgb_intent=0, gamma=45455)
    out = tmp_path / "out.png"
    png_doc.save(doc, out)
    assert written_chunks(out) == [("tEXt", b"a\x00b"), ("sRGB", b"\x00"), ("gAMA", GAMMA_22)]


def test_an_iccp_the_profile_does_not_carry_is_not_written_back(tmp_path):
    """A CMYK `iCCP`, or a greyscale one on a colour image, was not kept at
    open and said so; writing it back would contradict that sentence."""
    for icc in (CMYK_ICC, GREY_ICC):
        doc = png_doc.load(png_file(tmp_path, ("iCCP", iccp(icc)), ("gAMA", GAMMA_22)))
        assert doc.color_profile == ColorProfile(gamma=45455)
        out = tmp_path / "out.png"
        png_doc.save(doc, out)
        assert written_chunks(out) == [("gAMA", GAMMA_22)]


def test_a_greyscale_profile_is_dropped_once_the_image_saves_in_colour(tmp_path):
    payload = iccp(GREY_ICC, b"Grey")
    doc = png_doc.load(png_file(tmp_path, ("iCCP", payload), color_type=0))
    assert doc.color_profile.icc == GREY_ICC

    doc.layers[0].pixels[0, 0, :3] = (255, 0, 0)
    out = tmp_path / "colour.png"
    png_doc.save(doc, out)
    assert png_doc.GREY_PROFILE_DROPPED in doc.warnings
    assert "iCCP" not in [name for name, _ in written_chunks(out)]

    doc.layers[0].pixels[0, 0, :3] = (100, 100, 100)
    png_doc.save(doc, out)
    assert png_doc.GREY_PROFILE_DROPPED not in doc.warnings
    assert ("iCCP", payload) in written_chunks(out)


def test_losses_names_a_greyscale_profile_before_the_save_drops_it(tmp_path):
    """Control: remove the `profile_left_out` append from `png_doc.losses`
    and the coloured case comes back without the line."""
    doc = png_doc.load(png_file(tmp_path, ("iCCP", iccp(GREY_ICC, b"Grey")), color_type=0))
    assert png_doc.GREY_PROFILE_DROPPED not in png_doc.losses(doc)

    doc.layers[0].pixels[0, 0, :3] = (255, 0, 0)
    assert png_doc.GREY_PROFILE_DROPPED in png_doc.losses(doc)
    png_doc.save(doc, tmp_path / "out.png")
    assert png_doc.GREY_PROFILE_DROPPED in doc.warnings


def test_an_indexed_document_with_a_greyscale_profile_names_the_drop():
    doc = Document(
        size=Size(2, 2),
        kind=PixelKind.INDEX8,
        layers=[Layer(pixels=np.zeros((2, 2), dtype=np.uint8))],
        palette=Palette.from_rgb_bytes(bytes(6)),
        save_bit_depth=8,
        color_profile=ColorProfile(icc=GREY_ICC),
    )
    assert png_doc.GREY_PROFILE_DROPPED in png_doc.losses(doc)


def test_an_rgb_profile_on_a_greyscale_png_is_left_out_and_named(tmp_path):
    """The PNG spec forbids an RGB `iCCP` on colour types 0 and 4, and
    readers discard one. Control: drop the RGB half of `_iccp_left_out` and
    the saved file carries the P3 `iCCP` on colour type 0."""
    doc = png_doc.load(png_file(tmp_path, ("tEXt", b"k\x00v"), color_type=0))
    doc.color_profile = ColorProfile(icc=P3_ICC)
    assert png_doc.RGB_PROFILE_ON_GREY_DROPPED in png_doc.losses(doc)

    out = tmp_path / "out.png"
    png_doc.save(doc, out)
    assert png_chunks.read_chunks(out.read_bytes())[0].data[9] == 0  # colour type
    assert written_chunks(out) == [("tEXt", b"k\x00v")]
    assert png_doc.RGB_PROFILE_ON_GREY_DROPPED in doc.warnings

    # Painted with colour, the file goes out RGB and the profile with it.
    doc.layers[0].pixels[0, 0, :3] = (255, 0, 0)
    assert png_doc.RGB_PROFILE_ON_GREY_DROPPED not in png_doc.losses(doc)
    png_doc.save(doc, out)
    assert png_doc.RGB_PROFILE_ON_GREY_DROPPED not in doc.warnings
    assert [name for name, _ in written_chunks(out)] == ["tEXt", "iCCP"]


def test_an_srgb_equivalent_rgb_profile_on_greyscale_becomes_an_srgb_chunk(tmp_path):
    doc = png_doc.load(png_file(tmp_path, color_type=0))
    doc.color_profile = ColorProfile(icc=SRGB_ICC)
    assert png_doc.losses(doc) == ()
    out = tmp_path / "out.png"
    png_doc.save(doc, out)
    assert written_chunks(out) == [("sRGB", b"\x00")]
    assert png_doc.RGB_PROFILE_ON_GREY_DROPPED not in doc.warnings


def test_an_rgb_iccp_a_greyscale_png_arrived_with_round_trips_untouched(tmp_path):
    """A file that already broke the rule is written back as it was read:
    the rule binds only a profile assigned since. Control: pass
    `as_read=False` from `_apply_color_profile` and both files lose the
    `iCCP`."""
    for icc in (P3_ICC, SRGB_ICC):
        chunks = [("iCCP", iccp(icc)), ("gAMA", GAMMA_22), ("tEXt", b"k\x00v")]
        doc = png_doc.load(png_file(tmp_path, *chunks, color_type=0))
        assert doc.color_profile.icc == icc
        assert png_doc.losses(doc) == ()
        out = tmp_path / "out.png"
        png_doc.save(doc, out)
        assert png_chunks.read_chunks(out.read_bytes())[0].data[9] == 0  # colour type
        assert written_chunks(out) == chunks
        assert png_doc.RGB_PROFILE_ON_GREY_DROPPED not in doc.warnings


def test_an_apng_save_names_a_profile_its_frames_cannot_carry(tmp_path):
    """One frame (the still-PNG path) and two frames (each layer written as
    it is) alike. Control: remove the `profile_loss_for` append from
    `apng_doc.losses` and every assertion on `losses` fails."""
    doc = png_doc.load(png_file(tmp_path, color_type=0))
    doc.color_profile = ColorProfile(icc=P3_ICC)
    line = png_doc.RGB_PROFILE_ON_GREY_DROPPED
    assert line in apng_doc.losses(doc)
    apng_doc.save(doc, tmp_path / "one.apng")
    assert line in doc.warnings

    doc.layers.append(Layer(pixels=doc.layers[0].pixels.copy()))
    assert line in apng_doc.losses(doc)
    out = tmp_path / "two.apng"
    apng_doc.save(doc, out)
    assert line in doc.warnings
    assert png_chunks.read_chunks(out.read_bytes())[0].data[9] == 0
    assert "iCCP" not in [name for name, _ in written_chunks(out)]

    # A coloured frame takes the file to RGB, where the profile is kept.
    doc.layers[1].pixels[0, 0, :3] = (255, 0, 0)
    assert line not in apng_doc.losses(doc)

    grey = png_doc.load(png_file(tmp_path, ("iCCP", iccp(GREY_ICC, b"Grey")), color_type=0))
    grey.layers.append(Layer(pixels=grey.layers[0].pixels.copy()))
    assert png_doc.GREY_PROFILE_DROPPED not in apng_doc.losses(grey)
    grey.layers[1].pixels[0, 0, :3] = (255, 0, 0)
    assert png_doc.GREY_PROFILE_DROPPED in apng_doc.losses(grey)


def test_a_multi_frame_apng_writes_the_profile_too(tmp_path):
    out = tmp_path / "anim.apng"
    apng_doc.save(rgba_doc(ColorProfile(icc=P3_ICC), layers=2), out)
    back = apng_doc.load(out)
    assert len(back.layers) == 2
    assert back.color_profile.icc == P3_ICC


# ----------------------------------------------------------------------
# .daub
# ----------------------------------------------------------------------


def test_a_p3_document_round_trips_through_daub(tmp_path):
    source = png_doc.load(png_file(tmp_path, ("iCCP", iccp(P3_ICC)), ("gAMA", GAMMA_22)))
    path = tmp_path / "doc.daub"
    daub_doc.save(source, path)
    back = daub_doc.load(path)
    assert back.color_profile == source.color_profile
    assert P3_WARNING in back.warnings
    out = tmp_path / "out.png"
    png_doc.save(back, out)
    assert written_chunks(out) == [("iCCP", iccp(P3_ICC)), ("gAMA", GAMMA_22)]


@pytest.mark.parametrize("name, codec, options", ICC_WRITERS[:1] + ICC_WRITERS[3:])
def test_an_embedded_profile_survives_daub(tmp_path, name, codec, options):
    """A JPEG, WebP, AVIF or TIFF document keeps no source, so the field is
    the only record of its profile."""
    first = tmp_path / name
    codec.save(rgba_doc(ColorProfile(icc=P3_ICC)), first, **options)
    path = tmp_path / "doc.daub"
    daub_doc.save(codec.load(first), path)
    assert daub_doc.load(path).color_profile == ColorProfile(icc=P3_ICC)


def test_an_explicitly_untagged_document_reopens_untagged(tmp_path):
    """Untagged written as such beats a colour chunk still in the source."""
    doc = png_doc.load(png_file(tmp_path, ("iCCP", iccp(P3_ICC))))
    doc.color_profile = None
    path = tmp_path / "doc.daub"
    daub_doc.save(doc, path)
    back = daub_doc.load(path)
    assert ("iCCP", iccp(P3_ICC)) in back.source.ancillary
    assert back.color_profile is None
    assert P3_WARNING not in back.warnings


# ----------------------------------------------------------------------
# Losses: one line, from one place, said once
# ----------------------------------------------------------------------

#: Writers that keep every colour chunk.
HOLD_EVERY_PROFILE = {png_doc, apng_doc, daub_doc}
#: Writers that embed an ICC profile and nothing else.
HOLD_AN_ICC_PROFILE = {jpeg_doc, webp_doc, avif_doc, tiff_doc}
#: Writers with no place for a profile at all. Written out rather than read
#: from `CODECS`, so a new writer has to be placed in one of the three.
HOLD_NO_PROFILE = {
    bmp_doc, gif_doc, tga_doc, pcx_doc, ico_doc, cur_doc,
    picture_doc, flat_doc, miptex_doc, ora_doc,
}


def tagged_doc(*colour_chunks: tuple[str, bytes]) -> Document:
    """A 64x64 indexed document from a PNG carrying `colour_chunks` and a
    `tEXt`, a shape every writer answers `losses` for."""
    ancillary = (("tEXt", b"k\x00v"), *colour_chunks)
    profile, _ = profile_from_png_chunks(ancillary, greyscale=False)
    palette = Palette.from_rgb_bytes(bytes(range(256)) * 3)
    return Document(
        size=Size(64, 64),
        kind=PixelKind.INDEX8,
        layers=[Layer(pixels=np.zeros((64, 64), dtype=np.uint8))],
        palette=palette,
        save_bit_depth=8,
        color_profile=profile,
        source=SourceInfo(
            color_type=3,
            bit_depth=8,
            chunk_order=("PLTE", *(name for name, _ in ancillary)),
            ancillary=ancillary,
            loaded_palette=palette,
        ),
    )


def writers():
    seen = set()
    for extension, module in formats.CODECS.items():
        if module.WRITABLE and module not in seen:
            seen.add(module)
            yield Path(f"a{extension}"), module


def named_chunks(drops) -> set[str]:
    """Every chunk type a parenthesised list in `drops` names."""
    return {
        name
        for drop in drops
        for listed in re.findall(r"\(([^)]*)\)", drop)
        for name in listed.split(", ")
    }


def test_every_writer_is_placed_by_what_profile_it_can_hold():
    walked = {module for _path, module in writers()}
    assert walked == HOLD_EVERY_PROFILE | HOLD_AN_ICC_PROFILE | HOLD_NO_PROFILE


def test_a_writer_that_cannot_hold_a_p3_profile_names_it_once():
    """Control: remove the `profile_loss` append from one codec (BMP's
    `_write_plan`) and its row comes back without the line."""
    doc = tagged_doc(("iCCP", iccp(P3_ICC)), ("gAMA", GAMMA_22))
    for path, module in writers():
        drops = formats.losses_for(doc, path)
        expected = 0 if module in HOLD_EVERY_PROFILE | HOLD_AN_ICC_PROFILE else 1
        assert drops.count(P3_LOST) == expected, path
        assert not named_chunks(drops) & set(cp.COLOR_CHUNK_TYPES), (path, drops)
        if module in HOLD_NO_PROFILE:
            assert "tEXt" in named_chunks(drops), (path, drops)


def test_an_srgb_tagged_document_loses_nothing_anywhere():
    """The user-visible change: an `sRGB`+`gAMA` file, a very common pair in
    real sprites, no longer lists those chunks as lost to BMP and the rest,
    since untagged means sRGB."""
    doc = tagged_doc(("sRGB", b"\x00"), ("gAMA", GAMMA_22))
    for path, _module in writers():
        drops = formats.losses_for(doc, path)
        assert not [d for d in drops if "tagged" in d or "colour profile" in d], path
        assert not named_chunks(drops) & set(cp.COLOR_CHUNK_TYPES), (path, drops)


def test_a_gamma_only_tag_is_named_by_every_writer_but_the_png_family():
    """`gAMA` 1.8 alone has no ICC bytes to embed, so the embedding formats
    lose it too."""
    doc = tagged_doc(("gAMA", GAMMA_18))
    line = cp.PROFILE_LOST.format(description="gamma 1.8")
    for path, module in writers():
        drops = formats.losses_for(doc, path)
        assert drops.count(line) == (0 if module in HOLD_EVERY_PROFILE else 1), path


def test_an_unreadable_profile_is_named_as_unreadable():
    doc = tagged_doc(("iCCP", b"Broken\x00\x00not zlib"))
    for path, module in writers():
        drops = formats.losses_for(doc, path)
        expected = 0 if module in HOLD_EVERY_PROFILE else 1
        assert drops.count(cp.UNREADABLE_PROFILE_LOST) == expected, path


@pytest.mark.parametrize("name, codec, options", ICC_WRITERS)
def test_unreadable_icc_bytes_are_named_and_not_embedded(tmp_path, name, codec, options):
    """Bytes that are no ICC profile would be garbage in the file. Control:
    drop the `readable` test from `embeddable_icc` and the loss line goes."""
    junk = ColorProfile(icc=b"not an ICC profile at all")
    assert cp.embeddable_icc(junk) is None
    doc = rgba_doc(junk)
    assert cp.UNREADABLE_PROFILE_LOST in codec.losses(doc)
    path = tmp_path / name
    codec.save(doc, path, **options)
    assert codec.load(path).color_profile is None


def test_unreadable_icc_bytes_still_go_back_into_a_png(tmp_path):
    """The PNG-only exception: a well-formed `iCCP` holding junk is kept."""
    payload = iccp(b"not an ICC profile at all", b"Junk")
    doc = png_doc.load(png_file(tmp_path, ("iCCP", payload)))
    assert not doc.color_profile.readable
    assert png_doc.losses(doc) == ()
    out = tmp_path / "out.png"
    png_doc.save(doc, out)
    assert written_chunks(out) == [("iCCP", payload)]


def test_profile_loss_reads_the_document_alone():
    assert cp.profile_loss(None) is None
    assert cp.profile_loss(ColorProfile(icc=SRGB_ICC)) is None
    assert cp.profile_loss(ColorProfile(icc=P3_ICC)) == P3_LOST
    assert cp.profile_loss(ColorProfile(icc=P3_ICC), holds_icc=True) is None
    grey = ColorProfile(icc=GREY_18_ICC)
    assert cp.profile_loss(grey, holds_icc=True) == cp.PROFILE_LOST.format(
        description="Grey 1.8"
    )


@pytest.mark.parametrize(
    "name, expected",
    [
        ("Display P3", b"Display P3"),
        (None, b"ICC Profile"),
        ("", b"ICC Profile"),
        (" leading", b"ICC Profile"),
        ("x" * 80, b"ICC Profile"),
        ("café", "café".encode("latin-1")),
        ("日本", b"ICC Profile"),
    ],
)
def test_an_iccp_name_follows_the_spec(name, expected):
    payload = cp.iccp_payload_for(ColorProfile(icc=P3_ICC, icc_name=name))
    assert payload.split(b"\x00", 1)[0] == expected
