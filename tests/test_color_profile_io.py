"""Colour profiles on the way in: every format that can carry one fills
`Document.color_profile`, and an open says one sentence about a profile that
is not sRGB, or one that is not kept.

The fixture profiles are `tests/icc_fixture.py`'s; nothing here needs the
corpus.
"""

from __future__ import annotations

import json
import zlib

import numpy as np
import pytest
from PIL import Image

from daubed.core import color_profile as cp
from daubed.core.color_profile import ColorProfile
from daubed.core.document import Document, SourceInfo
from daubed.core.geometry import Size
from daubed.core.layer import Layer, PixelKind
from daubed.io import (
    apng_doc,
    avif_doc,
    bmp_codec,
    bmp_doc,
    daub_doc,
    jpeg_doc,
    png_chunks,
    png_doc,
    tiff_doc,
    webp_doc,
    webp_riff,
)
from daubed.io.daub_doc import DaubError, document_from_daub, document_to_daub
from tests import apng_fixtures, bmp_fixtures, icc_fixture, png_fixtures

SRGB_ICC = icc_fixture.srgb_profile()
P3_ICC = icc_fixture.p3_profile()
GREY_ICC = icc_fixture.grey_profile()
CMYK_ICC = icc_fixture.header_only_profile(b"CMYK")
P3_WARNING = cp.TAGGED_WARNING.format(description="Display P3")


def iccp(icc: bytes, name: bytes = b"ICC Profile") -> bytes:
    return name + b"\x00\x00" + zlib.compress(icc)


def profile_warnings(doc: Document) -> list[str]:
    """Every warning about a colour profile, whatever profile it names."""
    tagged = cp.TAGGED_WARNING.split("{")[0]
    return [w for w in doc.warnings if w.startswith(tagged) or "colour profile" in w]


def rgb_png(*chunks: tuple[str, bytes], color_type: int = 2) -> bytes:
    channels = {0: 1, 2: 3}[color_type]
    shape = (2, 2) if channels == 1 else (2, 2, 3)
    pixels = np.full(shape, 100, dtype=np.uint8)
    return png_fixtures.build_png(
        2, 2, 8, color_type, pixels,
        extra_chunks=tuple(("before_plte", t, d) for t, d in chunks),
    )


def pillow_file(tmp_path, fmt: str, *, mode="RGB", icc=P3_ICC, **save) -> str:
    suffix = {"JPEG": ".jpg", "WEBP": ".webp", "AVIF": ".avif", "TIFF": ".tif"}[fmt]
    path = tmp_path / f"image{suffix}"
    channels = {"RGB": 3, "L": 1, "CMYK": 4}[mode]
    pixels = np.full((8, 8, channels), 120, dtype=np.uint8).squeeze()
    Image.fromarray(pixels, mode=mode).save(path, format=fmt, icc_profile=icc, **save)
    return str(path)


# ----------------------------------------------------------------------
# PNG and APNG
# ----------------------------------------------------------------------


def test_a_p3_png_is_tagged_once_and_keeps_its_chunk(tmp_path):
    payload = iccp(P3_ICC, b"Display P3")
    path = tmp_path / "p3.png"
    path.write_bytes(rgb_png(("iCCP", payload)))

    doc = png_doc.load(path)

    assert doc.color_profile == ColorProfile(
        icc=P3_ICC, icc_name="Display P3", iccp_payload=payload
    )
    assert profile_warnings(doc) == [P3_WARNING]
    assert ("iCCP", payload) in doc.source.ancillary


def test_a_p3_png_still_saves_its_iccp_verbatim(tmp_path):
    """An untouched field writes the chunks as they came: in their slots,
    byte for byte."""
    payload = iccp(P3_ICC, b"Display P3")
    path = tmp_path / "p3.png"
    path.write_bytes(rgb_png(("iCCP", payload), ("gAMA", bytes((0, 0, 177, 143)))))
    doc = png_doc.load(path)
    out = tmp_path / "out.png"
    png_doc.save(doc, out)
    chunks = [(c.type, c.data) for c in png_chunks.read_chunks(out.read_bytes())]
    assert chunks[1:3] == [("iCCP", payload), ("gAMA", bytes((0, 0, 177, 143)))]


def test_an_srgb_tagged_png_says_nothing(tmp_path):
    path = tmp_path / "srgb.png"
    path.write_bytes(rgb_png(("sRGB", b"\x00"), ("gAMA", bytes((0, 0, 177, 143)))))
    doc = png_doc.load(path)
    assert doc.color_profile == ColorProfile(srgb_intent=0, gamma=45455)
    assert profile_warnings(doc) == []


def test_an_untagged_png_has_no_profile(tmp_path):
    path = tmp_path / "plain.png"
    path.write_bytes(rgb_png())
    doc = png_doc.load(path)
    assert doc.color_profile is None
    assert doc.warnings == []


def test_a_malformed_iccp_opens_and_round_trips_its_payload(tmp_path):
    payload = b"Broken\x00\x00not a zlib stream"
    path = tmp_path / "broken.png"
    path.write_bytes(rgb_png(("iCCP", payload)))
    doc = png_doc.load(path)
    assert doc.color_profile.iccp_payload == payload
    assert doc.color_profile.description == "unreadable profile"
    assert profile_warnings(doc) == [cp.UNREADABLE_WARNING]
    out = tmp_path / "out.png"
    png_doc.save(doc, out)
    assert ("iCCP", payload) in [
        (c.type, c.data) for c in png_chunks.read_chunks(out.read_bytes())
    ]


def _with_chunks_after_ihdr(data: bytes, *chunks: tuple[str, bytes]) -> bytes:
    """`data` with `chunks` spliced in right after its IHDR (8-byte
    signature, 25-byte IHDR chunk)."""
    extra = b"".join(png_fixtures.raw_chunk(t, d) for t, d in chunks)
    return data[:33] + extra + data[33:]


def test_the_pillow_fallback_keeps_the_colour_chunks(tmp_path):
    """16-bit and interlaced PNGs decode through Pillow, which keeps no
    chunks; the colour ones come through verbatim anyway. Control: return
    `ancillary=[]` from `_decode_via_pillow` and both open untagged."""
    from daubed.io import png_codec

    gamma = bytes((0, 0, 177, 143))
    interlaced = _with_chunks_after_ihdr(
        png_fixtures.build_interlaced_rgba(np.full((8, 8, 4), 200, dtype=np.uint8)),
        ("iCCP", iccp(P3_ICC)),
        ("gAMA", gamma),
        ("tEXt", b"k\x00v"),
    )
    decoded = png_codec.decode(interlaced)
    assert decoded.normalized
    assert [(c.type, c.data) for c in decoded.ancillary] == [
        ("iCCP", iccp(P3_ICC)),
        ("gAMA", gamma),
    ]
    path = tmp_path / "interlaced.png"
    path.write_bytes(interlaced)
    doc = png_doc.load(path)
    assert doc.color_profile.icc == P3_ICC
    assert P3_WARNING in profile_warnings(doc)


def test_a_16_bit_tagged_png_keeps_its_profile_through_open_and_save(tmp_path):
    grey_18 = icc_fixture.grey_profile(para=(1.8, 1.0, 0.0, 1.0, 0.0), description="Grey 1.8")
    path = tmp_path / "sixteen.png"
    arr16 = (np.arange(16, dtype=np.uint16) * 4000).reshape(4, 4)
    Image.fromarray(arr16).save(path, format="PNG", icc_profile=grey_18)
    assert path.read_bytes()[24] == 16  # IHDR bit depth

    doc = png_doc.load(path)
    assert doc.color_profile.icc == grey_18
    assert cp.TAGGED_WARNING.format(description="Grey 1.8") in doc.warnings

    out = tmp_path / "out.png"
    png_doc.save(doc, out)
    written = [(c.type, c.data) for c in png_chunks.read_chunks(out.read_bytes())]
    assert written[0][1][8] == 8  # IHDR bit depth: 8, as the fallback normalised it
    assert [name for name, _ in written if name in cp.COLOR_CHUNK_TYPES] == ["iCCP"]
    assert png_doc.load(out).color_profile.icc == grey_18
    with Image.open(out) as img:
        assert img.info.get("icc_profile") == grey_18


def test_a_greyscale_png_keeps_its_greyscale_profile(tmp_path):
    path = tmp_path / "grey.png"
    path.write_bytes(rgb_png(("iCCP", iccp(GREY_ICC)), color_type=0))
    doc = png_doc.load(path)
    assert doc.color_profile.icc == GREY_ICC
    assert profile_warnings(doc) == []


def test_a_colour_png_with_a_greyscale_profile_drops_it_with_a_warning(tmp_path):
    path = tmp_path / "mismatch.png"
    path.write_bytes(rgb_png(("iCCP", iccp(GREY_ICC))))
    doc = png_doc.load(path)
    assert doc.color_profile is None
    assert profile_warnings(doc) == [cp.NOT_KEPT_WARNING.format(space="greyscale")]


def test_an_apng_is_tagged_from_its_chunks(tmp_path):
    payload = iccp(P3_ICC)
    frames = [{"pixels": np.full((2, 2, 3), v, dtype=np.uint8)} for v in (10, 200)]
    path = tmp_path / "anim.apng"
    path.write_bytes(
        apng_fixtures.build_apng(
            2, 2, 8, 2, frames, extra_chunks=(("before_plte", "iCCP", payload),)
        )
    )
    doc = apng_doc.load(path)
    assert len(doc.layers) == 2
    assert doc.color_profile == ColorProfile(
        icc=P3_ICC, icc_name="ICC Profile", iccp_payload=payload
    )
    assert profile_warnings(doc) == [P3_WARNING]


# ----------------------------------------------------------------------
# Pillow-read formats and TIFF
# ----------------------------------------------------------------------


@pytest.mark.parametrize(
    "fmt, codec, save",
    [
        ("JPEG", jpeg_doc, {}),
        ("WEBP", webp_doc, {"lossless": True}),
        ("AVIF", avif_doc, {}),
        ("TIFF", tiff_doc, {}),
    ],
)
def test_an_embedded_profile_is_read(tmp_path, fmt, codec, save):
    doc = codec.load(pillow_file(tmp_path, fmt, **save))
    assert doc.color_profile == ColorProfile(icc=P3_ICC)
    assert profile_warnings(doc) == [P3_WARNING]

    srgb = codec.load(pillow_file(tmp_path, fmt, icc=SRGB_ICC, **save))
    assert srgb.color_profile == ColorProfile(icc=SRGB_ICC)
    assert profile_warnings(srgb) == []


@pytest.mark.parametrize("fmt, codec", [("JPEG", jpeg_doc), ("TIFF", tiff_doc)])
def test_a_greyscale_file_keeps_its_greyscale_profile(tmp_path, fmt, codec):
    doc = codec.load(pillow_file(tmp_path, fmt, mode="L", icc=GREY_ICC))
    assert doc.color_profile == ColorProfile(icc=GREY_ICC)
    assert profile_warnings(doc) == []


def test_a_cmyk_jpeg_opens_without_its_profile_and_says_so(tmp_path):
    doc = jpeg_doc.load(pillow_file(tmp_path, "JPEG", mode="CMYK", icc=CMYK_ICC))
    assert doc.kind is PixelKind.RGBA8
    assert doc.color_profile is None
    assert profile_warnings(doc) == [cp.NOT_KEPT_WARNING.format(space="CMYK")]


def test_an_animated_webp_reads_its_iccp_chunk(tmp_path):
    frames = [Image.fromarray(np.full((4, 4, 3), v, dtype=np.uint8)) for v in (10, 200)]
    path = tmp_path / "anim.webp"
    frames[0].save(
        path, format="WEBP", save_all=True, append_images=frames[1:],
        duration=[10, 20], lossless=True, icc_profile=P3_ICC,
    )
    data = path.read_bytes()
    assert webp_riff.is_animated(data)
    assert webp_riff.icc_profile(data) == P3_ICC

    doc = webp_doc.load(path)
    assert len(doc.layers) == 2
    assert doc.color_profile == ColorProfile(icc=P3_ICC)
    assert profile_warnings(doc) == [P3_WARNING]


def test_a_simple_format_webp_has_no_iccp_chunk(tmp_path):
    path = tmp_path / "plain.webp"
    Image.fromarray(np.zeros((4, 4, 3), dtype=np.uint8)).save(path, format="WEBP")
    assert webp_riff.icc_profile(path.read_bytes()) is None
    assert webp_doc.load(path).color_profile is None


# ----------------------------------------------------------------------
# BMP: detected, never carried
# ----------------------------------------------------------------------


@pytest.mark.parametrize(
    "cs_type, how",
    [(bmp_codec.PROFILE_EMBEDDED, "embeds"), (bmp_codec.PROFILE_LINKED, "links to")],
)
def test_a_bmp_naming_a_profile_says_it_is_not_kept(cs_type, how):
    rgba = np.full((1, 2, 4), 200, dtype=np.uint8)
    header = bmp_fixtures.v5_header(
        2, 1, 32, bmp_codec.DEFAULT_32BPP_MASKS, cs_type=cs_type
    )
    img = bmp_codec.decode(bmp_fixtures.build_bmp(header, bmp_fixtures.pack_bgra(rgba)))
    assert bmp_codec.PROFILE_NOT_KEPT_WARNING.format(how=how) in img.warnings


def test_a_bmp_documents_warnings_carry_the_profile_sentence(tmp_path):
    rgba = np.full((1, 2, 4), 200, dtype=np.uint8)
    header = bmp_fixtures.v5_header(
        2, 1, 32, bmp_codec.DEFAULT_32BPP_MASKS, cs_type=bmp_codec.PROFILE_EMBEDDED
    )
    path = tmp_path / "profiled.bmp"
    path.write_bytes(bmp_fixtures.build_bmp(header, bmp_fixtures.pack_bgra(rgba)))
    doc = bmp_doc.load(path)
    assert doc.color_profile is None
    assert bmp_codec.PROFILE_NOT_KEPT_WARNING.format(how="embeds") in doc.warnings


def test_an_srgb_bmp_says_nothing_about_profiles():
    rgba = np.full((1, 2, 4), 200, dtype=np.uint8)
    header = bmp_fixtures.v5_header(2, 1, 32, bmp_codec.DEFAULT_32BPP_MASKS)
    img = bmp_codec.decode(bmp_fixtures.build_bmp(header, bmp_fixtures.pack_bgra(rgba)))
    assert not [w for w in img.warnings if "profile" in w]


# ----------------------------------------------------------------------
# .daub
# ----------------------------------------------------------------------


def png_sourced_doc(*ancillary: tuple[str, bytes]) -> Document:
    return Document(
        size=Size(2, 2),
        kind=PixelKind.RGBA8,
        layers=[Layer(pixels=np.full((2, 2, 4), 90, dtype=np.uint8))],
        source=SourceInfo(
            color_type=6,
            bit_depth=8,
            chunk_order=tuple(name for name, _ in ancillary),
            ancillary=tuple(ancillary),
        ),
    )


def reopen_with_key(doc: Document, profile: ColorProfile | None) -> Document:
    """`doc` through the manifest with a `color_profile` key stating
    `profile`, as the save path will write it, and back."""
    manifest, members = document_to_daub(doc)
    entry, extra = daub_doc._color_profile_to_json(profile)
    manifest["color_profile"] = entry
    members.update({name: build() for name, build in extra.items()})
    manifest = json.loads(json.dumps(manifest))
    return document_from_daub(manifest, members.__getitem__)


def test_a_p3_key_round_trips_with_its_payload_stored_once():
    payload = iccp(P3_ICC, b"Display P3")
    profile = ColorProfile(
        icc=P3_ICC, icc_name="Display P3", iccp_payload=payload,
        srgb_intent=0, gamma=45455, chrm=bytes(range(32)),
    )
    entry, members = daub_doc._color_profile_to_json(profile)
    assert set(members) == {daub_doc.ICCP_MEMBER}

    doc = reopen_with_key(png_sourced_doc(("iCCP", payload)), profile)

    assert doc.color_profile == profile
    assert profile_warnings(doc) == [P3_WARNING]


def test_an_embedded_profile_with_no_png_payload_gets_its_own_member():
    profile = ColorProfile(icc=P3_ICC)
    _entry, members = daub_doc._color_profile_to_json(profile)
    assert set(members) == {daub_doc.ICC_MEMBER}
    doc = Document(
        size=Size(2, 2),
        kind=PixelKind.RGBA8,
        layers=[Layer(pixels=np.zeros((2, 2, 4), dtype=np.uint8))],
    )
    assert reopen_with_key(doc, profile).color_profile == profile


def test_a_malformed_iccp_payload_round_trips_through_the_key():
    payload = b"Broken\x00\x00not zlib"
    profile = ColorProfile(icc_name="Broken", iccp_payload=payload)
    doc = reopen_with_key(png_sourced_doc(("iCCP", payload)), profile)
    assert doc.color_profile == profile
    assert profile_warnings(doc) == [cp.UNREADABLE_WARNING]


def test_an_explicit_untagged_key_beats_a_stale_chunk():
    """The reason untagged is `{"untagged": true}` and never null: a chunk
    still sitting in ancillary must not bring a removed profile back."""
    entry, members = daub_doc._color_profile_to_json(None)
    assert entry == {"untagged": True} and members == {}
    doc = reopen_with_key(png_sourced_doc(("iCCP", iccp(P3_ICC))), None)
    assert doc.color_profile is None
    assert profile_warnings(doc) == []


def test_a_file_from_before_the_key_falls_back_to_its_chunks(tmp_path):
    """Every `.daub` written so far has no `color_profile` key; loading one
    untagged would let a later PNG export drop the chunks it carries."""
    payload = iccp(P3_ICC, b"Display P3")
    manifest, members = document_to_daub(
        png_sourced_doc(("sRGB", b"\x00"), ("iCCP", payload))
    )
    # The writer states the key for every document; without it is how every
    # file written before it looks.
    assert manifest.pop("color_profile") == {"untagged": True}

    doc = document_from_daub(manifest, members.__getitem__)

    assert doc.color_profile == ColorProfile(
        icc=P3_ICC, icc_name="Display P3", iccp_payload=payload, srgb_intent=0
    )
    assert profile_warnings(doc) == [P3_WARNING]


def test_a_real_file_from_a_p3_png_reopens_tagged(tmp_path):
    source = tmp_path / "p3.png"
    source.write_bytes(rgb_png(("iCCP", iccp(P3_ICC))))
    path = tmp_path / "doc.daub"
    daub_doc.save(png_doc.load(source), path)
    doc = daub_doc.load(path)
    assert doc.color_profile.icc == P3_ICC
    assert profile_warnings(doc) == [P3_WARNING]


@pytest.mark.parametrize(
    "entry",
    [
        "Display P3",
        {"gamma": "45455"},
        {"chrm": "not hex"},
        {"iccp": {"member": "color_profile/missing.bin"}},
        {},
    ],
)
def test_a_malformed_key_is_refused(entry):
    manifest, members = document_to_daub(png_sourced_doc())
    manifest["color_profile"] = entry
    with pytest.raises(DaubError):
        document_from_daub(manifest, members.__getitem__)

