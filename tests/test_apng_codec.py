"""The APNG frame layer: acTL/fcTL/fdAT parsing, and the composition
algorithm (disposal and blend, indexed and truecolour) that turns per-frame
rectangles into full-canvas layers.

Every fixture here is hand-built in `tests/apng_fixtures.py` from `struct`
and `zlib` rather than by `apng_codec.encode_frames`, so a decode test cannot
pass merely because the encoder and the decoder share a mistake. The
composition cases are chosen to fail on a plausible wrong implementation: a
disposal applied before capturing the frame instead of after, an indexed OVER
that blends colour instead of picking a winner, a truecolour OVER with no
guard against dividing by a zero backdrop alpha.
"""

from __future__ import annotations

import struct

import numpy as np
import pytest

from daubed.io.apng_codec import decode_frames, encode_frames, has_animation
from daubed.io.png_chunks import Chunk, PngError, read_chunks, write_chunks
from tests import apng_fixtures as fx
from tests.png_fixtures import PNG_SIGNATURE, build_ihdr, build_png, raw_chunk

RED_TRANSPARENT_PALETTE = bytes([0, 0, 0, 255, 0, 0])  # index0 black, index1 red
RED_TRANSPARENT_TRNS = bytes([0, 255])  # index0 alpha0, index1 alpha255


def test_has_animation_true_only_with_an_actl_chunk():
    animated = fx.build_apng(
        2, 2, 8, 3,
        [{"pixels": np.zeros((2, 2), dtype=np.uint8)}],
        palette=RED_TRANSPARENT_PALETTE,
    )
    assert has_animation(read_chunks(animated))

    still = build_png(
        2, 2, 8, 3, np.zeros((2, 2), dtype=np.uint8), palette=RED_TRANSPARENT_PALETTE
    )
    assert not has_animation(read_chunks(still))


def test_decode_frames_reads_num_plays_and_delay():
    data = fx.build_apng(
        2, 2, 8, 3,
        [
            {"pixels": np.ones((2, 2), dtype=np.uint8), "delay_num": 1, "delay_den": 3},
            {"pixels": np.ones((2, 2), dtype=np.uint8), "delay_num": 250, "delay_den": 1000},
        ],
        palette=RED_TRANSPARENT_PALETTE,
        trns=RED_TRANSPARENT_TRNS,
        num_plays=7,
    )
    img = decode_frames(data)
    assert img.num_plays == 7
    assert len(img.frames) == 2
    # A non-100 denominator (1/3 s = 333ms rounded) is exactly the case a
    # decoder that assumes delay_den is always 100 or 1000 gets wrong.
    assert img.frames[0].delay_ms == round(1000 / 3)
    assert img.frames[1].delay_ms == 250


def test_delay_den_zero_is_treated_as_100_per_spec():
    data = fx.build_apng(
        1, 1, 8, 3,
        [{"pixels": np.zeros((1, 1), dtype=np.uint8), "delay_num": 5, "delay_den": 0}],
        palette=RED_TRANSPARENT_PALETTE,
    )
    img = decode_frames(data)
    assert img.frames[0].delay_ms == 50


def test_indexed_over_is_topmost_non_transparent_index_wins():
    """Indexed documents do not blend: OVER must pick whichever pixel is
    non-transparent, never average or otherwise mix colour. A wrong
    implementation that alpha-blends indices (nonsensical, but a plausible
    bug if the indexed and truecolour paths are not kept separate) would
    produce a value that is neither 0 nor 1 here.
    """
    frame0 = np.ones((2, 2), dtype=np.uint8)  # all opaque red
    frame1 = np.array([[0, 1], [1, 1]], dtype=np.uint8)  # top-left transparent
    data = fx.build_apng(
        2, 2, 8, 3,
        [
            {"pixels": frame0, "dispose_op": fx.DISPOSE_NONE, "blend_op": fx.BLEND_SOURCE},
            {"pixels": frame1, "dispose_op": fx.DISPOSE_NONE, "blend_op": fx.BLEND_OVER},
        ],
        palette=RED_TRANSPARENT_PALETTE,
        trns=RED_TRANSPARENT_TRNS,
    )
    img = decode_frames(data)
    # The transparent top-left pixel of frame 1 must let frame 0's red show
    # through untouched, not turn into some blended value.
    assert np.array_equal(img.frames[1].pixels, np.array([[1, 1], [1, 1]], dtype=np.uint8))


def test_truecolour_over_alpha_blends_against_the_backdrop():
    red_opaque = np.zeros((2, 2, 4), dtype=np.uint8)
    red_opaque[:, :, :] = [255, 0, 0, 255]
    half_green = np.zeros((1, 1, 4), dtype=np.uint8)
    half_green[:, :, :] = [0, 255, 0, 128]
    data = fx.build_apng(
        2, 2, 8, 6,
        [
            {"pixels": red_opaque, "dispose_op": fx.DISPOSE_NONE, "blend_op": fx.BLEND_SOURCE},
            {
                "pixels": half_green,
                "w": 1, "h": 1, "x": 0, "y": 0,
                "dispose_op": fx.DISPOSE_NONE, "blend_op": fx.BLEND_OVER,
            },
        ],
    )
    img = decode_frames(data)
    blended = img.frames[1].pixels[0, 0]
    # Over an opaque red backdrop, output alpha must stay opaque, and the
    # result must sit strictly between red and green on both channels: not
    # the raw source (that would be SOURCE, not OVER) and not the backdrop
    # untouched (that would be no blend at all).
    assert blended[3] == 255
    assert 0 < blended[0] < 255
    assert 0 < blended[1] < 255
    # Untouched corners still show the opaque red backdrop.
    assert img.frames[1].pixels[1, 1].tolist() == [255, 0, 0, 255]


def test_background_disposal_clears_the_region_before_the_next_frame():
    red_opaque = np.zeros((2, 2, 4), dtype=np.uint8)
    red_opaque[:, :, :] = [255, 0, 0, 255]
    half_green = np.zeros((1, 1, 4), dtype=np.uint8)
    half_green[:, :, :] = [0, 255, 0, 128]
    data = fx.build_apng(
        2, 2, 8, 6,
        [
            {
                "pixels": red_opaque,
                "dispose_op": fx.DISPOSE_BACKGROUND,
                "blend_op": fx.BLEND_SOURCE,
            },
            {
                "pixels": half_green,
                "w": 1, "h": 1, "x": 0, "y": 0,
                "dispose_op": fx.DISPOSE_NONE, "blend_op": fx.BLEND_OVER,
            },
        ],
    )
    img = decode_frames(data)
    # Frame 0's own displayed picture must still be the opaque red it just
    # rendered: disposal describes what the *next* frame sees, not this one.
    # Capturing after disposal instead of before would show this frame
    # already cleared to transparent, which a check on frame 1 alone cannot
    # tell apart from a correct implementation (the canvas fed to frame 1 is
    # the same cleared canvas either way).
    assert img.frames[0].pixels[0, 0].tolist() == [255, 0, 0, 255]
    # Frame 0 disposes to fully transparent before frame 1 renders, so
    # blending the half-alpha green OVER it must reproduce the source
    # exactly (compositing over nothing is the source itself), not the
    # red-tinted blend the NONE-disposal test above asserts.
    assert img.frames[1].pixels[0, 0].tolist() == [0, 255, 0, 128]


def test_previous_disposal_restores_the_pre_frame_canvas():
    red_opaque = np.zeros((2, 2, 4), dtype=np.uint8)
    red_opaque[:, :, :] = [255, 0, 0, 255]
    blue_opaque = np.zeros((1, 1, 4), dtype=np.uint8)
    blue_opaque[:, :, :] = [0, 0, 255, 255]
    half_green = np.zeros((1, 1, 4), dtype=np.uint8)
    half_green[:, :, :] = [0, 255, 0, 128]
    data = fx.build_apng(
        2, 2, 8, 6,
        [
            {"pixels": red_opaque, "dispose_op": fx.DISPOSE_NONE, "blend_op": fx.BLEND_SOURCE},
            {
                "pixels": blue_opaque,
                "w": 1, "h": 1, "x": 0, "y": 0,
                "dispose_op": fx.DISPOSE_PREVIOUS, "blend_op": fx.BLEND_SOURCE,
            },
            {
                "pixels": half_green,
                "w": 1, "h": 1, "x": 0, "y": 0,
                "dispose_op": fx.DISPOSE_NONE, "blend_op": fx.BLEND_OVER,
            },
        ],
    )
    img = decode_frames(data)
    # Frame 1's own displayed picture must still be the opaque blue it just
    # rendered: disposal describes what the *next* frame sees, not this one.
    # A check on frame 2 alone cannot tell "capture before disposal" apart
    # from "capture after", since the canvas frame 2 sees is the same
    # reverted-to-red state either way.
    assert img.frames[1].pixels[0, 0].tolist() == [0, 0, 255, 255]
    # Frame 1 (blue) disposes PREVIOUS: the canvas at (0,0) must revert to
    # frame 0's red before frame 2 renders, so frame 2's half-alpha green
    # OVER must show the same red tint the plain-NONE test above measured,
    # not blue and not transparent.
    px = img.frames[2].pixels[0, 0]
    assert px[0] > 100 and px[2] < 10, px


def test_round_trip_through_encode_and_decode_preserves_frames():
    data = fx.build_apng(
        2, 2, 8, 3,
        [
            {"pixels": np.ones((2, 2), dtype=np.uint8), "delay_num": 100, "delay_den": 1000},
            {
                "pixels": np.array([[0, 1], [1, 1]], dtype=np.uint8),
                "dispose_op": fx.DISPOSE_NONE,
                "blend_op": fx.BLEND_OVER,
                "delay_num": 250,
                "delay_den": 1000,
            },
        ],
        palette=RED_TRANSPARENT_PALETTE,
        trns=RED_TRANSPARENT_TRNS,
        num_plays=3,
    )
    img = decode_frames(data)
    out = encode_frames(img)
    img2 = decode_frames(out)

    assert img2.num_plays == img.num_plays
    assert img2.palette == img.palette
    assert img2.trns == img.trns
    assert [f.delay_ms for f in img2.frames] == [f.delay_ms for f in img.frames]
    for f1, f2 in zip(img.frames, img2.frames):
        assert np.array_equal(f1.pixels, f2.pixels)


def test_grab_and_ancillary_survive_the_still_metadata_path():
    grab_payload = (5).to_bytes(4, "big", signed=True) + (-3).to_bytes(4, "big", signed=True)
    data = fx.build_apng(
        2, 2, 8, 3,
        [{"pixels": np.zeros((2, 2), dtype=np.uint8)}],
        palette=RED_TRANSPARENT_PALETTE,
        trns=RED_TRANSPARENT_TRNS,
        extra_chunks=(("before_plte", "grAb", grab_payload),),
    )
    img = decode_frames(data)
    assert img.grab == (5, -3)
    assert img.palette == RED_TRANSPARENT_PALETTE
    assert img.trns == RED_TRANSPARENT_TRNS


def test_idat_with_no_preceding_fctl_is_rejected():
    """A structurally-broken APNG (IDAT before any fcTL, which a still-PNG
    reader would accept but an animated one cannot compose) is refused
    rather than silently misread."""
    pixels = np.zeros((1, 1), dtype=np.uint8)
    compressed = fx._compress_frame(pixels, 8, 3)
    data = b"".join(
        [
            PNG_SIGNATURE,
            raw_chunk("IHDR", build_ihdr(1, 1, 8, 3)),
            raw_chunk("PLTE", RED_TRANSPARENT_PALETTE),
            fx.actl_chunk(1, 0),
            raw_chunk("IDAT", compressed),
            raw_chunk("IEND", b""),
        ]
    )
    with pytest.raises(PngError, match="no preceding fcTL"):
        decode_frames(data)


def test_missing_actl_is_rejected():
    """A genuine still PNG has neither acTL nor fcTL: decode_frames refuses
    it rather than misreading it as a zero-frame or one-frame animation.
    The IDAT-with-no-preceding-fcTL check fires first here, since a still
    file has no fcTL either, which is itself a legitimate refusal."""
    still = build_png(
        2, 2, 8, 3, np.zeros((2, 2), dtype=np.uint8), palette=RED_TRANSPARENT_PALETTE
    )
    with pytest.raises(PngError):
        decode_frames(still)


def test_fctl_without_an_actl_is_rejected():
    """A spec-non-compliant file that has fcTL/IDAT but genuinely no acTL:
    the explicit "no acTL chunk found" check, distinct from the
    no-preceding-fcTL one above."""
    pixels = np.zeros((1, 1), dtype=np.uint8)
    compressed = fx._compress_frame(pixels, 8, 3)
    data = b"".join(
        [
            PNG_SIGNATURE,
            raw_chunk("IHDR", build_ihdr(1, 1, 8, 3)),
            raw_chunk("PLTE", RED_TRANSPARENT_PALETTE),
            fx.fctl_chunk(0, 1, 1, 0, 0, 100, 1000, 0, 0),
            raw_chunk("IDAT", compressed),
            raw_chunk("IEND", b""),
        ]
    )
    with pytest.raises(PngError, match="acTL"):
        decode_frames(data)


def test_declared_frame_count_mismatch_is_a_warning_not_an_error():
    data = fx.build_apng(
        1, 1, 8, 3,
        [{"pixels": np.zeros((1, 1), dtype=np.uint8)}],
        palette=RED_TRANSPARENT_PALETTE,
        num_plays=0,
    )
    # Corrupt the acTL's num_frames field to declare 5 frames when only one
    # fcTL/IDAT pair actually exists.
    chunks = read_chunks(data)
    corrupted = []
    for chunk in chunks:
        if chunk.type == "acTL":
            _num_frames, num_plays = struct.unpack(">II", chunk.data)
            chunk = Chunk("acTL", struct.pack(">II", 5, num_plays), crc_ok=True)
        corrupted.append(chunk)
    tampered = write_chunks(corrupted)

    img = decode_frames(tampered)
    assert len(img.frames) == 1
    assert any("acTL declares 5 frames" in w for w in img.warnings)


# ---- chunks after the image data ----

_TEXT = b"Comment\x00after the frames"


def _two_frame_apng(position: str) -> bytes:
    return fx.build_apng(
        2, 2, 8, 3,
        [
            {"pixels": np.ones((2, 2), dtype=np.uint8)},
            {"pixels": np.zeros((2, 2), dtype=np.uint8)},
        ],
        palette=RED_TRANSPARENT_PALETTE,
        trns=RED_TRANSPARENT_TRNS,
        extra_chunks=((position, "tEXt", _TEXT),),
    )


def _written_types(data: bytes) -> list[str]:
    return [c.type for c in read_chunks(data)]


def test_text_after_the_last_fdat_is_written_after_it_with_its_own_payload():
    """The animation stand-ins are inserted before the marker in both lists,
    or acTL would consume the tEXt payload when encode pairs them up."""
    img = decode_frames(_two_frame_apng("after_idat"))
    assert img.chunk_order[-2:] == ["IDAT", "tEXt"]
    out = encode_frames(img)
    types = _written_types(out)
    assert types[-2:] == ["tEXt", "IEND"]
    assert types.index("fdAT") < types.index("tEXt")
    texts = [c.data for c in read_chunks(out) if c.type == "tEXt"]
    assert texts == [_TEXT]
    assert [c.data for c in decode_frames(out).ancillary if c.type == "tEXt"] == [_TEXT]


def test_text_between_idat_and_the_next_frame_is_written_after_the_last_frame():
    img = decode_frames(_two_frame_apng("after_first_idat"))
    assert "IDAT" in img.chunk_order
    types = _written_types(encode_frames(img))
    assert types[-2:] == ["tEXt", "IEND"]


def test_text_between_frame_zeros_fctl_and_idat_stays_before_idat():
    img = decode_frames(_two_frame_apng("before_idat"))
    assert "IDAT" not in img.chunk_order
    types = _written_types(encode_frames(img))
    assert types.index("tEXt") < types.index("IDAT")


def test_a_malformed_phys_alone_after_the_frames_leaves_no_marker():
    bad = fx.build_apng(
        2, 2, 8, 3,
        [{"pixels": np.ones((2, 2), dtype=np.uint8)} for _ in range(2)],
        palette=RED_TRANSPARENT_PALETTE,
        extra_chunks=(("after_idat", "pHYs", b"\x00"),),
    )
    img = decode_frames(bad)
    assert any("pHYs chunk dropped" in w for w in img.warnings)
    assert "IDAT" not in img.chunk_order


def test_two_idat_markers_refuse_to_encode_frames():
    img = decode_frames(_two_frame_apng("after_idat"))
    img.chunk_order = [*img.chunk_order, "IDAT"]
    with pytest.raises(PngError, match="more than one IDAT"):
        encode_frames(img)
