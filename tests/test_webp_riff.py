"""The WebP RIFF container: walking it, and telling an animation from a still."""

from __future__ import annotations

import numpy as np
import pytest

from daubed.io import webp_riff
from tests import webp_fixtures as wf


def _pixels() -> np.ndarray:
    pixels = np.zeros((3, 4, 4), np.uint8)
    pixels[..., 0] = 200
    pixels[..., 3] = 255
    pixels[0, 0, 3] = 40
    return pixels


# ----------------------------------------------------------------------
# chunks()
# ----------------------------------------------------------------------


def test_the_walker_yields_every_top_level_chunk_in_order():
    data = wf.pillow_animation(wf.three_changing_frames(), [10, 20, 30], loop=0)
    assert [fourcc for fourcc, _ in webp_riff.chunks(data)] == [
        b"VP8X", b"ANIM", b"ANMF", b"ANMF", b"ANMF",
    ]


def test_the_walker_steps_over_an_odd_chunks_pad_byte():
    data = wf.riff(
        b"ABCD\x03\x00\x00\x00xyz\x00",
        b"EFGH\x02\x00\x00\x00pq",
    )
    assert list(webp_riff.chunks(data)) == [(b"ABCD", b"xyz"), (b"EFGH", b"pq")]


@pytest.mark.parametrize(
    "data",
    [b"", b"RIFF\x04\x00\x00\x00WEBP"[:10], b"RIFF\x04\x00\x00\x00WAVE", b"GIF89a" + bytes(20)],
)
def test_anything_but_a_riff_webp_header_is_refused(data):
    with pytest.raises(webp_riff.WebpError):
        list(webp_riff.chunks(data))


def test_a_chunk_running_past_the_end_is_refused_as_truncated():
    whole = wf.pillow_still(_pixels())
    with pytest.raises(webp_riff.WebpError, match="truncated"):
        list(webp_riff.chunks(whole[:-5]))


# ----------------------------------------------------------------------
# is_animated(): the header's flag, not Pillow's frame count
# ----------------------------------------------------------------------


def test_a_pillow_still_is_not_animated():
    assert webp_riff.is_animated(wf.pillow_still(_pixels())) is False


def test_a_multi_frame_file_is_animated():
    data = wf.pillow_animation(wf.three_changing_frames(), [10, 20, 30], loop=0)
    assert webp_riff.is_animated(data) is True


def test_a_one_frame_animated_file_is_animated():
    """The case Pillow cannot answer: it reports `is_animated=False` here."""
    assert webp_riff.is_animated(wf.one_frame_animation(_pixels(), 70, 2)) is True


def test_is_animated_refuses_a_non_webp_file():
    with pytest.raises(webp_riff.WebpError):
        webp_riff.is_animated(b"\x89PNG\r\n\x1a\n" + bytes(40))


# ----------------------------------------------------------------------
# encode_frame(): a Pillow still, reduced to its bitstream chunks
# ----------------------------------------------------------------------


def _fourccs(frame_chunks: bytes) -> list[bytes]:
    return [fourcc for fourcc, _ in webp_riff.chunks(wf.riff(frame_chunks))]


def test_a_lossless_frame_is_one_vp8l_chunk():
    assert _fourccs(webp_riff.encode_frame(_pixels(), True, 95)) == [b"VP8L"]


def test_a_lossy_frame_with_alpha_keeps_alph_and_drops_the_stills_own_header():
    """Pillow writes a lossy still with alpha as `VP8X`, `ALPH`, `VP8 `; the
    `VP8X` describes that still file, not a frame inside an animation."""
    assert _fourccs(webp_riff.encode_frame(_pixels(), False, 80)) == [b"ALPH", b"VP8 "]


def test_a_lossy_opaque_frame_is_one_vp8_chunk():
    opaque = _pixels()
    opaque[..., 3] = 255
    assert _fourccs(webp_riff.encode_frame(opaque, False, 80)) == [b"VP8 "]


def test_an_unexpected_chunk_in_an_encoded_frame_is_refused(monkeypatch):
    real = webp_riff.chunks

    def with_metadata(data):
        yield from real(data)
        yield b"EXIF", b"xx"

    monkeypatch.setattr(webp_riff, "chunks", with_metadata)
    with pytest.raises(webp_riff.WebpError, match="EXIF"):
        webp_riff.encode_frame(_pixels(), True, 95)


# ----------------------------------------------------------------------
# mux()
# ----------------------------------------------------------------------


def _anmf_headers(data: bytes) -> list[tuple[int, ...]]:
    out = []
    for fourcc, payload in webp_riff.chunks(data):
        if fourcc == b"ANMF":
            fields = [int.from_bytes(payload[o : o + 3], "little") for o in range(0, 15, 3)]
            out.append((*fields, payload[15]))
    return out


def test_mux_writes_the_header_the_loop_and_one_full_canvas_frame_each():
    frame = webp_riff.encode_frame(_pixels(), True, 95)
    data = webp_riff.mux(4, 3, [(frame, 10), (frame, 16777215)], loop=65535, has_alpha=True)

    listed = list(webp_riff.chunks(data))
    assert [fourcc for fourcc, _ in listed] == [b"VP8X", b"ANIM", b"ANMF", b"ANMF"]
    vp8x = listed[0][1]
    assert vp8x[0] == webp_riff.VP8X_ANIMATION | webp_riff.VP8X_ALPHA
    assert int.from_bytes(vp8x[4:7], "little") == 3
    assert int.from_bytes(vp8x[7:10], "little") == 2
    assert listed[1][1] == bytes(4) + (65535).to_bytes(2, "little")
    # x/2, y/2, width-1, height-1, duration, flags
    assert _anmf_headers(data) == [(0, 0, 3, 2, 10, 0x03), (0, 0, 3, 2, 16777215, 0x03)]
    assert webp_riff.is_animated(data)


def test_mux_leaves_the_alpha_flag_off_when_no_frame_has_alpha():
    frame = webp_riff.encode_frame(_pixels(), True, 95)
    data = webp_riff.mux(4, 3, [(frame, 10)], loop=0, has_alpha=False)
    assert next(webp_riff.chunks(data))[1][0] == webp_riff.VP8X_ANIMATION


@pytest.mark.parametrize(
    "kwargs",
    [
        {"frames": []},
        {"loop": 65536},
        {"loop": -1},
        {"duration": 16777216},
        {"width": 16384},
    ],
)
def test_mux_refuses_what_its_fields_cannot_hold_rather_than_wrapping(kwargs):
    frame = webp_riff.encode_frame(_pixels(), True, 95)
    frames = kwargs.get("frames", [(frame, kwargs.get("duration", 10))])
    with pytest.raises(webp_riff.WebpError):
        webp_riff.mux(kwargs.get("width", 4), 3, frames, kwargs.get("loop", 0), True)
