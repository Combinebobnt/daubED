"""The WebP RIFF container, read and written directly rather than through Pillow.

**Why the container is ours when the pixels are not.** Pillow (with its
bundled libwebp) decodes an animated WebP correctly, composing every frame to
a full canvas with blend and disposal already applied, so the read side needs
this module only for one question Pillow cannot answer: whether a file is an
animation at all. A Pillow-written still reports `loop=1`, while a one-frame
animated file reports `n_frames=1` and `is_animated=False`, so the only
reliable discriminator is the animation bit in the file's own `VP8X` header.

**The write side wraps Pillow-encoded still frames in a container built
here**, rather than calling Pillow's own animated writer, for two measured
reasons (Pillow 12.3.0, libwebp 1.6.0):

- Pillow's animated writer merges identical consecutive frames, so frames
  `[A, A, B]` at 10, 20 and 30 ms come back as two frames at 30 and 30 ms.
  Playback matches, but the layer count on reopen does not, and a held frame
  is ordinary in sprite animation.
- It never passes `exact` to libwebp's animation encoder, so colour under
  alpha 0 is zeroed even with `lossless=True, exact=True`, where the still
  writer keeps it.

Each frame is therefore encoded as a still (so `exact` holds), and its
`ALPH`/`VP8 `/`VP8L` chunks are carried into an `ANMF` here, one complete
frame per layer. That is larger on disk than libwebp's own cropped output
and correct by construction, the same trade the APNG writer makes.

**Every frame is written full-canvas, no-blend, dispose-to-background.**
ImageMagick 6.9.11 (its own libwebp 1.2.4) ignores the no-blend flag and
composites each frame over the previous one; disposing to background clears
that previous frame first, which makes it agree with Pillow exactly on frames
with transparency, where dispose-none leaves its later frames wrong.

**The `ANIM` background colour is written as transparent black** and read by
neither decoder: both show a disposed area as alpha 0 whatever it is set to.

Qt-free, like the rest of `io/`.
"""

from __future__ import annotations

import io
import struct
from collections.abc import Iterator

import numpy as np

#: The `VP8X` flags byte's animation, alpha and ICC profile bits.
VP8X_ANIMATION = 0x02
VP8X_ALPHA = 0x10
VP8X_ICC = 0x20

#: An `ANMF` frame's flags byte: bit 1 set is "do not blend", bit 0 set is
#: "dispose to background".
ANMF_NO_BLEND = 0x02
ANMF_DISPOSE_BACKGROUND = 0x01

#: The format's own field widths: an `ANMF` duration is 24 bits and the
#: `ANIM` loop count 16 bits (0 meaning forever). The largest side a VP8 or
#: VP8L bitstream can hold is 14 bits.
MAX_DURATION_MS = 0xFFFFFF
MAX_LOOP_COUNT = 0xFFFF
MAX_SIDE = 16383

#: The chunks one still frame's bitstream may consist of. A `VP8X` header
#: also appears on a lossy frame with alpha; it describes the still file, not
#: the frame, so it is dropped.
_FRAME_CHUNKS = frozenset({b"ALPH", b"VP8 ", b"VP8L"})
_STILL_HEADER = b"VP8X"


class WebpError(ValueError):
    """A file that is not a well-formed WebP RIFF container."""


def chunks(data: bytes) -> Iterator[tuple[bytes, bytes]]:
    """Every top-level chunk of a WebP file, as `(fourcc, payload)` in file
    order. Raises `WebpError` for anything that is not a `RIFF`/`WEBP`
    container, or whose chunk runs past the end of the data.

    A generator, so a caller that only wants the first chunk never walks (or
    fails on) the rest.
    """
    if len(data) < 12 or data[:4] != b"RIFF" or data[8:12] != b"WEBP":
        raise WebpError("not a WebP file (no RIFF/WEBP header)")
    end = min(len(data), 8 + struct.unpack_from("<I", data, 4)[0])
    pos = 12
    while pos < end:
        if pos + 8 > end:
            raise WebpError("truncated WebP file: a chunk header runs past the end")
        fourcc = data[pos : pos + 4]
        size = struct.unpack_from("<I", data, pos + 4)[0]
        start = pos + 8
        if start + size > end:
            raise WebpError(
                f"truncated WebP file: its {fourcc.decode('latin-1')!r} chunk "
                "runs past the end"
            )
        yield fourcc, data[start : start + size]
        # Chunks are padded to an even length; the pad byte is not in `size`.
        pos = start + size + (size & 1)


def is_animated(data: bytes) -> bool:
    """Whether `data` is an animated WebP, by its `VP8X` animation flag.

    Only an extended-format file (first chunk `VP8X`) can be animated, so a
    simple-format still answers from its first chunk alone.
    """
    for fourcc, payload in chunks(data):
        if fourcc != b"VP8X":
            return False
        if len(payload) < 1:
            raise WebpError("truncated WebP file: its VP8X header is empty")
        return bool(payload[0] & VP8X_ANIMATION)
    raise WebpError("not a WebP file (no image chunk)")


def icc_profile(data: bytes) -> bytes | None:
    """The file's `ICCP` chunk payload, or None. Only an extended-format file
    (first chunk `VP8X`) can carry one, and it sits before the image data."""
    for fourcc, payload in chunks(data):
        if fourcc == b"ICCP":
            return payload
        if fourcc in (b"ANIM", b"ANMF", b"VP8 ", b"VP8L", b"ALPH"):
            return None
    return None


def _chunk(fourcc: bytes, payload: bytes) -> bytes:
    pad = b"\x00" if len(payload) & 1 else b""
    return fourcc + struct.pack("<I", len(payload)) + payload + pad


def _u24(value: int) -> bytes:
    return value.to_bytes(3, "little")


def encode_frame(rgba: np.ndarray, lossless: bool, quality: int) -> bytes:
    """One frame's bitstream chunks (`ALPH` and `VP8 `, or `VP8L`), ready to
    sit inside an `ANMF`, encoded by Pillow as a still. Raises `WebpError`
    if Pillow's still carries any other chunk, since dropping one silently
    could lose something the frame needs."""
    from PIL import Image

    out = io.BytesIO()
    img = Image.fromarray(np.ascontiguousarray(rgba), mode="RGBA")
    if lossless:
        img.save(out, format="WEBP", lossless=True, exact=True)
    else:
        img.save(out, format="WEBP", quality=quality)
    kept = []
    for fourcc, payload in chunks(out.getvalue()):
        if fourcc == _STILL_HEADER:
            continue
        if fourcc not in _FRAME_CHUNKS:
            raise WebpError(
                f"unexpected {fourcc.decode('latin-1')!r} chunk in an encoded frame"
            )
        kept.append(_chunk(fourcc, payload))
    return b"".join(kept)


def mux(
    width: int,
    height: int,
    frames: list[tuple[bytes, int]],
    loop: int,
    has_alpha: bool,
    icc: bytes | None = None,
) -> bytes:
    """An animated WebP file: `frames` is `(encode_frame output, duration
    ms)` per frame, every one full-canvas at the origin. The caller clamps
    durations and the loop count; an out-of-range one raises `WebpError`
    here rather than wrapping. `icc`, when given, is written as the file's
    `ICCP` chunk, straight after `VP8X` as the format requires."""
    if not frames:
        raise WebpError("an animated WebP needs at least one frame")
    if not (1 <= width <= MAX_SIDE and 1 <= height <= MAX_SIDE):
        raise WebpError(f"{width}x{height} is outside WebP's 1 to {MAX_SIDE} range")
    if not 0 <= loop <= MAX_LOOP_COUNT:
        raise WebpError(f"loop count {loop} does not fit 16 bits")
    flags = VP8X_ANIMATION | (VP8X_ALPHA if has_alpha else 0)
    if icc:
        flags |= VP8X_ICC
    body = [
        _chunk(b"VP8X", bytes((flags, 0, 0, 0)) + _u24(width - 1) + _u24(height - 1)),
    ]
    if icc:
        body.append(_chunk(b"ICCP", icc))
    body.append(_chunk(b"ANIM", bytes(4) + struct.pack("<H", loop)))
    frame_flags = ANMF_NO_BLEND | ANMF_DISPOSE_BACKGROUND
    for bitstream, duration in frames:
        if not 0 <= duration <= MAX_DURATION_MS:
            raise WebpError(f"frame duration {duration} ms does not fit 24 bits")
        header = (
            _u24(0) + _u24(0) + _u24(width - 1) + _u24(height - 1)
            + _u24(duration) + bytes((frame_flags,))
        )
        body.append(_chunk(b"ANMF", header + bitstream))
    riff_body = b"WEBP" + b"".join(body)
    return b"RIFF" + struct.pack("<I", len(riff_body)) + riff_body
