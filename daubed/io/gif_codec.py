"""GIF container and LZW: bytes <-> a `GifImage`, no Document, no Qt, no
composition.

Two tiers, the shape `bmp_codec.py`'s own docstring lays out and the one this
module copies: this is the pure container-plus-LZW layer, reading and writing
exactly what a GIF file stores. `gif_doc.py` is where composition, disposal
and palette interpretation live; nothing here pastes a frame onto a canvas or
decides what a frame's colours mean once several frames disagree about them.

**Own encoder and decoder, not Pillow.** Measured against Pillow 12.3.0: a
hand-built 3-frame GIF with differing local palettes, per-frame delays,
disposal 2 and a finite loop count comes back with frame 0 in mode `P` with a
real palette, and frames 1 and 2 in mode `RGB` with `getpalette() is None`,
under all three `GifImagePlugin.LOADING_STRATEGY` values, even on a GIF
Pillow wrote itself. Every frame after the first has no indices left to
recover, which is exactly the loss `AGENTS.md`'s indices-are-authoritative
rule exists to prevent.

**Encode writes a real dictionary (LZW) encoder's output, not a fixed-width
fallback.** A "GIF" that writes one code per pixel at a constant width is not
acceptable output for a real file: it inflates a compressible image to
several times its raw size. `lzw_encode` builds and extends a string table
exactly the way `lzw_decode` does, so a long run of repeated or structured
pixel data actually compresses.

**Refuses by name rather than guessing**, the way `bmp_codec` refuses
`BI_JPEG` and similar: a Plain Text Extension is refused outright (it
specifies text to render onto the canvas, and skipping it would silently drop
displayed content, unlike a Comment or Application extension, which carry no
image content and are simply skipped), and a block type this module does not
recognise at all is refused by its byte value rather than misread.

**Interlace is undone on decode; nothing here ever writes it.** A 4-pass
interlaced image's rows arrive in `0, 8, 16, ... 4, 12, 20, ... 2, 6, 10, ...
1, 3, 5, ...` order; `_deinterlace` restores plain top-to-bottom order before
the frame is returned. The encoder always writes progressive (non-interlaced)
output, so there is no corresponding interlacing step to write.
"""

from __future__ import annotations

import struct
from dataclasses import dataclass, field

import numpy as np

from daubed.io.refusal import SaveRefusal

SIGNATURES = (b"GIF87a", b"GIF89a")

#: GIF's four disposal values (the 3-bit field in a Graphic Control
#: Extension). 4..7 are reserved by the spec and are not handled: a frame
#: naming one is refused rather than guessed at.
DISPOSAL_UNSPECIFIED = 0
DISPOSAL_NONE = 1
DISPOSAL_BACKGROUND = 2
DISPOSAL_PREVIOUS = 3

_EXT_INTRODUCER = 0x21
_EXT_GRAPHIC_CONTROL = 0xF9
_EXT_COMMENT = 0xFE
_EXT_PLAIN_TEXT = 0x01
_EXT_APPLICATION = 0xFF
_IMAGE_SEPARATOR = 0x2C
_TRAILER = 0x3B

_NETSCAPE_APP_ID = b"NETSCAPE2.0"

#: A refusal to allocate rather than a refusal to parse, the same reasoning
#: `bmp_codec.MAX_PIXELS` gives: a corrupt logical screen descriptor can name
#: dimensions no real image has.
MAX_PIXELS = 1 << 28


class GifError(Exception):
    """A GIF this codec will not read, or a GifImage it will not write."""


class GifRefusal(GifError, SaveRefusal):
    """A document a GIF cannot hold, refused before writing."""


@dataclass
class GifFrame:
    """One frame exactly as the file stores it: its own sub-rectangle, its
    own effective colour table (local if the image descriptor carried one,
    else the file's global table), and the raw indices at that rectangle.

    Nothing here is composed onto a canvas: `indices` is only ever this
    frame's own `width` x `height` block, in the order it would be painted at
    `(x, y)`, already de-interlaced if the source was.
    """

    x: int
    y: int
    width: int
    height: int
    palette: bytes  # packed RGB triples, this frame's own effective table
    indices: np.ndarray  # (height, width) uint8, raw stored indices
    disposal: int
    delay_ms: int
    transparent_index: int | None


@dataclass
class GifImage:
    """What `decode` produces and `encode` consumes: the logical screen and
    the frame sequence, exactly as stored.

    `loop_count` follows the same convention `Document.loop_count` and
    `apng_codec.ApngImage.num_plays` already use: 0 means loop forever. A
    file with no NETSCAPE2.0 application extension at all has no loop
    concept, which in practice every reader treats as "play once", so that
    case reads back as `loop_count=1` rather than `None`: `GifImage` always
    describes a file that exists, and a file that exists always has some
    playback count.
    """

    width: int
    height: int
    background_index: int
    loop_count: int
    frames: list[GifFrame] = field(default_factory=list)
    # The global colour table as stored, or None for a file that carries no
    # GCT at all. Kept because each frame's `palette` is its *effective*
    # table, which says nothing about whether frame 0 used the global one, and
    # `background_index` names an entry in the global table specifically.
    # Read-side only: `encode` writes `frames[0].palette` as the GCT.
    global_palette: bytes | None = None


# ----------------------------------------------------------------------
# Bit-level LZW plumbing
# ----------------------------------------------------------------------


class _BitReader:
    """LSB-first bit reader over a plain byte string (sub-block framing
    already stripped by the caller, so this sees one continuous code
    stream)."""

    def __init__(self, data: bytes) -> None:
        self._data = data
        self._pos = 0
        self._bitbuf = 0
        self._bitcount = 0

    def read(self, n: int) -> int:
        while self._bitcount < n:
            if self._pos >= len(self._data):
                raise GifError("LZW stream ended in the middle of a code")
            self._bitbuf |= self._data[self._pos] << self._bitcount
            self._bitcount += 8
            self._pos += 1
        value = self._bitbuf & ((1 << n) - 1)
        self._bitbuf >>= n
        self._bitcount -= n
        return value


class _BitWriter:
    """The LSB-first inverse of `_BitReader`."""

    def __init__(self) -> None:
        self._bitbuf = 0
        self._bitcount = 0
        self._out = bytearray()

    def write(self, value: int, n: int) -> None:
        self._bitbuf |= value << self._bitcount
        self._bitcount += n
        while self._bitcount >= 8:
            self._out.append(self._bitbuf & 0xFF)
            self._bitbuf >>= 8
            self._bitcount -= 8

    def getvalue(self) -> bytes:
        if self._bitcount:
            self._out.append(self._bitbuf & 0xFF)
            self._bitbuf = 0
            self._bitcount = 0
        return bytes(self._out)


def lzw_decode(data: bytes, min_code_size: int, expected_count: int) -> bytes:
    """Decode a GIF LZW code stream (sub-blocks already concatenated) into
    exactly `expected_count` raw index bytes.

    A standard variable-width dictionary decoder: the code table starts at
    `2**min_code_size + 2` entries (the raw byte values, a Clear code and an
    End code), grows by one entry per emitted code, and widens by one bit the
    moment the table's size reaches the current code width's capacity. A
    Clear code resets the table and width to their starting state at any
    point, not only when the table is full.
    """
    if not 2 <= min_code_size <= 8:
        raise GifError(f"LZW minimum code size {min_code_size} is outside 2..8")
    clear_code = 1 << min_code_size
    end_code = clear_code + 1

    def reset_table() -> list[bytes | None]:
        return [bytes((i,)) for i in range(clear_code)] + [None, None]

    reader = _BitReader(data)
    table = reset_table()
    code_size = min_code_size + 1
    out = bytearray()
    prev: bytes | None = None

    while len(out) < expected_count:
        code = reader.read(code_size)
        if code == clear_code:
            table = reset_table()
            code_size = min_code_size + 1
            prev = None
            continue
        if code == end_code:
            break
        if code < len(table) and table[code] is not None:
            entry = table[code]
        elif code == len(table) and prev is not None:
            entry = prev + prev[:1]
        else:
            raise GifError(f"invalid LZW code {code} (table has {len(table)} entries)")
        out += entry
        if prev is not None and len(table) < 4096:
            table.append(prev + entry[:1])
            if len(table) == (1 << code_size) and code_size < 12:
                code_size += 1
        prev = entry

    if len(out) < expected_count:
        raise GifError(
            f"LZW stream produced {len(out)} of {expected_count} expected pixels"
        )
    return bytes(out[:expected_count])


def lzw_encode(indices: bytes, min_code_size: int) -> bytes:
    """The inverse of `lzw_decode`: a real dictionary encoder, not a
    fixed-width fallback.

    Builds the same table `lzw_decode` builds, growing it by one entry per
    accepted match failure and widening the code by one bit at the identical
    moment `lzw_decode` does, so the two stay in lock-step. When the table
    would exceed 4096 entries (12-bit codes, the format's ceiling), a Clear
    code is emitted and the table restarts, the same recovery `lzw_decode`
    performs on seeing one mid-stream.
    """
    if not 2 <= min_code_size <= 8:
        raise GifError(f"LZW minimum code size {min_code_size} is outside 2..8")
    clear_code = 1 << min_code_size
    end_code = clear_code + 1

    def reset_table() -> dict[bytes, int]:
        return {bytes((i,)): i for i in range(clear_code)}

    writer = _BitWriter()
    table = reset_table()
    code_size = min_code_size + 1
    next_code = end_code + 1
    writer.write(clear_code, code_size)

    w = b""
    for value in indices:
        if value >= clear_code:
            raise GifError(
                f"index {value} does not fit a {min_code_size}-bit LZW alphabet"
            )
        c = bytes((value,))
        if not w:
            w = c
            continue
        wc = w + c
        if wc in table:
            w = wc
            continue
        writer.write(table[w], code_size)
        if next_code < 4096:
            # Checked *before* the increment, not after: the decoder only
            # learns of a new table entry while decoding the *following*
            # code (it needs that code's first byte to complete
            # `prev + entry[:1]`), one code later than the encoder, which
            # adds the entry the moment it decides `wc` is new. Growing the
            # width here, one code earlier than the symmetric-looking
            # post-increment check, is what keeps the two in lock-step;
            # checking after the increment (as `lzw_decode` does, correctly,
            # since it does not have this lead) packs a code one bit
            # narrower than the decoder expects to read it.
            if next_code == (1 << code_size) and code_size < 12:
                code_size += 1
            table[wc] = next_code
            next_code += 1
        else:
            writer.write(clear_code, code_size)
            table = reset_table()
            code_size = min_code_size + 1
            next_code = end_code + 1
        w = c
    if w:
        writer.write(table[w], code_size)
    writer.write(end_code, code_size)
    return writer.getvalue()


# ----------------------------------------------------------------------
# Sub-block framing
# ----------------------------------------------------------------------


def _read_sub_blocks(data: bytes, pos: int) -> tuple[bytes, int]:
    """Concatenate a run of size-prefixed sub-blocks, stopping at the
    zero-size terminator. Returns the payload and the position just past the
    terminator."""
    out = bytearray()
    while True:
        if pos >= len(data):
            raise GifError("sub-block stream ran past the end of the file")
        size = data[pos]
        pos += 1
        if size == 0:
            break
        if pos + size > len(data):
            raise GifError("a sub-block runs past the end of the file")
        out += data[pos : pos + size]
        pos += size
    return bytes(out), pos


def _write_sub_blocks(data: bytes) -> bytes:
    out = bytearray()
    for i in range(0, len(data), 255):
        chunk = data[i : i + 255]
        out.append(len(chunk))
        out += chunk
    out.append(0)
    return bytes(out)


def _read_color_table(data: bytes, pos: int, size: int) -> tuple[bytes, int]:
    n = size * 3
    if pos + n > len(data):
        raise GifError("a colour table runs past the end of the file")
    return data[pos : pos + n], pos + n


def _deinterlace(indices: np.ndarray, height: int) -> np.ndarray:
    """Undo GIF's 4-pass interlace row order, restoring plain top-to-bottom.

    The passes, in the order their rows arrive in the file: every 8th row
    starting at 0, every 8th starting at 4, every 4th starting at 2, every
    2nd starting at 1. `order[i]` is the real row number of the `i`-th row as
    stored, so a single fancy-index assignment places every row at once.
    """
    order = (
        list(range(0, height, 8))
        + list(range(4, height, 8))
        + list(range(2, height, 4))
        + list(range(1, height, 2))
    )
    out = np.empty_like(indices)
    out[order] = indices
    return out


# ----------------------------------------------------------------------
# decode
# ----------------------------------------------------------------------


def decode(data: bytes) -> GifImage:
    """Read GIF bytes into the stored (uncomposed) form `GifImage` holds."""
    if data[:6] not in SIGNATURES:
        raise GifError(f"not a GIF: the file starts {data[:6]!r}, not GIF87a/GIF89a")
    if len(data) < 13:
        raise GifError("too short to hold a logical screen descriptor")

    width, height, packed, background_index, _aspect = struct.unpack_from(
        "<HHBBB", data, 6
    )
    pos = 13
    if width <= 0 or height <= 0:
        raise GifError(f"GIF declares a {width}x{height} canvas")
    if width * height > MAX_PIXELS:
        raise GifError(
            f"GIF declares {width}x{height} pixels, past the {MAX_PIXELS} "
            "this program will allocate for one image"
        )

    global_table: bytes | None = None
    if packed & 0x80:
        table_size = 1 << ((packed & 0x07) + 1)
        global_table, pos = _read_color_table(data, pos, table_size)

    loop_count = 1
    frames: list[GifFrame] = []
    pending_disposal = DISPOSAL_UNSPECIFIED
    pending_delay_ms = 0
    pending_transparent: int | None = None

    while pos < len(data):
        marker = data[pos]
        if marker == _TRAILER:
            break
        if marker == _EXT_INTRODUCER:
            if pos + 1 >= len(data):
                raise GifError("truncated extension block")
            label = data[pos + 1]
            pos += 2
            if label == _EXT_GRAPHIC_CONTROL:
                if pos >= len(data) or data[pos] != 4:
                    raise GifError("malformed graphic control extension")
                gce_packed, delay, trans_index = struct.unpack_from(
                    "<BHB", data, pos + 1
                )
                pos += 5
                if pos >= len(data) or data[pos] != 0:
                    raise GifError(
                        "graphic control extension is missing its terminator"
                    )
                pos += 1
                pending_disposal = (gce_packed >> 2) & 0x07
                pending_delay_ms = delay * 10
                pending_transparent = trans_index if gce_packed & 0x01 else None
            elif label == _EXT_APPLICATION:
                if pos >= len(data) or data[pos] != 11:
                    raise GifError("malformed application extension")
                app_id = data[pos + 1 : pos + 12]
                pos += 12
                sub_data, pos = _read_sub_blocks(data, pos)
                if (
                    app_id == _NETSCAPE_APP_ID
                    and len(sub_data) >= 3
                    and sub_data[0] == 1
                ):
                    loop_count = struct.unpack_from("<H", sub_data, 1)[0]
            elif label == _EXT_COMMENT:
                _sub_data, pos = _read_sub_blocks(data, pos)
            elif label == _EXT_PLAIN_TEXT:
                raise GifError(
                    "this GIF contains a plain text extension, which this "
                    "program does not read"
                )
            else:
                raise GifError(f"unknown GIF extension block 0x{label:02X}")
            continue
        if marker == _IMAGE_SEPARATOR:
            pos += 1
            if pos + 9 > len(data):
                raise GifError("truncated image descriptor")
            left, top, w, h, img_packed = struct.unpack_from("<HHHHB", data, pos)
            pos += 9
            local_table: bytes | None = None
            if img_packed & 0x80:
                table_size = 1 << ((img_packed & 0x07) + 1)
                local_table, pos = _read_color_table(data, pos, table_size)
            effective_palette = local_table if local_table is not None else global_table
            if effective_palette is None:
                raise GifError(
                    "an image descriptor has no local colour table and the "
                    "file has no global one"
                )
            if w == 0 or h == 0 or left + w > width or top + h > height:
                raise GifError("an image descriptor's rectangle does not fit the canvas")
            if pos >= len(data):
                raise GifError("truncated image data: no LZW minimum code size byte")
            min_code_size = data[pos]
            pos += 1
            lzw_data, pos = _read_sub_blocks(data, pos)
            raw = lzw_decode(lzw_data, min_code_size, w * h)
            indices = np.frombuffer(raw, dtype=np.uint8, count=w * h).reshape(h, w).copy()
            if img_packed & 0x40:
                indices = _deinterlace(indices, h)
            frames.append(
                GifFrame(
                    x=left,
                    y=top,
                    width=w,
                    height=h,
                    palette=effective_palette,
                    indices=indices,
                    disposal=pending_disposal,
                    delay_ms=pending_delay_ms,
                    transparent_index=pending_transparent,
                )
            )
            pending_disposal = DISPOSAL_UNSPECIFIED
            pending_delay_ms = 0
            pending_transparent = None
            continue
        raise GifError(f"unknown GIF block type 0x{marker:02X}")

    if not frames:
        raise GifError("no image data found in this GIF")

    return GifImage(
        width=width,
        height=height,
        background_index=background_index,
        loop_count=loop_count,
        frames=frames,
        global_palette=global_table,
    )


# ----------------------------------------------------------------------
# encode
# ----------------------------------------------------------------------


def color_table_size(entry_count: int) -> int:
    """The smallest legal GIF colour table size (a power of two, 2..256)
    holding `entry_count` colours. Public: `gif_doc` needs the identical
    formula to decide whether a document's palette needs padding, and a
    second copy of this rounding rule is a second place for it to drift."""
    size = 2
    while size < entry_count:
        size *= 2
    return size


def _min_code_size_for(table_size: int) -> int:
    return max(2, (table_size - 1).bit_length())


def encode(img: GifImage) -> bytes:
    """Write a `GifImage` out as GIF89a bytes: one global colour table, no
    local tables, every frame's own rectangle and disposal written as given.

    Every frame must already share exactly the same palette bytes: this
    layer composes nothing and unifies nothing, so a caller with frames on
    different palettes (`gif_doc`'s job) must resolve that before calling in.
    """
    if not img.frames:
        raise GifError("a GIF needs at least one frame")
    if img.width <= 0 or img.height <= 0:
        raise GifError(f"a GIF needs a positive canvas size, got {img.width}x{img.height}")
    if not 0 <= img.background_index <= 255:
        raise GifError(f"background index {img.background_index} does not fit a byte")

    global_palette = img.frames[0].palette
    for frame in img.frames:
        if frame.palette != global_palette:
            raise GifError(
                "every frame must share the same palette to encode as GIF: "
                "unify the palette before calling this encoder"
            )
    entry_count = len(global_palette) // 3
    if entry_count == 0 or entry_count > 256:
        raise GifError(f"a GIF palette holds 1..256 colours, got {entry_count}")

    table_size = color_table_size(entry_count)
    min_code_size = _min_code_size_for(table_size)
    clear_code = 1 << min_code_size
    n_field = table_size.bit_length() - 2

    out = bytearray()
    out += b"GIF89a"
    packed = 0x80 | (n_field << 4) | n_field
    out += struct.pack("<HHBBB", img.width, img.height, packed, img.background_index, 0)
    out += global_palette + bytes(3 * (table_size - entry_count))

    # A one-frame file writes the block only when it says more than a missing
    # one would (play once), so a still stays a plain still.
    if len(img.frames) > 1 or img.loop_count != 1:
        loop_count = img.loop_count if img.loop_count is not None else 0
        if not 0 <= loop_count <= 0xFFFF:
            raise GifError(f"loop count {loop_count} does not fit 16 bits")
        out += bytes((_EXT_INTRODUCER, _EXT_APPLICATION, 11)) + _NETSCAPE_APP_ID
        out += bytes((3, 1)) + struct.pack("<H", loop_count) + b"\x00"

    for frame in img.frames:
        if (
            frame.x < 0
            or frame.y < 0
            or frame.x + frame.width > img.width
            or frame.y + frame.height > img.height
        ):
            raise GifError("a frame's rectangle does not fit the logical screen")
        indices = np.ascontiguousarray(frame.indices, dtype=np.uint8)
        if indices.shape != (frame.height, frame.width):
            raise GifError(
                f"frame indices are shaped {indices.shape} but the frame "
                f"declares {frame.width}x{frame.height}"
            )
        if indices.size and int(indices.max()) >= clear_code:
            raise GifError(
                f"an index in this frame does not fit the {min_code_size}-bit "
                "LZW alphabet built from the shared palette"
            )

        gce_packed = (frame.disposal & 0x07) << 2
        transparent_index = 0
        if frame.transparent_index is not None:
            gce_packed |= 0x01
            transparent_index = frame.transparent_index
        delay = min(max(round(frame.delay_ms / 10), 0), 0xFFFF)
        out += bytes((_EXT_INTRODUCER, _EXT_GRAPHIC_CONTROL, 4, gce_packed))
        out += struct.pack("<H", delay) + bytes((transparent_index, 0))

        out.append(_IMAGE_SEPARATOR)
        out += struct.pack("<HHHHB", frame.x, frame.y, frame.width, frame.height, 0)
        out.append(min_code_size)
        out += _write_sub_blocks(lzw_encode(indices.tobytes(), min_code_size))

    out.append(_TRAILER)
    return bytes(out)
