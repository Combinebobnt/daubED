"""Pixel-level PNG encode/decode built on png_chunks, preserving bit depth and
PLTE/tRNS exactly.

Owns the decoder/encoder for colour types 0/2/3/4/6 at bit depths 1/2/4/8,
non-interlaced, which is the shape of practically every real sprite: 16-bit
and interlaced files are rare there. 16-bit and interlaced input fall back
to Pillow, normalised to 8-bit non-interlaced; PngImage.normalized flags that
so nothing downstream can claim fidelity for it. The document model is 8-bit
only, so 16-bit input can never be re-emitted as 16-bit: a documented lossy
import, not a bug to fix later. The generated corpus covers the fallback with
16-bit and Adam7 files carrying no chunks beyond the colour ones; any other
chunk on such a file is lost, a known loss the corpus holds out.

PLTE/tRNS lengths are preserved metadata, not derived: normalising either to
256 entries would be exactly the kind of helpful rewrite this project exists
to prevent (see AGENTS.md).
"""

from __future__ import annotations

import struct
import zlib
from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np

from daubed.core.color_profile import COLOR_CHUNK_TYPES
from daubed.core.resolution import Resolution
from daubed.io.ext_chunks import PHYS_CHUNK_TYPE, parse_grab, parse_phys
from daubed.io.png_chunks import (
    Chunk,
    PngError,
    UnsupportedPngError,
    read_chunks,
    write_chunks,
)

CHANNELS_BY_COLOR_TYPE = {0: 1, 2: 3, 3: 1, 4: 2, 6: 4}

#: A `chunk_order` entry marking where the image data sat. Never an ancillary
#: name, since decode routes IDAT apart, and never the last entry.
IDAT_MARKER = "IDAT"
_WRITER_SLOTS = ("PLTE", "tRNS")


def record_chunk_position(order: list[str], chunk_type: str, *, after_image: bool) -> None:
    """Append `chunk_type` to `order`, opening the IDAT marker before the first
    chunk read after the image data.

    PLTE and tRNS read after the image data (a malformed file) are recorded
    ahead of the marker instead: PLTE is critical and libpng refuses one after
    IDAT, so keeping that position would write a file other programs reject.
    """
    if after_image and chunk_type in _WRITER_SLOTS:
        if IDAT_MARKER in order:
            order.insert(order.index(IDAT_MARKER), chunk_type)
        else:
            order.append(chunk_type)
        return
    if after_image and IDAT_MARKER not in order:
        order.append(IDAT_MARKER)
    order.append(chunk_type)


def idat_index(order: Sequence[object]) -> int:
    """Where the image data goes in `order`: the marker's index, else the end."""
    return order.index(IDAT_MARKER) if IDAT_MARKER in order else len(order)


def drop_trailing_idat_marker(order: list[str]) -> None:
    """Remove a marker with nothing after it, which means the same as no marker."""
    if order and order[-1] == IDAT_MARKER:
        order.pop()

# Budget for a band's input samples. Keep at least one whole row for wide images.
_FILTER_BAND_BYTES = 128 * 1024
# zlib's own default: measured about 5x faster than 9 on small sprites for 3% more bytes.
ZLIB_LEVEL = 6
_SIGNED_BYTE_ABS = np.asarray([min(i, 256 - i) for i in range(256)], dtype=np.uint8)


@dataclass
class PngImage:
    """The full contract this codec hands to (eventual) png_doc.py: every
    field here matters for fidelity, so none of them is safe to drop.
    """

    width: int
    height: int
    bit_depth: int
    color_type: int
    pixels: np.ndarray  # (h,w) uint8 indices/grayscale, or (h,w,channels) uint8
    palette: bytes | None  # verbatim PLTE payload, ORIGINAL length
    trns: bytes | None  # verbatim tRNS payload, ORIGINAL length
    ancillary: list[Chunk]  # every non-PLTE/tRNS chunk, verbatim, original order
    chunk_order: list[str]  # full non-IDAT type sequence (incl. PLTE/tRNS), in
    # original position: the "slot marker" that lets encode() reconstruct
    # the original interleaving without guessing where PLTE/tRNS/ancillary go.
    # An "IDAT" entry marks where the image data sat, present only when an
    # ancillary chunk followed it; with none, IDAT is written after the list.
    grab: tuple[int, int] | None = None  # parsed convenience view; the source
    # of truth for re-encoding is still the verbatim grAb Chunk in ancillary
    phys: Resolution | None = None  # same arrangement as grab: a parsed view
    # over the verbatim pHYs Chunk, which stays the one that holds its slot
    normalized: bool = False  # True only via the Pillow fallback path
    warnings: list[str] = field(default_factory=list)  # formatted FROM
    # Chunk.crc_ok + normalisation notices; not an independent source of truth


def _bpp_bytes(channels: int, bit_depth: int) -> int:
    """Bytes-per-pixel used for filter distance (the 'a'/'c' predictor terms),
    always at least 1, per the PNG spec."""
    bits = channels * bit_depth
    return max(1, (bits + 7) // 8)


def _stride_bytes(width: int, channels: int, bit_depth: int) -> int:
    return (width * channels * bit_depth + 7) // 8


def _paeth_predictor(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> np.ndarray:
    """a, b, c as signed arrays of already-known byte values (0..255); returns
    the predictor, which is always exactly one of a, b, or c. Ties break in
    the order a, then b, then c, per the PNG spec."""
    p = a + b - c
    pa = np.abs(p - a)
    pb = np.abs(p - b)
    pc = np.abs(p - c)
    return np.where((pa <= pb) & (pa <= pc), a, np.where(pb <= pc, b, c))


#: Rows per wavefront band. Scratch is (band + width) x (band + 1) x bpp
#: bytes, about 25 MB for a 5000-wide RGBA image; 2048 rows ran 8% faster
#: for twice that.
_UNFILTER_BAND_ROWS = 1024

#: A band takes the wavefront only when its Average/Paeth bytes reach this
#: many per diagonal step, since each step costs a few microseconds of numpy
#: overhead whatever its length. 64 puts the break-even near 32x32 pixels.
_WAVEFRONT_MIN_BYTES_PER_STEP = 64


def _unfilter_scanlines(
    raw: bytes,
    height: int,
    stride: int,
    bpp: int,
    *,
    band_rows: int | None = None,
    min_bytes_per_step: int | None = None,
) -> np.ndarray:
    """Reverse PNG scanline filtering into a fresh (height, stride) uint8 array.

    None, Sub and Up rows are one numpy call each: Sub is a running sum per
    channel, which uint8 accumulation wraps mod 256 exactly as the filter
    does. Average and Paeth cannot be done a row at a time, because byte x
    needs the already-decoded byte to its left as well as the row above.

    Those rows go through an anti-diagonal wavefront instead: pixel (row i,
    column x) depends only on (i, x-1), (i-1, x) and (i-1, x-1), so every
    pixel on the diagonal i + x = d can be decoded at once from diagonals d-1
    and d-2. The band is copied into a skewed array whose first axis is the
    diagonal, so each step is a few slices rather than a gather. That is
    height + width steps per band instead of a Python step per byte.

    The wavefront pays its step count whatever the filters are, so a band
    with little Average/Paeth work (small sprites, thin strips, a lone Paeth
    row among Sub rows) decodes row by row, with a per-byte loop for just its
    Average/Paeth rows. `band_rows` and `min_bytes_per_step` default to the
    module constants, read at call time.
    """
    if band_rows is None:
        band_rows = _UNFILTER_BAND_ROWS
    if min_bytes_per_step is None:
        min_bytes_per_step = _WAVEFRONT_MIN_BYTES_PER_STEP
    expected = height * (stride + 1)
    if len(raw) < expected:
        raise PngError(
            f"pixel data truncated at scanline {len(raw) // (stride + 1)}"
        )
    arr = np.frombuffer(raw, dtype=np.uint8, count=expected).reshape(
        height, stride + 1
    )
    ft = arr[:, 0]
    data = arr[:, 1:]
    bad = np.flatnonzero(ft > 4)
    if bad.size:
        r = int(bad[0])
        raise UnsupportedPngError(
            f"unsupported filter type {int(ft[r])} at scanline {r}"
        )
    assert stride % bpp == 0, (stride, bpp)
    width = stride // bpp
    out = np.empty((height, stride), dtype=np.uint8)

    sequential = np.flatnonzero(ft >= 3)
    first = int(sequential[0]) if sequential.size else height
    last = int(sequential[-1]) + 1 if sequential.size else height

    prev = np.zeros(stride, dtype=np.uint8)
    prev = _unfilter_rows(data, ft, out, 0, first, prev, width, bpp)
    for top in range(first, last, band_rows):
        end = min(last, top + band_rows)
        work = int(np.count_nonzero(ft[top:end] >= 3)) * stride
        if work >= min_bytes_per_step * (end - top + width):
            _unfilter_wavefront(data[top:end], ft[top:end], prev, out[top:end], width, bpp)
            prev = out[end - 1]
        else:
            prev = _unfilter_rows(data, ft, out, top, end, prev, width, bpp)
    _unfilter_rows(data, ft, out, last, height, prev, width, bpp)
    return out


def _unfilter_rows(
    data: np.ndarray,
    ft: np.ndarray,
    out: np.ndarray,
    start: int,
    end: int,
    prev: np.ndarray,
    width: int,
    bpp: int,
) -> np.ndarray:
    """Decode rows start..end one at a time; returns the last decoded row."""
    for r in range(start, end):
        ftype = ft[r]
        row = data[r]
        if ftype == 0:
            out[r] = row
        elif ftype == 1:
            np.cumsum(
                row.reshape(width, bpp), axis=0, dtype=np.uint8,
                out=out[r].reshape(width, bpp),
            )
        elif ftype == 2:
            np.add(row, prev, out=out[r], dtype=np.uint8, casting="unsafe")
        else:
            out[r] = _unfilter_row_bytewise(row, prev, int(ftype), bpp)
        prev = out[r]
    return prev


def _unfilter_row_bytewise(
    row: np.ndarray, prev: np.ndarray, ftype: int, bpp: int
) -> np.ndarray:
    """One Average (3) or Paeth (4) row, byte by byte: cheaper than the
    wavefront's fixed per-step cost when there are few such bytes."""
    cur = bytearray(row.tobytes())
    up = prev.tobytes()
    for i in range(len(cur)):
        a = cur[i - bpp] if i >= bpp else 0
        b = up[i]
        if ftype == 3:
            pred = (a + b) >> 1
        else:
            c = up[i - bpp] if i >= bpp else 0
            pa = abs(b - c)
            pb = abs(a - c)
            pc = abs(a + b - 2 * c)
            pred = a if (pa <= pb and pa <= pc) else (b if pb <= pc else c)
        cur[i] = (cur[i] + pred) & 0xFF
    return np.frombuffer(bytes(cur), dtype=np.uint8)


def _unfilter_wavefront(
    data: np.ndarray,
    ft: np.ndarray,
    prev: np.ndarray,
    out: np.ndarray,
    width: int,
    bpp: int,
) -> None:
    """Decode one band of any filters along anti-diagonals (see
    _unfilter_scanlines). prev is the decoded row above the band."""
    h = data.shape[0]
    # skew[d + 1, i + 1] holds pixel (i, d - i); slot 0 holds the row above,
    # pixel x at skew[x, 0]. Slots never written stand for x = -1 and stay 0.
    skew = np.zeros((h + width, h + 1, bpp), dtype=np.uint8)
    s0, s1, s2 = skew.strides
    pixels = np.lib.stride_tricks.as_strided(
        skew[1:, 1:], shape=(h, width, bpp), strides=(s0 + s1, s0, s2)
    )
    pixels[...] = data.reshape(h, width, bpp)
    skew[:width, 0] = prev.reshape(width, bpp)

    f = ft[:, None]
    kinds = set(np.unique(ft).tolist())
    masks = {k: f == k for k in (0, 1, 2, 3) if k in kinds}
    zero = np.zeros((min(h, width), bpp), dtype=np.int16)
    for d in range(h + width - 1):
        lo = max(0, d - width + 1)
        hi = min(h, d + 1)
        a = skew[d, lo + 1 : hi + 1].astype(np.int16)
        b = skew[d, lo:hi].astype(np.int16)
        c = skew[d - 1, lo:hi].astype(np.int16) if d else zero[: hi - lo]
        if 4 in kinds:
            pa = np.abs(b - c)
            pb = np.abs(a - c)
            pc = np.abs(a + b - 2 * c)
            pred = np.where((pa <= pb) & (pa <= pc), a, np.where(pb <= pc, b, c))
        else:
            pred = zero[: hi - lo]
        if 3 in masks:
            pred = np.where(masks[3][lo:hi], (a + b) >> 1, pred)
        if 2 in masks:
            pred = np.where(masks[2][lo:hi], b, pred)
        if 1 in masks:
            pred = np.where(masks[1][lo:hi], a, pred)
        if 0 in masks:
            pred = np.where(masks[0][lo:hi], 0, pred)
        cur = skew[d + 1, lo + 1 : hi + 1]
        np.add(cur, pred, out=cur, casting="unsafe")
    # Through out's own (contiguous) view: reshaping the skewed view would copy.
    out.reshape(h, width, bpp)[...] = pixels


def _shift_cols(mat: np.ndarray, bpp: int) -> np.ndarray:
    """Shift each row right by bpp columns, filling with zero: the 'a'/'c'
    predictor terms reference the pixel bpp bytes to the left."""
    if bpp <= 0:
        return np.zeros_like(mat)
    out = np.zeros_like(mat)
    out[:, bpp:] = mat[:, :-bpp]
    return out


def _filter_band(
    sample_bytes: np.ndarray,
    bpp: int,
    previous_row: np.ndarray | None,
    *,
    no_filter: bool,
) -> np.ndarray:
    """Score filters on a band, using the preceding raw row at the seam."""
    height, stride = sample_bytes.shape
    out = np.empty((height, stride + 1), dtype=np.uint8)
    if no_filter:
        # Palette and sub-8-bit images use filter None, without scoring candidates.
        out[:, 0] = 0
        out[:, 1:] = sample_bytes
        return out

    # Int16 covers Average and all Paeth distances (at most 510).
    orig = sample_bytes.astype(np.int16)
    a = _shift_cols(orig, bpp)
    b = np.empty_like(orig)
    b[0] = 0 if previous_row is None else previous_row
    b[1:] = orig[:-1]
    c = _shift_cols(b, bpp)

    # Assignment to uint8 wraps each residual modulo 256, as PNG requires.
    candidates = np.empty((5, height, stride), dtype=np.uint8)
    candidates[0] = sample_bytes
    candidates[1] = orig - a
    candidates[2] = orig - b
    candidates[3] = orig - (a + b) // 2
    candidates[4] = orig - _paeth_predictor(a, b, c)

    costs = _SIGNED_BYTE_ABS[candidates].sum(axis=2)
    chosen_filter = costs.argmin(axis=0)
    out[:, 0] = chosen_filter
    out[:, 1:] = candidates[chosen_filter, np.arange(height)]
    return out


def _unpack_bits(arr: np.ndarray, width: int, bit_depth: int) -> np.ndarray:
    """Generic sub-byte sample unpacker for bit depths 1/2/4, covers colour
    types 0 (grayscale) and 3 (indexed), the only two the PNG spec allows
    below 8 bits. MSB-first, matching the PNG spec's bit order. `arr` is the
    unfiltered (height, stride) byte array."""
    height = arr.shape[0]
    bits = np.unpackbits(arr, axis=1, bitorder="big")
    total_samples = bits.shape[1] // bit_depth
    bits = bits[:, : total_samples * bit_depth].reshape(
        height, total_samples, bit_depth
    )
    weights = (1 << np.arange(bit_depth - 1, -1, -1)).astype(np.uint16)
    vals = (bits.astype(np.uint16) * weights).sum(axis=2).astype(np.uint8)
    return np.ascontiguousarray(vals[:, :width])


def _pack_bits(vals: np.ndarray, bit_depth: int) -> tuple[np.ndarray, int]:
    """Inverse of _unpack_bits: pack (height, width) sample values back into
    bit_depth-wide fields, MSB-first, zero-padded to a byte boundary per row.
    Returns (packed 2D uint8 array, stride)."""
    height, width = vals.shape
    bits = np.zeros((height, width, bit_depth), dtype=np.uint8)
    for b in range(bit_depth):
        shift = bit_depth - 1 - b
        bits[:, :, b] = (vals.astype(np.uint8) >> shift) & 1
    bits = bits.reshape(height, width * bit_depth)
    pad = (-bits.shape[1]) % 8
    if pad:
        bits = np.pad(bits, ((0, 0), (0, pad)))
    packed = np.packbits(bits, axis=1, bitorder="big")
    return packed, packed.shape[1]


@dataclass
class _CarriedChunks:
    ancillary: list[Chunk]
    chunk_order: list[str]
    palette: bytes | None
    trns: bytes | None
    warnings: list[str]


def _carried_chunks(chunks: list[Chunk], *, indexed: bool) -> _CarriedChunks:
    """The chunks ahead of the first `IDAT` that stay true of the normalised
    pixels, verbatim and in their original slots, with a bad-CRC warning for
    each as the native path says it.

    The `iCCP`, `sRGB`, `gAMA` and `cHRM` chunks depend on neither bit depth
    nor interlacing. An indexed image's `PLTE` and `tRNS` are carried too:
    Pillow keeps the original indices when it widens them to 8 bits, so the
    file's own palette still describes them, and taking it verbatim keeps its
    length where Pillow folds a one-transparent-entry `tRNS` to an index.
    """
    carried = _CarriedChunks([], [], None, None, [])
    for chunk in chunks[1:]:
        if chunk.type in ("IDAT", "IEND"):
            break
        if chunk.type in COLOR_CHUNK_TYPES:
            carried.ancillary.append(chunk)
        elif indexed and chunk.type == "PLTE":
            carried.palette = chunk.data
        elif indexed and chunk.type == "tRNS":
            carried.trns = chunk.data
        else:
            continue
        carried.chunk_order.append(chunk.type)
        if not chunk.crc_ok:
            carried.warnings.append(
                f"chunk {chunk.type!r} had a bad CRC on read; repaired on write"
            )
    return carried


def _decode_via_pillow(data: bytes, note: str, chunks: list[Chunk]) -> PngImage:
    """Fallback for 16-bit and interlaced input, which this codec does not
    implement natively. Normalises to 8-bit, non-interlaced. Approximate
    (see module docstring): treat it as good enough for general-editing
    input, not fidelity-preserving.

    The colour chunks, and an indexed image's `PLTE` and `tRNS`, are the
    exception: they come through verbatim and in place (`_carried_chunks`),
    so the image keeps its colour profile and palette and a save writes them
    back as any other PNG's.
    """
    import io as std_io

    from PIL import Image

    img = Image.open(std_io.BytesIO(data))
    img.load()
    mode = img.mode
    palette: bytes | None = None
    trns: bytes | None = None

    if mode == "P":
        # PLTE and tRNS come from the file itself, below.
        pixels = np.array(img, dtype=np.uint8)
        color_type = 3
    elif mode == "RGB":
        pixels = np.array(img, dtype=np.uint8)
        color_type = 2
    elif mode == "RGBA":
        pixels = np.array(img, dtype=np.uint8)
        color_type = 6
    elif mode == "L":
        pixels = np.array(img, dtype=np.uint8)
        color_type = 0
    elif mode == "LA":
        pixels = np.array(img, dtype=np.uint8)
        color_type = 4
    elif mode in ("I;16", "I;16B", "I;16L", "I"):
        # 16-bit grayscale, the mode Pillow reports for a 16-bit-depth PNG
        # when it decoded from IHDR bit_depth 16 above. Normalize down to
        # 8-bit by dropping the low byte, see the module docstring's
        # "documented lossy import" note.
        arr16 = np.array(img)
        if arr16.dtype != np.uint16:
            arr16 = arr16.astype(np.uint32).clip(0, 65535).astype(np.uint16)
        pixels = (arr16 >> 8).astype(np.uint8)
        color_type = 0
    else:
        raise UnsupportedPngError(f"Pillow fallback: unsupported image mode {mode!r}")

    carried = _carried_chunks(chunks, indexed=color_type == 3)
    if color_type == 3:
        if carried.palette is None:
            raise PngError("color type 3 (indexed) requires a PLTE chunk")
        palette, trns = carried.palette, carried.trns
    return PngImage(
        width=img.width,
        height=img.height,
        bit_depth=8,
        color_type=color_type,
        pixels=pixels,
        palette=palette,
        trns=trns,
        ancillary=carried.ancillary,
        chunk_order=carried.chunk_order,
        grab=None,
        phys=None,
        normalized=True,
        warnings=[note, *carried.warnings],
    )


def decode_pixels(
    raw_zlib_stream: bytes, width: int, height: int, bit_depth: int, color_type: int
) -> np.ndarray:
    """Reconstruct pixels from a compressed scanline stream: the pixel half of
    decode(), factored out because an APNG frame is the same pixel format at
    a different rectangle, so this is the seam that keeps one scanline
    implementation rather than two.
    """
    channels = CHANNELS_BY_COLOR_TYPE[color_type]
    raw = zlib.decompress(raw_zlib_stream)
    stride = _stride_bytes(width, channels, bit_depth)
    bpp = _bpp_bytes(channels, bit_depth)
    expected = height * (stride + 1)
    if len(raw) != expected:
        raise PngError(
            f"decompressed pixel data has {len(raw)} bytes, expected {expected}"
        )

    # A fresh array, never a view of `raw`, so documents own writable pixels.
    unfiltered = _unfilter_scanlines(raw, height, stride, bpp)

    if bit_depth == 8:
        pixels = (
            unfiltered.reshape(height, width, channels)
            if channels > 1
            else unfiltered.reshape(height, width)
        )
    else:
        pixels = _unpack_bits(unfiltered, width, bit_depth)
    return pixels


def encode_pixels(
    pixels: np.ndarray, width: int, height: int, bit_depth: int, color_type: int
) -> bytes:
    """Compress a pixel array into a filtered, zlib-compressed scanline
    stream: the encode-side counterpart to decode_pixels. Kept alongside it
    for the same reason: an APNG frame is encoded through the same scanline
    filtering a still image is.
    """
    channels = CHANNELS_BY_COLOR_TYPE[color_type]
    shape = (height, width) if channels == 1 else (height, width, channels)
    if pixels.shape != shape:
        raise PngError(f"pixel array has shape {pixels.shape}, expected {shape}")

    bpp = _bpp_bytes(channels, bit_depth)
    row_samples = width * channels
    rows_per_band = max(1, _FILTER_BAND_BYTES // max(1, row_samples))
    no_filter = color_type == 3 or bit_depth < 8
    compressor = zlib.compressobj(level=ZLIB_LEVEL)
    compressed = []
    previous_row = None
    for start in range(0, height, rows_per_band):
        band = pixels[start : start + rows_per_band]
        if bit_depth == 8:
            sample_bytes = np.asarray(band, dtype=np.uint8).reshape(len(band), row_samples)
        else:
            sample_bytes, _stride = _pack_bits(band, bit_depth)
        filtered = _filter_band(sample_bytes, bpp, previous_row, no_filter=no_filter)
        compressed.append(compressor.compress(filtered))
        if not no_filter:
            previous_row = sample_bytes[-1].copy()
    # A single unflushed stream preserves the old zlib output and IDAT layout.
    compressed.append(compressor.flush())
    return b"".join(compressed)


def decode(data: bytes) -> PngImage:
    chunks = read_chunks(data)
    if not chunks or chunks[0].type != "IHDR":
        raise PngError("PNG must start with an IHDR chunk")

    ihdr = chunks[0]
    if len(ihdr.data) != 13:
        raise PngError(f"IHDR must be 13 bytes, got {len(ihdr.data)}")
    width, height, bit_depth, color_type, compression, filter_method, interlace = (
        struct.unpack(">IIBBBBB", ihdr.data)
    )
    if compression != 0:
        raise UnsupportedPngError(f"unsupported compression method {compression}")
    if filter_method != 0:
        raise UnsupportedPngError(f"unsupported filter method {filter_method}")
    if color_type not in CHANNELS_BY_COLOR_TYPE:
        raise UnsupportedPngError(f"unsupported color type {color_type}")

    if interlace != 0:
        return _decode_via_pillow(
            data,
            "interlaced PNG decoded via Pillow fallback; normalized to "
            "non-interlaced 8-bit, not fidelity-preserving",
            chunks,
        )
    if bit_depth == 16:
        return _decode_via_pillow(
            data,
            "16-bit PNG decoded via Pillow fallback; normalized to 8-bit, "
            "not fidelity-preserving",
            chunks,
        )
    if bit_depth not in (1, 2, 4, 8):
        raise UnsupportedPngError(f"unsupported bit depth {bit_depth}")

    if bit_depth < 8 and color_type not in (0, 3):
        raise UnsupportedPngError(
            f"bit depth {bit_depth} is not valid for color type {color_type}"
        )

    palette: bytes | None = None
    trns: bytes | None = None
    ancillary: list[Chunk] = []
    chunk_order: list[str] = []
    idat_parts: list[bytes] = []
    warnings: list[str] = []

    for chunk in chunks[1:]:
        if chunk.type == "IEND":
            break
        if chunk.type == "IDAT":
            idat_parts.append(chunk.data)
            continue
        if not chunk.crc_ok:
            warnings.append(
                f"chunk {chunk.type!r} had a bad CRC on read; repaired on write"
            )
        if chunk.type == "PLTE":
            palette = chunk.data
        elif chunk.type == "tRNS":
            trns = chunk.data
        else:
            ancillary.append(chunk)
        record_chunk_position(chunk_order, chunk.type, after_image=bool(idat_parts))

    if color_type == 3 and palette is None:
        raise PngError("color type 3 (indexed) requires a PLTE chunk")
    if not idat_parts:
        raise PngError("no IDAT chunk found")

    pixels = decode_pixels(b"".join(idat_parts), width, height, bit_depth, color_type)

    grab = None
    for chunk in ancillary:
        if chunk.type == "grAb":
            grab = parse_grab(chunk.data)
            break

    # **A malformed pHYs warns and is dropped rather than failing the load.**
    # `pHYs` is universal where `grAb` is a Doom-specific private chunk, so
    # refusing a file every other viewer opens would be the worse bug. The
    # chunk is dropped from `ancillary` as well as left unparsed: keeping the
    # payload verbatim with no field to match it would let the save path
    # delete it later with nothing said, which is the silent direction.
    phys = None
    for chunk in list(ancillary):
        if chunk.type == PHYS_CHUNK_TYPE:
            try:
                phys = parse_phys(chunk.data)
            except ValueError as exc:
                warnings.append(f"{PHYS_CHUNK_TYPE} chunk dropped: {exc}")
                ancillary.remove(chunk)
                chunk_order.remove(PHYS_CHUNK_TYPE)
                drop_trailing_idat_marker(chunk_order)
            break

    return PngImage(
        width=width,
        height=height,
        bit_depth=bit_depth,
        color_type=color_type,
        pixels=pixels,
        palette=palette,
        trns=trns,
        ancillary=ancillary,
        chunk_order=chunk_order,
        grab=grab,
        phys=phys,
        normalized=False,
        warnings=warnings,
    )


def encode(img: PngImage) -> bytes:
    channels = CHANNELS_BY_COLOR_TYPE.get(img.color_type)
    if channels is None:
        raise UnsupportedPngError(f"unsupported color type {img.color_type}")
    if img.bit_depth not in (1, 2, 4, 8):
        raise UnsupportedPngError(f"unsupported bit depth {img.bit_depth} for encoding")
    if img.bit_depth < 8 and img.color_type not in (0, 3):
        raise UnsupportedPngError(
            f"bit depth {img.bit_depth} is not valid for color type {img.color_type}"
        )
    if img.color_type == 3 and img.palette is None:
        raise PngError("color type 3 (indexed) image has no palette to encode")

    if img.bit_depth < 8:
        max_val = (1 << img.bit_depth) - 1
        if img.pixels.size and int(img.pixels.max()) > max_val:
            # A save-corruption path: silently masking the high bits would
            # write a file whose pixels don't match what was in memory.
            raise PngError(
                f"pixel value exceeds {max_val} for bit depth {img.bit_depth} "
                f"(color type {img.color_type}): would silently corrupt on save"
            )

    compressed = encode_pixels(
        img.pixels, img.width, img.height, img.bit_depth, img.color_type
    )

    ihdr_data = struct.pack(
        ">IIBBBBB", img.width, img.height, img.bit_depth, img.color_type, 0, 0, 0
    )
    out_chunks = [Chunk("IHDR", ihdr_data)]

    if img.chunk_order.count(IDAT_MARKER) > 1:
        raise PngError("chunk order holds more than one IDAT position")
    anc_iter = iter(img.ancillary)
    for chunk_type in img.chunk_order:
        if chunk_type == "PLTE":
            out_chunks.append(Chunk("PLTE", img.palette))
        elif chunk_type == "tRNS":
            out_chunks.append(Chunk("tRNS", img.trns))
        elif chunk_type == IDAT_MARKER:
            out_chunks.append(Chunk("IDAT", compressed))
        else:
            out_chunks.append(next(anc_iter))

    if IDAT_MARKER not in img.chunk_order:
        out_chunks.append(Chunk("IDAT", compressed))
    out_chunks.append(Chunk("IEND", b""))

    return write_chunks(out_chunks)
