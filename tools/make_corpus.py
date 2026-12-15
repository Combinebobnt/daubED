#!/usr/bin/env python3
"""The generated test corpus: every PNG the corpus legs and the hard-case
tests run over, built by this script and nothing else.

Nothing is downloaded and no file is third-party art. A deterministic script
builds every pixel and every chunk, so a clean clone runs the whole suite.

**Three writers, because real files come from more than one encoder.** Most
files come from the hand writer below: it builds chunks, filters and zlib
streams itself, so it can write every adversarial shape real sprite sets were
found to hold (short palettes, `tRNS` of every length, two transparent
indices, a `grAb` with a corrupt CRC, chunks in unusual orders, all five
filter types, IDAT split into pieces, an empty IDAT, unusual zlib settings).
A slice comes from Pillow's own PNG encoder and a slice from Qt's
`QImage.save` (libpng), each writing ordinary shapes the way those libraries
choose to. None of it is built with `daubed`: a corpus written by the codec
under test would only prove the codec agrees with itself.

**What it cannot stand in for** is a file another project's tools wrote. The
Doom real-lump leg (`DAUBED_DOOM_LUMPS`, a Freedoom IWAD) covers that for
lumps, and the Pillow and ImageMagick read oracles elsewhere in the suite
cover reads.

**Deterministic without a byte hash.** Compressed bytes depend on the zlib,
Pillow and Qt builds, so nothing pins a digest of the output. Randomness comes
only from the raw stream of `numpy.random.PCG64`, which NumPy keeps stable
across releases (its `Generator` methods are not promised to be), seeded per
file from the file's name. No set iteration decides order or content.

**Every hand-written file carries `expect`**, the facts its writer intended
(colour type, bit depth, palette and `tRNS` lengths, `grAb`, a repaired CRC,
the chunk order before IDAT), plus tags derived from them and from its shape.
`tests/test_make_corpus.py` checks `expect` against what the round-trip
harness reports for the file, so a tag cannot drift from the bytes.

Usage:
    .venv/bin/python tools/make_corpus.py --out DIR      # write the corpus as a tree
    .venv/bin/python tools/make_corpus.py --hard-cases --out DIR
    .venv/bin/python tools/make_corpus.py --held-out --out DIR
    .venv/bin/python tools/make_corpus.py --list         # names and tags
"""

from __future__ import annotations

import argparse
import colorsys
import functools
import io
import struct
import sys
import zlib
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from tests import icc_fixture  # noqa: E402
from tests.png_fixtures import (  # noqa: E402
    PNG_SIGNATURE,
    build_ihdr,
    build_interlaced,
    pack_samples,
    raw_chunk,
    raw_chunk_bad_crc,
)

#: The default `--out` location, under the already-ignored build directory.
DEFAULT_OUT = _ROOT / "build" / "corpus"

_CHANNELS = {0: 1, 2: 3, 3: 1, 4: 2, 6: 4}

#: The colour chunks the decoder's fallback path (16-bit, interlaced) keeps.
_COLOUR_CHUNKS = ("iCCP", "sRGB", "gAMA", "cHRM")

#: A private, safe-to-copy ancillary chunk type no decoder knows.
PRIVATE_CHUNK = "prVt"


@dataclass(frozen=True)
class CorpusFile:
    """One generated file. `expect` is empty for the Pillow and Qt slices,
    whose writers choose bit depth and extra chunks themselves."""

    name: str
    data: bytes
    tags: tuple[str, ...]
    expect: tuple[tuple[str, object], ...] = ()

    def has(self, tag: str) -> bool:
        return tag in self.tags


# ----------------------------------------------------------------------
# Randomness
# ----------------------------------------------------------------------


class _Rng:
    """Draws from PCG64's raw 64-bit output only."""

    def __init__(self, name: str, salt: int = 0):
        self._bits = np.random.PCG64(zlib.crc32(name.encode()) + (salt << 32))

    def raw(self, n: int) -> np.ndarray:
        return self._bits.random_raw(n)

    def below(self, n: int) -> int:
        return int(self.raw(1)[0] % np.uint64(n))

    def between(self, lo: int, hi: int) -> int:
        """Inclusive of both ends."""
        return lo + self.below(hi - lo + 1)

    def unit(self, shape=()) -> np.ndarray | float:
        count = int(np.prod(shape)) if shape else 1
        values = (self.raw(count) >> np.uint64(11)).astype(np.float64) * (2.0**-53)
        return values.reshape(shape) if shape else float(values[0])

    def pick(self, seq):
        return seq[self.below(len(seq))]

    def chance(self, p: float) -> bool:
        return self.unit() < p


# ----------------------------------------------------------------------
# Pictures: sprite-like blobs, not noise
# ----------------------------------------------------------------------


def _largest_from_centre(mask: np.ndarray) -> np.ndarray:
    """The 4-connected component of `mask` holding its centre pixel, grown by
    repeated dilation, so a blob is always one piece."""
    h, w = mask.shape
    seed = np.zeros_like(mask)
    seed[h // 2, w // 2] = True
    mask = mask.copy()
    mask[h // 2, w // 2] = True
    while True:
        grown = seed.copy()
        grown[1:, :] |= seed[:-1, :]
        grown[:-1, :] |= seed[1:, :]
        grown[:, 1:] |= seed[:, :-1]
        grown[:, :-1] |= seed[:, 1:]
        grown &= mask
        if np.array_equal(grown, seed):
            return seed
        seed = grown


def _blob(rng: _Rng, w: int, h: int, fill: float = 0.85):
    """A star-shaped blob filling about `fill` of the box, plus a shading
    value in [0, 1) per pixel (bright at the top left, darker at the rim).
    Returns (mask, shade)."""
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    cy, cx = (h - 1) / 2, (w - 1) / 2
    ry, rx = max(h * fill / 2, 0.5), max(w * fill / 2, 0.5)
    dy, dx = (yy - cy) / ry, (xx - cx) / rx
    radius = np.hypot(dy, dx)
    theta = np.arctan2(dy, dx)
    limit = np.ones_like(radius)
    for k in (2, 3, 5):
        amplitude = 0.12 * rng.unit()
        phase = 6.283185307179586 * rng.unit()
        limit += amplitude * np.cos(k * theta + phase)
    mask = _largest_from_centre(radius <= limit)
    light = 1.0 - np.clip(radius / limit, 0.0, 1.0)
    tilt = 0.25 * (-dx - dy) / 2
    dither = 0.12 * (rng.unit((h, w)) - 0.5)
    shade = np.clip(0.15 + 0.7 * light + tilt + dither, 0.0, 0.999)
    return mask, shade


def _soft_alpha(rng: _Rng, w: int, h: int) -> np.ndarray:
    """An alpha channel with a real partial ramp at the rim: a glow."""
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    cy, cx = (h - 1) / 2, (w - 1) / 2
    r = np.hypot((yy - cy) / max(h / 2, 0.5), (xx - cx) / max(w / 2, 0.5))
    edge = 0.55 + 0.2 * rng.unit()
    alpha = np.clip((1.0 - r) / (1.0 - edge), 0.0, 1.0)
    return (alpha * 255).astype(np.uint8)


def _hsv_rgb(h: float, s: float, v: float) -> tuple[int, int, int]:
    r, g, b = colorsys.hsv_to_rgb(h % 1.0, s, v)
    return int(round(r * 255)), int(round(g * 255)), int(round(b * 255))


# ----------------------------------------------------------------------
# Palettes
# ----------------------------------------------------------------------


def _ramp_palette(rng: _Rng, entries: int) -> np.ndarray:
    """Ramps of up to 16 shades of a hue each, dark to light, the way sprite
    palettes are laid out. Every entry is unique unless a caller duplicates
    one on purpose."""
    ramp = min(16, entries)
    rgb = np.zeros((entries, 3), dtype=np.uint8)
    seen: dict[tuple[int, int, int], int] = {}
    for start in range(0, entries, ramp):
        hue, sat = rng.unit(), 0.25 + 0.75 * rng.unit()
        for j in range(min(ramp, entries - start)):
            value = (j + 1) / (ramp + 1)
            colour = _hsv_rgb(hue, sat, value)
            # Nudge an accidental duplicate, so duplicates exist only where
            # a shape asks for one.
            while colour in seen:
                colour = ((colour[0] + 1) % 256, colour[1], colour[2])
            seen[colour] = start + j
            rgb[start + j] = colour
    return rgb


def _first_of_group(rgba: np.ndarray) -> np.ndarray:
    """For each palette entry, the lowest index holding the same RGBA."""
    first = np.arange(len(rgba))
    keys: dict[bytes, int] = {}
    for i, entry in enumerate(rgba):
        first[i] = keys.setdefault(entry.tobytes(), i)
    return first


def _palette_rgba(rgb: np.ndarray, trns: bytes | None) -> np.ndarray:
    alpha = np.full(len(rgb), 255, dtype=np.uint8)
    if trns:
        alpha[: len(trns)] = np.frombuffer(trns, dtype=np.uint8)[: len(rgb)]
    return np.concatenate([rgb, alpha[:, None]], axis=1)


def _renumbers(rgb: np.ndarray, trns: bytes | None, pixels: np.ndarray) -> bool:
    """Whether truecolour-and-back with no remembered indices moves a pixel:
    (a) a pixel on an entry that is not the first of its identical-RGBA group,
    or (b) a pixel index past the end of PLTE that lands elsewhere. Such a
    pixel comes out as (0, 0, 0, 0) and goes back to the palette's transparent
    entry when it has one; with none, a transparent entry is appended at
    exactly the PLTE length, so only an index beyond that moves."""
    rgba = _palette_rgba(rgb, trns)
    first = _first_of_group(rgba)
    used = np.unique(pixels)
    n = len(rgb)
    inside = used[used < n]
    if np.any(first[inside] != inside):
        return True
    past = used[used >= n]
    if not len(past):
        return False
    if np.any(rgba[:, 3] == 0):
        return True
    return bool(np.any(past > n))


# ----------------------------------------------------------------------
# The hand writer
# ----------------------------------------------------------------------


def _paeth(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> np.ndarray:
    a16, b16, c16 = a.astype(np.int16), b.astype(np.int16), c.astype(np.int16)
    p = a16 + b16 - c16
    pa, pb, pc = np.abs(p - a16), np.abs(p - b16), np.abs(p - c16)
    return np.where((pa <= pb) & (pa <= pc), a, np.where(pb <= pc, b, c))


def _filter_row(kind: int, row: np.ndarray, prior: np.ndarray, bpp: int) -> np.ndarray:
    left = np.concatenate([np.zeros(bpp, np.uint8), row[:-bpp]]) if len(row) else row
    upleft = np.concatenate([np.zeros(bpp, np.uint8), prior[:-bpp]]) if len(row) else row
    if kind == 0:
        return row
    if kind == 1:
        return row - left
    if kind == 2:
        return row - prior
    if kind == 3:
        avg = ((left.astype(np.uint16) + prior.astype(np.uint16)) // 2).astype(np.uint8)
        return row - avg
    return row - _paeth(left, prior, upleft)


#: How each row picks its filter. "adaptive" is the minimum-sum-of-absolute-
#: differences heuristic libpng uses; "mixed" draws one per row.
FILTER_MODES = ("none", "sub", "up", "average", "paeth", "adaptive", "mixed")


def _filtered_stream(
    raw: bytes, height: int, stride: int, bpp: int, mode: str, rng: _Rng
) -> bytes:
    rows = np.frombuffer(raw, dtype=np.uint8).reshape(height, stride)
    prior = np.zeros(stride, dtype=np.uint8)
    out = bytearray()
    for r in range(height):
        row = rows[r]
        if mode == "adaptive":
            best = None
            for kind in range(5):
                candidate = _filter_row(kind, row, prior, bpp)
                cost = int(np.minimum(candidate, 256 - candidate.astype(np.int16)).sum())
                if best is None or cost < best[0]:
                    best = (cost, kind, candidate)
            _, kind, filtered = best
        else:
            kind = rng.below(5) if mode == "mixed" else FILTER_MODES.index(mode)
            filtered = _filter_row(kind, row, prior, bpp)
        out.append(kind)
        out += filtered.tobytes()
        prior = row
    return bytes(out)


#: (level, strategy, wbits) choices. A small window and the fixed and RLE
#: strategies are legal streams that some encoders write and others never do.
ZLIB_CHOICES = (
    (6, zlib.Z_DEFAULT_STRATEGY, 15),
    (9, zlib.Z_DEFAULT_STRATEGY, 15),
    (1, zlib.Z_DEFAULT_STRATEGY, 15),
    (0, zlib.Z_DEFAULT_STRATEGY, 15),
    (6, zlib.Z_FILTERED, 15),
    (6, zlib.Z_HUFFMAN_ONLY, 15),
    (6, zlib.Z_RLE, 15),
    (6, zlib.Z_FIXED, 15),
    (9, zlib.Z_DEFAULT_STRATEGY, 9),
)


def _compress(data: bytes, choice: tuple[int, int, int]) -> bytes:
    level, strategy, wbits = choice
    obj = zlib.compressobj(level, zlib.DEFLATED, wbits, 8, strategy)
    return obj.compress(data) + obj.flush()


def _idat_chunks(stream: bytes, split: str, rng: _Rng) -> list[bytes]:
    """IDAT chunks for one zlib stream: whole, in several pieces, in tiny
    pieces, or with an empty IDAT among them."""
    if split == "one" or len(stream) < 2:
        pieces = [stream]
    elif split == "many":
        n = rng.between(2, 6)
        cuts = sorted({rng.between(1, len(stream) - 1) for _ in range(n)})
        bounds = [0, *cuts, len(stream)]
        pieces = [stream[a:b] for a, b in zip(bounds, bounds[1:])]
    elif split == "tiny":
        size = rng.between(1, min(16, len(stream) // 2))
        pieces = [stream[i : i + size] for i in range(0, len(stream), size)]
    else:  # "empty": a zero-length IDAT first, mid-stream and last
        mid = len(stream) // 2
        pieces = [b"", stream[:mid], b"", stream[mid:], b""]
    return [raw_chunk("IDAT", p) for p in pieces]


@dataclass
class Spec:
    """Everything one hand-written file is built from."""

    name: str
    color_type: int
    bit_depth: int
    pixels: np.ndarray
    palette: np.ndarray | None = None  # (n, 3) uint8
    trns: bytes | None = None
    grab: tuple[int, int] | None = None
    grab_bad_crc: bool = False
    #: Pre-IDAT chunk types in file order, PLTE and tRNS included.
    order: list[str] = field(default_factory=list)
    payloads: dict[str, bytes] = field(default_factory=dict)
    after_idat: list[tuple[str, bytes]] = field(default_factory=list)
    filter_mode: str = "adaptive"
    zlib_choice: tuple[int, int, int] = ZLIB_CHOICES[0]
    split: str = "one"
    interlace: bool = False
    tags: tuple[str, ...] = ()


def _write(spec: Spec, rng: _Rng) -> bytes:
    h, w = spec.pixels.shape[0], spec.pixels.shape[1]
    payloads = dict(spec.payloads)
    if spec.palette is not None:
        payloads["PLTE"] = spec.palette.astype(np.uint8).tobytes()
    if spec.trns is not None:
        payloads["tRNS"] = spec.trns
    if spec.grab is not None:
        payloads["grAb"] = struct.pack(">ii", *spec.grab)

    if spec.interlace:
        assert spec.bit_depth != 16 or spec.color_type != 3
        before = [(t, payloads[t]) for t in spec.order if t not in ("PLTE", "tRNS")]
        return build_interlaced(
            spec.pixels,
            spec.bit_depth,
            spec.color_type,
            before_palette=before,
            palette=payloads.get("PLTE"),
            trns=payloads.get("tRNS"),
        )

    channels = _CHANNELS[spec.color_type]
    raw, stride = pack_samples(spec.pixels, spec.bit_depth, channels)
    bpp = max(1, channels * spec.bit_depth // 8)
    stream = _filtered_stream(raw, h, stride, bpp, spec.filter_mode, rng)
    compressed = _compress(stream, spec.zlib_choice)

    parts = [
        PNG_SIGNATURE,
        raw_chunk("IHDR", build_ihdr(w, h, spec.bit_depth, spec.color_type)),
    ]
    for t in spec.order:
        if t == "grAb" and spec.grab_bad_crc:
            parts.append(raw_chunk_bad_crc(t, payloads[t]))
        else:
            parts.append(raw_chunk(t, payloads[t]))
    parts += _idat_chunks(compressed, spec.split, rng)
    parts += [raw_chunk(t, d) for t, d in spec.after_idat]
    parts.append(raw_chunk("IEND", b""))
    return b"".join(parts)


def _normalized_by_fallback(spec: Spec) -> bool:
    return spec.interlace or spec.bit_depth == 16


def _reported_color_type(spec: Spec) -> int:
    """Pillow opens a 16-bit grey-and-alpha file as RGBA, so the fallback
    reports colour type 6 for it."""
    if spec.bit_depth == 16 and spec.color_type == 4:
        return 6
    return spec.color_type


def _expect(spec: Spec) -> tuple[tuple[str, object], ...]:
    """What the round-trip harness must report for this file. A file the
    decoder hands to its Pillow fallback (16-bit, interlaced) reports 8 bits
    and no grAb, with PLTE and tRNS carried for an indexed one."""
    fallback = _normalized_by_fallback(spec)
    facts = {
        "color_type": _reported_color_type(spec),
        "bit_depth": 8 if fallback else spec.bit_depth,
        "palette_len": len(spec.palette) if spec.palette is not None else None,
        "trns_len": len(spec.trns) if spec.trns else None,
        "grab": None if fallback or spec.grab is None else list(spec.grab),
        "crc_repaired": spec.grab_bad_crc,
        "ancillary_order": list(spec.order),
        "normalized": fallback,
    }
    if spec.after_idat:
        # The harness reports this key only when there is something after IDAT.
        facts["post_idat_order"] = [t for t, _ in spec.after_idat]
    return tuple(sorted(facts.items()))


def _structural_tags(spec: Spec) -> list[str]:
    """Tags derived from the spec itself, so they cannot disagree with it."""
    tags = []
    fallback = _normalized_by_fallback(spec)
    depth = 8 if fallback else spec.bit_depth
    tags.append(f"ct{_reported_color_type(spec)}-d{depth}")
    if fallback:
        tags.append("normalized")
        tags.append("interlaced" if spec.interlace else "16-bit")
    if spec.palette is not None:
        n = len(spec.palette)
        tags.append("plte-full" if n == 256 else "plte-short")
        if n <= 16:
            tags.append("plte-16")
    if spec.trns is not None and spec.color_type == 3:
        alphas = np.frombuffer(spec.trns, dtype=np.uint8)
        n = len(spec.palette)
        if len(alphas) == 1:
            tags.append("trns-len1")
        elif len(alphas) == n:
            tags.append("trns-full")
        else:
            tags.append("trns-short")
        zeros = int((alphas == 0).sum())
        if zeros == 2:
            tags.append("trns-two-zero")
        if np.any((alphas > 0) & (alphas < 255)):
            tags.append("trns-partial")
    if spec.grab is not None:
        tags.append("grab")
        if min(spec.grab) < 0:
            tags.append("grab-negative")
        if spec.grab_bad_crc:
            tags.append("grab-bad-crc")
        order = spec.order
        g = order.index("grAb")
        if "PLTE" in order:
            p = order.index("PLTE")
            t = order.index("tRNS") if "tRNS" in order else p
            if g < p:
                tags.append("grab-before-plte")
            elif g > t:
                tags.append("grab-after-trns" if "tRNS" in order else "grab-after-plte")
            else:
                tags.append("grab-between-plte-trns")
    for t in spec.order:
        if t not in ("PLTE", "tRNS"):
            tags.append(f"chunk-{t}")
    if "iCCP" in spec.order:
        tags.append("iccp")
    if spec.after_idat:
        tags.append("after-idat")
    if spec.color_type == 3:
        if spec.pixels.size and int(spec.pixels.max()) >= len(spec.palette):
            tags.append("index-past-plte")
        if _renumbers(spec.palette, spec.trns, spec.pixels):
            tags.append("renumbers")
    if spec.color_type in (4, 6):
        # The fallback keeps the high byte of a 16-bit sample.
        alpha = spec.pixels[:, :, -1] >> (8 if spec.bit_depth == 16 else 0)
        if np.any((alpha > 0) & (alpha < 255)):
            tags.append("alpha-partial")
    if not spec.interlace:
        # build_interlaced filters, compresses and splits its own way.
        tags.append(f"filter-{spec.filter_mode}")
        tags.append(f"idat-{spec.split}")
        tags.append("zlib-{}-{}-{}".format(*spec.zlib_choice))
    h, w = spec.pixels.shape[0], spec.pixels.shape[1]
    tags.append(f"size-{_size_class(max(w, h))}")
    if (w * _CHANNELS[spec.color_type] * spec.bit_depth) % 8:
        tags.append("row-padding")
    return tags


def _size_class(longest: int) -> str:
    for limit, label in ((16, "16"), (64, "64"), (128, "128"), (256, "256"), (1024, "1024")):
        if longest <= limit:
            return label
    return "huge"


def _hand(spec: Spec, rng: _Rng) -> CorpusFile:
    tags = _structural_tags(spec) + list(spec.tags) + ["writer-hand"]
    if "/" in spec.name and not spec.name.endswith(".png"):
        tags.append("extensionless")
    return CorpusFile(
        spec.name, _write(spec, rng), tuple(sorted(dict.fromkeys(tags))), _expect(spec)
    )


# ----------------------------------------------------------------------
# Chunk payloads
# ----------------------------------------------------------------------


def _phys(rng: _Rng) -> bytes:
    unit = rng.pick((1, 1, 1, 0))
    ppm = rng.pick((2835, 3780, 11811)) if unit else rng.pick((1, 2))
    return struct.pack(">IIB", ppm, ppm, unit)


GAMA_SRGB = struct.pack(">I", 45455)
CHRM_SRGB = struct.pack(">8I", 31270, 32900, 64000, 33000, 30000, 60000, 15000, 6000)


def _iccp(profile: bytes, name: bytes) -> bytes:
    return name + b"\x00\x00" + zlib.compress(profile)


@functools.cache
def _srgb_profile() -> bytes:
    return icc_fixture.matrix_shaper_profile(
        icc_fixture.SRGB_PRIMARIES, description="sRGB IEC61966-2.1"
    )


def _time() -> bytes:
    return struct.pack(">HBBBBB", 2026, 1, 2, 3, 4, 5)


def _text(keyword: str, text: str) -> bytes:
    return keyword.encode("latin-1") + b"\x00" + text.encode("latin-1")


def _ztxt(keyword: str, text: str) -> bytes:
    return keyword.encode("latin-1") + b"\x00\x00" + zlib.compress(text.encode("latin-1"))


def _itxt(keyword: str, text: str) -> bytes:
    return keyword.encode("latin-1") + b"\x00\x00\x00en\x00" + b"\x00" + text.encode("utf-8")


#: A minimal big-endian TIFF header with an empty IFD.
EXIF = b"MM\x00\x2a\x00\x00\x00\x08\x00\x00\x00\x00\x00\x00"


def _sbit(color_type: int, bit_depth: int) -> bytes:
    depth = min(bit_depth, 8)
    count = {0: 1, 2: 3, 3: 3, 4: 2, 6: 4}[color_type]
    return bytes([depth if color_type != 3 else 8] * count)


def _bkgd(color_type: int, rng: _Rng, palette_len: int = 0) -> bytes:
    if color_type == 3:
        return bytes([rng.below(palette_len)])
    if color_type in (0, 4):
        return struct.pack(">H", 0)
    return struct.pack(">HHH", 0, 0, 0)


def _hist(palette_len: int, pixels: np.ndarray) -> bytes:
    counts = np.bincount(pixels.ravel(), minlength=palette_len)[:palette_len]
    return np.minimum(counts, 65535).astype(">u2").tobytes()


def _splt(palette: np.ndarray) -> bytes:
    entries = b"".join(
        bytes([int(r), int(g), int(b), 255]) + struct.pack(">H", 1) for r, g, b in palette[:8]
    )
    return b"suggested\x00\x08" + entries


# Chunks the spec requires before PLTE, and those it requires after it.
_BEFORE_PLTE = ("sBIT", "gAMA", "cHRM", "iCCP", "sRGB")
_AFTER_PLTE = ("tRNS", "bKGD", "hIST")


def _extras(rng: _Rng, color_type: int, bit_depth: int, palette, pixels, *, rich: bool):
    """A plausible spread of ancillary chunks: pHYs on most files, colour
    tags on some, the rarer chunks on a few. Returns (payloads, before, after)
    where `before` belong ahead of PLTE and `after` after it."""
    payloads: dict[str, bytes] = {}
    before: list[str] = []
    after: list[str] = []
    if rng.chance(0.3 if not rich else 0.6):
        payloads["gAMA"] = GAMA_SRGB
        before.append("gAMA")
        if rng.chance(0.9):
            payloads["sRGB"] = bytes([rng.below(4)])
            before.append("sRGB")
    if rich and rng.chance(0.15):
        payloads["sBIT"] = _sbit(color_type, bit_depth)
        before.insert(0, "sBIT")
    if rich and rng.chance(0.12):
        n = len(palette) if palette is not None else 0
        payloads["bKGD"] = _bkgd(color_type, rng, n)
        after.append("bKGD")
    if rich and palette is not None and rng.chance(0.06):
        payloads["hIST"] = _hist(len(palette), pixels)
        after.append("hIST")
    if rng.chance(0.8):
        payloads["pHYs"] = _phys(rng)
        after.append("pHYs")
    if rich and rng.chance(0.08):
        payloads["tIME"] = _time()
        after.append("tIME")
    if rich and rng.chance(0.08):
        payloads["tEXt"] = _text("Software", "make_corpus")
        after.append("tEXt")
    if rich and rng.chance(0.03):
        payloads["zTXt"] = _ztxt("Comment", "generated test image " * 4)
        after.append("zTXt")
    if rich and rng.chance(0.03):
        payloads["iTXt"] = _itxt("Title", "Generated sprite")
        after.append("iTXt")
    if rich and rng.chance(0.04):
        payloads["eXIf"] = EXIF
        after.append("eXIf")
    if rich and palette is not None and rng.chance(0.03):
        payloads["sPLT"] = _splt(palette)
        after.append("sPLT")
    if rich and rng.chance(0.03):
        payloads[PRIVATE_CHUNK] = b"generator private data"
        after.append(PRIVATE_CHUNK)
    return payloads, before, after


def _grab_offsets(rng: _Rng, w: int, h: int, negative: bool) -> tuple[int, int]:
    if negative:
        return (-rng.between(1, max(1, w)), rng.between(-h, h))
    return (w // 2 + rng.between(-3, 3), h - rng.between(0, 4))


def _place_grab(order: list[str], where: str) -> list[str]:
    """Put grAb into a chunk order: first (where SLADE writes it), after
    tRNS, between PLTE and tRNS, or last."""
    order = [t for t in order if t != "grAb"]
    if where == "first" or "PLTE" not in order:
        return ["grAb", *order] if where != "last" else [*order, "grAb"]
    if where == "between" and "tRNS" in order:
        return [*order[: order.index("tRNS")], "grAb", *order[order.index("tRNS") :]]
    if where == "after-trns" and "tRNS" in order:
        i = order.index("tRNS") + 1
        return [*order[:i], "grAb", *order[i:]]
    return [*order, "grAb"]


# ----------------------------------------------------------------------
# Families
# ----------------------------------------------------------------------


def _sprite_size(rng: _Rng) -> tuple[int, int]:
    """Sizes following real sprite sets: mostly 17 to 128 on the long side."""
    roll = rng.unit()
    if roll < 0.07:
        lo, hi = 3, 16
    elif roll < 0.47:
        lo, hi = 17, 64
    elif roll < 0.89:
        lo, hi = 65, 128
    elif roll < 0.985:
        lo, hi = 129, 256
    else:
        lo, hi = 257, 512
    longest = rng.between(lo, hi)
    other = max(1, int(longest * (0.45 + 0.55 * rng.unit())))
    return (longest, other) if rng.chance(0.4) else (other, longest)


def _indexed_pixels(rng, w, h, usable: np.ndarray, background: int | None, *, fill=0.85):
    """A shaded blob drawn with `usable` indices on `background` (or, when
    there is no transparent index, on the darkest usable entry)."""
    mask, shade = _blob(rng, w, h, fill)
    window = min(16, len(usable))
    start = rng.below(len(usable) - window + 1)
    choices = usable[start : start + window]
    body = choices[(shade * window).astype(np.int64)]
    ground = background if background is not None else int(usable[0])
    return np.where(mask, body, ground).astype(np.uint8)


def _indexed_family(rng: _Rng, name: str, *, palette_len=256, depth=8, trns_shape="full",
                    transparent_at=None, grab="maybe", rich=True, size=None,
                    duplicate=None, past_plte=None, extra_tags=(), split=None,
                    filter_mode=None, transparent_rgb_dup=False) -> Spec:
    """One indexed sprite. trns_shape: "full" (every entry, one zero),
    "len1" (only index 0, transparent), "short" (up to the transparent
    index), "none", "two-zero-full", "two-zero-short", "partial"."""
    w, h = size or _sprite_size(rng)
    rgb = _ramp_palette(rng, palette_len)
    n = palette_len
    if transparent_at is None:
        transparent_at = rng.pick((0, n - 1, n - 1, min(247, n - 1), n // 2))
    if trns_shape == "len1":
        transparent_at = 0
    transparent: list[int] = []
    alphas = np.full(n, 255, dtype=np.uint8)
    if trns_shape != "none":
        transparent.append(transparent_at)
        alphas[transparent_at] = 0
    if trns_shape.startswith("two-zero"):
        second = (transparent_at + 1 + rng.below(n - 1)) % n
        transparent.append(second)
        alphas[second] = 0
    if trns_shape == "partial":
        ramp_start = rng.below(max(1, n - 8))
        for k in range(8):
            idx = (ramp_start + k) % n
            if idx not in transparent:
                alphas[idx] = 32 * (k + 1) - 1
    if transparent_rgb_dup and n > 2:
        donor = (transparent_at + n // 3) % n
        rgb[transparent_at] = rgb[donor]
    if duplicate is not None:
        src, dst = duplicate
        rgb[dst] = rgb[src]
        alphas[dst] = alphas[src]

    if trns_shape == "none":
        trns = None
    elif trns_shape == "len1":
        trns = b"\x00"
    elif trns_shape in ("short", "two-zero-short"):
        trns = alphas[: max(transparent) + 1].tobytes()
    else:
        trns = alphas.tobytes()

    rgba = _palette_rgba(rgb, trns)
    first = _first_of_group(rgba)
    opaque = np.array(
        [i for i in range(n) if rgba[i, 3] == 255 and first[i] == i], dtype=np.uint8
    )
    if len(opaque) == 0:
        opaque = np.array([i for i in range(n) if i not in transparent], dtype=np.uint8)
    background = transparent[0] if transparent else None
    pixels = _indexed_pixels(rng, w, h, opaque, background)
    if trns_shape.startswith("two-zero") and len(transparent) == 2:
        # Both transparent indices in use: the lower half of the field.
        field_mask = pixels == transparent[0]
        field_mask[: h // 2, :] = False
        pixels[field_mask] = transparent[1]
    if trns_shape == "partial":
        partial = np.flatnonzero((alphas > 0) & (alphas < 255))
        glow = _soft_alpha(rng, w, h)
        rim = (pixels == (background if background is not None else -1)) & (glow > 0)
        if len(partial):
            pixels[rim] = partial[np.minimum(glow[rim] // 32, len(partial) - 1)]
    if duplicate is not None:
        src, dst = duplicate
        pixels[pixels == src] = np.where(rng.unit(pixels.shape) < 0.5, dst, src)[pixels == src]
        if not np.any(pixels == dst):
            pixels[h // 2, w // 2] = dst
    if past_plte is not None:
        pixels[h // 2, w // 2] = past_plte
        pixels[0, 0] = past_plte
    if depth < 8:
        pixels = np.minimum(pixels, (1 << depth) - 1)

    payloads, before, after = _extras(rng, 3, depth, rgb, pixels, rich=rich)
    order = before + ["PLTE"] + (["tRNS"] if trns is not None else []) + after
    spec_grab = None
    if grab == "maybe" and rng.chance(0.76):
        grab = "yes"
    if grab in ("yes", "negative"):
        spec_grab = _grab_offsets(rng, w, h, grab == "negative" or rng.chance(0.05))
        where = rng.pick(("first", "first", "first", "first", "after-trns", "between", "last"))
        order = _place_grab(order, where)
    return Spec(
        name=name, color_type=3, bit_depth=depth, pixels=pixels, palette=rgb, trns=trns,
        grab=spec_grab, order=order, payloads=payloads,
        filter_mode=filter_mode or rng.pick(
            ("none", "none", "adaptive", "mixed", "sub", "up", "average", "paeth")
        ),
        zlib_choice=rng.pick(ZLIB_CHOICES),
        split=split or rng.pick(("one", "one", "one", "many", "tiny", "empty")),
        tags=tuple(extra_tags),
    )


def _truecolour_family(rng: _Rng, name: str, *, color_type=6, partial=False, size=None,
                       grab="maybe", rich=True, depth=8, extra_tags=()) -> Spec:
    w, h = size or _sprite_size(rng)
    mask, shade = _blob(rng, w, h)
    hue, sat = rng.unit(), 0.3 + 0.7 * rng.unit()
    ramp = np.array([_hsv_rgb(hue + 0.08 * (k / 15), sat, 0.2 + 0.8 * k / 15) for k in range(16)],
                    dtype=np.uint8)
    rgb = ramp[(shade * 16).astype(np.int64)]
    if color_type == 2:
        backdrop = np.array(_hsv_rgb(rng.unit(), 0.3, 0.3), dtype=np.uint8)
        pixels = np.where(mask[:, :, None], rgb, backdrop).astype(np.uint8)
    elif color_type == 6:
        alpha = np.where(mask, 255, 0).astype(np.uint8)
        if partial:
            glow = _soft_alpha(rng, w, h)
            alpha = np.where(mask, 255, np.minimum(glow, 254)).astype(np.uint8)
            if not np.any((alpha > 0) & (alpha < 255)):
                alpha[0, 0] = 128
        junk = rng.chance(0.2)
        clear_rgb = rgb if junk else np.zeros_like(rgb)
        rgb = np.where((alpha > 0)[:, :, None], rgb, clear_rgb)
        pixels = np.concatenate([rgb, alpha[:, :, None]], axis=2).astype(np.uint8)
    elif color_type == 0:
        grey = (shade * 255).astype(np.uint8)
        pixels = np.where(mask, grey, 16).astype(np.uint8)
        if depth < 8:
            pixels = (pixels >> (8 - depth)).astype(np.uint8)
    else:  # 4
        grey = (shade * 255).astype(np.uint8)
        alpha = np.where(mask, 255, 0).astype(np.uint8)
        if partial:
            alpha = np.maximum(alpha, np.minimum(_soft_alpha(rng, w, h), 200))
        pixels = np.stack([np.where(alpha > 0, grey, 0), alpha], axis=2).astype(np.uint8)
    if depth == 16:
        pixels = pixels.astype(np.uint16) * 257
        pixels ^= (rng.raw(pixels.size) % np.uint64(256)).astype(np.uint16).reshape(pixels.shape)

    payloads, before, after = _extras(rng, color_type, depth, None, pixels, rich=rich)
    order = before + after
    spec_grab = None
    if grab == "maybe" and rng.chance(0.6):
        grab = "yes"
    if grab in ("yes", "negative"):
        spec_grab = _grab_offsets(rng, w, h, grab == "negative" or rng.chance(0.05))
        order = _place_grab(order, rng.pick(("first", "first", "last")))
    return Spec(
        name=name, color_type=color_type, bit_depth=depth, pixels=pixels, grab=spec_grab,
        order=order, payloads=payloads,
        filter_mode=rng.pick(FILTER_MODES), zlib_choice=rng.pick(ZLIB_CHOICES),
        split=rng.pick(("one", "one", "one", "many", "tiny", "empty")), tags=tuple(extra_tags),
    )


def _bare(spec: Spec, *, keep_colour: bool) -> Spec:
    """Strip a spec down to what the decoder's fallback keeps: the colour
    chunks (when `keep_colour`), PLTE and tRNS."""
    keep = set(_COLOUR_CHUNKS) if keep_colour else set()
    spec.order = [t for t in spec.order if t in keep or t in ("PLTE", "tRNS")]
    spec.grab = None
    spec.grab_bad_crc = False
    return spec


# ----------------------------------------------------------------------
# HELD_OUT: shapes known and deliberately not generated
# ----------------------------------------------------------------------


def _walk(data: bytes):
    """(IHDR fields, chunk types before the first IDAT, chunk types after
    the last IDAT bar IEND), from raw bytes, independently of any decoder."""
    pos, before, after, ihdr, seen_idat = 8, [], [], None, False
    while pos + 8 <= len(data):
        length = struct.unpack(">I", data[pos : pos + 4])[0]
        kind = data[pos + 4 : pos + 8].decode("latin-1")
        if kind == "IHDR":
            ihdr = struct.unpack(">IIBBBBB", data[pos + 8 : pos + 21])
        elif kind == "IDAT":
            seen_idat = True
        elif kind != "IEND":
            (after if seen_idat else before).append(kind)
        pos += 12 + length
    return ihdr, before, after


@dataclass(frozen=True)
class HeldOut:
    """A shape the generator knows and leaves out of `corpus_files()`.
    `held_out_files()` builds an example of each, so the predicate is shown
    to match something."""

    shape: str
    reason: str

    def matches(self, file: CorpusFile) -> bool:
        ihdr, before, after = _walk(file.data)
        _w, _h, depth, color_type, _c, _f, interlace = ihdr
        if self.shape == "colour-key-trns":
            return color_type in (0, 2) and "tRNS" in before
        if self.shape == "fallback-with-other-chunks":
            if depth != 16 and not interlace:
                return False
            allowed = set(_COLOUR_CHUNKS) | {"PLTE", "tRNS"}
            return any(t not in allowed for t in before) or bool(after)
        raise KeyError(self.shape)


HELD_OUT = (
    HeldOut(
        "colour-key-trns",
        "a colour-key tRNS on a greyscale or RGB image is dropped by design on "
        "load, with a warning, so no round trip can keep it",
    ),
    HeldOut(
        "fallback-with-other-chunks",
        "a 16-bit or interlaced file decodes through Pillow, which keeps only the "
        "colour chunks, PLTE and tRNS; any other chunk, before or after the image "
        "data, is a documented loss",
    ),
)


def _held_out_specs() -> list[tuple[Spec, _Rng]]:
    out = []

    def make(name, fn=_indexed_family, **kw):
        rng = _Rng(name, salt=3)
        spec = fn(rng, name, **kw)
        out.append((spec, rng))
        return spec

    s = make("held/colour-key-grey.png", fn=_truecolour_family, color_type=0, rich=False)
    s.payloads["tRNS"] = struct.pack(">H", 16)
    s.order = [*s.order, "tRNS"]
    s = make("held/colour-key-rgb.png", fn=_truecolour_family, color_type=2, rich=False)
    s.payloads["tRNS"] = struct.pack(">HHH", 0, 0, 0)
    s.order = [*s.order, "tRNS"]
    s = make("held/sixteen-with-phys.png", fn=_truecolour_family, depth=16, grab="no", rich=False)
    s.payloads["pHYs"] = _phys(_Rng(s.name))
    s.order = ["pHYs"]
    s = make("held/adam7-with-grab.png", fn=_truecolour_family, grab="yes", rich=False)
    s.order = [t for t in s.order if t == "grAb"]
    s.interlace = True
    return out


@functools.cache
def held_out_files() -> tuple[CorpusFile, ...]:
    """One or more examples of every `HELD_OUT` shape, never in the corpus.
    For whoever fixes one: write them out with `--held-out`."""
    return tuple(_hand(spec, rng) for spec, rng in _held_out_specs())


# ----------------------------------------------------------------------
# The Pillow and Qt slices
# ----------------------------------------------------------------------


def _pillow_files() -> list[CorpusFile]:
    """Ordinary shapes through Pillow's own encoder: P at 1/2/4 bits, LA,
    RGBA, text through PngInfo and grAb through `PngInfo.add`."""
    from PIL import Image
    from PIL.PngImagePlugin import PngInfo

    files = []
    for i in range(60):
        name = f"pillow/sprite-{i:03d}.png"
        rng = _Rng(name)
        w, h = _sprite_size(rng)
        info = PngInfo()
        if rng.chance(0.5):
            info.add_text("Comment", f"pillow sprite {i}")
        kind = ("p1", "p2", "p4", "p8", "la", "rgba")[i % 6]
        if rng.chance(0.6):
            info.add(b"grAb", struct.pack(">ii", w // 2, h - 2))
        options: dict = {"pnginfo": info}
        if kind.startswith("p"):
            bits = int(kind[1:])
            n = 1 << bits
            rgb = _ramp_palette(rng, n)
            pixels = _indexed_pixels(rng, w, h, np.arange(1, n, dtype=np.uint8), 0)
            image = Image.frombytes("P", (w, h), pixels.tobytes())
            image.putpalette(rgb.tobytes())
            options["transparency"] = 0
            if bits < 8:
                options["bits"] = bits
            tag = "indexed"
        elif kind == "la":
            mask, shade = _blob(rng, w, h)
            grey = (shade * 255).astype(np.uint8)
            alpha = np.where(mask, 255, 0).astype(np.uint8)
            la = np.stack([grey * mask, alpha], axis=2).astype(np.uint8)
            image = Image.frombytes("LA", (w, h), la.tobytes())
            tag = "grey"
        else:
            spec = _truecolour_family(
                rng, name, color_type=6, partial=rng.chance(0.3), rich=False, size=(w, h)
            )
            image = Image.frombytes("RGBA", (w, h), spec.pixels.tobytes())
            tag = "truecolour"
        out = io.BytesIO()
        image.save(out, format="PNG", **options)
        files.append(CorpusFile(
            name, out.getvalue(),
            tuple(sorted(("writer-pillow", tag, f"size-{_size_class(max(w, h))}"))),
        ))
    return files


def _qt_files() -> list[CorpusFile]:
    """Indexed, RGB and ARGB files through `QImage.save`, which is libpng,
    with text keys and a resolution. Imported here, never at module level."""
    from PyQt5.QtCore import QBuffer, QByteArray, QIODevice
    from PyQt5.QtGui import QImage

    files = []
    for i in range(60):
        name = f"qt/sprite-{i:03d}.png"
        rng = _Rng(name)
        w, h = _sprite_size(rng)
        kind = ("indexed", "rgb", "argb")[i % 3]
        if kind == "indexed":
            rgb = _ramp_palette(rng, 256)
            pixels = _indexed_pixels(rng, w, h, np.arange(1, 256, dtype=np.uint8), 0)
            image = QImage(w, h, QImage.Format_Indexed8)
            table = [(0 << 24) | (int(r) << 16) | (int(g) << 8) | int(b) for r, g, b in rgb[:1]]
            table += [(255 << 24) | (int(r) << 16) | (int(g) << 8) | int(b) for r, g, b in rgb[1:]]
            image.setColorTable(table)
            channels = 1
            tag = "indexed"
        else:
            spec = _truecolour_family(rng, name, color_type=6, rich=False, size=(w, h))
            # Qt stores ARGB32 as native-endian 32-bit words: B, G, R, A in
            # memory on a little-endian host.
            rgba = spec.pixels
            pixels = np.stack(
                [rgba[:, :, 2], rgba[:, :, 1], rgba[:, :, 0],
                 rgba[:, :, 3] if kind == "argb" else np.full((h, w), 255, np.uint8)],
                axis=2,
            )
            if sys.byteorder == "big":
                pixels = pixels[:, :, ::-1]
            image = QImage(w, h, QImage.Format_ARGB32 if kind == "argb" else QImage.Format_RGB32)
            channels = 4
            tag = "truecolour"
        ptr = image.bits()
        ptr.setsize(image.sizeInBytes())
        view = np.frombuffer(ptr, dtype=np.uint8).reshape(h, image.bytesPerLine())
        view[:, : w * channels] = pixels.reshape(h, w * channels)
        image.setText("Description", f"qt sprite {i}")
        if rng.chance(0.5):
            image.setDotsPerMeterX(2835)
            image.setDotsPerMeterY(2835)
        data = QByteArray()
        buffer = QBuffer(data)
        buffer.open(QIODevice.WriteOnly)
        if not image.save(buffer, "PNG"):
            raise RuntimeError(f"QImage.save failed for {name}")
        buffer.close()
        files.append(CorpusFile(
            name, bytes(data),
            tuple(sorted(("writer-qt", tag, f"size-{_size_class(max(w, h))}"))),
        ))
    return files


# ----------------------------------------------------------------------
# The corpus
# ----------------------------------------------------------------------


def _sheet_family() -> list[Spec]:
    """Sprites sharing one 256-entry palette with exactly one transparent
    index, each a single blob under 120 px, first in corpus order so a test
    collecting a same-palette set reaches its count here."""
    rng = _Rng("family/sheet-palette")
    rgb = _ramp_palette(rng, 256)
    alphas = np.full(256, 255, dtype=np.uint8)
    alphas[255] = 0
    usable = np.arange(0, 255, dtype=np.uint8)
    specs = []
    for i in range(16):
        name = f"gen/sheet-{i:02d}.png"
        r = _Rng(name)
        w, h = r.between(14, 60), r.between(20, 90)
        pixels = _indexed_pixels(r, w, h, usable, 255)
        payloads = {"pHYs": _phys(r)}
        specs.append(Spec(
            name=name, color_type=3, bit_depth=8, pixels=pixels, palette=rgb.copy(),
            trns=alphas.tobytes(), grab=(w // 2, h - 3), order=["grAb", "PLTE", "tRNS", "pHYs"],
            payloads=payloads, filter_mode="none", tags=("sheet-family",),
        ))
    return specs


def _specs() -> list[tuple[Spec, _Rng]]:
    out: list[tuple[Spec, _Rng]] = []

    def add(spec_fn, name, **kw):
        rng = _Rng(name)
        out.append((spec_fn(rng, name, **kw), rng))

    for spec in _sheet_family():
        out.append((spec, _Rng(spec.name, salt=1)))

    # The bulk: 8-bit indexed sprites with a full PLTE and a full tRNS.
    for i in range(700):
        add(_indexed_family, f"gen/indexed-{i:04d}.png")
    for i in range(80):
        add(_indexed_family, f"lumps/indexed-{i:03d}")
    for i in range(80):
        add(_indexed_family, f"gen/trns-len1-{i:03d}.png", trns_shape="len1")
    for i in range(60):
        add(_indexed_family, f"gen/plte-short-{i:03d}.png",
            palette_len=17 + (i * 37) % 239, trns_shape="short")
    for i in range(20):
        add(_indexed_family, f"gen/plte-short-opaque-{i:03d}.png",
            palette_len=17 + (i * 53) % 239, trns_shape="none")
    for i in range(40):
        n = 2 + (i * 7) % 15
        add(_indexed_family, f"gen/depth4-{i:03d}.png", palette_len=n, depth=4,
            trns_shape=("len1", "short", "none", "full")[i % 4])
    for i in range(10):
        add(_indexed_family, f"gen/depth2-{i:03d}.png", palette_len=(3, 4)[i % 2], depth=2,
            trns_shape=("len1", "none")[i % 2])
    for i in range(10):
        add(_indexed_family, f"gen/depth1-{i:03d}.png", palette_len=2, depth=1,
            trns_shape=("len1", "none")[i % 2])
    for i in range(12):
        add(_indexed_family, f"gen/two-zero-full-{i:03d}.png", trns_shape="two-zero-full")
        add(_indexed_family, f"gen/two-zero-short-{i:03d}.png",
            palette_len=40 + 9 * i, trns_shape="two-zero-short")
    for i in range(16):
        add(_indexed_family, f"gen/partial-{i:03d}.png", trns_shape="partial")
    for i in range(10):
        add(_indexed_family, f"gen/transparent-dup-{i:03d}.png", transparent_rgb_dup=True,
            transparent_at=(247, 255, 0, 128, 7)[i % 5])
    for i in range(12):
        add(_indexed_family, f"gen/duplicate-{i:03d}.png", duplicate=(3 + i, 200 + i),
            trns_shape=("full", "len1", "none")[i % 3])
    for i in range(10):
        add(_indexed_family, f"gen/grab-negative-{i:03d}.png", grab="negative")
    # Flats: opaque, exact flat sizes, no tRNS.
    for i, side in enumerate((64, 64, 64, 64, 64, 64, 128, 128, 32, 16, 8, 256)):
        add(_indexed_family, f"lumps/flat-{i:03d}", size=(side, side), trns_shape="none",
            grab="no", extra_tags=("flat",))
    add(_indexed_family, "lumps/flat-sky", size=(64, 65), trns_shape="none", grab="no",
        extra_tags=("flat",))
    # Large and odd sizes.
    for i, size in enumerate(((300, 200), (512, 384), (640, 480), (1024, 768), (900, 300),
                              (400, 1000), (257, 257), (777, 333))):
        add(_indexed_family, f"gen/large-{i:03d}.png", size=size)
    for i, size in enumerate(((1100, 60), (40, 1300))):
        add(_indexed_family, f"gen/huge-{i:03d}.png", size=size, extra_tags=("huge",))
    add(_indexed_family, "gen/past-lump-limit.png", size=(2049, 12), grab="no",
        extra_tags=("past-lump-limit",))
    for i in range(6):
        add(_indexed_family, f"gen/one-pixel-{i:03d}.png", size=(1, 1),
            trns_shape=("none", "full", "len1")[i % 3], grab="no", extra_tags=("one-pixel",))

    # Truecolour.
    for i in range(400):
        add(_truecolour_family, f"gen/rgba-{i:04d}.png")
    for i in range(40):
        add(_truecolour_family, f"lumps/rgba-{i:03d}")
    for i in range(120):
        add(_truecolour_family, f"gen/rgba-partial-{i:03d}.png", partial=True)
    for i in range(120):
        add(_truecolour_family, f"gen/rgb-{i:03d}.png", color_type=2)
    for i in range(10):
        add(_truecolour_family, f"lumps/rgb-{i:03d}", color_type=2)
    for i in range(24):
        add(_truecolour_family, f"gen/grey-{i:03d}.png", color_type=0, depth=8)
    for depth in (1, 2, 4):
        for i in range(6):
            add(_truecolour_family, f"gen/grey{depth}-{i:03d}.png", color_type=0, depth=depth)
    for i in range(16):
        add(_truecolour_family, f"gen/grey-alpha-{i:03d}.png", color_type=4,
            partial=i % 2 == 1)
    return out


def _special_specs() -> list[tuple[Spec, _Rng]]:
    """The shapes that need a hand-placed chunk or setting."""
    out: list[tuple[Spec, _Rng]] = []

    def keep(spec: Spec, rng: _Rng):
        out.append((spec, rng))

    # A grAb whose CRC is wrong: indexed, truecolour and an extensionless lump.
    for i, (fn, kw) in enumerate((
        (_indexed_family, {"grab": "negative"}),
        (_indexed_family, {"grab": "yes"}),
        (_indexed_family, {"grab": "negative", "trns_shape": "len1"}),
        (_truecolour_family, {"grab": "yes"}),
    )):
        name = f"gen/grab-bad-crc-{i}.png" if i != 2 else "lumps/grab-bad-crc-2"
        rng = _Rng(name)
        spec = fn(rng, name, **kw)
        spec.grab_bad_crc = True
        keep(spec, rng)

    # Colour-tagged files the colour-profile checks look for.
    for i in range(6):
        name = f"gen/iccp-srgb-{i:03d}.png"
        rng = _Rng(name)
        spec = _indexed_family(rng, name, grab="yes") if i % 2 else _truecolour_family(rng, name)
        label = b"ICC Profile" if i < 3 else b"sRGB IEC61966-2.1"
        spec.payloads.update({
            "iCCP": _iccp(_srgb_profile(), label), "gAMA": GAMA_SRGB, "cHRM": CHRM_SRGB,
        })
        spec.order = ["gAMA", "cHRM", "iCCP"] + [
            t for t in spec.order if t not in ("gAMA", "cHRM", "iCCP", "sRGB")
        ]
        spec.tags = (*spec.tags, "iccp-srgb-gama-chrm")
        keep(spec, rng)
    for i in range(4):
        name = f"gen/iccp-p3-{i:03d}.png"
        rng = _Rng(name)
        spec = _truecolour_family(rng, name)
        spec.payloads["iCCP"] = _iccp(
            icc_fixture.p3_profile(), b"Display P3" if i else b"ICC Profile"
        )
        spec.order = ["iCCP"] + [t for t in spec.order if t not in ("gAMA", "sRGB", "iCCP")]
        spec.tags = (*spec.tags, "iccp-p3")
        keep(spec, rng)
    for i in range(2):
        # The pHYs, iCCP, cHRM order real files carry.
        name = f"gen/order-phys-iccp-chrm-{i}.png"
        rng = _Rng(name)
        spec = _truecolour_family(rng, name, grab="no")
        spec.payloads.update({
            "pHYs": _phys(rng), "iCCP": _iccp(_srgb_profile(), b"ICC Profile"), "cHRM": CHRM_SRGB,
        })
        spec.order = ["pHYs", "iCCP", "cHRM"]
        spec.tags = (*spec.tags, "order-phys-iccp-chrm")
        keep(spec, rng)
    for i in range(6):
        name = f"gen/srgb-gama-{i:03d}.png"
        rng = _Rng(name)
        spec = _truecolour_family(rng, name) if i % 2 else _indexed_family(rng, name)
        spec.payloads.update({"sRGB": b"\x00", "gAMA": GAMA_SRGB})
        spec.order = ["sRGB", "gAMA"] + [t for t in spec.order if t not in ("sRGB", "gAMA", "iCCP")]
        spec.tags = (*spec.tags, "srgb-gama")
        keep(spec, rng)
    for i in range(2):
        # tIME, pHYs, gAMA, then PLTE: an order real files carry.
        name = f"gen/order-time-phys-gama-{i}.png"
        rng = _Rng(name)
        spec = _indexed_family(rng, name, grab="no", rich=False)
        spec.payloads.update({"tIME": _time(), "pHYs": _phys(rng), "gAMA": GAMA_SRGB})
        spec.order = ["tIME", "pHYs", "gAMA", "PLTE", "tRNS"]
        spec.tags = (*spec.tags, "order-time-phys-gama-plte")
        keep(spec, rng)

    # Every rarer chunk at least a few times, on both kinds.
    rare = (
        ("tIME", lambda r, s: _time()),
        ("bKGD", lambda r, s: _bkgd(
            s.color_type, r, len(s.palette) if s.palette is not None else 0
        )),
        ("tEXt", lambda r, s: _text("Author", "make_corpus")),
        ("zTXt", lambda r, s: _ztxt("Comment", "compressed comment " * 8)),
        ("iTXt", lambda r, s: _itxt("Title", "Ünïcode title")),
        ("sBIT", lambda r, s: _sbit(s.color_type, s.bit_depth)),
        ("eXIf", lambda r, s: EXIF),
        ("hIST", lambda r, s: _hist(len(s.palette), s.pixels)),
        ("sPLT", lambda r, s: _splt(
            s.palette if s.palette is not None else np.zeros((8, 3), np.uint8)
        )),
        (PRIVATE_CHUNK, lambda r, s: b"private"),
    )
    for chunk, make in rare:
        for i in range(6):
            name = f"gen/chunk-{chunk.lower()}-{i}.png"
            rng = _Rng(name)
            indexed = chunk == "hIST" or i % 2 == 0
            spec = _indexed_family(rng, name, rich=False) if indexed else _truecolour_family(
                rng, name, rich=False)
            spec.payloads[chunk] = make(rng, spec)
            spec.order = [t for t in spec.order if t != chunk]
            if chunk == "sBIT":
                spec.order.insert(0, chunk)
            elif chunk in ("bKGD", "hIST") and "PLTE" in spec.order:
                anchor = spec.order.index("tRNS" if "tRNS" in spec.order else "PLTE")
                spec.order.insert(anchor + 1, chunk)
            else:
                spec.order.append(chunk)
            keep(spec, rng)
    # Every filter mode, IDAT split and zlib setting at least a few times.
    for mode in FILTER_MODES:
        for i in range(4):
            name = f"gen/filter-{mode}-{i}.png"
            rng = _Rng(name)
            spec = (_truecolour_family(rng, name) if i % 2 else _indexed_family(rng, name))
            spec.filter_mode = mode
            keep(spec, rng)
    for split in ("many", "tiny", "empty"):
        for i in range(4):
            name = f"gen/idat-{split}-{i}.png"
            rng = _Rng(name)
            spec = (_truecolour_family(rng, name) if i % 2 else _indexed_family(rng, name))
            spec.split = split
            keep(spec, rng)
    for k, choice in enumerate(ZLIB_CHOICES):
        for i in range(3):
            name = f"gen/zlib-{k}-{i}.png"
            rng = _Rng(name)
            spec = (_truecolour_family(rng, name) if i % 2 else _indexed_family(rng, name))
            spec.zlib_choice = choice
            keep(spec, rng)

    # Decoded through the fallback: 16-bit and Adam7 files, bare or with the
    # colour chunks only (HELD_OUT says why).
    for i, (ct, colour) in enumerate(((6, False), (6, True), (0, False), (0, True),
                                      (2, False), (4, False))):
        for j in range(2):
            name = f"gen/sixteen-ct{ct}-{i}{j}.png"
            rng = _Rng(name)
            spec = _bare(_truecolour_family(rng, name, color_type=ct, depth=16), keep_colour=colour)
            keep(spec, rng)
    for i, (ct, depth) in enumerate(((6, 8), (2, 8), (0, 8), (3, 8), (3, 4), (3, 2), (3, 1))):
        for j in range(2):
            name = f"gen/adam7-ct{ct}-d{depth}-{j}.png"
            rng = _Rng(name)
            if ct == 3:
                spec = _indexed_family(rng, name, palette_len=min(256, 1 << depth), depth=depth,
                                       trns_shape=("len1", "none")[j])
            else:
                spec = _truecolour_family(rng, name, color_type=ct, depth=depth)
            spec = _bare(spec, keep_colour=j == 1)
            spec.interlace = True
            keep(spec, rng)

    # Chunks after the image data, which the spec allows for text, time and
    # private chunks. Appended last so no earlier file changes position.
    after_text = ("tEXt", _text("Comment", "after the image data"))
    for i in range(5):
        name = f"gen/after-idat-{i}.png"
        rng = _Rng(name)
        if i == 1:
            spec = _indexed_family(rng, name, grab="yes", rich=False)
        else:
            spec = _truecolour_family(rng, name, rich=False)
        if i == 0:
            spec.after_idat = [after_text, ("tIME", _time())]
        elif i == 2:
            spec.payloads["tEXt"] = _text("Title", "before the image data")
            spec.order = [*spec.order, "tEXt"]
            spec.after_idat = [after_text]
        elif i == 3:
            spec.split = "many"
            spec.after_idat = [("zTXt", _ztxt("Comment", "compressed, after the data " * 4))]
        elif i == 4:
            spec.after_idat = [(PRIVATE_CHUNK, b"private, after the data")]
        else:
            spec.after_idat = [after_text]
        keep(spec, rng)

    # An index at or past a short PLTE's end: (length, index, tRNS shape, transparent
    # index, depth). 180 over 100 entries passes the 128 table GIF would pad them to.
    for i, (n, past, shape, at, depth) in enumerate((
        (40, 40, "none", None, 8), (40, 45, "none", None, 8), (40, 40, "short", 20, 8),
        (100, 180, "full", 50, 8), (15, 15, "none", None, 4), (60, 70, "short", 10, 8),
        (60, 60, "full", 0, 8), (200, 230, "full", 199, 8), (32, 33, "len1", None, 8),
        (128, 128, "none", None, 8), (50, 52, "full", 49, 8),
    )):
        name = f"gen/index-past-plte-{i:02d}.png"
        rng = _Rng(name)
        keep(_indexed_family(rng, name, palette_len=n, past_plte=past, trns_shape=shape,
                             transparent_at=at, depth=depth), rng)
    # Opaque and flat-sized, so the flat leg writes the index verbatim.
    for i, (n, past) in enumerate(((100, 180), (40, 40))):
        name = f"lumps/index-past-plte-flat-{i}"
        rng = _Rng(name)
        keep(_indexed_family(rng, name, palette_len=n, past_plte=past, trns_shape="none",
                             size=(64, 64), grab="no", extra_tags=("flat",)), rng)
    return out


@functools.cache
def corpus_files() -> tuple[CorpusFile, ...]:
    """The whole corpus, in a fixed order, built once per process."""
    files = [_hand(spec, rng) for spec, rng in _specs() + _special_specs()]
    files += _pillow_files()
    files += _qt_files()
    return tuple(files)


# ----------------------------------------------------------------------
# Hard cases
# ----------------------------------------------------------------------

#: The side of the large hard case: a square well past the compositor's
#: banded recomposite threshold (4 bands of 65,536 pixels), so it takes 7 bands.
LARGE_SIDE = 640


def _hard_specs() -> list[tuple[Spec, _Rng]]:
    out = []

    def make(name, fn=_indexed_family, **kw):
        rng = _Rng(name, salt=7)
        spec = fn(rng, name, **kw)
        out.append((spec, rng))
        return spec

    make("hard/two-transparent-full.png", trns_shape="two-zero-full", grab="yes", size=(48, 64))
    make("hard/two-transparent-short.png", trns_shape="two-zero-short", palette_len=96,
         grab="yes", size=(40, 56))
    make("hard/partial-ramp-full.png", trns_shape="partial", size=(64, 64), grab="yes")
    make("hard/partial-ramp-short.png", trns_shape="partial", palette_len=64, size=(52, 44))
    s = make("hard/grab-bad-crc-negative-a.png", grab="negative", size=(60, 70))
    s.grab_bad_crc = True
    s = make("hard/grab-bad-crc-negative-b.png", grab="negative", trns_shape="len1", size=(33, 47))
    s.grab_bad_crc = True
    s = make("hard/grab-bad-crc-truecolour.png", fn=_truecolour_family, grab="yes", size=(50, 50))
    s.grab_bad_crc = True
    make("hard/depth4-fifteen-entries.png", palette_len=15, depth=4, trns_shape="short",
         transparent_at=14, size=(31, 45))
    make("hard/plte-short.png", palette_len=100, trns_shape="short", size=(40, 60))
    make("hard/truecolour-rgb.png", fn=_truecolour_family, color_type=2, grab="yes", size=(64, 48))
    make("hard/no-transparent-index.png", trns_shape="none", size=(64, 64))
    make("hard/transparent-duplicates-opaque.png", transparent_rgb_dup=True, transparent_at=247,
         size=(48, 72), grab="yes")
    make("hard/duplicate-opaque-colours.png", duplicate=(20, 220), size=(56, 56))
    make("hard/large.png", size=(LARGE_SIDE, LARGE_SIDE), grab="yes")
    return out


@functools.cache
def hard_cases() -> tuple[CorpusFile, ...]:
    """About a dozen named sprite-like files covering the awkward real cases:
    two transparent indices, partial-alpha ramps, bad-CRC grAb with negative
    offsets, 4-bit with a 15-entry palette, a short palette, truecolour, no
    transparent index, a transparent entry whose RGB duplicates an opaque
    one, duplicate opaque colours, and one large file."""
    return tuple(_hand(spec, rng) for spec, rng in _hard_specs())


# ----------------------------------------------------------------------
# CLI
# ----------------------------------------------------------------------


def write_tree(files, out: Path) -> int:
    for f in files:
        path = out / f.name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(f.data)
    return len(files)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--out", type=Path, default=None,
                        help=f"write the files as a tree (default {DEFAULT_OUT}/<set>)")
    parser.add_argument("--hard-cases", action="store_true",
                        help="the hard-case set instead of the corpus")
    parser.add_argument("--held-out", action="store_true",
                        help="examples of every HELD_OUT shape instead of the corpus")
    parser.add_argument("--list", action="store_true", help="print each name and its tags")
    args = parser.parse_args(argv)

    if args.hard_cases:
        files, subdir = hard_cases(), "hard-cases"
    elif args.held_out:
        files, subdir = held_out_files(), "held-out"
    else:
        files, subdir = corpus_files(), "corpus"
    if args.list:
        for f in files:
            print(f"{f.name}\t{' '.join(f.tags)}")
        return 0
    out = args.out or (DEFAULT_OUT / subdir)
    count = write_tree(files, out)
    print(f"wrote {count} files under {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
