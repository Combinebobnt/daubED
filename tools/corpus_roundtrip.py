#!/usr/bin/env python3
"""Corpus round-trip harness: the product-thesis check.

Loads every PNG in a corpus (by default the generated one from
tools/make_corpus.py; or any .pk3/.zip archive or directory of loose files
given as PATH), round-trips each through daubed.io.png_codec
(decode -> encode -> decode), and reports whether pixels, bit depth, PLTE,
tRNS, grAb, and the ancillary chunk set/order survive.

Never writes into the source archive: entries are read into memory and
round-tripped in memory only; nothing is ever extracted to disk and no
archive is ever opened for writing.

Acceptance is semantic identity, not a checksum: zlib settings legitimately
differ between our encoder and whatever produced the original file.

Usage:
    python3 tools/corpus_roundtrip.py [PATH] [--json] [--limit N]
                                       [--fail-fast] [--verbose]
                                       [--via-document] [--via-native] [--via-bmp]
                                       [--via-tga] [--via-tiff] [--via-apng]
                                       [--via-gif]
                                       [--via-lump] [--via-convert]
                                       [--via-geometry] [--via-sort]
                                       [--compare-baseline PATH]

With no PATH, the generated corpus is checked: the same files the test
suite's corpus legs run over. PATH may be a .zip/.pk3 archive or a directory,
walked recursively for *.png files and extensionless PNG lumps.
"""

from __future__ import annotations

import argparse
import dataclasses
import io
import json
import re
import string
import sys
import tempfile
import zipfile
import zlib
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from daubed.core import geom_ops, palette_sort  # noqa: E402
from daubed.core.convert import ConversionRefused  # noqa: E402
from daubed.core.document import Document, edits_invalidating, save_flatten  # noqa: E402
from daubed.core.geometry import Point, Rect  # noqa: E402
from daubed.core.history import commands  # noqa: E402
from daubed.core.layer import PixelKind  # noqa: E402
from daubed.core.selection import Selection  # noqa: E402
from daubed.io import (  # noqa: E402
    apng_doc,
    bmp_codec,
    bmp_doc,
    daub_doc,
    doom_codec,
    flat_doc,
    gif_doc,
    picture_doc,
    png_chunks,
    png_codec,
    png_doc,
    tga_codec,
    tga_doc,
    tiff_doc,
)

# Ancillary chunks the PNG spec requires before PLTE ...
BEFORE_PLTE = {"cHRM", "gAMA", "iCCP", "sBIT", "sRGB"}
# ... and ones that must come after PLTE (if present) but before IDAT.
AFTER_PLTE_BEFORE_IDAT = {"bKGD", "hIST", "tRNS"}

# The per-file keys --compare-baseline diffs. Deliberately an allowlist of
# fidelity-bearing fields, not whole-dict equality: whole dicts would turn
# every future field added to check_one() into a false regression, which
# creates pressure to regenerate the baseline, and a regenerated baseline
# is a worthless one.
FIDELITY_KEYS = (
    "ok",
    "color_type",
    "bit_depth",
    "palette_len",
    "trns_len",
    "grab",
    "ancillary_order",
    "post_idat_order",
    "crc_repaired",
    "normalized",
)


PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"


def _is_corpus_png(name: str, data: bytes) -> bool:
    # Either test admits a file: Doom mods ship many PNG lumps with no
    # extension, and a misnamed `.png` must still fail its check, not vanish.
    return name.lower().endswith(".png") or data.startswith(PNG_SIGNATURE)


def iter_corpus(path: Path):
    """Yield (name, bytes) pairs for every PNG in a .pk3/.zip archive or a
    directory tree, by `.png` name or by PNG signature. Read-only: nothing is
    ever extracted to disk.

    An archive is read whole into memory before the first member is yielded,
    so a file rewritten while a leg is still iterating it cannot fail a later
    member with `BadZipFile`."""
    if path.is_dir():
        for p in sorted(path.rglob("*")):
            if p.is_file():
                data = p.read_bytes()
                # `/`-separated on every OS, as archive member names are, so a
                # tree and its zip report (and compare to a baseline) alike.
                name = p.relative_to(path).as_posix()
                if _is_corpus_png(name, data):
                    yield name, data
        return
    with zipfile.ZipFile(io.BytesIO(path.read_bytes())) as zf:
        for name in sorted(zf.namelist()):
            if name.endswith("/"):
                continue
            data = zf.read(name)
            if _is_corpus_png(name, data):
                yield name, data


def _pre_idat_order(chunks: list[png_chunks.Chunk]) -> list[str]:
    """Pre-IDAT chunk type sequence, read directly off the raw chunk list,
    independent of png_codec's own PngImage.chunk_order bookkeeping, so a bug
    there doesn't hide behind itself in this check."""
    order = []
    for c in chunks:
        if c.type == "IDAT":
            break
        if c.type == "IHDR":
            continue
        order.append(c.type)
    return order


def _post_idat_order(chunks: list[png_chunks.Chunk]) -> list[str]:
    """Chunk types after the first IDAT, read off the raw chunk list the way
    `_pre_idat_order` is; image data (IDAT, and an APNG's fcTL/fdAT) and IEND
    are left out."""
    order: list[str] = []
    seen_idat = False
    for c in chunks:
        if c.type == "IDAT":
            seen_idat = True
        elif seen_idat and c.type not in ("IEND", "fcTL", "fdAT"):
            order.append(c.type)
    return order


def _order_mismatches(
    prefix: str, reencoded: bytes, original_order: list[str], post_order: list[str]
) -> list[str]:
    """The ancillary set and order before IDAT, and the order after it."""
    chunks = png_chunks.read_chunks(reencoded)
    reencoded_order = _pre_idat_order(chunks)
    mismatches = []
    if sorted(original_order) != sorted(reencoded_order):
        mismatches.append(f"{prefix}ancillary_set")
    if original_order != reencoded_order:
        mismatches.append(f"{prefix}ancillary_order")
    if _post_idat_order(chunks) != post_order:
        mismatches.append(f"{prefix}post_idat_order")
    return mismatches


def _spec_order_violations(order: list[str]) -> list[str]:
    if "PLTE" not in order:
        return []
    p = order.index("PLTE")
    violations = []
    for t in order[:p]:
        if t in AFTER_PLTE_BEFORE_IDAT:
            violations.append(f"{t} before PLTE")
    for t in order[p:]:
        if t in BEFORE_PLTE:
            violations.append(f"{t} after PLTE")
    return violations


def _colour_facts(img: png_codec.PngImage) -> tuple:
    """The colour chunks' content, parsed: the `iCCP` name and decompressed
    profile, and the `sRGB`, `gAMA` and `cHRM` payloads, first of each type.

    Parsed here rather than through `daubed.core.color_profile`, so a defect
    in the module that builds the document's profile cannot hide behind
    itself. Needed beside the ancillary-order check for the same reason
    `phys` is: that check compares chunk type names only, so an `iCCP`
    rewritten under another name, or with another profile, passes it.
    """
    facts: dict[str, object] = {}
    for chunk in img.ancillary:
        if chunk.type in facts or chunk.type not in ("iCCP", "sRGB", "gAMA", "cHRM"):
            continue
        if chunk.type == "iCCP":
            name, _, rest = chunk.data.partition(b"\x00")
            try:
                facts["iCCP"] = (name, zlib.decompress(rest[1:]))
            except zlib.error:
                facts["iCCP"] = (name, chunk.data)
        else:
            facts[chunk.type] = chunk.data
    return tuple(sorted(facts.items()))


def _document_mismatches(
    img1: png_codec.PngImage, original_order: list[str], post_order: list[str]
) -> list[str]:
    """Round-trip a decoded image through the editable document model and
    report what failed to survive.

    Driven off the caller's existing `decode` rather than decoding again:
    the whole point of threading `via_document` through check_one instead of
    running the harness twice.
    """
    doc = png_doc.document_from_png(img1)
    doc.validate()
    reencoded = png_codec.encode(png_doc.document_to_png(doc))
    img2 = png_codec.decode(reencoded)

    mismatches = []
    if not np.array_equal(img1.pixels, img2.pixels):
        mismatches.append("doc:pixels")
    if img1.bit_depth != img2.bit_depth:
        mismatches.append("doc:bit_depth")
    if img1.color_type != img2.color_type:
        mismatches.append("doc:color_type")
    if img1.palette != img2.palette:
        mismatches.append("doc:palette")
    if img1.trns != img2.trns:
        mismatches.append("doc:trns")
    if img1.grab != img2.grab:
        mismatches.append("doc:grab")
    # Compared as a parsed value, the way `grab` already is. The
    # ancillary comparison below is over chunk *type names*, so a
    # pHYs whose payload was rewritten or zeroed is invisible to it:
    # the set and the order both still match.
    if img1.phys != img2.phys:
        mismatches.append("doc:phys")
    if _colour_facts(img1) != _colour_facts(img2):
        mismatches.append("doc:colour")
    mismatches += _order_mismatches("doc:", reencoded, original_order, post_order)
    return mismatches


def _native_mismatches(
    img1: png_codec.PngImage, original_order: list[str], post_order: list[str], tmp_dir: Path
) -> list[str]:
    """PNG -> Document -> .daub -> Document -> PNG, reporting what failed.

    **This is the check that catches a dropped SourceInfo**, and nothing else
    does. A native format that persisted only "layers plus palette plus
    geometry" would pass every fixture and every visual inspection while
    quietly replacing a file's recorded chunk order and ancillary chunks with
    synthesised ones the next time it was exported.

    Goes through a real file rather than the in-memory halves, so the zip
    container and the atomic write are on the path too.
    """
    doc = png_doc.document_from_png(img1)
    doc.validate()

    path = tmp_dir / "roundtrip.daub"
    daub_doc.save(doc, path)
    doc2 = daub_doc.load(path)

    reencoded = png_codec.encode(png_doc.document_to_png(doc2))
    img2 = png_codec.decode(reencoded)

    mismatches = []
    if not np.array_equal(img1.pixels, img2.pixels):
        mismatches.append("native:pixels")
    if img1.bit_depth != img2.bit_depth:
        mismatches.append("native:bit_depth")
    if img1.color_type != img2.color_type:
        mismatches.append("native:color_type")
    if img1.palette != img2.palette:
        mismatches.append("native:palette")
    if img1.trns != img2.trns:
        mismatches.append("native:trns")
    if img1.grab != img2.grab:
        mismatches.append("native:grab")
    # Compared as a parsed value, the way `grab` already is. The
    # ancillary comparison below is over chunk *type names*, so a
    # pHYs whose payload was rewritten or zeroed is invisible to it:
    # the set and the order both still match.
    if img1.phys != img2.phys:
        mismatches.append("native:phys")
    if _colour_facts(img1) != _colour_facts(img2):
        mismatches.append("native:colour")
    mismatches += _order_mismatches("native:", reencoded, original_order, post_order)
    return mismatches


def _apng_mismatches(
    img1: png_codec.PngImage, original_order: list[str], post_order: list[str], tmp_dir: Path
) -> tuple[list[str], str]:
    """PNG -> Document -> 1-frame APNG -> Document -> PNG, reporting what
    failed to survive.

    A single-frame APNG is a PNG plus acTL and one fcTL, so this is the
    whole existing fidelity bar (pixels, bit depth, PLTE, tRNS, grAb, the
    ancillary chunk set and order) applied to the new chunk plumbing, on
    every corpus file, at no new asset cost. Every corpus document is
    single-layer, which is exactly the case `apng_doc`'s single-frame save
    path is built to answer identically to a still PNG save
    (`document_to_apng` reuses `png_doc.document_to_png`'s own decision for
    it), so nothing is expected to sit outside this leg's subset.

    Returns (mismatches, skip reason), the same shape `_bmp_mismatches`
    returns even though no file is expected to use the second half of it:
    if a corpus file ever did need to sit outside this leg's subset,
    it would get a named reason string here rather than silently narrowing
    what "covered" counts, the same discipline `--via-bmp`'s own skip
    reasons follow.
    """
    doc = png_doc.document_from_png(img1)
    doc.validate()

    path = tmp_dir / "roundtrip.apng"
    apng_doc.save(doc, path)
    doc2 = apng_doc.load(path)

    reencoded = png_codec.encode(png_doc.document_to_png(doc2))
    img2 = png_codec.decode(reencoded)

    mismatches = []
    if len(doc2.layers) != 1:
        mismatches.append("apng:layer_count")
    if not np.array_equal(img1.pixels, img2.pixels):
        mismatches.append("apng:pixels")
    if img1.bit_depth != img2.bit_depth:
        mismatches.append("apng:bit_depth")
    if img1.color_type != img2.color_type:
        mismatches.append("apng:color_type")
    if img1.palette != img2.palette:
        mismatches.append("apng:palette")
    if img1.trns != img2.trns:
        mismatches.append("apng:trns")
    if img1.grab != img2.grab:
        mismatches.append("apng:grab")
    # Compared as a parsed value, the way `grab` already is. The
    # ancillary comparison below is over chunk *type names*, so a
    # pHYs whose payload was rewritten or zeroed is invisible to it:
    # the set and the order both still match.
    if img1.phys != img2.phys:
        mismatches.append("apng:phys")
    if _colour_facts(img1) != _colour_facts(img2):
        mismatches.append("apng:colour")
    mismatches += _order_mismatches("apng:", reencoded, original_order, post_order)
    return mismatches, ""


def template_pattern(template: str) -> re.Pattern[str]:
    """A warning template with every `{field}` matching a number, so a check
    finds the warning by its constant rather than by repeating its words."""
    parts = string.Formatter().parse(template)
    return re.compile("".join(re.escape(lit) + (r"\d+" if f else "") for lit, f, _, _ in parts))


def _table_mismatches(
    prefix: str, doc: Document, doc2: Document, flat: np.ndarray, short_warning: str
) -> list[str]:
    """The colour table a BMP or TGA reload carries, against the original
    palette's RGB. An index past the end of a short palette makes the writer
    pad the table with black up to the highest index, so the reload is the
    original followed by black and ends at that index, and the reader has no
    short table of its own to pad and warn about."""
    mismatches = []
    pattern = template_pattern(short_warning)
    if any(pattern.fullmatch(w) for w in doc2.warnings):
        mismatches.append(f"{prefix}:short_table")
    before = doc.palette.to_rgb_bytes()
    after = doc2.palette.to_rgb_bytes()
    largest = int(flat.max()) if flat.size else 0
    if (
        after[: len(before)] != before
        or len(after) != max(len(before), 3 * (largest + 1))
        or any(after[len(before):])
    ):
        mismatches.append(f"{prefix}:palette_rgb")
    return mismatches


#: Why a file sits outside the --via-bmp leg. Reported rather than dropped
#: quietly: a leg that silently skipped most of the corpus would read as
#: "covered everything" when it covered a minority.
BMP_SKIP_TWO_BIT = "2-bit, which BMP has no mode for"
BMP_SKIP_ALPHA = "truecolour with alpha, which a 24-bit BMP cannot hold"


def _bmp_mismatches(img1: png_codec.PngImage, tmp_dir: Path) -> tuple[list[str], str]:
    """PNG -> Document -> BMP -> Document, over the subset BMP can represent.

    **Split by document kind, not by opacity**, which is the filter that looks
    obvious and would gut the leg: a large share of real sprites are
    indexed, and indexed sprites are *predominantly* non-opaque, because they carry a
    transparent index. Filtering on opacity would leave this running over the
    24-bit truecolour minority, which is not the class it exists to cover.

    - Indexed: no opacity filter at all. BMP holds indices and palette RGB
      losslessly, and transparency there is a *palette-level* fact rather than
      a pixel-level one, so the indices survive byte-exact and only the
      palette's alpha side is lost. Palette alpha is excluded from the
      comparison the same way grAb and the ancillary chunks already are,
      because BMP has no slot for any of them.
    - Truecolour: filtered on opacity. 24bpp genuinely drops alpha, and the
      32bpp path is not what a corpus PNG round-trips through.

    Returns (mismatches, skip reason). A non-empty reason means the file was
    outside the subset rather than that it passed.
    """
    doc = png_doc.document_from_png(img1)
    doc.validate()
    if doc.save_bit_depth == 2:
        return [], BMP_SKIP_TWO_BIT

    flat = save_flatten(doc)
    truecolour = doc.kind is not PixelKind.INDEX8
    if truecolour and bool((flat[:, :, 3] != 255).any()):
        return [], BMP_SKIP_ALPHA

    path = tmp_dir / "roundtrip.bmp"
    bmp_doc.save(doc, path)
    doc2 = bmp_doc.load(path)

    mismatches = []
    if doc2.kind is not doc.kind:
        return ["bmp:kind"], ""
    if truecolour:
        if not np.array_equal(flat[:, :, :3], doc2.layers[0].pixels[:, :, :3]):
            mismatches.append("bmp:pixels")
        if not (doc2.layers[0].pixels[:, :, 3] == 255).all():
            mismatches.append("bmp:alpha")
    else:
        if not np.array_equal(flat, doc2.layers[0].pixels):
            mismatches.append("bmp:indices")
        if doc.save_bit_depth != doc2.save_bit_depth:
            mismatches.append("bmp:bit_depth")
        mismatches += _table_mismatches("bmp", doc, doc2, flat, bmp_codec.SHORT_TABLE_WARNING)
    return mismatches, ""


#: Why a file sits outside the --via-tiff leg, reported like --via-bmp's.
TIFF_SKIP_TWO_BIT = "2-bit, which is written as 4-bit and so does not come back at 2"


def _tiff_mismatches(img1: png_codec.PngImage, tmp_dir: Path) -> tuple[list[str], str]:
    """PNG -> Document -> TIFF -> Document, over the subset TIFF can represent.

    Split by document kind, not by opacity, for the reason --via-bmp is:
    indexed sprites are predominantly non-opaque and would be filtered out.

    - Indexed: indices, palette RGB and bit depth. Palette alpha is excluded
      like grAb and the ancillary chunks, since TIFF has no slot for them, and
      the palette is compared over the *original* length only: a `ColorMap` is
      mandated to hold exactly 2**bits entries, so a shorter palette comes back
      padded with black.
    - Truecolour: no opacity filter, unlike BMP. TIFF declares its alpha with
      `ExtraSamples`, so the whole flattened RGBA must come back exactly.

    Returns (mismatches, skip reason).
    """
    doc = png_doc.document_from_png(img1)
    doc.validate()
    if doc.save_bit_depth == 2:
        return [], TIFF_SKIP_TWO_BIT

    flat = save_flatten(doc)
    truecolour = doc.kind is not PixelKind.INDEX8

    path = tmp_dir / "roundtrip.tif"
    tiff_doc.save(doc, path)
    doc2 = tiff_doc.load(path)

    mismatches = []
    if doc2.kind is not doc.kind:
        return ["tiff:kind"], ""
    if truecolour:
        if not np.array_equal(flat, doc2.layers[0].pixels):
            mismatches.append("tiff:pixels")
    else:
        if not np.array_equal(flat, doc2.layers[0].pixels):
            mismatches.append("tiff:indices")
        if doc.save_bit_depth != doc2.save_bit_depth:
            mismatches.append("tiff:bit_depth")
        before = doc.palette.to_rgb_bytes()
        if before != doc2.palette.to_rgb_bytes()[: len(before)]:
            mismatches.append("tiff:palette_rgb")
    return mismatches, ""


#: Why a file sits outside the --via-tga leg. Named rather than dropped
#: quietly, the same discipline --via-bmp's own skips follow.
TGA_SKIP_SUB_EIGHT_BIT = "1, 2 or 4-bit indexed, which TGA has no mode for"


def _tga_mismatches(img1: png_codec.PngImage, tmp_dir: Path) -> tuple[list[str], str]:
    """PNG -> Document -> TGA -> Document, over the subset TGA can represent.

    **Wider than BMP's subset on one axis and narrower on another**, which is
    what makes this a leg of its own rather than a copy of that one. TGA's
    32-bit truecolour carries a real alpha channel, so nothing is filtered on
    opacity at all, where BMP's leg has to drop every truecolour file with any;
    but TGA's colour-mapped mode is 8-bit only, so the 1, 2 and 4-bit indexed
    files BMP keeps are outside this one.

    Palette alpha is excluded from the comparison the same way grAb and the
    ancillary chunks already are: `tga_doc` writes 24-bit colour maps, and
    `losses` says so on every save that would lose one.

    Returns (mismatches, skip reason). A non-empty reason means the file was
    outside the subset rather than that it passed.
    """
    doc = png_doc.document_from_png(img1)
    doc.validate()
    truecolour = doc.kind is not PixelKind.INDEX8
    if not truecolour and doc.save_bit_depth != 8:
        return [], TGA_SKIP_SUB_EIGHT_BIT

    flat = save_flatten(doc)
    path = tmp_dir / "roundtrip.tga"
    tga_doc.save(doc, path)
    doc2 = tga_doc.load(path)

    mismatches = []
    if doc2.kind is not doc.kind:
        return ["tga:kind"], ""
    if not np.array_equal(flat, doc2.layers[0].pixels):
        mismatches.append("tga:pixels" if truecolour else "tga:indices")
    if not truecolour:
        if doc2.save_bit_depth != 8:
            mismatches.append("tga:bit_depth")
        mismatches += _table_mismatches("tga", doc, doc2, flat, tga_codec.SHORT_MAP_WARNING)
    return mismatches, ""


#: Why a file sits outside the --via-gif leg. Named rather than dropped, for
#: the same reason --via-bmp's own skips are: a leg that silently narrowed
#: its subset would read as "covered everything" when it covered a minority.
GIF_SKIP_TRUECOLOUR = "truecolour, so GIF has no palette to hold it without inventing one"
GIF_SKIP_PARTIAL_ALPHA = "partial alpha, which GIF cannot represent"
GIF_SKIP_MULTI_TRANSPARENT = (
    "more than one fully-transparent palette index, which a GIF frame cannot represent"
)


def _gif_mismatches(img1: png_codec.PngImage, tmp_dir: Path) -> tuple[list[str], str]:
    """PNG -> Document -> GIF -> Document, over the subset GIF can
    represent: indexed, at most one fully-transparent index, no partial
    alpha. A GIF colour table is always a power of two in length, so the
    reloaded palette is compared only over the *original* palette's own
    length; the padded remainder is `gif_doc`'s own documented, forced-by-
    the-format loss (`gif_doc.PALETTE_PADDED_WARNING`), not a fidelity bug.

    Returns (mismatches, skip reason), the same shape `_bmp_mismatches`
    returns.
    """
    doc = png_doc.document_from_png(img1)
    doc.validate()
    if doc.kind is not PixelKind.INDEX8:
        return [], GIF_SKIP_TRUECOLOUR
    if doc.palette.has_partial_alpha:
        return [], GIF_SKIP_PARTIAL_ALPHA
    if len(doc.palette.transparent_indices) > 1:
        return [], GIF_SKIP_MULTI_TRANSPARENT

    path = tmp_dir / "roundtrip.gif"
    gif_doc.save(doc, path)
    doc2 = gif_doc.load(path)

    mismatches = []
    if doc2.kind is not PixelKind.INDEX8:
        return ["gif:kind"], ""
    flat = save_flatten(doc)
    if not np.array_equal(flat, doc2.layers[0].pixels):
        mismatches.append("gif:indices")
    n = len(doc.palette)
    if doc.palette.to_rgb_bytes() != doc2.palette.to_rgb_bytes()[: n * 3]:
        mismatches.append("gif:palette_rgb")
    if doc.palette.transparent_index != doc2.palette.transparent_index:
        mismatches.append("gif:transparent_index")
    return mismatches, ""


#: Why a file sits outside the --via-lump leg. Named rather than dropped
#: quietly, the same discipline --via-bmp's own skips follow.
LUMP_SKIP_TRUECOLOUR = "truecolour, so it has no indices to write into a lump"
LUMP_SKIP_PARTIAL_ALPHA = (
    "a palette entry with partial alpha, which a lump has no partial "
    "transparency to represent"
)
LUMP_SKIP_MULTI_TRANSPARENT = (
    "more than one transparent palette index, which a lump collapses onto "
    "the same gap"
)


def _lump_mismatches(img1: png_codec.PngImage, tmp_dir: Path) -> tuple[list[str], str]:
    """PNG -> Document -> .lmp and/or .flat -> Document, over the subset a
    Doom lump can represent.

    **Deliberately not filtered on opacity.** `--via-bmp` learned that
    filtering on "has any transparency" guts a leg, since most indexed corpus
    files carry a transparent index. Here a single transparent index is fine:
    it becomes a structural gap and comes back, which is the whole point of
    this format. Only *two or more* transparent indices are a problem, since
    they all collapse onto the same gap and which one it was is lost.

    A picture-shaped save is tried for any indexed file within
    `doom_codec.MAX_DIMENSION`; a flat-shaped save is tried only when the
    image's size is one of `doom_codec.FLAT_SIDES` squared (or the 64x65
    special case), so most corpus files only exercise the picture half.

    **Indices are compared at opaque positions only, never at a transparent
    one.** A lump stores no palette (an expected delta, like BMP's own
    palette-alpha exclusion), and a picture lump's gap has no index of its
    own at all: decoding invents `DEFAULT_TRANSPARENT_INDEX` for it, so the
    original transparent index's numeric value cannot survive by
    construction. What must survive is every opaque pixel's index, whether a
    transparent pixel is still transparent after the round trip, and (for the
    picture leg) the sprite offsets, which are native to the header.

    **An opaque pixel whose own index equals `DEFAULT_TRANSPARENT_INDEX` is a
    further expected delta, not a defect.** `picture_doc`'s own
    `AMBIGUOUS_INDEX_WARNING` already names this: the format cannot tell that
    pixel apart from a real gap once decoded, so it reads back as transparent
    regardless of the round trip's own correctness. Real files hit this
    (files carrying an opaque index 247), so such pixels
    are excluded from both comparisons below rather than reported as a
    mismatch this leg exists to catch.

    **Each file is saved twice**: once indexed, and once converted to
    truecolour with the save-back flag set, the way opening it with "open
    indexed as truecolour" leaves it. Both are compared against the same
    original indices, the second under `lump:*_writeback_*` names.

    Returns (mismatches, skip reason). A non-empty reason means the file was
    outside the subset rather than that it passed.
    """
    doc = png_doc.document_from_png(img1)
    doc.validate()
    if doc.kind is not PixelKind.INDEX8:
        return [], LUMP_SKIP_TRUECOLOUR

    palette = doc.palette
    alphas = palette.alphas
    if ((alphas > 0) & (alphas < 255)).any():
        return [], LUMP_SKIP_PARTIAL_ALPHA
    if len(palette.transparent_indices) > 1:
        return [], LUMP_SKIP_MULTI_TRANSPARENT

    flat = save_flatten(doc)
    # The LUT is padded to 256: an index past a short palette's end is a gap too.
    transparent = ~palette.opaque_lut[flat]
    opaque = ~transparent
    mismatches: list[str] = []

    # The same file opened as truecolour and armed to save back must write what
    # the indexed pass does: remembered indices make an unedited writeback exact.
    armed = png_doc.document_from_png(img1)
    commands.convert_to_rgba(armed, restore_on_save=True)

    for source, tag in ((doc, ""), (armed, "_writeback")):
        if doc.size.w <= doom_codec.MAX_DIMENSION and doc.size.h <= doom_codec.MAX_DIMENSION:
            path = tmp_dir / "roundtrip.lmp"
            picture_doc.save(source, path)
            doc2 = picture_doc.load(path)
            pixels2 = doc2.layers[0].pixels

            ambiguous = opaque & (flat == doom_codec.DEFAULT_TRANSPARENT_INDEX)
            comparable = opaque & ~ambiguous
            if not np.array_equal(flat[comparable], pixels2[comparable]):
                mismatches.append(f"lump:picture{tag}_indices")
            gap2 = ~doc2.palette.opaque_lut[pixels2]
            if not np.array_equal(transparent[~ambiguous], gap2[~ambiguous]):
                mismatches.append(f"lump:picture{tag}_transparency_shape")
            offsets = doc.offsets if doc.offsets is not None else Point(0, 0)
            if doc2.offsets != offsets:
                mismatches.append(f"lump:picture{tag}_offsets")

        if doom_codec.flat_size_for(doc.size.w * doc.size.h) == (doc.size.w, doc.size.h):
            path = tmp_dir / "roundtrip.flat"
            flat_doc.save(source, path)
            doc2 = flat_doc.load(path)
            if not np.array_equal(flat, doc2.layers[0].pixels):
                mismatches.append(f"lump:flat{tag}_indices")

    return mismatches, ""


#: Why a file sits outside the --via-convert leg. Named rather than dropped,
#: for the same reason --via-bmp names its skips.
CONVERT_SKIP_TRUECOLOUR = "truecolour, so it has no index identity to lose"
CONVERT_SKIP_REFUSED = "the way back has no exact entry for some colour"


def _convert_mismatches(img1: png_codec.PngImage) -> tuple[list[str], str, bool, bool]:
    """PNG -> Document -> truecolour -> indexed, twice: once as the program
    does it, once with the remembered indices cleared.

    **The first leg is a bit-exactness assertion.** With each layer's
    pre-conversion indices remembered, an unedited round trip returns every
    pixel to the index it came in on, so anything else is a defect rather than
    a warning-worthy event. That includes the file carrying an index past the
    end of a short PLTE: such an index resolves to (0, 0, 0, 0) on the way out
    and the memory is what brings it home.

    **The second leg keeps the fallback measurable rather than letting it go
    dark.** Clearing the memory restores the old first-match behaviour, whose
    property is an agreement rather than a count: every file that renumbered
    warned, and every file that warned renumbered. That stays true whatever
    the corpus holds, where "8 files renumber" goes stale the first time it
    changes. The two flags returned describe *that* leg. A past-end pixel is
    held to the same agreement: it lands wherever (0, 0, 0, 0) goes, and the
    warning counts it whenever that is not its own index. Its colour check is
    that it stays invisible, since its landing entry's RGB is whatever that
    entry holds; every other pixel must keep its exact straight colour.

    This is the *manual* round trip (Image > Convert to Truecolour then
    Convert to Indexed), which is a different path from the save-back one:
    there is no `save_flatten` in it, so a transparent shadowed index is not
    normalised on the way through and the figure can legitimately differ.

    Returns (mismatches, skip reason, renumbered, warned). A non-empty reason
    means the file was outside the subset rather than that it passed; the two
    flags are reported either way, so a skipped bucket is measured rather than
    hidden.
    """
    doc = png_doc.document_from_png(img1)
    doc.validate()
    if doc.kind is not PixelKind.INDEX8:
        return [], CONVERT_SKIP_TRUECOLOUR, False, False

    palette = doc.palette
    before = [layer.pixels.copy() for layer in doc.layers]

    commands.convert_to_rgba(doc)
    # Snapshotted, not compared against empty: a file can arrive already
    # carrying a load-time warning of its own (a corrupt grAb CRC, say), and
    # what this leg measures is what the *conversion*
    # added, not what the document was already saying.
    announced_before = len(doc.warnings)
    try:
        commands.convert_to_indexed(doc)
    except ConversionRefused:
        return [], CONVERT_SKIP_REFUSED, False, False

    mismatches = []
    # The headline this leg is judged on: bit-exact, and nothing announced.
    if any(
        not np.array_equal(layer.pixels, original)
        for layer, original in zip(doc.layers, before)
    ):
        mismatches.append("convert:renumbered")
    if len(doc.warnings) > announced_before:
        mismatches.append("convert:warned_about_an_exact_round_trip")

    # The fallback, from the same starting file with the memory cleared.
    fallback = png_doc.document_from_png(img1)
    commands.convert_to_rgba(fallback)
    fallback.former_indices = None
    try:
        commands.convert_to_indexed(fallback)
    except ConversionRefused:
        return mismatches, "", False, False

    warned = fallback.former_renumbering_warning is not None
    renumbered = any(
        not np.array_equal(layer.pixels, original)
        for layer, original in zip(fallback.layers, before)
    )
    if renumbered and not warned:
        mismatches.append("convert:renumbered_silently")
    if warned and not renumbered:
        mismatches.append("convert:false_alarm")

    # Colour identity is the guarantee that holds even when indices move, and
    # it is what makes a renumbering merely worth announcing rather than a
    # corruption. Checked here so a leg about the warning cannot go green
    # while the picture changed. A past-end pixel need only stay invisible.
    entries = len(palette)
    landed_palette = fallback.palette
    for layer, original in zip(fallback.layers, before):
        same = np.all(
            landed_palette.lut_straight[layer.pixels] == palette.lut_straight[original], axis=-1
        )
        invisible = (original >= entries) & ~landed_palette.opaque_lut[layer.pixels]
        if not np.all(same | invisible):
            mismatches.append("convert:colour")
            break
    return mismatches, "", renumbered, warned


#: Why a file sits outside the --via-sort leg. Named rather than dropped, for
#: the same reason --via-bmp and --via-convert name theirs.
SORT_SKIP_TRUECOLOUR = "truecolour, so it has no palette to reorder"
SORT_SKIP_ALREADY_SORTED = "already in hue order, so the sort is refused"


def _sort_mismatches(img1: png_codec.PngImage) -> tuple[list[str], str]:
    """PNG -> Document -> sort the palette -> save -> reload, twice over.

    Hue only, not all three modes: the property under test is the reorder
    machinery, which is mode-independent, and one mode over every indexed file
    in the corpus is already the strongest statement available.

    The picture is compared *resolved through the palette*, not as raw
    indices. A sort is defined to change the indices, so comparing those would
    assert the opposite of the property.
    """
    doc = png_doc.document_from_png(img1)
    doc.validate()
    if doc.kind is not PixelKind.INDEX8:
        return [], SORT_SKIP_TRUECOLOUR

    before = doc.palette.lut_straight[save_flatten(doc)]
    order = palette_sort.sort_order(doc.palette, "hue")
    if commands.reorder_palette(doc, order) == ():
        return [], SORT_SKIP_ALREADY_SORTED
    doc.validate()

    mismatches = []
    if not np.array_equal(doc.palette.lut_straight[save_flatten(doc)], before):
        mismatches.append("sort:image")

    encoded = png_doc.document_to_png(doc)
    reloaded = png_doc.document_from_png(png_codec.decode(png_codec.encode(encoded)))
    reloaded.validate()
    if not np.array_equal(reloaded.palette.lut_straight[save_flatten(reloaded)], before):
        mismatches.append("sort:image_after_save")
    if reloaded.palette.to_rgb_bytes() != doc.palette.to_rgb_bytes():
        mismatches.append("sort:palette_rgb")
    if reloaded.palette.to_alpha_bytes() != doc.palette.to_alpha_bytes():
        mismatches.append("sort:palette_alpha")
    if reloaded.save_bit_depth != doc.save_bit_depth:
        mismatches.append("sort:bit_depth")
    return mismatches, ""


def _selection_for_geometry_check(document: Document, use_mask: bool) -> Selection:
    """A selection to exercise the geometry involutions with.

    Every corpus document loads with `selection=None`, so without this the
    "identity on pixels, size, offsets **and selection**" claim would test
    nothing about the selection at all. Alternates between a bare rectangle
    and a genuinely non-rectangular (checkerboard) mask across the corpus, so
    both of `Selection`'s two representations get real coverage rather than
    only whichever one a single fixture happened to pick.
    """
    rect = Rect(0, 0, max(1, document.size.w // 2), max(1, document.size.h // 2))
    rect = rect.intersect(document.rect)
    if not use_mask:
        return Selection.from_rect(rect)
    checkerboard = np.indices((rect.h, rect.w)).sum(axis=0) % 2 == 0
    return Selection.from_mask(rect, checkerboard)


def _apply_geometry(document: Document, geometry: geom_ops.Geometry) -> Document:
    """A throwaway document carrying a prepared `Geometry`, for chaining a
    second geometry op onto the first. Stands in for the eventual
    history-recorded apply, which this harness predates."""
    return dataclasses.replace(
        document,
        layers=geometry.layers,
        size=geometry.size,
        offsets=geometry.offsets,
        selection=geometry.selection,
    )


def _same_geometry_state(a: Document, b: Document) -> bool:
    if a.size != b.size or a.offsets != b.offsets or a.selection != b.selection:
        return False
    if len(a.layers) != len(b.layers):
        return False
    return all(
        np.array_equal(x.pixels, y.pixels) for x, y in zip(a.layers, b.layers)
    )


def _geometry_mismatches(img1: png_codec.PngImage, name: str) -> list[str]:
    """Round-trip every geometry op through its own inverse, in memory, and
    assert pixels, size, offsets and selection all come back exactly, with
    `validate()` passing at every intermediate step. Crop to the full rect
    and scale to the current size are checked as the no-op each is supposed
    to be, which is the strongest form of "identity" there is.
    """
    doc = png_doc.document_from_png(img1)
    doc.validate()
    use_mask = zlib.crc32(name.encode()) % 2 == 0
    doc = dataclasses.replace(
        doc, selection=_selection_for_geometry_check(doc, use_mask)
    )
    doc.validate()

    mismatches = []

    def _run(tag: str, op, times: int) -> None:
        current = doc
        for _ in range(times):
            current = _apply_geometry(current, op(current))
            current.validate()
        if not _same_geometry_state(doc, current):
            mismatches.append(tag)

    _run("geometry:flip_h_involution", lambda d: geom_ops.flipped(d, horizontal=True), 2)
    _run("geometry:flip_v_involution", lambda d: geom_ops.flipped(d, horizontal=False), 2)
    _run(
        "geometry:rotate_90_four_times",
        lambda d: geom_ops.rotated_quarter(d, clockwise=True),
        4,
    )
    _run("geometry:rotate_180_twice", lambda d: geom_ops.rotated_half(d), 2)

    if geom_ops.cropped(doc, doc.rect) is not None:
        mismatches.append("geometry:crop_to_full_rect_not_identity")
    if geom_ops.scaled(doc, doc.size) is not None:
        mismatches.append("geometry:scale_to_current_size_not_identity")

    return mismatches


def check_one(
    name: str,
    data: bytes,
    *,
    via_document: bool = False,
    via_native: Path | None = None,
    via_bmp: Path | None = None,
    via_tga: Path | None = None,
    via_tiff: Path | None = None,
    via_apng: Path | None = None,
    via_gif: Path | None = None,
    via_lump: Path | None = None,
    via_convert: bool = False,
    via_geometry: bool = False,
    via_sort: bool = False,
) -> dict:
    """Round-trip one file's bytes and report what survived.

    With via_document, the same decode is additionally round-tripped through
    core.Document, so the fidelity guarantee is checked through the editable
    model, not only through the codec. With via_native (a scratch directory),
    it is round-tripped through the layered `.daub` format as well. Every path
    shares one decode, which is what keeps the full-corpus run from taking as
    many times as long as it has modes.
    """
    result: dict = {"path": name, "ok": False, "error": None}
    try:
        original_chunks = png_chunks.read_chunks(data)
    except png_chunks.PngError as exc:
        result["error"] = f"unreadable: {exc}"
        return result

    original_order = _pre_idat_order(original_chunks)
    post_order = _post_idat_order(original_chunks)
    result["ancillary_order"] = original_order
    # Only when non-empty, so a baseline taken before this key existed still
    # compares clean for every file with nothing after IDAT.
    if post_order:
        result["post_idat_order"] = post_order
    result["spec_order_violations"] = _spec_order_violations(original_order)
    result["iccp_srgb_coexist"] = "iCCP" in original_order and "sRGB" in original_order
    result["invalidated_by_edit"] = sorted(
        {kind for t in original_order + post_order for kind in edits_invalidating(t)}
    )

    try:
        img1 = png_codec.decode(data)
    except Exception as exc:
        result["error"] = f"decode failed: {exc}"
        return result

    result["bit_depth"] = img1.bit_depth
    result["color_type"] = img1.color_type
    result["normalized"] = img1.normalized
    result["grab"] = list(img1.grab) if img1.grab else None
    result["palette_len"] = len(img1.palette) // 3 if img1.palette else None
    result["trns_len"] = len(img1.trns) if img1.trns else None
    result["crc_repaired"] = [w for w in img1.warnings if "bad CRC" in w]

    try:
        reencoded = png_codec.encode(img1)
        img2 = png_codec.decode(reencoded)
    except Exception as exc:
        result["error"] = f"round-trip failed: {exc}"
        return result

    mismatches = []
    if not np.array_equal(img1.pixels, img2.pixels):
        mismatches.append("pixels")
    if img1.bit_depth != img2.bit_depth:
        mismatches.append("bit_depth")
    if img1.color_type != img2.color_type:
        mismatches.append("color_type")
    if img1.palette != img2.palette:
        mismatches.append("palette")
    if img1.trns != img2.trns:
        mismatches.append("trns")
    if img1.grab != img2.grab:
        mismatches.append("grab")
    mismatches += _order_mismatches("", reencoded, original_order, post_order)

    if via_document:
        try:
            mismatches += _document_mismatches(img1, original_order, post_order)
        except Exception as exc:
            result["mismatches"] = mismatches
            result["error"] = f"document round-trip failed: {exc}"
            return result

    if via_native is not None:
        try:
            mismatches += _native_mismatches(img1, original_order, post_order, via_native)
        except Exception as exc:
            result["mismatches"] = mismatches
            result["error"] = f"native round-trip failed: {exc}"
            return result

    if via_bmp is not None:
        try:
            found, skipped = _bmp_mismatches(img1, via_bmp)
        except Exception as exc:
            result["mismatches"] = mismatches
            result["error"] = f"BMP round-trip failed: {exc}"
            return result
        mismatches += found
        result["bmp_skipped"] = skipped or None

    if via_tiff is not None:
        try:
            found, skipped = _tiff_mismatches(img1, via_tiff)
        except Exception as exc:
            result["mismatches"] = mismatches
            result["error"] = f"TIFF round-trip failed: {exc}"
            return result
        mismatches += found
        result["tiff_skipped"] = skipped or None

    if via_tga is not None:
        try:
            found, skipped = _tga_mismatches(img1, via_tga)
        except Exception as exc:
            result["mismatches"] = mismatches
            result["error"] = f"TGA round-trip failed: {exc}"
            return result
        mismatches += found
        result["tga_skipped"] = skipped or None

    if via_apng is not None:
        try:
            found, skipped = _apng_mismatches(img1, original_order, post_order, via_apng)
        except Exception as exc:
            result["mismatches"] = mismatches
            result["error"] = f"APNG round-trip failed: {exc}"
            return result
        mismatches += found
        result["apng_skipped"] = skipped or None

    if via_gif is not None:
        try:
            found, skipped = _gif_mismatches(img1, via_gif)
        except Exception as exc:
            result["mismatches"] = mismatches
            result["error"] = f"GIF round-trip failed: {exc}"
            return result
        mismatches += found
        result["gif_skipped"] = skipped or None

    if via_lump is not None:
        try:
            found, skipped = _lump_mismatches(img1, via_lump)
        except Exception as exc:
            result["mismatches"] = mismatches
            result["error"] = f"lump round-trip failed: {exc}"
            return result
        mismatches += found
        result["lump_skipped"] = skipped or None

    if via_convert:
        try:
            found, skipped, renumbered, warned = _convert_mismatches(img1)
        except Exception as exc:
            result["mismatches"] = mismatches
            result["error"] = f"convert round-trip failed: {exc}"
            return result
        mismatches += found
        result["convert_skipped"] = skipped or None
        result["convert_renumbered"] = renumbered
        result["convert_warned"] = warned

    if via_sort:
        try:
            found, skipped = _sort_mismatches(img1)
        except Exception as exc:
            result["mismatches"] = mismatches
            result["error"] = f"sort round-trip failed: {exc}"
            return result
        mismatches += found
        result["sort_skipped"] = skipped or None

    if via_geometry:
        try:
            mismatches += _geometry_mismatches(img1, name)
        except Exception as exc:
            result["mismatches"] = mismatches
            result["error"] = f"geometry round-trip failed: {exc}"
            return result

    result["mismatches"] = mismatches
    result["ok"] = not mismatches
    if mismatches:
        result["error"] = f"round-trip mismatch: {', '.join(mismatches)}"
    return result


def compare_to_baseline(
    results: list[dict], baseline: dict, *, partial: bool = False
) -> list[str]:
    """Diff a run's results against a committed baseline over FIDELITY_KEYS
    only. Returns human-readable difference lines; empty means no regression.

    Files missing from either side are reported rather than ignored: a
    silently shrinking corpus would otherwise read as a clean run. Under
    --limit that check is meaningless (every unreached file is "missing"), so
    partial=True drops it and compares only the files actually visited.
    """
    base_by_path = {r["path"]: r for r in baseline.get("results", [])}
    now_by_path = {r["path"]: r for r in results}

    differences = []
    if not partial:
        for path in sorted(set(base_by_path) - set(now_by_path)):
            differences.append(f"{path}: in baseline, missing from this run")
    for path in sorted(set(now_by_path) - set(base_by_path)):
        differences.append(f"{path}: in this run, missing from baseline")

    for path in sorted(set(base_by_path) & set(now_by_path)):
        old, new = base_by_path[path], now_by_path[path]
        for key in FIDELITY_KEYS:
            if old.get(key) != new.get(key):
                differences.append(
                    f"{path}: {key} was {old.get(key)!r}, now {new.get(key)!r}"
                )
    return differences


def iter_source(path: Path | None):
    """(name, bytes) pairs from `path` as `iter_corpus` reads it, or from the
    generated corpus when `path` is None."""
    if path is not None:
        yield from iter_corpus(path)
        return
    from tools import make_corpus

    for f in make_corpus.corpus_files():
        yield f.name, f.data


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "path", nargs="?", default=None,
        help="an archive or directory to check instead of the generated corpus",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="emit a JSON report instead of a text summary",
    )
    parser.add_argument(
        "--limit", type=int, default=None, help="only check the first N files"
    )
    parser.add_argument(
        "--fail-fast", action="store_true", help="stop at the first failure"
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="print a line per file, not just failures",
    )
    parser.add_argument(
        "--via-document",
        action="store_true",
        help="also round-trip each file through core.Document (the document-model gate)",
    )
    parser.add_argument(
        "--via-native",
        action="store_true",
        help="also round-trip each file through the layered .daub format",
    )
    parser.add_argument(
        "--via-bmp",
        action="store_true",
        help="also round-trip the BMP-representable subset through .bmp",
    )
    parser.add_argument(
        "--via-tga",
        action="store_true",
        help="also round-trip the TGA-representable subset through .tga",
    )
    parser.add_argument(
        "--via-tiff",
        action="store_true",
        help="also round-trip the TIFF-representable subset through .tif",
    )
    parser.add_argument(
        "--via-apng",
        action="store_true",
        help="also round-trip each file through a 1-frame .apng, the whole "
        "still-PNG fidelity bar applied to the new animated-PNG chunk plumbing",
    )
    parser.add_argument(
        "--via-gif",
        action="store_true",
        help="also round-trip the GIF-representable subset through .gif",
    )
    parser.add_argument(
        "--via-lump",
        action="store_true",
        help="also round-trip the lump-representable subset through .lmp "
        "and/or .flat",
    )
    parser.add_argument(
        "--via-convert",
        action="store_true",
        help="also round-trip each indexed file through truecolour and back, "
        "checking the renumbering warning against what the indices did",
    )
    parser.add_argument(
        "--via-sort",
        action="store_true",
        help="also sort each indexed file's palette for real and check the "
        "picture survives the reorder and a save/reload",
    )
    parser.add_argument(
        "--via-geometry",
        action="store_true",
        help="also run every geometry op through its own inverse in memory, "
        "checking pixels, size, offsets and selection all come back exactly",
    )
    parser.add_argument(
        "--compare-baseline",
        metavar="PATH",
        default=None,
        help="diff this run against a --json baseline over the fidelity keys",
    )
    args = parser.parse_args(argv)

    corpus_path = Path(args.path) if args.path is not None else None
    if corpus_path is not None and not corpus_path.exists():
        print(f"corpus path does not exist: {corpus_path}", file=sys.stderr)
        return 2

    results = []
    n = 0
    # One scratch directory reused for every file rather than one per file:
    # the native check writes a real archive so the container and the atomic
    # write are exercised, and each save replaces the last.
    with tempfile.TemporaryDirectory(prefix="daubed-roundtrip-") as scratch:
        native_dir = Path(scratch) if args.via_native else None
        bmp_dir = Path(scratch) if args.via_bmp else None
        tga_dir = Path(scratch) if args.via_tga else None
        tiff_dir = Path(scratch) if args.via_tiff else None
        apng_dir = Path(scratch) if args.via_apng else None
        gif_dir = Path(scratch) if args.via_gif else None
        lump_dir = Path(scratch) if args.via_lump else None
        for name, data in iter_source(corpus_path):
            if args.limit is not None and n >= args.limit:
                break
            n += 1
            r = check_one(
                name,
                data,
                via_document=args.via_document,
                via_native=native_dir,
                via_bmp=bmp_dir,
                via_tga=tga_dir,
                via_tiff=tiff_dir,
                via_apng=apng_dir,
                via_gif=gif_dir,
                via_lump=lump_dir,
                via_convert=args.via_convert,
                via_geometry=args.via_geometry,
                via_sort=args.via_sort,
            )
            results.append(r)
            if args.verbose and not args.json:
                print(("OK  " if r["ok"] else "FAIL") + f"  {name}")
            if not r["ok"] and args.fail_fast:
                break

    total = len(results)
    failures = [r for r in results if not r["ok"]]
    crc_repaired = [r for r in results if r.get("crc_repaired")]
    normalized = [r for r in results if r.get("normalized")]
    spec_violations = [r for r in results if r.get("spec_order_violations")]
    iccp_srgb = [r for r in results if r.get("iccp_srgb_coexist")]

    baseline_differences: list[str] = []
    if args.compare_baseline:
        baseline_path = Path(args.compare_baseline)
        if not baseline_path.exists():
            print(f"baseline does not exist: {baseline_path}", file=sys.stderr)
            return 2
        with baseline_path.open() as fh:
            baseline_differences = compare_to_baseline(
                results, json.load(fh), partial=args.limit is not None
            )

    if args.json:
        print(json.dumps({"total": total, "results": results}, indent=2))
    else:
        passed = total - len(failures)
        print(f"\n{total} files checked, {passed} passed, {len(failures)} failed")
        if crc_repaired:
            print(f"\nCRC repaired ({len(crc_repaired)}):")
            for r in crc_repaired:
                print(f"  {r['path']}: {r['crc_repaired']}")
        if normalized:
            print(f"\nDecoded via Pillow fallback / normalized ({len(normalized)}):")
            for r in normalized:
                print(f"  {r['path']}")
        if args.via_bmp:
            # Named counts rather than a bare pass line: a leg that quietly
            # skipped most of the corpus reads as "covered everything".
            reasons: dict[str, int] = {}
            for r in results:
                reason = r.get("bmp_skipped")
                if reason:
                    reasons[reason] = reasons.get(reason, 0) + 1
            covered = total - sum(reasons.values())
            print(f"\n--via-bmp covered {covered} of {total} files")
            for reason, count in sorted(reasons.items()):
                print(f"  {count} outside the subset: {reason}")
        if args.via_tga:
            reasons: dict[str, int] = {}
            for r in results:
                reason = r.get("tga_skipped")
                if reason:
                    reasons[reason] = reasons.get(reason, 0) + 1
            covered = total - sum(reasons.values())
            print(f"\n--via-tga covered {covered} of {total} files")
            for reason, count in sorted(reasons.items()):
                print(f"  {count} outside the subset: {reason}")
        if args.via_tiff:
            reasons: dict[str, int] = {}
            for r in results:
                reason = r.get("tiff_skipped")
                if reason:
                    reasons[reason] = reasons.get(reason, 0) + 1
            covered = total - sum(reasons.values())
            print(f"\n--via-tiff covered {covered} of {total} files")
            for reason, count in sorted(reasons.items()):
                print(f"  {count} outside the subset: {reason}")
        if args.via_apng:
            reasons: dict[str, int] = {}
            for r in results:
                reason = r.get("apng_skipped")
                if reason:
                    reasons[reason] = reasons.get(reason, 0) + 1
            covered = total - sum(reasons.values())
            print(f"\n--via-apng covered {covered} of {total} files")
            for reason, count in sorted(reasons.items()):
                print(f"  {count} outside the subset: {reason}")
        if args.via_gif:
            reasons: dict[str, int] = {}
            for r in results:
                reason = r.get("gif_skipped")
                if reason:
                    reasons[reason] = reasons.get(reason, 0) + 1
            covered = total - sum(reasons.values())
            print(f"\n--via-gif covered {covered} of {total} files")
            for reason, count in sorted(reasons.items()):
                print(f"  {count} outside the subset: {reason}")
        if args.via_lump:
            reasons: dict[str, int] = {}
            for r in results:
                reason = r.get("lump_skipped")
                if reason:
                    reasons[reason] = reasons.get(reason, 0) + 1
            covered = total - sum(reasons.values())
            print(f"\n--via-lump covered {covered} of {total} files")
            for reason, count in sorted(reasons.items()):
                print(f"  {count} outside the subset: {reason}")
        if args.via_convert:
            reasons: dict[str, int] = {}
            for r in results:
                reason = r.get("convert_skipped")
                if reason:
                    reasons[reason] = reasons.get(reason, 0) + 1
            covered = [r for r in results if not r.get("convert_skipped")]
            renumbered = [r for r in covered if r.get("convert_renumbered")]
            warned = [r for r in covered if r.get("convert_warned")]
            print(f"\n--via-convert covered {len(covered)} of {total} files")
            # The default path is bit-exact, so a renumbering here is a
            # mismatch rather than a statistic. The two counts describe the
            # fallback sub-leg, run with the remembered indices cleared, whose
            # property is that they agree rather than that they are small.
            exact = len(covered) - sum(
                1 for r in covered if any(m.startswith("convert:") for m in r["mismatches"])
            )
            print(f"  {exact} of {len(covered)} came back bit-exact")
            print(
                f"  fallback (memory cleared): {len(renumbered)} renumbered, "
                f"{len(warned)} warned"
            )
            for reason, count in sorted(reasons.items()):
                skipped = [r for r in results if r.get("convert_skipped") == reason]
                moved = sum(1 for r in skipped if r.get("convert_renumbered"))
                print(f"  {count} outside the subset: {reason}", end="")
                print(f" ({moved} of them renumbered)" if moved else "")
        if args.via_sort:
            reasons: dict[str, int] = {}
            for r in results:
                reason = r.get("sort_skipped")
                if reason:
                    reasons[reason] = reasons.get(reason, 0) + 1
            covered = total - sum(reasons.values())
            print(f"\n--via-sort covered {covered} of {total} files")
            for reason, count in sorted(reasons.items()):
                print(f"  {count} outside the subset: {reason}")
        if spec_violations:
            print(f"\nSpec chunk-order violations ({len(spec_violations)}):")
            for r in spec_violations:
                print(f"  {r['path']}: {r['spec_order_violations']}")
        if iccp_srgb:
            print(f"\niCCP+sRGB coexisting ({len(iccp_srgb)}):")
            for r in iccp_srgb:
                print(f"  {r['path']}")
        if baseline_differences:
            print(f"\nBaseline differences ({len(baseline_differences)}):")
            for line in baseline_differences[:50]:
                print(f"  {line}")
            if len(baseline_differences) > 50:
                print(f"  ... and {len(baseline_differences) - 50} more")
        elif args.compare_baseline:
            print("\nBaseline: no differences")
        if failures:
            print(f"\nFailures ({len(failures)}):")
            for r in failures:
                print(f"  {r['path']}: {r['error']}")

    return 1 if (failures or baseline_differences) else 0


if __name__ == "__main__":
    raise SystemExit(main())
