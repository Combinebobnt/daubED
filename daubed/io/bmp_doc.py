"""Document <-> BMP bridge, mirroring `png_doc.py`'s shape.

BMP is the first format here that is neither PNG nor native, so it is also the
first real test of the extension->codec seam. Two things make it worth having
ahead of the rest of the format backlog: an 8-bit BMP carries an indexed
palette the same way PNG's `PLTE` does, which maps onto this program's central
invariant rather than fighting it, and it is the common interchange format for
the older texture and sprite tooling this program's users work alongside.

**`doc.source` stays `None` on every BMP load.** `SourceInfo.color_type` and
`bit_depth` are typed as *PNG's own* integers and are read unguarded by
`choose_color_type` and `document_to_png`; BMP's depths are 1/4/8/16/24/32, of
which 16, 24 and 32 are not legal PNG bit depths at all. The case that settles
it rather than merely supporting it: a 32bpp BMP that declares an alpha channel
but happens to be fully opaque. Mapping it to colour type 6 would pin it there,
because `choose_color_type`'s `source_type == 6` branch never narrows, so that
document would export to PNG as RGBA forever, for content that has none.
`source=None` takes the no-provenance branch, `6 if has_alpha else 2`, which
narrows correctly. A positive side effect: no spurious "colour type changed"
warning naming `sBIT`/`hIST`/`bKGD` chunks that never existed for a file that
was never a PNG.

**What BMP cannot hold, and therefore what `losses` reports**: sprite offsets,
per-index palette transparency, any PNG metadata the document arrived with,
and a one-layer document's frame delay or loop count. `_write_plan` is the one
place any of that is decided, so the sentence the save dialog shows and the
bytes the encoder writes cannot drift apart.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from daubed.core.color_profile import COLOR_CHUNK_TYPES, profile_loss
from daubed.core.convert import effective_save_palette as _effective_palette
from daubed.core.convert import writeback_to_source_palette
from daubed.core.document import Document, save_flatten
from daubed.core.geometry import Size
from daubed.core.layer import Layer, PixelKind
from daubed.core.palette import Palette
from daubed.io import png_doc
from daubed.io.atomic import write_bytes
from daubed.io.bmp_codec import BmpError, BmpImage, decode, encode
from daubed.io.ext_chunks import GRAB_CHUNK_TYPE

#: The extension, and what the program calls a file carrying it. The dialog
#: labels are derived from this rather than written out again, so there is one
#: place a format states its own name.
EXTENSION = ".bmp"
FORMAT_NAME = "BMP image"

#: Written as well as read, so the `save` and `losses` members below
#: are part of the contract `io/formats.py` enforces.
WRITABLE = True

#: The sentences `losses` returns. Named so tests and the window can match on
#: them without restating the wording, and phrased as what happens to the file
#: rather than as a property of the format.
OFFSETS_LOST = (
    "the sprite offsets this image carries have no place in a BMP and will "
    "not be saved"
)
PALETTE_ALPHA_LOST = (
    "a BMP colour table has no transparency, so this image's transparent and "
    "partly-transparent palette colours will be saved as solid colour"
)
METADATA_LOST = (
    "the PNG metadata this image arrived with ({chunks}) has no BMP equivalent "
    "and will not be saved"
)
TWO_BIT_WIDENED = (
    "BMP has no 2-bit mode, so this 2-bit image will be saved as 4-bit"
)


@dataclass(frozen=True)
class BmpWritePlan:
    """How a document becomes a BMP, decided once and read by both callers.

    `losses()` and `document_to_bmp()` must read the same predicate or the
    dialog will one day describe a file the encoder does not write, so neither
    decides anything for itself: they both ask for one of these.
    """

    indexed: bool
    bit_count: int | None  # None only when `flat` was withheld and the
    # document writes as truecolour, where 24-vs-32 is a fact about the pixels
    palette: Palette | None
    drops: tuple[str, ...]  # what `losses()` returns, verbatim
    # The re-indexed pixels when the document is going back into a palette it
    # was opened out of. Carried here rather than recomputed by the
    # caller because recomputing means running the whole colour lookup twice,
    # and because a second computation is a second chance to disagree.
    indices: np.ndarray | None = field(default=None, compare=False, repr=False)


def _bmp_depth(depth: int) -> int:
    """BMP has 1, 4 and 8-bit indexed modes but no 2-bit one, so a 2-bit
    document widens. A widening loses no content, but it is still an
    unrequested format change, which this program reports rather than
    performs silently."""
    return 4 if depth == 2 else depth


def _write_plan(doc: Document, flat: np.ndarray | None = None) -> BmpWritePlan:
    """The one decision about how `doc` becomes a BMP.

    `flat` is only needed to settle 24-vs-32bpp for a truecolour document, and
    to re-index one that is going back into its own palette. `losses(doc)`
    calls this with `flat=None`: every entry in `drops` is answerable from the
    document's palette, offsets and provenance alone, and `losses()` has to
    stay flatten-free, since it runs on every save and a document large enough
    to be worth warning about is not one worth flattening twice just to ask.

    **The one place the two calls can disagree, stated so it is a decision
    rather than a surprise.** For a document being written back into the
    palette it was opened out of, `drops` assumes the writeback will succeed,
    because that is what the window has already promised on the status bar
    ("saving puts it back in its own palette unless off-palette colours are
    used"). If the document has since outgrown that palette the save actually
    goes out as truecolour and keeps its alpha, so the palette-transparency
    sentence over-reports. Over-reporting a loss that does not happen is the
    safe direction of that error; under-reporting one that does is the class
    of silent rewrite this program exists to prevent.
    """
    source_palette, depth = _effective_palette(doc)
    palette = source_palette
    indices: np.ndarray | None = None
    indexed = palette is not None
    bit_count: int | None = _bmp_depth(depth) if indexed else None

    if flat is not None and indexed and doc.kind is PixelKind.RGBA8:
        writeback = writeback_to_source_palette(doc, flat)
        if writeback is None:
            # The content has genuinely outgrown the palette, so the file goes
            # out as truecolour rather than the pixels being requantised.
            indexed, palette, bit_count = False, None, None
        else:
            indices = writeback.indices
            palette = writeback.palette
            bit_count = _bmp_depth(writeback.bit_depth)
    elif flat is not None and indexed:
        indices = flat

    if flat is not None and not indexed:
        bit_count = 32 if (flat[:, :, 3] != 255).any() else 24

    # **Every sentence below is read off `source_palette`, not off whatever the
    # writeback settled on**, so `losses(doc)` and the real save agree without
    # `losses` ever having to flatten.
    drops: list[str] = []
    if doc.offsets is not None:
        drops.append(OFFSETS_LOST)
    if source_palette is not None and (source_palette.alphas != 255).any():
        # Read off the palette, never off a pixel scan for whether the
        # transparent index is actually in use: that scan is exactly what
        # `losses()` must not do.
        drops.append(PALETTE_ALPHA_LOST)
    if doc.source is not None:
        # grAb is excluded because the offsets sentence covers it, the timing
        # chunks because the timing sentence does, and the colour chunks
        # because the profile sentence does: said twice reads as two losses.
        timing_chunks = png_doc.still_timing_chunks(doc)
        names = sorted(
            {
                name
                for name, _payload in doc.source.ancillary
                if name != GRAB_CHUNK_TYPE
                and name not in timing_chunks
                and name not in COLOR_CHUNK_TYPES
            }
        )
        if names:
            drops.append(METADATA_LOST.format(chunks=", ".join(names)))
    # A 32-bit BMP's header says sRGB and the others say nothing, which a
    # viewer reads the same way, so one sentence fits both.
    profile = profile_loss(doc.color_profile)
    if profile is not None:
        drops.append(profile)
    timing = png_doc.still_timing_loss(doc)
    if timing is not None:
        drops.append(timing)
    if source_palette is not None and depth == 2:
        drops.append(TWO_BIT_WIDENED)

    return BmpWritePlan(
        indexed=indexed,
        bit_count=bit_count,
        palette=palette,
        drops=tuple(drops),
        indices=indices,
    )


def losses(doc: Document) -> tuple[str, ...]:
    """What saving `doc` to a BMP would not carry across. Empty means nothing.

    Part of the four-member contract every codec in this program implements
    (`load`, `save`, `FORMAT_NAME`, `losses`). Mandatory rather than optional
    on purpose: an optional hook lets a codec that never implemented it claim
    losslessness by omission, which is the opposite of what this seam is for.
    """
    return _write_plan(doc).drops


# ----------------------------------------------------------------------
# BMP -> Document
# ----------------------------------------------------------------------


def document_from_bmp(img: BmpImage, path: str | None = None) -> Document:
    """Build an editable Document from a decoded BMP.

    `path` is accepted for symmetry with `png_doc.document_from_png` and
    deliberately unused: recording it would mean a `SourceInfo`, and see the
    module docstring for why a BMP-loaded document has none.
    """
    if img.palette is not None:
        palette = Palette.from_rgb_bytes(img.palette)
        pixels = np.ascontiguousarray(img.pixels)
        kind = PixelKind.INDEX8
        save_bit_depth = img.bit_depth
    else:
        palette = None
        pixels = np.ascontiguousarray(img.pixels)
        kind = PixelKind.RGBA8
        save_bit_depth = 8

    doc = Document(
        size=Size(img.width, img.height),
        kind=kind,
        layers=[Layer(pixels=pixels, name="Background")],
        palette=palette,
        save_bit_depth=save_bit_depth,
        active_index=0,
        source=None,
        warnings=list(img.warnings),
    )
    doc.validate()
    return doc


# ----------------------------------------------------------------------
# Document -> BMP
# ----------------------------------------------------------------------


def document_to_bmp(doc: Document) -> BmpImage:
    """Render a Document to the BmpImage the codec writes.

    Ordering mirrors `document_to_png` because the ordering is load-bearing
    rather than incidental: the depth is synced and the document validated
    before anything reads either, and the writeback into a source palette is
    asked before the depth is chosen, since it decides that depth.
    """
    doc.sync_save_bit_depth()
    doc.validate()

    flat = save_flatten(doc)
    plan = _write_plan(doc, flat)

    if plan.indexed:
        if plan.palette is None or plan.indices is None:
            raise BmpError("indexed document has no palette to encode")
        pixels = np.ascontiguousarray(plan.indices)
        palette_bytes: bytes | None = plan.palette.to_rgb_bytes()
        # An index past a short palette's end gets opaque black, as decode pads it.
        largest = int(pixels.max()) if pixels.size else 0
        palette_bytes = palette_bytes.ljust(3 * (largest + 1), b"\0")
    else:
        pixels = np.ascontiguousarray(flat)
        palette_bytes = None

    return BmpImage(
        width=doc.size.w,
        height=doc.size.h,
        bit_depth=plan.bit_count,
        pixels=pixels,
        palette=palette_bytes,
        warnings=list(doc.warnings),
    )


# ----------------------------------------------------------------------
# File-level entry points
# ----------------------------------------------------------------------


def load(path: str | os.PathLike) -> Document:
    """Read a BMP file into an editable Document."""
    path = Path(path)
    return document_from_bmp(decode(path.read_bytes()), path=str(path))


def refusal(doc: Document) -> str | None:
    """None: BMP writes any document the model can hold."""
    return None


def save(doc: Document, path: str | os.PathLike) -> None:
    """Write a Document to a BMP file, atomically."""
    write_bytes(Path(path), encode(document_to_bmp(doc)))
