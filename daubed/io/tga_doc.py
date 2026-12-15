"""Document <-> TGA bridge, mirroring `bmp_doc.py`'s shape.

TGA sits in the same tier as BMP rather than with the import-once doors: its
8-bit colour-mapped mode carries indices and colour map the way PNG's `PLTE`
does, so it maps onto this program's central invariant rather than fighting
it, and it is the interchange format the older texture pipelines this
program's users work alongside expect. `tga_codec.py` records why the codec
is this project's own rather than Pillow's.

**One thing TGA holds that BMP cannot, and one it does not.** A TGA colour
map can be 32 bits per entry, so a *loaded* file's per-index alpha reaches the
document as real palette transparency, which no BMP can carry. Saving does not
write that back: `tga_codec` writes 24-bit colour maps, because a 32-bit one
produces a file Pillow itself refuses to open, so the alpha is a reported loss
rather than a compatibility gamble taken on the user's behalf.

**`doc.source` stays `None` on every TGA load**, for the reason `bmp_doc.py`'s
own docstring sets out at length: `SourceInfo.color_type` and `bit_depth` are
typed as *PNG's* integers and are read unguarded by `choose_color_type`, and a
32-bit TGA that declares an alpha channel but happens to be fully opaque would
be pinned to colour type 6 forever if it were mapped onto one.

**What TGA cannot hold, and therefore what `losses` reports**: sprite offsets,
per-index colour map transparency, any PNG metadata the document arrived with,
a one-layer document's frame delay or loop count, and any indexed depth below
8, since the format has no sub-8-bit mode at all. `_write_plan` is the one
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
from daubed.io.ext_chunks import GRAB_CHUNK_TYPE
from daubed.io.tga_codec import TgaError, TgaImage, decode, encode

#: The extension, and what the program calls a file carrying it. The dialog
#: labels are derived from this rather than written out again, so there is one
#: place a format states its own name.
EXTENSION = ".tga"
FORMAT_NAME = "TGA image"

#: Written as well as read, so the `save` and `losses` members below
#: are part of the contract `io/formats.py` enforces.
WRITABLE = True

#: The sentences `losses` returns. Named so tests and the window can match on
#: them without restating the wording, and phrased as what happens to the file
#: rather than as a property of the format.
OFFSETS_LOST = (
    "the sprite offsets this image carries have no place in a TGA and will "
    "not be saved"
)
PALETTE_ALPHA_LOST = (
    "a TGA colour map is written with no transparency, so this image's "
    "transparent and partly-transparent palette colours will be saved as "
    "solid colour"
)
METADATA_LOST = (
    "the PNG metadata this image arrived with ({chunks}) has no TGA equivalent "
    "and will not be saved"
)
DEPTH_WIDENED = (
    "TGA has no indexed mode below 8 bits, so this {depth}-bit image will be "
    "saved as 8-bit"
)

#: The only indexed depth the format has. Named rather than written as a bare
#: 8 in three places, since it is the same fact each time.
INDEXED_DEPTH = 8


@dataclass(frozen=True)
class TgaWritePlan:
    """How a document becomes a TGA, decided once and read by both callers.

    `losses()` and `document_to_tga()` must read the same predicate or the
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


def _write_plan(doc: Document, flat: np.ndarray | None = None) -> TgaWritePlan:
    """The one decision about how `doc` becomes a TGA.

    `flat` is only needed to settle 24-vs-32bpp for a truecolour document, and
    to re-index one that is going back into its own palette. `losses(doc)`
    calls this with `flat=None`: every entry in `drops` is answerable from the
    document's palette, offsets and provenance alone, and `losses()` has to
    stay flatten-free, since it runs on every save.

    The one place the two calls can disagree is the same one `bmp_doc` records
    and for the same reason: for a document being written back into the palette
    it was opened out of, `drops` assumes the writeback will succeed. If the
    content has outgrown that palette the save goes out as truecolour and keeps
    its alpha, so the palette-transparency sentence over-reports. Over-reporting
    a loss that does not happen is the safe direction of that error.
    """
    source_palette, depth = _effective_palette(doc)
    palette = source_palette
    indices: np.ndarray | None = None
    indexed = palette is not None
    bit_count: int | None = INDEXED_DEPTH if indexed else None

    if flat is not None and indexed and doc.kind is PixelKind.RGBA8:
        writeback = writeback_to_source_palette(doc, flat)
        if writeback is None:
            # The content has genuinely outgrown the palette, so the file goes
            # out as truecolour rather than the pixels being requantised.
            indexed, palette, bit_count = False, None, None
        else:
            indices = writeback.indices
            palette = writeback.palette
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
    profile = profile_loss(doc.color_profile)
    if profile is not None:
        drops.append(profile)
    timing = png_doc.still_timing_loss(doc)
    if timing is not None:
        drops.append(timing)
    if source_palette is not None and depth < INDEXED_DEPTH:
        drops.append(DEPTH_WIDENED.format(depth=depth))

    return TgaWritePlan(
        indexed=indexed,
        bit_count=bit_count,
        palette=palette,
        drops=tuple(drops),
        indices=indices,
    )


def losses(doc: Document) -> tuple[str, ...]:
    """What saving `doc` to a TGA would not carry across. Empty means nothing.

    Part of the four-member contract every codec in this program implements
    (`load`, `save`, `FORMAT_NAME`, `losses`). Mandatory rather than optional
    on purpose: an optional hook lets a codec that never implemented it claim
    losslessness by omission, which is the opposite of what this seam is for.
    """
    return _write_plan(doc).drops


# ----------------------------------------------------------------------
# TGA -> Document
# ----------------------------------------------------------------------


def document_from_tga(img: TgaImage, path: str | None = None) -> Document:
    """Build an editable Document from a decoded TGA.

    `path` is accepted for symmetry with `png_doc.document_from_png` and
    deliberately unused: recording it would mean a `SourceInfo`, and see the
    module docstring for why a TGA-loaded document has none.
    """
    if img.palette is not None:
        # `palette_alphas` is the per-index alpha of a 32-bit colour map, which
        # arrives as palette transparency the same way a PNG's tRNS does.
        palette = Palette.from_rgb_bytes(img.palette, img.palette_alphas)
        kind = PixelKind.INDEX8
    else:
        palette = None
        kind = PixelKind.RGBA8

    doc = Document(
        size=Size(img.width, img.height),
        kind=kind,
        layers=[Layer(pixels=np.ascontiguousarray(img.pixels), name="Background")],
        palette=palette,
        save_bit_depth=INDEXED_DEPTH,
        active_index=0,
        source=None,
        warnings=list(img.warnings),
    )
    doc.validate()
    return doc


# ----------------------------------------------------------------------
# Document -> TGA
# ----------------------------------------------------------------------


def document_to_tga(doc: Document) -> TgaImage:
    """Render a Document to the TgaImage the codec writes.

    Ordering mirrors `document_to_bmp` because the ordering is load-bearing
    rather than incidental: the depth is synced and the document validated
    before anything reads either, and the writeback into a source palette is
    asked before the pixels are read, since it decides what they are.
    """
    doc.sync_save_bit_depth()
    doc.validate()

    flat = save_flatten(doc)
    plan = _write_plan(doc, flat)

    if plan.indexed:
        if plan.palette is None or plan.indices is None:
            raise TgaError("indexed document has no palette to encode")
        pixels = np.ascontiguousarray(plan.indices)
        # The palette's own alpha stops here rather than at the encoder: a
        # 24-bit colour map has nowhere to put it, and `losses` has already
        # said so.
        palette_bytes: bytes | None = plan.palette.to_rgb_bytes()
        # An index past a short palette's end gets opaque black, as decode pads it.
        largest = int(pixels.max()) if pixels.size else 0
        palette_bytes = palette_bytes.ljust(3 * (largest + 1), b"\0")
    else:
        pixels = np.ascontiguousarray(flat)
        palette_bytes = None

    return TgaImage(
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
    """Read a TGA file into an editable Document."""
    path = Path(path)
    return document_from_tga(decode(path.read_bytes()), path=str(path))


def refusal(doc: Document) -> str | None:
    """None: TGA writes any document the model can hold."""
    return None


def save(doc: Document, path: str | os.PathLike) -> None:
    """Write a Document to a TGA file, atomically."""
    write_bytes(Path(path), encode(document_to_tga(doc)))
