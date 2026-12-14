"""Document <-> PCX bridge, mirroring `tga_doc.py`'s shape.

**An import/export door, not the corpus round-trip tier.** PCX's pixels are
lossless the way BMP's and TGA's are, but its palette is not: a version 5 file
stores exactly 256 entries behind its `0x0C` marker and the sub-8-bit modes
store exactly 16, so a document with a 5-colour palette cannot come back with
one. BMP's `biClrUsed` and TGA's colour map length both carry that count and
PCX has no field for it, which is why a handful of synthetic fixtures rather
than a corpus leg is the right bar here. `pcx_codec.py` records why the codec
is this project's own rather than Pillow's.

It earns a place ahead of the rest of the format backlog for one reason:
`.pcx` was the interchange format the DeuTex-era Doom tooling actually used,
before the PNG-based pipelines took over, so it is what the older asset
archives this program's users work through are full of.

**`doc.source` stays `None` on every PCX load**, for the reason `bmp_doc.py`'s
own docstring sets out at length: `SourceInfo.color_type` and `bit_depth` are
typed as *PNG's* integers and are read unguarded by `choose_color_type`.

**What PCX cannot hold, and therefore what `losses` reports**: sprite offsets,
transparency of any kind (there is no alpha channel and no per-index alpha at
any depth), the palette's own length, any PNG metadata the document arrived
with, a one-layer document's frame delay or loop count, and any indexed depth
below 8, since the sub-8-bit modes are ones this program reads and does not
write. `_write_plan` is the one place any of that is decided, so the sentence
the save dialog shows and the bytes the encoder writes cannot drift apart.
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
from daubed.io.pcx_codec import PcxError, PcxImage, decode, encode

#: The extension, and what the program calls a file carrying it. The dialog
#: labels are derived from this rather than written out again, so there is one
#: place a format states its own name.
EXTENSION = ".pcx"
FORMAT_NAME = "PCX image"

#: Written as well as read, so the `save` and `losses` members below
#: are part of the contract `io/formats.py` enforces.
WRITABLE = True

#: The sentences `losses` returns. Named so tests and the window can match on
#: them without restating the wording, and phrased as what happens to the file
#: rather than as a property of the format.
OFFSETS_LOST = (
    "the sprite offsets this image carries have no place in a PCX and will "
    "not be saved"
)
PALETTE_ALPHA_LOST = (
    "a PCX palette has no transparency, so this image's transparent and "
    "partly-transparent palette colours will be saved as solid colour"
)
ALPHA_LOST = (
    "a PCX has no alpha channel, so any transparency in this image will be "
    "saved as solid colour"
)
PALETTE_PADDED = (
    "a PCX always stores 256 palette entries, so this image's {entries}-colour "
    "palette will be saved padded out to 256"
)
METADATA_LOST = (
    "the PNG metadata this image arrived with ({chunks}) has no PCX equivalent "
    "and will not be saved"
)
DEPTH_WIDENED = (
    "this program writes 8-bit PCXs, so this {depth}-bit image will be saved "
    "as 8-bit"
)

#: The only indexed depth this program writes, and the fixed length of the
#: palette it writes alongside it.
INDEXED_DEPTH = 8
PALETTE_ENTRIES = 256


@dataclass(frozen=True)
class PcxWritePlan:
    """How a document becomes a PCX, decided once and read by both callers.

    `losses()` and `document_to_pcx()` must read the same predicate or the
    dialog will one day describe a file the encoder does not write, so neither
    decides anything for itself: they both ask for one of these.
    """

    indexed: bool
    bit_count: int  # 8 indexed or 24 truecolour: PCX has no 32-bit mode, so
    # unlike BMP's and TGA's plans this is answerable without the pixels
    palette: Palette | None
    drops: tuple[str, ...]  # what `losses()` returns, verbatim
    # The re-indexed pixels when the document is going back into a palette it
    # was opened out of. Carried here rather than recomputed by the
    # caller because recomputing means running the whole colour lookup twice,
    # and because a second computation is a second chance to disagree.
    indices: np.ndarray | None = field(default=None, compare=False, repr=False)


def _write_plan(doc: Document, flat: np.ndarray | None = None) -> PcxWritePlan:
    """The one decision about how `doc` becomes a PCX.

    `flat` is only needed to re-index a document going back into its own
    palette; unlike BMP's and TGA's plans it settles no depth, since PCX's
    only truecolour mode is 24-bit. `losses(doc)` calls this with `flat=None`:
    every entry in `drops` is answerable from the document's palette, offsets
    and provenance alone, and `losses()` has to stay flatten-free, since it
    runs on every save.

    The one place the two calls can disagree is the same one `tga_doc` records
    and for the same reason: for a document being written back into the palette
    it was opened out of, `drops` assumes the writeback will succeed. If the
    content has outgrown that palette the save goes out as truecolour, where
    the palette sentences over-report and `ALPHA_LOST` is not said at all. The
    over-report is the safe direction; the missing sentence is covered in that
    case by the palette-transparency one whenever there was any transparency to
    lose.
    """
    source_palette, depth = _effective_palette(doc)
    palette = source_palette
    indices: np.ndarray | None = None
    indexed = palette is not None
    bit_count = INDEXED_DEPTH if indexed else 24

    if flat is not None and indexed and doc.kind is PixelKind.RGBA8:
        writeback = writeback_to_source_palette(doc, flat)
        if writeback is None:
            # The content has genuinely outgrown the palette, so the file goes
            # out as truecolour rather than the pixels being requantised.
            indexed, palette, bit_count = False, None, 24
        else:
            indices = writeback.indices
            palette = writeback.palette
    elif flat is not None and indexed:
        indices = flat

    # **Every sentence below is read off `source_palette`, not off whatever the
    # writeback settled on**, so `losses(doc)` and the real save agree without
    # `losses` ever having to flatten.
    drops: list[str] = []
    if doc.offsets is not None:
        drops.append(OFFSETS_LOST)
    if source_palette is None:
        # Said for every truecolour document rather than only for one whose
        # pixels carry alpha, the same kind-level answer `webp_doc.losses`
        # gives: finding out which it is means a pixel scan, and a scan is what
        # this function must not do.
        drops.append(ALPHA_LOST)
    else:
        if (source_palette.alphas != 255).any():
            # Read off the palette, never off a pixel scan for whether the
            # transparent index is actually in use: that scan is exactly what
            # `losses()` must not do.
            drops.append(PALETTE_ALPHA_LOST)
        if len(source_palette) != PALETTE_ENTRIES:
            drops.append(PALETTE_PADDED.format(entries=len(source_palette)))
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

    return PcxWritePlan(
        indexed=indexed,
        bit_count=bit_count,
        palette=palette,
        drops=tuple(drops),
        indices=indices,
    )


def losses(doc: Document) -> tuple[str, ...]:
    """What saving `doc` to a PCX would not carry across. Empty means nothing.

    Part of the four-member contract every codec in this program implements
    (`load`, `save`, `FORMAT_NAME`, `losses`). Mandatory rather than optional
    on purpose: an optional hook lets a codec that never implemented it claim
    losslessness by omission, which is the opposite of what this seam is for.
    """
    return _write_plan(doc).drops


# ----------------------------------------------------------------------
# PCX -> Document
# ----------------------------------------------------------------------


def document_from_pcx(img: PcxImage, path: str | None = None) -> Document:
    """Build an editable Document from a decoded PCX.

    The loaded depth is kept as `save_bit_depth` rather than promoted to 8,
    unlike `tga_doc`'s: a 4-bit EGA file re-saved as PNG should still come out
    4-bit, and saving it back to PCX reports the widening through
    `DEPTH_WIDENED` instead of having silently forgotten it.

    `path` is accepted for symmetry with `png_doc.document_from_png` and
    deliberately unused: recording it would mean a `SourceInfo`, and see the
    module docstring for why a PCX-loaded document has none.
    """
    if img.palette is not None:
        palette = Palette.from_rgb_bytes(img.palette)
        kind = PixelKind.INDEX8
        depth = img.bit_depth
    else:
        palette = None
        kind = PixelKind.RGBA8
        depth = 8

    doc = Document(
        size=Size(img.width, img.height),
        kind=kind,
        layers=[Layer(pixels=np.ascontiguousarray(img.pixels), name="Background")],
        palette=palette,
        save_bit_depth=depth,
        active_index=0,
        source=None,
        warnings=list(img.warnings),
    )
    doc.validate()
    return doc


# ----------------------------------------------------------------------
# Document -> PCX
# ----------------------------------------------------------------------


def document_to_pcx(doc: Document) -> PcxImage:
    """Render a Document to the PcxImage the codec writes.

    Ordering mirrors `document_to_tga` because the ordering is load-bearing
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
            raise PcxError("indexed document has no palette to encode")
        pixels = np.ascontiguousarray(plan.indices)
        # The palette's own alpha stops here rather than at the encoder, and so
        # does its length: PCX has nowhere to put either, and `losses` has
        # already said so.
        palette_bytes: bytes | None = plan.palette.to_rgb_bytes()
    else:
        pixels = np.ascontiguousarray(flat)
        palette_bytes = None

    return PcxImage(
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
    """Read a PCX file into an editable Document."""
    path = Path(path)
    return document_from_pcx(decode(path.read_bytes()), path=str(path))


def refusal(doc: Document) -> str | None:
    """None: PCX writes any document the model can hold."""
    return None


def save(doc: Document, path: str | os.PathLike) -> None:
    """Write a Document to a PCX file, atomically."""
    write_bytes(Path(path), encode(document_to_pcx(doc)))
