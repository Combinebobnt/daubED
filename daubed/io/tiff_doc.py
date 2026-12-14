"""Document <-> TIFF bridge, mirroring `bmp_doc.py`'s shape.

TIFF is here for interchange: it is what print, scan and photo-tool pipelines
hand you, and what GIMP, Photoshop and ImageMagick all round-trip. Its palette
story is weaker than PNG's or BMP's, because a TIFF `ColorMap` is mandated to
hold exactly `3 * 2**BitsPerSample` entries, so there is no original palette
length to preserve: a 5-colour palette saved at 4 bits reloads as 16 entries.
Indices, palette RGB and bit depth all survive, which is what earns it a corpus
leg beside BMP's; sprite offsets and per-index alpha do not.

**`doc.source` stays `None` on every TIFF load**, for the reason `bmp_doc.py`
sets out at length: `SourceInfo.color_type` and `bit_depth` are typed as PNG's
own integers and `choose_color_type`'s `source_type == 6` branch never narrows,
so a TIFF-opened RGBA document would export to PNG with an alpha channel it may
not need. `source=None` takes the narrowing `6 if has_alpha else 2` branch.

**Resolution is dropped with a load warning.** `Document` has no DPI field, and
adding one would touch `validate()`, the native manifest and the history tier,
which is a larger change than a codec. The warning is a load-time one: what
`losses()` knows of a document's past comes from its provenance, and a
TIFF-opened document has none. The file a save replaces is the one other thing
it reads, and only for its page count.

**What TIFF cannot hold, and therefore what `losses` reports**: sprite offsets,
per-index palette transparency, any PNG metadata the document arrived with,
and a one-layer document's frame delay or loop count. A save over a file
holding several pages also replaces them all with this one image, which
`losses(doc, target=)` counts from that file's IFD chain alone, never its
pixels: nothing is kept on the document, since only a save over a file
holding the pages destroys them.
`_write_plan` is the one place any of that is decided, so the sentence the save
dialog shows and the bytes the encoder writes cannot drift apart.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from daubed.core.color_profile import (
    COLOR_CHUNK_TYPES,
    embeddable_icc,
    profile_from_icc,
    profile_loss,
)
from daubed.core.convert import effective_save_palette as _effective_palette
from daubed.core.convert import writeback_to_source_palette
from daubed.core.document import Document, save_flatten
from daubed.core.geometry import Size
from daubed.core.layer import Layer, PixelKind
from daubed.core.palette import Palette
from daubed.io import png_doc, tiff_codec
from daubed.io.atomic import write_bytes
from daubed.io.ext_chunks import GRAB_CHUNK_TYPE
from daubed.io.tiff_codec import TiffError, TiffImage, decode, encode

#: `.tif` is what `ensure_extension` appends to a typed name; `.tiff` is
#: accepted on open and on an explicit save. **One `FORMATS` row, two
#: extensions**: split into two rows, `*.tif` would also match the `.tiff` row's
#: filter string and row order would silently decide the outcome.
EXTENSIONS = (".tif", ".tiff")
FORMAT_NAME = "TIFF image"

#: Written as well as read, so `save` and `losses` are part of the contract
#: `io/formats.py` enforces.
WRITABLE = True

OFFSETS_LOST = (
    "the sprite offsets this image carries have no place in a TIFF and will "
    "not be saved"
)
PALETTE_ALPHA_LOST = (
    "a TIFF colour map has no transparency, so this image's transparent and "
    "partly-transparent palette colours will be saved as solid colour"
)
METADATA_LOST = (
    "the PNG metadata this image arrived with ({chunks}) has no TIFF equivalent "
    "and will not be saved"
)
TWO_BIT_WIDENED = (
    "this program writes no 2-bit TIFF, so this 2-bit image will be saved as 4-bit"
)
TARGET_PAGES_REMOVED = (
    "the file being saved over holds {pages} pages, and this save replaces them "
    "all with this one image: a TIFF is saved as a single page"
)


@dataclass(frozen=True)
class TiffWritePlan:
    """How a document becomes a TIFF, decided once and read by both callers.

    `losses()` and `document_to_tiff()` must read the same predicate or the
    dialog will one day describe a file the encoder does not write, so neither
    decides anything for itself.
    """

    indexed: bool
    bit_depth: int | None  # None only when `flat` was withheld and the
    # document writes as truecolour, where 24-vs-32 is a fact about the pixels
    palette: Palette | None
    drops: tuple[str, ...]  # what `losses()` returns, verbatim
    # The re-indexed pixels when the document is going back into a palette it
    # was opened out of, carried so the colour lookup is not run twice.
    indices: np.ndarray | None = field(default=None, compare=False, repr=False)


def _tiff_depth(depth: int) -> int:
    """A 2-bit document writes at 4: a widening that loses no content, but
    still an unrequested format change, so it is reported."""
    return 4 if depth == 2 else depth


def _check_fits(palette: Palette, depth: int) -> None:
    """A `ColorMap` sized from the depth while the palette is longer would drop
    entries off the end and write a plausible wrong image. `sync_save_bit_depth`
    and `validate` make this unreachable, which is why it gets a named error
    rather than a silent truncation."""
    if len(palette.entries) > 1 << depth:
        raise TiffError(
            f"{len(palette.entries)} palette entries do not fit a {depth}-bit TIFF"
        )


def _write_plan(
    doc: Document, flat: np.ndarray | None = None, *, target_pages: int | None = None
) -> TiffWritePlan:
    """The one decision about how `doc` becomes a TIFF.

    `flat` is only needed to settle RGB-vs-RGBA for a truecolour document, and
    to re-index one that is going back into its own palette. `losses(doc)`
    calls this with `flat=None`: every entry in `drops` but the pages sentence
    is answerable from the document's palette, offsets and provenance alone,
    and `losses()` runs on every save, so it must not flatten. That sentence
    comes from `target_pages`, the page count of the file being saved over,
    which the caller supplies; the encoder never passes it.

    **The one place the two calls can disagree, stated so it is a decision.**
    For a document being written back into the palette it was opened out of,
    `drops` assumes the writeback will succeed, because that is what the
    window has already promised on the status bar. If the document has since
    outgrown that palette the save goes out as truecolour and keeps its alpha,
    so the palette-transparency sentence over-reports. Over-reporting a loss
    that does not happen is the safe direction; under-reporting one that does
    is the silent rewrite this program exists to prevent.
    """
    source_palette, depth = _effective_palette(doc)
    palette = source_palette
    indices: np.ndarray | None = None
    indexed = palette is not None
    bit_depth: int | None = _tiff_depth(depth) if indexed else None

    if flat is not None and indexed and doc.kind is PixelKind.RGBA8:
        writeback = writeback_to_source_palette(doc, flat)
        if writeback is None:
            # The content has outgrown the palette, so the file goes out as
            # truecolour rather than the pixels being requantised.
            indexed, palette, bit_depth = False, None, None
        else:
            indices = writeback.indices
            palette = writeback.palette
            bit_depth = _tiff_depth(writeback.bit_depth)
    elif flat is not None and indexed:
        indices = flat

    if indexed and palette is not None and bit_depth is not None:
        _check_fits(palette, bit_depth)

    if flat is not None and not indexed:
        bit_depth = 32 if (flat[:, :, 3] != 255).any() else 24

    drops: list[str] = []
    # One page over one page is an ordinary overwrite: naming it would fire on
    # routine saves and train the warning away.
    if target_pages is not None and target_pages >= 2:
        capped = target_pages >= tiff_codec.MAX_PEEK_PAGES
        pages = f"at least {target_pages}" if capped else str(target_pages)
        drops.append(TARGET_PAGES_REMOVED.format(pages=pages))
    # Every sentence below is read off `source_palette`, not off whatever the
    # writeback settled on, so `losses(doc)` and the real save agree.
    if doc.offsets is not None:
        drops.append(OFFSETS_LOST)
    if source_palette is not None and (source_palette.alphas != 255).any():
        # Read off the palette, never off a pixel scan for whether the
        # transparent index is in use: that scan is what `losses()` avoids.
        drops.append(PALETTE_ALPHA_LOST)
    if doc.source is not None:
        # grAb is excluded because the offsets sentence covers it, the timing
        # chunks because the timing sentence does, and the colour chunks
        # because the profile is written, or named below when it cannot be.
        skip = {GRAB_CHUNK_TYPE, *COLOR_CHUNK_TYPES, *png_doc.still_timing_chunks(doc)}
        names = sorted({n for n, _payload in doc.source.ancillary if n not in skip})
        if names:
            drops.append(METADATA_LOST.format(chunks=", ".join(names)))
    profile = profile_loss(doc.color_profile, holds_icc=True)
    if profile is not None:
        drops.append(profile)
    timing = png_doc.still_timing_loss(doc)
    if timing is not None:
        drops.append(timing)
    if source_palette is not None and depth == 2:
        drops.append(TWO_BIT_WIDENED)

    return TiffWritePlan(
        indexed=indexed,
        bit_depth=bit_depth,
        palette=palette,
        drops=tuple(drops),
        indices=indices,
    )


#: `formats.losses_for` passes `target=` the destination path, since the other
#: pages a save over a multi-page file destroys are known only to that file.
LOSSES_READ_TARGET = True


def losses(doc: Document, *, target: str | os.PathLike | None = None) -> tuple[str, ...]:
    """What saving `doc` to a TIFF (at `target`, if given) would not carry
    across. Empty means nothing.

    `target`'s IFD chain is walked, never its pixels, for the pages a save
    over it would replace; a missing or unreadable file has none."""
    pages = tiff_codec.peek_page_count(target) if target is not None else None
    return _write_plan(doc, target_pages=pages).drops


# ----------------------------------------------------------------------
# TIFF -> Document
# ----------------------------------------------------------------------


def document_from_tiff(img: TiffImage, path: str | None = None) -> Document:
    """Build an editable Document from a decoded TIFF.

    `path` is accepted for symmetry with `png_doc.document_from_png` and
    deliberately unused: recording it would mean a `SourceInfo`.
    """
    pixels = np.ascontiguousarray(img.pixels)
    if img.palette is not None:
        palette = Palette.from_rgb_bytes(img.palette)
        kind = PixelKind.INDEX8
        save_bit_depth = img.bit_depth
    else:
        palette = None
        kind = PixelKind.RGBA8
        save_bit_depth = 8
    color_profile, profile_warnings = profile_from_icc(img.icc, greyscale=img.greyscale)

    doc = Document(
        size=Size(img.width, img.height),
        kind=kind,
        layers=[Layer(pixels=pixels, name="Background")],
        palette=palette,
        save_bit_depth=save_bit_depth,
        active_index=0,
        source=None,
        color_profile=color_profile,
        warnings=list(img.warnings) + profile_warnings,
    )
    doc.validate()
    return doc


# ----------------------------------------------------------------------
# Document -> TIFF
# ----------------------------------------------------------------------


def document_to_tiff(doc: Document) -> TiffImage:
    """Render a Document to the TiffImage the codec writes.

    Ordering mirrors `document_to_bmp` because it is load-bearing: the depth is
    synced and the document validated before anything reads either, and the
    writeback into a source palette is asked before the kind branch, since it
    decides the depth.
    """
    doc.sync_save_bit_depth()
    doc.validate()

    flat = save_flatten(doc)
    plan = _write_plan(doc, flat)

    if plan.indexed:
        if plan.palette is None or plan.indices is None or plan.bit_depth is None:
            raise TiffError("indexed document has no palette to encode")
        pixels = np.ascontiguousarray(plan.indices)
        palette_bytes: bytes | None = plan.palette.to_rgb_bytes()
    else:
        pixels = np.ascontiguousarray(flat)
        palette_bytes = None

    return TiffImage(
        width=doc.size.w,
        height=doc.size.h,
        bit_depth=plan.bit_depth,
        pixels=pixels,
        palette=palette_bytes,
        warnings=list(doc.warnings),
        icc=embeddable_icc(doc.color_profile),
    )


# ----------------------------------------------------------------------
# File-level entry points
# ----------------------------------------------------------------------


def load(path: str | os.PathLike) -> Document:
    """Read the first page of a TIFF file into an editable Document."""
    path = Path(path)
    return document_from_tiff(decode(path.read_bytes()), path=str(path))


def refusal(doc: Document) -> str | None:
    """None: TIFF writes any document the model can hold."""
    return None


def save(doc: Document, path: str | os.PathLike) -> None:
    """Write a Document to a TIFF file, atomically."""
    write_bytes(Path(path), encode(document_to_tiff(doc)))
