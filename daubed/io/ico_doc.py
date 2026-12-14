"""Document <-> ICO bridge, and the shared half of the `.cur` one.

**Reading takes cursor-ness from the file, never from the extension**, so
`cur_doc` loads through `document_from_bytes` below unchanged. Writing is where
the two extensions part: an icon has nowhere to keep sprite offsets, while a
cursor stores them as its hotspot, and `refusal(doc)` is asked without the path
(`losses` sees it only to read the file being replaced, never to decide
cursor-ness). So each extension has its own module, and both write through
`document_to_ico(doc, cursor=...)` here.

**A save is one entry at the image's own size, as a bare DIB.** Nothing is
resampled, so a side over 256 is refused rather than shrunk. An indexed image
stays indexed at its own depth, with the AND mask set wherever a pixel's index
is fully transparent, unless its palette has partly transparent colours, which
only a 32-bit entry can carry. Truecolour is always 32-bit. A document opened
from several sizes carries the others as `other_icon_sizes`, which `losses`
names and a successful save clears, since the file it wrote holds no others.

**`losses` also reads the directory of the file being saved over** (never its
payloads), because after a Save As elsewhere the original's other sizes live
only in that file: saving back over it, or saving any image over some other
multi-size icon, would otherwise destroy them unnamed. When that file holds
two or more images, its sentence names every one but the image this save
replaces, and stands in for the `other_icon_sizes` one rather than joining it.

**Every fully transparent colour is written black**: each alpha-0 palette entry,
used or not, and the RGB of each alpha-0 pixel in a 32-bit entry. A reader that
draws through the AND mask XORs that colour over the background, so anything
but black tints what shows through. `losses` names it whenever a colour changes.

**Routing happens here, at the Document level, because the two payload kinds
want different bridges.** A PNG payload goes through `png_codec` and
`png_doc.document_from_png`, which keeps its `tRNS`, ancillary chunks and
original palette length. A DIB payload goes through `ico_codec.decode_dib` and
`document_from_ico` below.

**`doc.source` stays `None` on every load**, PNG payloads included: two `.ico`
files would otherwise behave differently on a later PNG export purely because
of an internal encoding detail the user cannot see. It is also the reason
`dds_doc.py` gives: `SourceInfo.color_type` is typed as PNG's integer, and
`choose_color_type`'s `source_type == 6` branch never narrows, so pinning a
32bpp icon to type 6 would make every later PNG export carry an alpha channel it
may not need.

**Warning order matters.** `main_window._report_warnings` shows only
`document.warnings[-1]`, so when an icon both drops sizes and widens to
truecolour the sizes sentence goes first and the widening last: the widening is
the one that changed the document the user is now editing.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from daubed.core.color_profile import COLOR_CHUNK_TYPES, profile_loss
from daubed.core.convert import effective_save_palette, writeback_to_source_palette
from daubed.core.document import Document, save_flatten
from daubed.core.flatten import _single_plain_layer
from daubed.core.geometry import Point, Size
from daubed.core.layer import Layer, PixelKind
from daubed.core.palette import Palette
from daubed.io import png_codec, png_doc
from daubed.io.atomic import write_bytes
from daubed.io.ext_chunks import GRAB_CHUNK_TYPE
from daubed.io.ico_codec import (
    MAX_SIDE,
    IcoEntry,
    IcoImage,
    IcoRefusal,
    decode_dib,
    describe_entries,
    encode_container,
    encode_dib,
    peek_directory,
    read_container,
)

#: The dialog label is `f"{FORMAT_NAME}s"`. `.cur` is `cur_doc`'s.
EXTENSION = ".ico"
FORMAT_NAME = "Windows icon"

#: Written as well as read, so `save` and `losses` below are part of the
#: contract `io/formats.py` enforces.
WRITABLE = True

#: The sentences `losses` returns, worded with `{noun}` ("icon" or "cursor")
#: since `cur_doc` shares them.
SIZE_REFUSED = (
    "a {width}x{height} image is too large for a Windows {noun}, which is at "
    "most 256x256; shrink it first with Image > Resize Image"
)
OFFSETS_LOST = (
    "the sprite offsets this image carries have no place in a Windows icon and "
    "will not be saved (a cursor, .cur, keeps them as its hotspot)"
)
HOTSPOT_CLAMPED = (
    "a cursor's hotspot must lie inside the image, so this image's offsets "
    "({x}, {y}) will be saved as the hotspot ({hx}, {hy})"
)
PARTIAL_ALPHA_WIDENED = (
    "an indexed Windows {noun} has no partial transparency, so this image will "
    "be saved as a 32-bit truecolour {noun} to keep its partly-transparent "
    "palette colours"
)
METADATA_LOST = (
    "the PNG metadata this image arrived with ({chunks}) has no Windows {noun} "
    "equivalent and will not be saved"
)
TWO_BIT_WIDENED = (
    "a Windows {noun} has no 2-bit mode, so this 2-bit image will be saved as 4-bit"
)
TRANSPARENT_ENTRY_BLACKENED = (
    "Windows mixes a see-through pixel's colour into whatever shows behind the "
    "{noun} unless that colour is black, so this image's fully transparent "
    "palette colours will be saved as black and will be black when the file is "
    "reopened"
)
TRANSPARENT_PIXEL_BLACKENED = (
    "Windows mixes a see-through pixel's colour into whatever shows behind the "
    "{noun} unless that colour is black, so the colour hidden under this "
    "image's fully transparent pixels will be saved as black and will be black "
    "when the file is reopened"
)
OTHER_SIZES_DROPPED = (
    "the file this image was opened from also holds other sizes ({sizes}), "
    "which will not be saved: a Windows {noun} is saved as this one image only"
)
TARGET_SIZES_REMOVED = (
    "the file being saved over also holds other sizes ({sizes}), which this "
    "save will remove: a Windows {noun} is saved as this one image only"
)

WIDENED_WARNING = (
    "this icon's transparency mask marks the same palette colour both "
    "transparent and opaque, which a palette cannot hold, so it was opened as "
    "truecolour"
)


def _indexed_document_parts(img: IcoImage):
    """(palette, pixels, kind, warning) for an indexed icon.

    The AND mask is per *pixel* but palette alpha is per *index*. When the
    indices under transparent pixels and the indices under opaque ones are
    disjoint, the icon is representable as-is and indices stay authoritative,
    which is the common case since icon authors reserve a background colour.
    Overlapping means one colour is transparent in one place and opaque in
    another, which no palette can say, so the pixels are built as RGBA here
    (there is no document yet, so `core.convert` has nothing to convert).
    """
    mask = img.and_mask
    indices = img.pixels
    if mask is None or not mask.any():
        return Palette.from_rgb_bytes(img.palette), indices, PixelKind.INDEX8, None

    transparent = np.unique(indices[mask])
    opaque = np.unique(indices[~mask])
    if not np.intersect1d(transparent, opaque).size:
        table = bytearray(b"\xff" * (int(transparent.max()) + 1))
        for index in transparent:
            table[int(index)] = 0
        palette = Palette.from_rgb_bytes(img.palette, bytes(table))
        return palette, indices, PixelKind.INDEX8, None

    palette = Palette.from_rgb_bytes(img.palette)
    rgba = np.ascontiguousarray(palette.lut_straight[indices])
    rgba[..., 3] = np.where(mask, 0, 255)
    return None, rgba, PixelKind.RGBA8, WIDENED_WARNING


def document_from_ico(img: IcoImage, path: str | None = None) -> Document:
    """Build an editable Document from a decoded DIB icon or cursor.

    `path` is accepted for symmetry with the other bridges and deliberately
    unused: recording it would mean a `SourceInfo`, and see the module
    docstring for why an icon-loaded document has none.
    """
    warnings = list(img.warnings)
    palette: Palette | None = None
    save_bit_depth = 8
    if img.palette is not None:
        palette, pixels, kind, widened = _indexed_document_parts(img)
        # The icon's own depth is kept rather than promoted to 8: a 16-colour
        # icon exported to PNG should come out 4-bit.
        save_bit_depth = img.bit_depth if kind is PixelKind.INDEX8 else 8
        if widened:
            warnings.append(widened)
    else:
        pixels = np.ascontiguousarray(img.pixels).copy()
        kind = PixelKind.RGBA8
        if not img.has_alpha and img.and_mask is not None:
            # 24bpp has no alpha of its own, and a 32bpp entry whose alpha bytes
            # are all zero relies on its mask instead. Where alpha *is* present
            # it wins: real 32bpp icons routinely ship a junk mask, and applying
            # it over a good alpha channel is the classic decoder bug.
            pixels[..., 3] = np.where(img.and_mask, 0, 255)

    doc = Document(
        size=Size(img.width, img.height),
        kind=kind,
        layers=[Layer(pixels=pixels, name="Background")],
        palette=palette,
        save_bit_depth=save_bit_depth,
        active_index=0,
        source=None,
        warnings=warnings,
    )
    if img.hotspot is not None:
        # A patch's (leftoffset, topoffset) names the artwork pixel that lands
        # on the sprite's origin and a cursor's hotspot names the pixel that
        # lands under the pointer, so the two conventions coincide.
        doc.offsets = Point(*img.hotspot)
    doc.validate()
    return doc


def document_from_bytes(data: bytes) -> Document:
    """Read an icon or cursor's largest image into an editable Document."""
    chosen = read_container(data)
    other_sizes = chosen.other_sizes or None
    if chosen.is_png:
        doc = png_doc.document_from_png(png_codec.decode(chosen.payload))
        doc.source = None
        doc.other_icon_sizes = other_sizes
        if chosen.entry.hotspot is not None:
            doc.offsets = Point(*chosen.entry.hotspot)
        doc.warnings = chosen.warnings + list(doc.warnings)
        doc.validate()
        return doc
    img = decode_dib(chosen.payload, chosen.entry)
    doc = document_from_ico(img)
    doc.other_icon_sizes = other_sizes
    doc.warnings = chosen.warnings + list(doc.warnings)
    return doc


def load(path: str | os.PathLike) -> Document:
    """Read an `.ico` or `.cur` file's largest image into an editable Document."""
    return document_from_bytes(Path(path).read_bytes())


# ----------------------------------------------------------------------
# Document -> ICO/CUR
# ----------------------------------------------------------------------


@dataclass(frozen=True)
class IcoWritePlan:
    """How a document becomes an icon or cursor, decided once and read by both
    `losses()` and `document_to_ico()`, the same shape `BmpWritePlan` is."""

    bit_count: int  # 1, 4 or 8 indexed, or 32
    palette: Palette | None  # None exactly when the entry is 32-bit
    hotspot: tuple[int, int] | None  # a cursor's, already clamped
    drops: tuple[str, ...]
    refusal: str | None = None
    indices: np.ndarray | None = field(default=None, compare=False, repr=False)


def _ico_depth(depth: int) -> int:
    """No 2-bit mode, so a 2-bit document widens to 4, and says so."""
    return 4 if depth == 2 else depth


def _hides_colour(rgba: np.ndarray) -> bool:
    """Whether any fully transparent entry (or pixel) of `rgba` is not black."""
    return bool(rgba[rgba[..., 3] == 0, :3].any())


def _hides_colour_under_pixels(doc: Document) -> bool:
    """Whether a truecolour save would carry colour under alpha 0 to be blackened.

    Only the single-plain-layer flatten copies a layer verbatim. Every other
    stack composites premultiplied and comes out transparent black, so one
    layer is read here and nothing is flattened.
    """
    layer = _single_plain_layer(doc.layers)
    return layer is not None and _hides_colour(layer.pixels)


def _black_under_transparency(rgba: np.ndarray) -> np.ndarray:
    """`rgba` with the colour of every alpha-0 entry or pixel zeroed, as a copy.

    Classic Windows drawing ANDs the mask into the screen and then XORs the
    colour over it, so a masked pixel shows the background only if its colour
    is black. Palette entries are zeroed whether a pixel uses them or not.
    """
    out = np.array(rgba, dtype=np.uint8)
    out[out[..., 3] == 0, :3] = 0
    return out


def _removed_from_target(
    target_entries: list[IcoEntry] | None, size: tuple[int, int], bit_count: int
) -> list[IcoEntry]:
    """The entries of the file being saved over that this save destroys.

    Nothing unless that file holds two or more: replacing a single image is an
    ordinary overwrite, already confirmed, and naming it would fire on routine
    saves. Otherwise all of them but the one this save supersedes, the first
    at the image's own size and depth, else the first at its size.
    """
    if not target_entries or len(target_entries) < 2:
        return []
    same_size = [e for e in target_entries if (e.width, e.height) == size]
    same_depth = [e for e in same_size if e.bit_count == bit_count]
    superseded = (same_depth or same_size or [None])[0]
    return [e for e in target_entries if e is not superseded]


def _write_plan(
    doc: Document,
    flat: np.ndarray | None = None,
    *,
    cursor: bool,
    target_entries: list[IcoEntry] | None = None,
) -> IcoWritePlan:
    """The one decision about how `doc` becomes an icon or cursor.

    `losses(doc)` calls this with `flat=None`: the size refusal, every sentence
    and the choice between an indexed and a 32-bit entry are answerable from
    the size, offsets, palette and provenance alone, so `losses()` never
    flattens. `flat` is needed only to re-index a document going back into
    the palette it was opened out of, and as in `bmp_doc`, the sentences
    assume that writeback succeeds.

    `target_entries` is the directory of the file being saved over, if any,
    and decides at most one sizes sentence: the file's own sizes when the save
    destroys some, since that is what actually happens, else the sizes the
    document was opened without.
    """
    noun = "cursor" if cursor else "icon"
    w, h = doc.size.w, doc.size.h
    refusal = None
    if w > MAX_SIDE or h > MAX_SIDE:
        refusal = SIZE_REFUSED.format(width=w, height=h, noun=noun)

    source_palette, depth = effective_save_palette(doc)
    # Expanding to 32-bit keeps partial alpha without requantising anything,
    # so the indices-are-authoritative rule is not in play.
    partial = source_palette is not None and source_palette.has_partial_alpha
    indexed = source_palette is not None and not partial
    palette = source_palette if indexed else None
    bit_count = _ico_depth(depth) if indexed else 32
    indices: np.ndarray | None = None

    if flat is not None and indexed and doc.kind is PixelKind.RGBA8:
        writeback = writeback_to_source_palette(doc, flat)
        if writeback is None:
            # Outgrown its palette: written as truecolour, never requantised.
            palette, bit_count = None, 32
        else:
            indices = writeback.indices
            palette = writeback.palette
            bit_count = _ico_depth(writeback.bit_depth)
    elif flat is not None and indexed:
        indices = flat

    drops: list[str] = []
    removed = _removed_from_target(target_entries, (w, h), bit_count)
    if removed:
        sizes = describe_entries([(e.width, e.height, e.bit_count) for e in removed], (w, h))
        drops.append(TARGET_SIZES_REMOVED.format(sizes=sizes, noun=noun))
    elif doc.other_icon_sizes:
        sizes = describe_entries([(sw, sh, 0) for sw, sh in doc.other_icon_sizes], (w, h))
        drops.append(OTHER_SIZES_DROPPED.format(sizes=sizes, noun=noun))
    hotspot: tuple[int, int] | None = None
    if cursor:
        x, y = (doc.offsets.x, doc.offsets.y) if doc.offsets is not None else (0, 0)
        # Doom offsets are routinely negative or past the edge; a hotspot cannot be.
        hotspot = (min(max(x, 0), w - 1), min(max(y, 0), h - 1))
        if hotspot != (x, y):
            drops.append(HOTSPOT_CLAMPED.format(x=x, y=y, hx=hotspot[0], hy=hotspot[1]))
    elif doc.offsets is not None:
        drops.append(OFFSETS_LOST)
    if partial:
        drops.append(PARTIAL_ALPHA_WIDENED.format(noun=noun))
    if doc.source is not None:
        # grAb is left out: the offsets sentence (or the hotspot) covers it,
        # as the timing and profile sentences cover the timing and colour
        # chunks.
        skip = {GRAB_CHUNK_TYPE, *COLOR_CHUNK_TYPES, *png_doc.still_timing_chunks(doc)}
        names = sorted({name for name, _payload in doc.source.ancillary if name not in skip})
        if names:
            drops.append(METADATA_LOST.format(chunks=", ".join(names), noun=noun))
    profile = profile_loss(doc.color_profile)
    if profile is not None:
        drops.append(profile)
    timing = png_doc.still_timing_loss(doc)
    if timing is not None:
        drops.append(timing)
    if indexed and depth == 2:
        drops.append(TWO_BIT_WIDENED.format(noun=noun))
    if source_palette is not None:
        if _hides_colour(source_palette.entries):
            drops.append(TRANSPARENT_ENTRY_BLACKENED.format(noun=noun))
    elif refusal is None and _hides_colour_under_pixels(doc):
        drops.append(TRANSPARENT_PIXEL_BLACKENED.format(noun=noun))

    return IcoWritePlan(
        bit_count=bit_count,
        palette=palette,
        hotspot=hotspot,
        drops=tuple(drops),
        refusal=refusal,
        indices=indices,
    )


def losses_for_target(
    doc: Document, *, cursor: bool, target: str | os.PathLike | None = None
) -> tuple[str, ...]:
    """What saving `doc` as an icon (or cursor) to `target` would not carry
    across. Whether it can be saved at all is `refusal_for_target`'s answer.

    `target`'s directory is read, never its pixels, for the sizes a save over
    it would destroy; a missing or unreadable file has none."""
    entries = peek_directory(target) if target is not None else None
    return _write_plan(doc, cursor=cursor, target_entries=entries).drops


def refusal_for_target(doc: Document, *, cursor: bool) -> str | None:
    """The one sentence naming why `doc` cannot be saved as an icon (or
    cursor), or None."""
    return _write_plan(doc, cursor=cursor).refusal


#: `formats.losses_for` passes `target=` the destination path, since the other
#: images a save over a multi-size file destroys are known only to that file.
LOSSES_READ_TARGET = True


def losses(doc: Document, *, target: str | os.PathLike | None = None) -> tuple[str, ...]:
    """What saving `doc` to an `.ico` (at `target`, if given) would not carry
    across. Empty means nothing."""
    return losses_for_target(doc, cursor=False, target=target)


def refusal(doc: Document) -> str | None:
    """Why `doc` cannot be saved to an `.ico` at all, or None."""
    return refusal_for_target(doc, cursor=False)


def document_to_ico(doc: Document, *, cursor: bool) -> bytes:
    """Render a Document to `.ico` (or `.cur`) bytes.

    Depth synced and document validated before anything reads either, as in
    `document_to_bmp`, then the size refusal before `save_flatten`, so an
    oversized image never pays for a flatten it cannot use.
    """
    doc.sync_save_bit_depth()
    doc.validate()
    plan = _write_plan(doc, cursor=cursor)
    if plan.refusal is not None:
        raise IcoRefusal(plan.refusal)

    flat = save_flatten(doc)
    plan = _write_plan(doc, flat, cursor=cursor)
    w, h = doc.size.w, doc.size.h
    if plan.palette is not None:
        assert plan.indices is not None
        pixels = np.ascontiguousarray(plan.indices)
        # Per-index alpha read through the padded LUT, so an index past a short
        # palette's end is masked, the way the canvas draws it.
        and_mask = plan.palette.lut_straight[:, 3][pixels] == 0
        entries = _black_under_transparency(plan.palette.entries)
        palette_bytes: bytes | None = np.ascontiguousarray(entries[:, :3]).tobytes()
    else:
        if doc.kind is PixelKind.INDEX8:
            pixels = _black_under_transparency(doc.palette.lut_straight[flat])
        else:
            pixels = _black_under_transparency(flat)
        # Written for readers that ignore alpha. A fully transparent image gets
        # an all-set mask, which is also what the read path falls back to.
        and_mask = pixels[:, :, 3] == 0
        palette_bytes = None

    payload = encode_dib(w, h, plan.bit_count, pixels, palette_bytes, and_mask)
    return encode_container(
        payload,
        w,
        h,
        bit_count=plan.bit_count,
        colour_count=(1 << plan.bit_count) if plan.bit_count < 8 else 0,
        hotspot=plan.hotspot,
    )


def write_document(doc: Document, path: str | os.PathLike, *, cursor: bool) -> None:
    """Write `doc` as an icon or cursor, atomically, then forget its other sizes.

    Cleared only once the write has succeeded: the file now holds one size, so
    the next save over it has none to name. A refused or failed save keeps them.
    """
    write_bytes(Path(path), document_to_ico(doc, cursor=cursor))
    doc.other_icon_sizes = None


def save(doc: Document, path: str | os.PathLike) -> None:
    """Write a Document to an `.ico` file, atomically."""
    write_document(doc, path, cursor=False)
