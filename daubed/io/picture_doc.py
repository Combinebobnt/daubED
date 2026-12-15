"""Document <-> Doom picture (patch) bridge, mirroring `bmp_doc.py`'s shape.

A picture lump stores no palette at all: its bytes are indices into whatever
palette the engine happens to have loaded. So a lump load cannot produce a
document with real colours, only a placeholder grey ramp, and the window is
the one that offers a real palette afterward (this module has no say in that
and does not attempt to guess one).

**The ramp reserves one index at alpha 0, `DEFAULT_TRANSPARENT_INDEX` unless
the caller passes `transparent_index`.** A picture's own transparency is
structural (a post simply omits a row), so `doom_codec.py` hands back a
separate `covered` plane rather than an index, and mapping that plane onto a
palette entry is this layer's job. The index is a read-time choice because
247 is only right for Doom's own palette, where it duplicates another colour;
a Heretic, Hexen or custom palette may need a different one kept free. On
write the direction reverses and there is no structural signal left to read:
any pixel whose palette entry has alpha 0 becomes a gap, decided purely from
the palette, not from whichever index was reserved on read, so no option
reaches `save()`. A truecolour pixel at alpha 0 is a gap too, whatever RGB it
kept, before its colour is looked up in the palette.

**A truecolour document is refused outright, not quantised.** A save must not
choose colours on the user's behalf: nearest-colour matching inside a save is
the proximity guess the indices rule exists to prevent. Where the document
carries a former palette, Quantize then Convert to Indexed is the explicit route.
The one exception is a document armed to save back into the palette it was
opened out of: that writeback matches exactly and chooses nothing, so it is
honoured, and content that has outgrown the palette is refused at save.
`_write_plan` decides this once and both `losses()` and `document_to_picture`
read the same answer, so the save dialog and the encoder cannot describe two
different outcomes.
"""

from __future__ import annotations

import operator
import os
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from daubed.core.color_profile import COLOR_CHUNK_TYPES, profile_loss
from daubed.core.convert import effective_save_palette, writeback_to_source_palette
from daubed.core.document import Document, save_flatten
from daubed.core.geometry import Point, Size
from daubed.core.layer import Layer, PixelKind
from daubed.core.palette import Palette
from daubed.io import png_doc
from daubed.io.atomic import write_bytes
from daubed.io.doom_codec import (
    DEFAULT_TRANSPARENT_INDEX,
    MAX_DIMENSION,
    DoomLumpError,
    DoomLumpRefusal,
    PictureImage,
    decode_picture,
    encode_picture,
    flat_size_for,
)
from daubed.io.ext_chunks import GRAB_CHUNK_TYPE

EXTENSION = ".lmp"
FORMAT_NAME = "Doom picture"
WRITABLE = True

#: Signals the window that a just-opened document is on the placeholder ramp
#: and needs the palette-attach step before it is adopted as the real editing
#: target. Absent (so `False` via `getattr`) on every other codec.
NEEDS_PALETTE_ATTACH = True

#: Load-time options this codec accepts as keyword arguments, so a caller can
#: pass one without having to know which module it dispatched to. Absent (so
#: empty via `getattr`) on every other codec.
LOAD_OPTIONS: tuple[str, ...] = ("transparent_index",)

TRUECOLOUR_REFUSED = (
    "a truecolour image has no indices to write into a Doom picture; convert "
    "to indexed first (Image > Convert to Indexed)"
)
PALETTE_OUTGROWN_REFUSED = (
    "this image now uses colours outside the palette it was opened with, and "
    "a Doom picture has no truecolour form; Image > Convert to Indexed names "
    "the colours that do not fit"
)
OVERSIZED_REFUSED = (
    f"a Doom picture cannot be larger than {MAX_DIMENSION}x{MAX_DIMENSION}"
)
OFFSET_REFUSED = (
    "the sprite offset does not fit a Doom picture's header, which stores "
    "16-bit offsets (-32768..32767), not 32-bit ones"
)
PALETTE_PARTIAL_ALPHA_LOST = (
    "a Doom picture has no partial transparency, so any palette colour with "
    "partial alpha will be saved as fully opaque or fully absent"
)
MULTIPLE_TRANSPARENT_LOST = (
    "a Doom picture has only one kind of gap, so more than one transparent "
    "palette index collapses to the same gap and which index it was is lost"
)
METADATA_LOST = (
    "the PNG metadata this image arrived with ({chunks}) has no Doom picture "
    "equivalent and will not be saved"
)
AMBIGUOUS_INDEX_WARNING = (
    "{count} pixel(s) covered by a post genuinely use index {index}, the "
    "index this program reserves for a gap; they will read back as "
    "transparent rather than as that colour"
)
TRANSPARENT_INDEX_OUT_OF_RANGE = (
    "the transparent index for a Doom picture must be a palette index "
    "from 0 to 255, not {index}"
)


@dataclass(frozen=True)
class PictureWritePlan:
    """How a document becomes a Doom picture, decided once and read by both
    `losses()` and `document_to_picture()`, exactly as `BmpWritePlan` is.

    `refusal` is kept apart from `drops` rather than being one more entry:
    the save dialog needs to show one sentence and stop, not a sentence among
    several that implies saving still happens.
    """

    left: int
    top: int
    drops: tuple[str, ...]
    refusal: str | None = None
    # The indices and gap plane the encoder writes, filled in only when this
    # plan was built with `flat` in hand. Carried here rather than recomputed
    # by the caller for the same reason `BmpWritePlan.indices` is: a second
    # computation is a second chance to disagree with `losses()`.
    indices: np.ndarray | None = field(default=None, compare=False, repr=False)
    covered: np.ndarray | None = field(default=None, compare=False, repr=False)


def _write_plan(doc: Document, flat: np.ndarray | None = None) -> PictureWritePlan:
    """The one decision about how `doc` becomes a Doom picture.

    `losses(doc)` calls this with `flat=None`: every entry in `drops`, and
    whether the document is refused outright, is answerable from the palette,
    size, offsets and provenance alone, so `losses()` stays flatten-free.

    The palette read here is the one the save goes through, which for a
    truecolour document opened out of an indexed file is the palette it came
    from. The one place the two calls can disagree is the one `gif_doc`
    records: `losses()` assumes that writeback succeeds, and content that has
    outgrown the palette is refused only once `flat` is in hand. Refusing at
    save is the safe direction to be wrong in.
    """
    palette, _depth = effective_save_palette(doc)
    refusal: str | None = None
    if palette is None:
        refusal = TRUECOLOUR_REFUSED
    elif doc.size.w > MAX_DIMENSION or doc.size.h > MAX_DIMENSION:
        refusal = OVERSIZED_REFUSED

    offsets = doc.offsets if doc.offsets is not None else Point(0, 0)
    if refusal is None and not (
        -32768 <= offsets.x <= 32767 and -32768 <= offsets.y <= 32767
    ):
        refusal = OFFSET_REFUSED

    drops: list[str] = []
    if palette is not None:
        alphas = palette.alphas
        if ((alphas > 0) & (alphas < 255)).any():
            drops.append(PALETTE_PARTIAL_ALPHA_LOST)
        if len(palette.transparent_indices) > 1:
            drops.append(MULTIPLE_TRANSPARENT_LOST)
    if doc.source is not None:
        # The timing and colour chunks are left to the timing and profile
        # sentences, so each loss is said once.
        skip = {GRAB_CHUNK_TYPE, *COLOR_CHUNK_TYPES, *png_doc.still_timing_chunks(doc)}
        names = sorted({name for name, _payload in doc.source.ancillary if name not in skip})
        if names:
            drops.append(METADATA_LOST.format(chunks=", ".join(names)))
    profile = profile_loss(doc.color_profile)
    if profile is not None:
        drops.append(profile)
    timing = png_doc.still_timing_loss(doc)
    if timing is not None:
        drops.append(timing)

    indices: np.ndarray | None = None
    covered: np.ndarray | None = None
    if flat is not None and refusal is None:
        assert palette is not None  # refusal already caught an unarmed truecolour doc
        gap = None
        if doc.kind is PixelKind.RGBA8:
            # Every alpha-0 pixel is a gap, whatever RGB it kept (an erased
            # pixel keeps its colour), so it stands in as an entry that matches.
            gap = flat[:, :, 3] == 0
            if gap.any():
                stand_in = palette.transparent_index
                flat = flat.copy()
                flat[gap] = palette.entries[stand_in if stand_in is not None else 0]
            writeback = writeback_to_source_palette(doc, flat)
            if writeback is None:
                refusal = PALETTE_OUTGROWN_REFUSED
            else:
                indices = writeback.indices
        else:
            indices = np.ascontiguousarray(flat)
        if indices is not None:
            # The LUT is padded to 256, so an index past the palette's end is a gap.
            covered = palette.opaque_lut[indices]
            if gap is not None:
                covered &= ~gap

    return PictureWritePlan(
        left=offsets.x,
        top=offsets.y,
        drops=tuple(drops),
        refusal=refusal,
        indices=indices,
        covered=covered,
    )


def losses(doc: Document) -> tuple[str, ...]:
    """What saving `doc` as a Doom picture would not carry across. Empty means
    nothing lost. Whether it can be saved at all is `refusal`'s answer."""
    return _write_plan(doc).drops


def refusal(doc: Document) -> str | None:
    """The one sentence naming why `doc` cannot be saved as a Doom picture,
    or None. Content outgrowing its palette can still refuse at save."""
    return _write_plan(doc).refusal


# ----------------------------------------------------------------------
# Picture -> Document
# ----------------------------------------------------------------------


def _checked_transparent_index(value) -> int:
    """`value` as a palette index, or `DoomLumpError`.

    Checked here and not only in the settings layer, because the two wrong
    values fail differently and neither readably: 256 raises `IndexError`
    from numpy, and -1 silently reserves entry 255 instead.
    """
    try:
        index = operator.index(value)
    except TypeError:
        raise DoomLumpError(TRANSPARENT_INDEX_OUT_OF_RANGE.format(index=value)) from None
    if isinstance(value, bool) or not 0 <= index <= 255:
        raise DoomLumpError(TRANSPARENT_INDEX_OUT_OF_RANGE.format(index=value))
    return index


def document_from_picture(
    img: PictureImage,
    path: str | None = None,
    *,
    transparent_index: int = DEFAULT_TRANSPARENT_INDEX,
) -> Document:
    """Build an editable Document from a decoded Doom picture.

    The palette is an invented grey ramp: a lump carries no colours of its
    own, so there is nothing else to build one from. `transparent_index` is
    forced to alpha 0 so a post gap, mapped onto that index below, actually
    composites as a hole rather than as an opaque grey pixel. Every other
    entry, 247 included when another index is chosen, is an opaque grey.
    """
    reserved = _checked_transparent_index(transparent_index)
    entries = np.zeros((256, 4), dtype=np.uint8)
    ramp = np.linspace(0, 255, 256).astype(np.uint8)
    entries[:, :3] = ramp[:, None]
    entries[:, 3] = 255
    entries[reserved, 3] = 0
    palette = Palette(entries=entries, trns_length=reserved + 1)

    indices = np.array(img.indices, dtype=np.uint8, copy=True)
    gap = ~img.covered
    indices[gap] = reserved

    ambiguous = int(np.count_nonzero(img.covered & (img.indices == reserved)))
    warnings = (
        [AMBIGUOUS_INDEX_WARNING.format(count=ambiguous, index=reserved)]
        if ambiguous
        else []
    )

    doc = Document(
        size=Size(img.width, img.height),
        kind=PixelKind.INDEX8,
        layers=[Layer(pixels=indices, name="Background")],
        palette=palette,
        save_bit_depth=8,
        active_index=0,
        offsets=Point(img.left, img.top),
        source=None,
        warnings=warnings,
    )
    doc.validate()
    return doc


# ----------------------------------------------------------------------
# Document -> Picture
# ----------------------------------------------------------------------


def document_to_picture(doc: Document) -> PictureImage:
    """Render a Document to the PictureImage the codec encodes.

    The refusal check runs before `save_flatten` is ever called, so a
    truecolour document with no palette to go back into never pays for a
    flatten it cannot use. The second check can still refuse, since whether a
    truecolour document fits its palette is a question about its pixels.
    """
    plan = _write_plan(doc)
    if plan.refusal is not None:
        raise DoomLumpRefusal(plan.refusal)

    doc.validate()
    flat = save_flatten(doc)
    plan = _write_plan(doc, flat)
    if plan.refusal is not None:
        raise DoomLumpRefusal(plan.refusal)
    assert plan.indices is not None and plan.covered is not None

    return PictureImage(
        width=doc.size.w,
        height=doc.size.h,
        left=plan.left,
        top=plan.top,
        indices=plan.indices,
        covered=plan.covered,
    )


# ----------------------------------------------------------------------
# File-level entry points
# ----------------------------------------------------------------------


def load(
    path: str | os.PathLike,
    *,
    transparent_index: int = DEFAULT_TRANSPARENT_INDEX,
) -> Document:
    """Read a Doom picture lump into an editable Document, its gaps mapped
    onto `transparent_index`."""
    _checked_transparent_index(transparent_index)
    path = Path(path)
    data = path.read_bytes()
    try:
        img = decode_picture(data)
    except DoomLumpError:
        # A nice-to-have, not the detector: `decode_picture` already refused
        # the file on its own merits. This only improves the message when the
        # file is cheaply recognisable as the other lump shape instead.
        if flat_size_for(len(data)) is not None:
            raise DoomLumpError(
                f"{path.name} is not a Doom picture; its size matches a flat "
                "lump instead, so try opening it as .flat"
            ) from None
        raise
    return document_from_picture(
        img, path=str(path), transparent_index=transparent_index
    )


def save(doc: Document, path: str | os.PathLike) -> None:
    """Write a Document to a Doom picture lump, atomically."""
    write_bytes(Path(path), encode_picture(document_to_picture(doc)))
