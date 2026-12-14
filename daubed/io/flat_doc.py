"""Document <-> Doom flat bridge, mirroring `bmp_doc.py`'s shape and sharing
`picture_doc.py`'s reasoning about the palette a lump load has to invent.

**A flat's ramp is fully opaque, unlike a picture's.** A flat has no gap
concept at all: every byte is an ordinary colour index that some floor or
ceiling texture is going to render, so reserving one for transparency here
would punch a hole where the format never had one. Consequently `document_to_flat`
never looks at alpha when building the byte array; it writes indices out raw,
which is the one real behavioural difference from `picture_doc`'s alpha-gated
write.

**A truecolour document is refused unless it is going back into the palette
it was opened out of**, the same exception `picture_doc` makes and for the
same reason: re-indexing by exact match into a remembered palette chooses no
colour on the user's behalf, where matching into any other palette would.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from daubed.core.color_profile import COLOR_CHUNK_TYPES, profile_loss
from daubed.core.convert import effective_save_palette, writeback_to_source_palette
from daubed.core.document import Document, save_flatten
from daubed.core.geometry import Size
from daubed.core.layer import Layer, PixelKind
from daubed.core.palette import Palette
from daubed.io import png_doc
from daubed.io.atomic import write_bytes
from daubed.io.doom_codec import (
    DoomLumpRefusal,
    FlatImage,
    decode_flat,
    encode_flat,
    flat_size_for,
)
from daubed.io.ext_chunks import GRAB_CHUNK_TYPE

EXTENSION = ".flat"
FORMAT_NAME = "Doom flat"
WRITABLE = True

#: Same seam as `picture_doc.NEEDS_PALETTE_ATTACH`: a just-opened flat is on a
#: placeholder ramp and needs the window to offer a real palette before it is
#: adopted as the editing target.
NEEDS_PALETTE_ATTACH = True

TRUECOLOUR_REFUSED = (
    "a truecolour image has no indices to write into a Doom flat; convert to "
    "indexed first (Image > Convert to Indexed)"
)
PALETTE_OUTGROWN_REFUSED = (
    "this image now uses colours outside the palette it was opened with, and "
    "a Doom flat has no truecolour form; Image > Convert to Indexed names the "
    "colours that do not fit"
)
FLAT_SIZE_REFUSED = (
    "a {width}x{height} image is not a size Doom writes as a flat (8, 16, "
    "32, 64, 128 or 256 squared, or Heretic's 64x65 scrolling flat)"
)
OFFSETS_LOST = "a Doom flat has no offsets, so this image's offsets will not be saved"
TRANSPARENT_INDEX_LOST = (
    "a Doom flat has no transparency at all, so any non-opaque palette colour "
    "is written as its own raw byte and will render as solid opaque colour"
)
METADATA_LOST = (
    "the PNG metadata this image arrived with ({chunks}) has no Doom flat "
    "equivalent and will not be saved"
)


@dataclass(frozen=True)
class FlatWritePlan:
    """How a document becomes a Doom flat, decided once and read by both
    `losses()` and `document_to_flat()`, the same shape `PictureWritePlan` is."""

    drops: tuple[str, ...]
    refusal: str | None = None
    indices: np.ndarray | None = field(default=None, compare=False, repr=False)


def _write_plan(doc: Document, flat: np.ndarray | None = None) -> FlatWritePlan:
    """The one decision about how `doc` becomes a Doom flat.

    `losses(doc)` calls this with `flat=None`: every entry in `drops`, and
    whether the document is refused outright, is answerable from the size,
    palette, offsets and provenance alone, so `losses()` stays flatten-free.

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
    elif flat_size_for(doc.size.w * doc.size.h) != (doc.size.w, doc.size.h):
        refusal = FLAT_SIZE_REFUSED.format(width=doc.size.w, height=doc.size.h)

    drops: list[str] = []
    if doc.offsets is not None:
        drops.append(OFFSETS_LOST)

    if palette is not None and (palette.alphas != 255).any():
        drops.append(TRANSPARENT_INDEX_LOST)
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
    if flat is not None and refusal is None:
        if doc.kind is PixelKind.RGBA8:
            writeback = writeback_to_source_palette(doc, flat)
            if writeback is None:
                refusal = PALETTE_OUTGROWN_REFUSED
            else:
                indices = writeback.indices
        else:
            indices = np.ascontiguousarray(flat)

    return FlatWritePlan(drops=tuple(drops), refusal=refusal, indices=indices)


def losses(doc: Document) -> tuple[str, ...]:
    """What saving `doc` as a Doom flat would not carry across. Empty means
    nothing lost. Whether it can be saved at all is `refusal`'s answer."""
    return _write_plan(doc).drops


def refusal(doc: Document) -> str | None:
    """The one sentence naming why `doc` cannot be saved as a Doom flat, or
    None. Content outgrowing its palette can still refuse at save."""
    return _write_plan(doc).refusal


# ----------------------------------------------------------------------
# Flat -> Document
# ----------------------------------------------------------------------


def document_from_flat(img: FlatImage, path: str | None = None) -> Document:
    """Build an editable Document from a decoded Doom flat.

    The palette is an invented grey ramp, fully opaque: a flat carries no
    colours of its own and no transparency concept either, so there is no
    index here that should start out as a hole.
    """
    entries = np.zeros((256, 4), dtype=np.uint8)
    ramp = np.linspace(0, 255, 256).astype(np.uint8)
    entries[:, :3] = ramp[:, None]
    entries[:, 3] = 255
    palette = Palette(entries=entries, trns_length=None)

    pixels = np.array(img.indices, dtype=np.uint8, copy=True)

    doc = Document(
        size=Size(img.width, img.height),
        kind=PixelKind.INDEX8,
        layers=[Layer(pixels=pixels, name="Background")],
        palette=palette,
        save_bit_depth=8,
        active_index=0,
        source=None,
    )
    doc.validate()
    return doc


# ----------------------------------------------------------------------
# Document -> Flat
# ----------------------------------------------------------------------


def document_to_flat(doc: Document) -> FlatImage:
    """Render a Document to the FlatImage the codec encodes.

    The refusal check runs before `save_flatten` is ever called, so a
    truecolour document with no palette to go back into, or one at a size
    Doom does not write as a flat, never pays for a flatten it cannot use.
    The second check can still refuse, since whether a truecolour document
    fits its palette is a question about its pixels.
    """
    plan = _write_plan(doc)
    if plan.refusal is not None:
        raise DoomLumpRefusal(plan.refusal)

    doc.validate()
    flat = save_flatten(doc)
    plan = _write_plan(doc, flat)
    if plan.refusal is not None:
        raise DoomLumpRefusal(plan.refusal)
    assert plan.indices is not None

    return FlatImage(width=doc.size.w, height=doc.size.h, indices=plan.indices)


# ----------------------------------------------------------------------
# File-level entry points
# ----------------------------------------------------------------------


def load(path: str | os.PathLike) -> Document:
    """Read a Doom flat lump into an editable Document."""
    path = Path(path)
    return document_from_flat(decode_flat(path.read_bytes()), path=str(path))


def save(doc: Document, path: str | os.PathLike) -> None:
    """Write a Document to a Doom flat lump, atomically."""
    write_bytes(Path(path), encode_flat(document_to_flat(doc)))
