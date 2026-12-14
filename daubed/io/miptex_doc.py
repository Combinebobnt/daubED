"""Document <-> Quake MIPTEX bridge, mirroring `flat_doc.py`'s shape and
sharing its reasoning about the palette a lump load has to invent.

**A MIPTEX lump stores no palette**, exactly like a Doom lump: its bytes are
indices into Quake's `palette.lmp`. A load therefore lands on the same
placeholder grey ramp, and `NEEDS_PALETTE_ATTACH` asks the window to offer a
real palette straight afterward. That attach keeps each entry's alpha and
takes only the colours, so a fence texture's transparent index survives it.

**Transparency depends on the texture's name, not on the pixels.** Quake
treats index 255 as see-through only in a texture whose name begins with `{`
(a fence texture, such as a grate or railing); in any other texture index 255
is an ordinary opaque colour. So the ramp is fully opaque unless the loaded
name starts with `{`, in which case entry 255 alone gets alpha 0. Pixel
indices are never rewritten either way.

**The name is taken from the file name on save, not stored on the
document.** The document model has no field for format metadata of this kind,
and `SourceInfo.ancillary` would carry it into a later PNG save as a bogus
chunk. So a save writes the file name's stem, cut to 15 bytes, and a load
whose stored name differs from its own file name says so. The consequence for
`losses()`, which never sees the target path: it cannot know whether the
saved name will begin with `{`, so a document whose only transparent index is
255 gets a sentence stating the naming condition rather than a verdict.

**A truecolour document is refused unless it is going back into the palette
it was opened out of**, as in `flat_doc`: that writeback matches exactly and
chooses no colour on the user's behalf.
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
from daubed.io.ext_chunks import GRAB_CHUNK_TYPE
from daubed.io.miptex_codec import (
    NAME_BYTES,
    SIDE_MULTIPLE,
    MipTexImage,
    MipTexRefusal,
    decode_miptex,
    encode_miptex,
)

EXTENSION = ".mip"
FORMAT_NAME = "Quake MIPTEX"
WRITABLE = True

#: Same seam as `flat_doc.NEEDS_PALETTE_ATTACH`: a just-opened texture is on
#: a placeholder ramp and needs the window to offer a real palette before it
#: is adopted as the editing target.
NEEDS_PALETTE_ATTACH = True

#: The one index Quake draws as see-through, and only in a fence texture.
FENCE_TRANSPARENT_INDEX = 255
FENCE_PREFIX = b"{"

TRUECOLOUR_REFUSED = (
    "a truecolour image has no indices to write into a Quake MIPTEX texture; "
    "convert to indexed first (Image > Convert to Indexed)"
)
PALETTE_OUTGROWN_REFUSED = (
    "this image now uses colours outside the palette it was opened with, and "
    "a Quake MIPTEX texture has no truecolour form; Image > Convert to Indexed "
    "names the colours that do not fit"
)
SIZE_REFUSED = (
    "a {width}x{height} image cannot be saved as a Quake MIPTEX texture, "
    f"whose width and height must both be multiples of {SIDE_MULTIPLE}"
)
OFFSETS_LOST = (
    "a Quake MIPTEX texture has no offsets, so this image's offsets will not "
    "be saved"
)
PARTIAL_ALPHA_LOST = (
    "a Quake MIPTEX texture has no partial transparency, so any palette "
    "colour with partial alpha is written as its own raw byte and will render "
    "as solid opaque colour"
)
MULTIPLE_TRANSPARENT_LOST = (
    "a Quake MIPTEX texture can be see-through at one index only, so more "
    "than one transparent palette index cannot all stay transparent"
)
TRANSPARENT_INDEX_LOST = (
    f"a Quake MIPTEX texture can be see-through only at index "
    f"{FENCE_TRANSPARENT_INDEX}, so transparent index {{indices}} will render "
    "as solid opaque colour"
)
FENCE_NAME_CONDITION = (
    f"index {FENCE_TRANSPARENT_INDEX} stays see-through only if the file name "
    "begins with {{ (a Quake fence texture), since the texture's name is taken "
    "from the file name; under any other name it renders as solid opaque colour"
)
METADATA_LOST = (
    "the PNG metadata this image arrived with ({chunks}) has no Quake MIPTEX "
    "equivalent and will not be saved"
)
NAME_DIFFERS_WARNING = (
    "this texture's own name is {name!r}; saving takes the name from the file "
    "name instead, so rename the file to keep it"
)


@dataclass(frozen=True)
class MipTexWritePlan:
    """How a document becomes a MIPTEX lump, decided once and read by both
    `losses()` and `document_to_miptex()`, the same shape `FlatWritePlan` is."""

    drops: tuple[str, ...]
    refusal: str | None = None
    indices: np.ndarray | None = field(default=None, compare=False, repr=False)


def _write_plan(doc: Document, flat: np.ndarray | None = None) -> MipTexWritePlan:
    """The one decision about how `doc` becomes a MIPTEX lump.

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
    w, h = doc.size.w, doc.size.h
    palette, _depth = effective_save_palette(doc)
    refusal: str | None = None
    if palette is None:
        refusal = TRUECOLOUR_REFUSED
    elif not (w > 0 and h > 0 and w % SIDE_MULTIPLE == 0 and h % SIDE_MULTIPLE == 0):
        refusal = SIZE_REFUSED.format(width=w, height=h)

    drops: list[str] = []
    if doc.offsets is not None:
        drops.append(OFFSETS_LOST)

    if palette is not None:
        if palette.has_partial_alpha:
            drops.append(PARTIAL_ALPHA_LOST)
        transparent = palette.transparent_indices
        if len(transparent) > 1:
            drops.append(MULTIPLE_TRANSPARENT_LOST)
        others = [i for i in transparent if i != FENCE_TRANSPARENT_INDEX]
        if others:
            drops.append(
                TRANSPARENT_INDEX_LOST.format(indices=", ".join(map(str, others)))
            )
        if FENCE_TRANSPARENT_INDEX in transparent:
            drops.append(FENCE_NAME_CONDITION)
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

    return MipTexWritePlan(drops=tuple(drops), refusal=refusal, indices=indices)


def losses(doc: Document) -> tuple[str, ...]:
    """What saving `doc` as a MIPTEX lump would not carry across. Empty means
    nothing lost. Whether it can be saved at all is `refusal`'s answer."""
    return _write_plan(doc).drops


def refusal(doc: Document) -> str | None:
    """The one sentence naming why `doc` cannot be saved as a MIPTEX lump, or
    None. Content outgrowing its palette can still refuse at save."""
    return _write_plan(doc).refusal


def texture_name_for(path: str | os.PathLike) -> bytes:
    """The name a save writes: the file name's stem, cut to 15 bytes so the
    16-byte field keeps its terminating NUL."""
    stem = Path(path).stem.encode("latin-1", errors="replace").replace(b"\0", b"")
    return stem[:NAME_BYTES]


# ----------------------------------------------------------------------
# MIPTEX -> Document
# ----------------------------------------------------------------------


def document_from_miptex(img: MipTexImage, path: str | None = None) -> Document:
    """Build an editable Document from a decoded MIPTEX lump's mip 0.

    The palette is an invented grey ramp, fully opaque except for entry 255
    in a fence texture (name beginning with `{`), the one case where Quake
    itself draws an index as a hole.
    """
    entries = np.zeros((256, 4), dtype=np.uint8)
    ramp = np.linspace(0, 255, 256).astype(np.uint8)
    entries[:, :3] = ramp[:, None]
    entries[:, 3] = 255
    trns_length = None
    if img.name.startswith(FENCE_PREFIX):
        entries[FENCE_TRANSPARENT_INDEX, 3] = 0
        trns_length = FENCE_TRANSPARENT_INDEX + 1
    palette = Palette(entries=entries, trns_length=trns_length)

    warnings = []
    if path is not None and img.name != texture_name_for(path):
        warnings.append(
            NAME_DIFFERS_WARNING.format(name=img.name.decode("latin-1"))
        )

    doc = Document(
        size=Size(img.width, img.height),
        kind=PixelKind.INDEX8,
        layers=[
            Layer(pixels=np.array(img.indices, dtype=np.uint8, copy=True), name="Background")
        ],
        palette=palette,
        save_bit_depth=8,
        active_index=0,
        source=None,
        warnings=warnings,
    )
    doc.validate()
    return doc


# ----------------------------------------------------------------------
# Document -> MIPTEX
# ----------------------------------------------------------------------


def document_to_miptex(doc: Document, name: bytes) -> MipTexImage:
    """Render a Document to the MipTexImage the codec encodes.

    The refusal check runs before `save_flatten` is ever called, so a
    truecolour document with no palette to go back into, or one at a size
    Quake cannot mip, never pays for a flatten it cannot use. The second check
    can still refuse, since whether a truecolour document fits its palette is
    a question about its pixels.
    """
    plan = _write_plan(doc)
    if plan.refusal is not None:
        raise MipTexRefusal(plan.refusal)

    doc.validate()
    flat = save_flatten(doc)
    plan = _write_plan(doc, flat)
    if plan.refusal is not None:
        raise MipTexRefusal(plan.refusal)
    assert plan.indices is not None

    return MipTexImage(
        name=name, width=doc.size.w, height=doc.size.h, indices=plan.indices
    )


# ----------------------------------------------------------------------
# File-level entry points
# ----------------------------------------------------------------------


def load(path: str | os.PathLike) -> Document:
    """Read a Quake MIPTEX lump's mip 0 into an editable Document."""
    path = Path(path)
    return document_from_miptex(decode_miptex(path.read_bytes()), path=str(path))


def save(doc: Document, path: str | os.PathLike) -> None:
    """Write a Document to a Quake MIPTEX lump, atomically, with mips 1 to 3
    regenerated from it and the texture name taken from the file name."""
    path = Path(path)
    image = document_to_miptex(doc, texture_name_for(path))
    write_bytes(path, encode_miptex(image))
