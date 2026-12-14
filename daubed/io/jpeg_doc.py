"""Document <-> JPEG bridge. An import/export door, not a round-trip target:
`AGENTS.md`'s Testing section puts JPEG in the tier that gets synthetic
fixtures and a manual sanity check, never the corpus discipline PNG and BMP
get, because no JPEG can hold this project's central invariants at all.

**Delegates to Pillow rather than a hand-rolled codec**, lazily imported the
same way `png_codec._decode_via_pillow` already is: JPEG's own entropy coding
is not something this project has a reason to reimplement, unlike PNG and BMP
where the format itself is the point.

**Load** always produces a truecolour, no-alpha, single-layer document: a
JPEG has no palette and no transparency to preserve, so there is nothing an
indexed or multi-layer result would be more faithful to.

**Save is unconditionally lossy and drops alpha**, so `losses()` is never
empty, unlike BMP's document-dependent report (BMP keeps alpha for a
truecolour save; only a palette's own per-index alpha is BMP's loss). Every
pixel is saved fully opaque, keeping whatever colour it already carried: a
transparent or partly transparent area shows that colour with no
transparency, not a fixed replacement colour, since this is the same
flattened buffer every other format's save reads and JPEG just never writes
its fourth channel.

**An indexed document goes through `core.convert.to_rgba` first**, the same
exact, lossless per-layer conversion "Convert to Truecolour" already uses,
because `core.document.save_flatten` answers indices for an `INDEX8`
document rather than composited colour, and JPEG has nowhere to put an
index either way.

**Default quality is 95, not Pillow's own 75.** This project's asset class is
almost entirely hard, high-contrast edges (pixel art, indexed sprite work),
which is block-DCT ringing's worst case rather than the smooth photographic
content Pillow's default was tuned for.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np

from daubed.core.color_profile import (
    ColorProfile,
    embeddable_icc,
    profile_from_icc,
    profile_loss,
)
from daubed.core.convert import to_rgba
from daubed.core.document import Document, save_flatten
from daubed.core.flatten import flatten_rgba
from daubed.core.geometry import Size
from daubed.core.layer import Layer, PixelKind
from daubed.io import png_doc
from daubed.io.atomic import writing

#: The extensions this codec claims, and what the program calls a file
#: carrying either. JPEG is the first format with more than one extension, so
#: `EXTENSIONS[0]` is what a typed name with no extension gets, and every
#: other member is just another spelling the same codec answers to.
EXTENSIONS = (".jpg", ".jpeg")
FORMAT_NAME = "JPEG image"

#: Written as well as read, so the `save` and `losses` members below
#: are part of the contract `io/formats.py` enforces.
WRITABLE = True

DEFAULT_QUALITY = 95

LOSSY_LOST = (
    "JPEG recompresses every pixel, so its exact colours will not survive "
    "the round trip"
)
ALPHA_LOST = (
    "JPEG has no transparency, so this image will be saved fully opaque: a "
    "transparent or partly transparent area keeps its colour but loses its "
    "transparency"
)
INDEX_LOST = (
    "JPEG has no indexed colour, so this image's palette identity will not "
    "be saved"
)


def losses(doc: Document) -> tuple[str, ...]:
    """What saving `doc` to a JPEG would not carry across. Never empty: JPEG
    is lossy and holds no alpha, so every save changes the document no matter
    what it contains, unlike BMP's document-dependent report. A one-layer
    document's frame delay or loop count is named too."""
    drops = [LOSSY_LOST, ALPHA_LOST]
    if doc.kind is PixelKind.INDEX8:
        drops.append(INDEX_LOST)
    timing = png_doc.still_timing_loss(doc)
    if timing is not None:
        drops.append(timing)
    profile = profile_loss(doc.color_profile, holds_icc=True)
    if profile is not None:
        drops.append(profile)
    return tuple(drops)


def document_from_jpeg(
    rgb: np.ndarray,
    warnings: list[str] | None = None,
    color_profile: ColorProfile | None = None,
) -> Document:
    """Build an editable Document from decoded JPEG pixels. Always truecolour,
    single-layer, and fully opaque: JPEG has no palette and no alpha to carry
    into the document either way."""
    height, width, _ = rgb.shape
    alpha = np.full((height, width, 1), 255, dtype=np.uint8)
    pixels = np.concatenate([rgb, alpha], axis=2)
    doc = Document(
        size=Size(width, height),
        kind=PixelKind.RGBA8,
        layers=[Layer(pixels=pixels, name="Background")],
        palette=None,
        save_bit_depth=8,
        active_index=0,
        source=None,
        color_profile=color_profile,
        warnings=list(warnings or []),
    )
    doc.validate()
    return doc


def load(path: str | os.PathLike) -> Document:
    """Read a JPEG file into an editable Document."""
    from PIL import Image

    path = Path(path)
    with Image.open(path) as img:
        img.load()
        # Read before `convert`, which keeps no `info`. A CMYK file's profile
        # is not kept: its numbers are RGB by the time the document holds them.
        color_profile, warnings = profile_from_icc(
            img.info.get("icc_profile"), greyscale=img.mode == "L"
        )
        rgb = np.array(img.convert("RGB"), dtype=np.uint8)
    return document_from_jpeg(rgb, warnings, color_profile)


def refusal(doc: Document) -> str | None:
    """None: JPEG writes any document the model can hold."""
    return None


def save(doc: Document, path: str | os.PathLike, quality: int = DEFAULT_QUALITY) -> None:
    """Write a Document to a JPEG file, atomically.

    `quality` is only ever passed by the save dialog's slider; every other
    caller (Save All, a script, a test) gets the same 1-95-ringing-averse
    default the dialog itself starts on.
    """
    from PIL import Image

    quality = max(1, min(100, quality))
    doc.validate()
    # `save_flatten` answers indices, not colour, for an INDEX8 document (it
    # is the buffer BMP and PNG re-index from), so JPEG converts through
    # `to_rgba` first and flattens that instead, same as every RGBA8 save.
    if doc.kind is PixelKind.INDEX8:
        flat = flatten_rgba(to_rgba(doc).layers, doc.size, groups=doc.layer_groups)
    else:
        flat = save_flatten(doc)
    rgb = np.ascontiguousarray(flat[:, :, :3])
    img = Image.fromarray(rgb, mode="RGB")
    icc = embeddable_icc(doc.color_profile)
    profile = {} if icc is None else {"icc_profile": icc}
    with writing(Path(path)) as fh:
        img.save(fh, format="JPEG", quality=quality, **profile)
