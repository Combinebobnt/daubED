"""Document <-> AVIF bridge. An import/export door per `AGENTS.md`'s Testing
section, not the corpus round-trip tier: synthetic fixtures and a manual
sanity check, since no AVIF this codec writes can hold an index, a palette or
`grAb`.

**Delegates to Pillow**, lazily imported the same way `jpeg_doc` and
`webp_doc` are. AVIF support only exists in Pillow 11.3 and later, and a
build can lack it, so `load` and `save` ask `PIL.features` first and raise a
sentence a user can act on instead of Pillow's own "cannot identify image
file".

**Load** always produces a truecolour, single-layer document, alpha
preserved. An animated AVIF loads its first frame, as WebP does.

**Save is unconditionally lossy, like JPEG and unlike WebP.** Measured
against Pillow 12.3.0 with libavif 1.4.2: Pillow's AVIF writer
never reads `lossless`, so `lossless=True` is silently ignored, and it never
asks for an identity matrix, so RGB always goes through YUV. Nothing it
exposes is bit-exact; quality 100 at 4:4:4 still moves a channel by 1 to 3.
So `losses()` is never empty, and the user picks only a quality.

**Chroma subsampling is always 4:4:4, never an option.** Pillow's default
4:2:0 wrecks hard-edged art: on a blocky sprite fixture the max channel error
was about 120 at every quality up to 100, against 2 at q100 with 4:4:4, for a
file size within about 10%. That is the same reasoning as WebP's
unconditional `exact=True`: a setting whose only effect on this project's
images is damage is not a choice worth offering.

**Alpha is exact** (AV1 codes it as its own monochrome plane), so no alpha
loss is named, and a fully transparent pixel keeps its colour to within the
same small drift as every other pixel, so nothing like WebP's `exact` is
needed either.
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

#: `.avifs` (an image sequence) is left unclaimed, the same way animated WebP
#: is out of scope.
EXTENSIONS = (".avif",)
FORMAT_NAME = "AVIF image"

#: Written as well as read, so the `save` and `losses` members below
#: are part of the contract `io/formats.py` enforces.
WRITABLE = True

#: 100, not JPEG's and WebP's 95: on sprite art it costs about 2% in size over
#: 95 and cuts the max channel error from 9 to 2.
DEFAULT_QUALITY = 100

#: Pillow raises outside this range, so `save` clamps into it.
MIN_QUALITY = 0
MAX_QUALITY = 100

NO_AVIF = "This Pillow build has no AVIF support; Pillow 11.3 or later is needed"

LOSSY_LOST = (
    "AVIF is always saved lossily here: colours may shift slightly, even at "
    "quality 100"
)
INDEX_LOST = (
    "AVIF has no indexed colour, so this image's palette identity will not "
    "be saved"
)


class AvifUnavailableError(RuntimeError):
    """The installed Pillow cannot read or write AVIF at all."""


def _require_avif() -> None:
    from PIL import features

    if not features.check("avif"):
        raise AvifUnavailableError(NO_AVIF)


def losses(doc: Document) -> tuple[str, ...]:
    """What saving `doc` to an AVIF would not carry across. Never empty,
    since every save is lossy; an indexed document also loses its indices,
    and a one-layer document its frame delay or loop count. Alpha is not
    named: it survives exactly."""
    drops = [LOSSY_LOST]
    if doc.kind is PixelKind.INDEX8:
        drops.append(INDEX_LOST)
    timing = png_doc.still_timing_loss(doc)
    if timing is not None:
        drops.append(timing)
    profile = profile_loss(doc.color_profile, holds_icc=True)
    if profile is not None:
        drops.append(profile)
    return tuple(drops)


def document_from_avif(
    rgba: np.ndarray,
    warnings: list[str] | None = None,
    color_profile: ColorProfile | None = None,
) -> Document:
    """Build an editable Document from decoded AVIF pixels. Always
    truecolour, single-layer, alpha preserved."""
    height, width, _ = rgba.shape
    doc = Document(
        size=Size(width, height),
        kind=PixelKind.RGBA8,
        layers=[Layer(pixels=rgba, name="Background")],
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
    """Read an AVIF file into an editable Document."""
    _require_avif()
    from PIL import Image

    path = Path(path)
    with Image.open(path) as img:
        img.load()
        color_profile, warnings = profile_from_icc(
            img.info.get("icc_profile"), greyscale=img.mode in ("L", "LA")
        )
        rgba = np.array(img.convert("RGBA"), dtype=np.uint8)
    return document_from_avif(rgba, warnings, color_profile)


def refusal(doc: Document) -> str | None:
    """None: AVIF writes any document the model can hold."""
    return None


def save(doc: Document, path: str | os.PathLike, quality: int = DEFAULT_QUALITY) -> None:
    """Write a Document to an AVIF file, atomically.

    `quality` is only ever passed by the save dialog's slider; every other
    caller (Save All, a script, a test) gets the same default the dialog
    itself starts on.
    """
    _require_avif()
    from PIL import Image

    quality = max(MIN_QUALITY, min(MAX_QUALITY, quality))
    doc.validate()
    # `save_flatten` answers indices, not colour, for an INDEX8 document, so
    # this takes the same `to_rgba` detour JPEG and WebP do.
    if doc.kind is PixelKind.INDEX8:
        flat = flatten_rgba(to_rgba(doc).layers, doc.size, groups=doc.layer_groups)
    else:
        flat = save_flatten(doc)
    rgba = np.ascontiguousarray(flat)
    img = Image.fromarray(rgba, mode="RGBA")
    icc = embeddable_icc(doc.color_profile)
    profile = {} if icc is None else {"icc_profile": icc}
    with writing(Path(path)) as fh:
        img.save(fh, format="AVIF", quality=quality, subsampling="4:4:4", **profile)
