"""Document <- DDS bridge. One direction only: this codec reads and never
writes.

**`WRITABLE = False`, and there is deliberately no `save` and no `losses`.**
Every other codec here implements four members and a contract test enforces
them; a read-only codec declares the flag instead, and the same test asserts
the two write members are *absent* rather than stubbed. A `losses()` that
always returned `()` would be the duck-typing hole that contract exists to
close, inverted: it would claim a lossless save for a format with no save at
all. `io/formats.py` raises `ReadOnlyFormatError` for a `.dds` target before
anything dispatches here.

**Truecolour except for `DDPF_PALETTEINDEXED8`.** That one D3D8-era variant is
the only DDS shape carrying indices, and they arrive intact along with a
per-index alpha table, so it maps onto this program's central invariant the
same way a PNG's `PLTE` plus `tRNS` does. Nothing else in the format has
indices to keep, and none of it is quantised back into any.

**`doc.source` stays `None` on every DDS load**, for the reason `bmp_doc.py`
sets out at length and one more besides. `SourceInfo.color_type` and
`bit_depth` are typed as *PNG's* own integers and are read unguarded by
`choose_color_type`, whose `source_type == 6` branch never narrows, so pinning
a DXT5-loaded texture to colour type 6 would make every later PNG export of it
carry an alpha channel it does not need. A DDS document has no save path of
its own, so an export is its only exit, and `source=None` takes the
`6 if has_alpha else 2` branch, which narrows correctly.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np

from daubed.core.document import Document
from daubed.core.geometry import Size
from daubed.core.layer import Layer, PixelKind
from daubed.core.palette import Palette
from daubed.io.dds_codec import DdsImage, decode

#: The extension, and what the program calls a file carrying it. The dialog
#: label is derived from this rather than written out again, so there is one
#: place the format states its own name.
EXTENSION = ".dds"
FORMAT_NAME = "DDS texture"

#: Read, never written. Declared beside the name rather than as a set in
#: `io/formats.py`, so the fact travels with the codec that knows it.
WRITABLE = False

#: What `formats.save_any` says when something asks for a DDS target anyway.
#: Worded for a user rather than as a type name, since the save path shows it
#: verbatim.
CANNOT_WRITE = (
    "daubED reads DDS textures but does not write them. Choose another format."
)

#: The only indexed depth DDS has: `DDPF_PALETTEINDEXED8` is 8-bit by
#: definition, and no other shape in the format carries indices at all.
INDEXED_DEPTH = 8


def document_from_dds(img: DdsImage, path: str | None = None) -> Document:
    """Build an editable Document from a decoded DDS.

    `path` is accepted for symmetry with `png_doc.document_from_png` and
    deliberately unused: recording it would mean a `SourceInfo`, and see the
    module docstring for why a DDS-loaded document has none.
    """
    if img.palette is not None:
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


def load(path: str | os.PathLike) -> Document:
    """Read a DDS file's top mip level into an editable Document."""
    path = Path(path)
    return document_from_dds(decode(path.read_bytes()), path=str(path))
