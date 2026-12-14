"""Indexed documents to display pixels: one gather, zero conversion.

`core.flatten` decides what the stack of layers *means*, topmost
non-transparent index wins, and hands back indices. Expanding those indices
to colour is a single fancy-index through the palette's premultiplied LUT,
which `Palette` already builds in display-ready form:

    out_u32[rect.slices()] = palette.lut_premul[flatten_indices(...)]

There is no conversion step and nothing to get wrong about channel order,
because `Palette._premultiply` packs `(a<<24)|(r<<16)|(g<<8)|b`, which is
exactly what `Format_ARGB32_Premultiplied` reads on a little-endian host.
`render/buffers.py` refuses to import on any other kind.

The LUT is padded to 256 entries regardless of the palette's real length, so an
index past the end of a short PLTE expands to transparent rather than raising
or reading out of bounds. Real files often have a PLTE shorter than 256, so
that is a real case, not a defensive flourish.
"""

from __future__ import annotations

import numpy as np

from daubed.core.flatten import flatten_indices
from daubed.core.geometry import Rect, Size
from daubed.core.palette import Palette


def composite_indexed(
    layers,
    size: Size,
    palette: Palette,
    out_u32: np.ndarray,
    rect: Rect | None = None,
    scratch: np.ndarray | None = None,
    *,
    groups=(),
) -> None:
    """Composite an indexed stack into `out_u32`, in place.

    `out_u32` is the whole canvas-sized buffer; `rect` selects the region to
    write. Only that region is touched: everything outside it keeps whatever
    it held, which is what makes dirty-rect repainting correct rather than
    merely faster.

    `scratch` is an optional (rect.h, rect.w) uint8 array for the intermediate
    indices. Passing one avoids an allocation per composite; omitting it is
    correct and just allocates.
    """
    rect = rect if rect is not None else Rect.from_size(size)
    if rect.is_empty:
        return
    indices = flatten_indices(layers, size, palette, rect, scratch, groups=groups)
    out_u32[rect.slices()] = palette.lut_premul[indices]
