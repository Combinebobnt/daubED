"""Truecolour documents to display pixels: flatten, then premultiply.

The asymmetry with `composite_indexed` is the whole content of this module.
An indexed document's palette is *already* premultiplied (`Palette` builds
`lut_premul` that way), so expansion is a gather and nothing else. A truecolour
document is stored in **straight** alpha by design, and Qt's only fast
blend format is premultiplied, so there is an explicit conversion step here
that the indexed path does not need.

Skipping it does not raise: it haloes every soft edge, because Qt reads the
straight colour as though it had already been scaled by alpha. That reads as a
bad anti-aliasing artifact rather than as a bug in the compositor, which is why
`pack_premultiplied` matches `core/palette.py`'s rounding exactly.

**The display is not byte-identical to the saved flatten, by decision.** It
goes through `render/fast_rgba.py`, the reference's formulas in float32 with
invisible layers skipped, and may differ from
`pack_premultiplied(save_flatten(doc))` by at most 1/255 per channel. Decided
2026-09-24: the float64 reference cost seconds per recomposite at a few layers
of 5000x5000, and one step in 255 is invisible. `core.flatten.flatten_rgba`
stays the reference that files are written from and that the tests diff this
against. An indexed document and its RGBA equivalent therefore display within
that same step of each other, not identically. A grouped tree holding a live
Color Dodge or Color Burn is the exception that is exact: it goes through
`render/exact_rgba.py`, byte-identical to the reference.
"""

from __future__ import annotations

import numpy as np

from daubed.core.geometry import Rect, Size
from daubed.render.fast_rgba import composite_rgba_display


def composite_rgba(
    layers,
    size: Size,
    out_u32: np.ndarray,
    rect: Rect | None = None,
    scratch: np.ndarray | None = None,
    *,
    groups=(),
) -> None:
    """Composite an RGBA stack into `out_u32`, in place. See
    `composite_indexed` for the `rect` contract, which is identical.

    `scratch` is accepted for signature parity with `composite_indexed` and
    unused: the display paths keep their own planes, per call or per thread."""
    rect = rect if rect is not None else Rect.from_size(size)
    if rect.is_empty:
        return
    out_u32[rect.slices()] = composite_rgba_display(layers, rect, groups=groups)
