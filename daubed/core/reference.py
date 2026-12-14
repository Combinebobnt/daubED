"""Reference image geometry and picking, kept apart from any document.

A reference is plain straight-alpha RGBA pixels the user draws from. It is
never a layer, so nothing here touches a `Document`; the window asks these
functions where to draw the reference and what a click on it picks.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

import numpy as np

from daubed.core.layer import PixelKind


class ReferenceSize(Enum):
    FIT = "fit"
    ACTUAL = "actual"


class ReferencePlacement(Enum):
    OFF = "off"
    UNDER = "under"
    OVER = "over"


def fitted_rect(
    ref_size: tuple[int, int],
    doc_size: tuple[int, int],
    mode: ReferenceSize,
    offset: tuple[float, float] = (0.0, 0.0),
) -> tuple[float, float, float, float]:
    """Where the reference lands in image pixels, as `(x, y, w, h)`.

    Fit scales it to fit inside the document with its aspect kept, centred;
    Actual maps one reference pixel to one image pixel at the top left. The
    offset applies in both modes. Sizes are `(width, height)`.
    """
    rw, rh = ref_size
    dw, dh = doc_size
    ox, oy = offset
    if mode is ReferenceSize.ACTUAL or rw <= 0 or rh <= 0:
        return (float(ox), float(oy), float(rw), float(rh))
    scale = min(dw / rw, dh / rh)
    w, h = rw * scale, rh * scale
    return ((dw - w) / 2 + ox, (dh - h) / 2 + oy, w, h)


@dataclass(frozen=True)
class PickResult:
    """What a click on the reference gives: a palette index on an indexed
    document, an RGBA tuple on a truecolour one, or None with the reason."""

    value: int | tuple[int, int, int, int] | None
    message: str


def pick_from_reference(rgba, kind: PixelKind, palette=None) -> PickResult:
    """Turn one reference pixel into a drawing colour for a `kind` document.

    On an indexed document the nearest palette entry by RGB, alpha ignored and
    transparent entries never candidates, so a pick can never land on a hole.
    """
    r, g, b, a = (int(c) for c in rgba)
    if a == 0:
        return PickResult(None, "Nothing picked: that reference pixel is transparent.")
    hex_rgb = f"#{r:02x}{g:02x}{b:02x}"
    if kind is not PixelKind.INDEX8:
        return PickResult((r, g, b, a), f"Picked {hex_rgb} from the reference.")
    index = int(palette.nearest_indices(np.array([[r, g, b]], dtype=np.uint8))[0])
    entry = palette.entries[index]
    if (int(entry[0]), int(entry[1]), int(entry[2])) == (r, g, b):
        return PickResult(index, f"Picked index {index} from the reference.")
    return PickResult(
        index, f"Picked index {index} from the reference (nearest to {hex_rgb})."
    )
