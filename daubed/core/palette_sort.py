"""Display orderings for a palette: a permutation, never an edit.

A separate module rather than methods on `Palette`, and that is the whole
point of it. Reordering a real palette rewrites every pixel's index, so it is
a document edit with an undo entry; sorting the *view* moves nothing and is a
window setting. A `Palette.sorted()` would sit one autocomplete away from the
destructive sibling this feature is defined not to be, on a class whose other
methods all return a new palette.

Nothing here reads or returns alpha. A transparent entry's RGB is what the
palette grid actually paints (the transparency mark is drawn over it), so
sorting by the visible colour keeps the grid monotonic in what a reader can
see, and a transparent entry sorts among its colour neighbours rather than
being herded to an end.

**Frequency-of-use ordering is deliberately not here.** It needs a per-document
pixel histogram, which has a different lifecycle from these seven modes: they are
pure functions of the colour table and nothing else.
"""

from __future__ import annotations

import colorsys

import numpy as np

from daubed.core.palette_ops import luma_values

#: Each mode's sort key chain, most significant first, in menu order. The palette
#: index is appended by `sort_order` as the final tiebreak, so no chain names it.
SORT_KEY_CHAINS = {
    "index": (),
    # Chains through saturation and then value because every grey has hue 0: a
    # bare hue sort drops the whole grey ramp in among the pure reds in file order.
    "hue": ("hue", "saturation", "value"),
    "luminance": ("luminance",),
    "saturation": ("saturation", "luminance"),
    "hue+luminance": ("hue", "luminance"),
    "luminance+hue": ("luminance", "hue"),
    "saturation+hue": ("saturation", "hue"),
}

#: Every ordering the view offers, in menu order. `"index"` is the default.
SORT_MODES = tuple(SORT_KEY_CHAINS)

DEFAULT_SORT_MODE = "index"


def _hsv_keys(entries: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """`(hue 0-359, saturation 0-255, value 0-255)` per entry.

    Per-entry `colorsys`, not a vectorised rewrite: this is the same call the
    Colours panel's readout makes, so a colour reported as hue 200 there sorts
    as hue 200 here. A palette is at most 256 entries, so the loop is free.
    """
    hue = np.zeros(len(entries), dtype=np.int32)
    saturation = np.zeros(len(entries), dtype=np.int32)
    value = np.zeros(len(entries), dtype=np.int32)
    for position, entry in enumerate(entries):
        red, green, blue = (int(channel) / 255.0 for channel in entry[:3])
        h, s, v = colorsys.rgb_to_hsv(red, green, blue)
        # Degrees, wrapped: 360 and 0 are the same hue, so a bare round could
        # put one red at each end of the ordering.
        hue[position] = int(round(h * 360)) % 360
        saturation[position] = int(round(s * 255))
        value[position] = int(round(v * 255))
    return hue, saturation, value


def _luma(entries: np.ndarray) -> np.ndarray:
    """Rec.601 luma per entry, the perceptual weighting, not a channel mean.

    The maths itself lives in `core.palette_ops.luma_values` so this ordering
    and the Greyscale adjustment cannot disagree about what luminance
    means. That function's contract is `(..., 3)`, like the rest of its
    module, so the alpha column is sliced off here rather than there.
    """
    return luma_values(entries[:, :3])


def sort_order(palette, mode: str) -> np.ndarray:
    """`(N,) intp` mapping a grid position to the palette index it shows.

    Built from `palette.entries`, never `lut_straight`: the LUT is padded to a
    full 256 entries, so keying off it would manufacture phantom black entries
    and hand back an order longer than the palette itself.

    `"index"` returns `np.arange(len(palette))` rather than `None`. No identity
    fast path, so the default mode exercises exactly the mapping code every
    other mode does, and a permutation bug cannot hide in the mode the program
    starts in.
    """
    if mode not in SORT_MODES:
        raise ValueError(
            f"unknown palette sort mode {mode!r}; expected one of {SORT_MODES}"
        )

    entries = palette.entries
    count = len(entries)
    index = np.arange(count, dtype=np.intp)
    if mode == "index":
        return index

    hue, saturation, value = _hsv_keys(entries)
    arrays = {
        "hue": hue,
        "saturation": saturation,
        "value": value,
        "luminance": _luma(entries),
    }
    # `np.lexsort` takes the primary key last. The index tiebreak is written
    # out in every chain rather than left to stable-sort folklore: the sort key
    # is not injective (a real palette here has 249 unique triples across 256
    # entries, one duplicate being a transparent index), so which of two equal
    # colours comes first is a decision, not an accident.
    chain = SORT_KEY_CHAINS[mode]
    keys = (index, *(arrays[name] for name in reversed(chain)))

    return np.lexsort(keys).astype(np.intp)


def inverse_order(order: np.ndarray) -> np.ndarray:
    """`(N,) intp` mapping a palette index to the grid position showing it.

    The inverse of `sort_order`, which is what walking the grid by arrow key
    needs: the selection is an index, and the step is a screen move.
    """
    order = np.asarray(order, dtype=np.intp)
    place = np.empty(len(order), dtype=np.intp)
    place[order] = np.arange(len(order), dtype=np.intp)
    return place
