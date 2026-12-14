"""Relative recolouring: move a colour by the difference between two others.

The rule is Paint.NET's Recolor: per RGB channel, a pixel becomes
`clip(pixel + (paint - reference))`, keeping its own alpha. Wherever nothing
clips, every pixel keeps its exact difference from the reference, so a shaded
band keeps its highlights and shadows in the new colour, and the reference
itself lands on the paint colour. Shades pushed past 0 or 255 crush together:
that is the cost of a per-channel delta, kept here because it is the rule a
user of that editor expects.

**Fully transparent pixels never move.** Their RGB is invisible, and shifting
it is a hidden edit a later operation could reveal.

**The result is always computed from the pixels as they were before the
stroke**, never from the live layer: the shift is then idempotent however
many dabs overlap, where re-shifting a pixel already shifted would move it
twice. Callers hand in the stroke's original pixels.

**On an indexed image the shift is a 256-entry lookup table** (`shift_lut`),
built once per stroke. Each entry's shifted colour is quantised to the nearest
entry of the same alpha, so an opaque pixel cannot land on a translucent entry
by proximity, and exact answers win wherever no colour decision is needed: an
entry at least as close as the search's answer stays itself, a shade landing
exactly on the paint colour takes the paint index, every alpha-0 entry stays
itself, and the reference becomes the paint index whenever the two share an
alpha (otherwise it too takes the nearest entry of its own alpha).

**The shift can also be measured from an average** (`weighted_mean_rgb`,
`indexed_mean_rgb`, `delta_to`): `paint - mean` over the pixels a stroke can
recolour, so the band's average lands on the paint colour wherever in it the
click fell. Each pixel weighs by its own alpha (an invisible one does not
vote), times its selection coverage when feathered. On an indexed image that
table is `shift_lut_by_delta`, which forces no entry onto the paint index:
the clicked shade moves by the same amount as every other.
"""

from __future__ import annotations

import numpy as np

from daubed.core.palette import Palette


def rgb_delta(reference_rgba, paint_rgba) -> np.ndarray:
    """`paint - reference` per RGB channel, signed (int16, shape 3)."""
    reference = np.asarray(reference_rgba, dtype=np.int16)[:3]
    paint = np.asarray(paint_rgba, dtype=np.int16)[:3]
    return paint - reference


def shift_truecolour(before: np.ndarray, delta: np.ndarray) -> np.ndarray:
    """`before` (h, w, 4) uint8 with `delta` added to its RGB, clipped, alpha
    copied; fully transparent pixels come back unchanged."""
    shifted = before.astype(np.int16)
    shifted[..., :3] += np.asarray(delta, dtype=np.int16)
    np.clip(shifted, 0, 255, out=shifted)
    out = shifted.astype(np.uint8)
    clear = before[..., 3] == 0
    out[clear] = before[clear]
    return out


def remap_lut(palette: Palette, targets) -> np.ndarray:
    """The uint8 (256,) table mapping each index to the entry nearest its
    target colour, `targets` holding one RGB row per palette entry.

    The search is among entries of the index's own alpha, an index wins a
    tie with itself, and every alpha-0 entry maps to itself, as does any
    index past the palette's end. So a target equal to the entry's own colour
    never moves it, however many duplicates the palette holds.
    """
    lut = np.arange(256, dtype=np.uint8)
    entries = palette.entries
    if len(entries) == 0:
        return lut
    rgb = entries[:, :3].astype(np.int32)
    alpha = entries[:, 3]
    targets = np.asarray(targets, dtype=np.int32)

    for level in np.unique(alpha):
        if level == 0:
            continue  # alpha-0 entries map to themselves
        group = np.flatnonzero(alpha == level)
        others = np.flatnonzero(alpha != level).tolist()
        found = palette.nearest_indices(targets[group], exclude=others).astype(np.intp)
        own = ((rgb[group] - targets[group]) ** 2).sum(axis=1)
        best = ((rgb[found] - targets[group]) ** 2).sum(axis=1)
        # An index wins a tie with itself, so a zero or clipped-away shift
        # never moves a pixel onto a lower duplicate.
        lut[group] = np.where(own <= best, group, found)
    return lut


def weighted_mean_rgb(rgba: np.ndarray, weights=None) -> np.ndarray | None:
    """The mean RGB (float64, shape 3) of `rgba` rows (N, 4) uint8, each
    weighted by its own alpha times `weights` (N,) when given; None when the
    total weight is 0."""
    rgba = np.asarray(rgba).reshape(-1, 4)
    w = rgba[:, 3].astype(np.float64)
    if weights is not None:
        w = w * np.asarray(weights, dtype=np.float64).reshape(-1)
    total = w.sum()
    if total <= 0:
        return None
    # Weight per channel level, so no float copy of every pixel's RGB is made.
    levels = np.arange(256, dtype=np.float64)
    sums = [np.bincount(rgba[:, c], weights=w, minlength=256) @ levels for c in range(3)]
    return np.array(sums) / total


def indexed_mean_rgb(indices, palette: Palette, weights=None) -> np.ndarray | None:
    """`weighted_mean_rgb` over indices into `palette`, counted per entry;
    indices past the palette's end read as transparent and carry no weight."""
    entries = palette.entries
    count = len(entries)
    if count == 0:
        return None
    indices = np.asarray(indices).reshape(-1).astype(np.intp)
    w = None if weights is None else np.asarray(weights, dtype=np.float64).reshape(-1)
    inside = indices < count
    if w is not None:
        w = w[inside]
    uses = np.bincount(indices[inside], weights=w, minlength=count)
    return weighted_mean_rgb(entries, uses)


def delta_to(mean_rgb, paint_rgba) -> np.ndarray:
    """`paint - mean` per RGB channel, rounded half up (int16, shape 3)."""
    paint = np.asarray(paint_rgba, dtype=np.float64)[:3]
    return np.floor(paint - np.asarray(mean_rgb, dtype=np.float64) + 0.5).astype(np.int16)


def shift_lut_by_delta(palette: Palette, delta, paint_index: int) -> np.ndarray:
    """The uint8 (256,) table moving each entry by `delta`, with no entry
    forced onto the paint index except one whose target is exactly it.

    Indices past the palette's end map to themselves.
    """
    entries = palette.entries
    count = len(entries)
    if count == 0:
        return np.arange(256, dtype=np.uint8)
    rgb = entries[:, :3].astype(np.int32)
    alpha = entries[:, 3]
    targets = np.clip(rgb + np.asarray(delta, dtype=np.int32), 0, 255)
    lut = remap_lut(palette, targets)

    paint_rgb = rgb[paint_index]
    lands_on_paint = (targets == paint_rgb).all(axis=1) & (alpha == alpha[paint_index])
    lut[:count][lands_on_paint] = paint_index
    clear = np.flatnonzero(alpha == 0)
    lut[clear] = clear
    return lut


def shift_lut(palette: Palette, reference_index: int, paint_index: int) -> np.ndarray:
    """The uint8 (256,) table mapping each index to its shifted index.

    Indices past the palette's end map to themselves.
    """
    entries = palette.entries
    if len(entries) == 0:
        return np.arange(256, dtype=np.uint8)
    delta = rgb_delta(entries[reference_index], entries[paint_index])
    lut = shift_lut_by_delta(palette, delta, paint_index)
    alpha = entries[:, 3]
    # Only within one alpha, as every other answer here: a pixel keeps its
    # transparency, the reference included.
    if alpha[reference_index] == alpha[paint_index]:
        lut[reference_index] = paint_index
    return lut


__all__ = [
    "delta_to",
    "indexed_mean_rgb",
    "remap_lut",
    "rgb_delta",
    "shift_lut",
    "shift_lut_by_delta",
    "shift_truecolour",
    "weighted_mean_rgb",
]
