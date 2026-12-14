"""Per-channel level counts, for the widgets that draw a histogram.

Its own module rather than part of `core/levels.py`, because more than one
adjustment draws the same histogram and none of them should have to import
another adjustment's LUT maths to reach it.

**These functions count what an adjustment will actually rewrite**, which is
a different set per document kind and is the whole reason this is not one
`np.bincount` call:

- On an indexed document the palette's RGB entries are counted, each weighted
  by how many pixels use that index. Unweighted entries would draw a
  histogram of the *palette*, which is flat for any uniformly sized palette
  whatever the image contains, and actively misleading on a Doom PLAYPAL
  where most entries go unused in any one sprite.
- On a truecolour document the active layer's RGB is counted, narrowed to the
  selection when one exists, since that is exactly the region a truecolour
  adjustment rewrites. Under a feathered selection each pixel counts as its
  coverage / 255, the share of it the adjustment will move.

**Fully transparent samples are excluded from both**, and the asymmetry is
worth stating plainly: a commit *does* transform those RGB values, this
function simply declines to plot them. A sprite canvas is mostly transparent
with arbitrary RGB underneath, so counting it puts a spike at whatever junk
value the transparent area holds, and that spike dominates the plot while
naming nothing anyone can see.

**A fourth row, luma, for an adjustment that curves brightness rather than
a channel.** `tone_histograms` adds it, counted from the same samples under
the same weighting and exclusion, so the luma plot and the three channel
plots cannot disagree about which pixels exist. The weights are
`palette_ops.luma_values`', the very function Curves' Luminosity mode reads
its input level from, so a bar at level L counts the pixels whose luma rounds
to L, the ones that mode reads the curve at nearest L. It is a separate
entry point rather than a fourth row everyone pays for: Auto Level never
draws luma, and Levels does only in its brightness-only mode, where it maps
its own samples (`plot_samples`) through `luma_levels` per change.

**`position_histogram` counts the same samples along an axis the caller
names**, for an adjustment whose input is neither a channel nor luma (Gradient
Map's hue, saturation or CMYK positions). It takes the position function
rather than a channel name, so the count can never round differently from
the adjustment that reads it.

**A plot may ask it to sample, through `limit`**, since hue costs about 1.7 s
on the first count at 5000x5000 and a 13 px bar cannot show the difference.
The picks are random, not a stride: a period-11 dither read through `[::11,
::11]` drew 13 px wrong, the whole bar. They come from the visible samples,
after the filters: picking first left 439 of 262,144 picks on a 200 x 200
sprite in a 5000 x 5000 canvas. Nothing that reads a level's count may sample,
which is why the other entry points have no `limit`: Auto Level reads
percentiles from theirs.
"""

from __future__ import annotations

import numpy as np

from daubed.core.geometry import Rect
from daubed.core.palette_ops import index_counts, luma_values

#: `tone_histograms`' rows, in order: `channel_histograms`' three, then luma.
TONE_ROWS = ("red", "green", "blue", "luma")
LUMA_ROW = TONE_ROWS.index("luma")

#: Samples per luma pass. `luma_values` works in float64, so a 5000x5000
#: layer converted in one go would hold 600 MB for its three channels alone.
_LUMA_CHUNK = 1 << 20

#: Samples a plot's `limit` reads. Measured at 5000x5000 under load: the count
#: is under 100 ms at the median and 280 ms at worst, a 13 px bar at most 2 px off.
PLOT_SAMPLES = 1 << 18

#: Fixed, so every channel reads the same pixels and a reopened dialog draws
#: the same plot.
_PICK_SEED = 0


def channel_histograms(document, *, selection=None) -> np.ndarray:
    """A `(3, 256)` int64 count of red, green and blue levels.

    `selection` defaults to the document's own. It is ignored on an indexed
    document: a selection there is refused before any adjustment runs, since
    it cannot narrow a whole-palette edit.
    """
    return _histograms(document, selection, rows=3)


def tone_histograms(document, *, selection=None) -> np.ndarray:
    """A `(4, 256)` int64 count: `channel_histograms`' three rows, then the
    Rec.601 luma of the same samples, rounded half up to a level.

    One pass over the samples for all four, since the sample gathering (the
    selection mask, the coverage weights, the transparent exclusion) is the
    shared part and a second call would repeat it whole. The luma row costs
    about 60 % on top of `channel_histograms`, measured over 5000x5000
    random RGBA, which is why a caller counts it once and keeps it.
    """
    return _histograms(document, selection, rows=len(TONE_ROWS))


def position_histogram(document, positions_of, *, selection=None, limit=None) -> np.ndarray:
    """A `(256,)` int64 count of where the samples land on a 0..255 axis
    that `positions_of` defines: it takes `(N, 4)` uint8 RGBA samples and
    returns their `(N,)` uint8 positions, such as a Gradient Map channel's.

    The samples and their weights are `channel_histograms`' own (palette
    entries weighted by use, the active layer under the selection, coverage
    weights, fully transparent samples left out), so this and the channel
    plots cannot disagree about which pixels exist. The axis is the caller's
    so an operation counts with its own position function, never a
    re-derivation of it that rounds differently.

    With `limit`, a truecolour count over more visible pixels than that reads
    a fixed random `limit` of them instead, so its total is the sample's: for
    a plot, which normalises. At or below `limit` it is exact, and an indexed
    count always is, being at most one sample per palette entry.
    """
    samples, weights = _samples(document, selection, limit)
    if len(samples) == 0:
        return np.zeros(256, dtype=np.int64)
    positions = np.asarray(positions_of(samples)).astype(np.intp)
    counts = np.bincount(positions, weights=weights, minlength=256)[:256]
    return np.rint(counts).astype(np.int64)


def plot_samples(document, *, selection=None, limit=None) -> tuple[np.ndarray, np.ndarray | None]:
    """The `(N, 4)` uint8 samples and weights (None for one each) every count
    here reads, for a plot that maps them itself before counting. `limit` is
    `position_histogram`'s."""
    return _samples(document, selection, limit)


def luma_levels(rgb: np.ndarray) -> np.ndarray:
    """The Rec.601 luma level of each `(..., 3)` uint8 colour, rounded half
    up and clipped, as an intp array: the rounding the luma row counts with."""
    return np.clip(np.floor(luma_values(rgb) + 0.5), 0, 255).astype(np.intp)


def _histograms(document, selection, *, rows: int) -> np.ndarray:
    samples, weights = _samples(document, selection)
    # Unweighted and use-count tallies are whole numbers, so only coverage rounds.
    return np.rint(_level_counts(samples, weights, rows)).astype(np.int64)


#: No samples at all, in the shape `_samples` returns.
_NO_SAMPLES = (np.zeros((0, 4), dtype=np.uint8), None)


def _samples(document, selection, limit=None) -> tuple[np.ndarray, np.ndarray | None]:
    """The `(N, 4)` uint8 samples a histogram counts and each one's weight,
    or None for one each. `selection` defaults to the document's own and is
    ignored on an indexed document, as `limit` is."""
    if document.palette is not None:
        return _indexed_samples(document)
    selection = document.selection if selection is None else selection
    return _truecolour_samples(document, selection, limit)


def _indexed_samples(document):
    """The opaque palette entries in use, each weighted by its pixel count."""
    entries = np.asarray(document.palette.entries, dtype=np.uint8)
    counts = index_counts(document)
    if entries.size == 0 or counts.size == 0:
        return _NO_SAMPLES
    counts = counts[: len(entries)]
    used = entries[: len(counts)]
    opaque = used[:, 3] > 0
    return used[opaque], counts[opaque]


def _truecolour_samples(document, selection, limit):
    pixels = document.layers[document.active_index].pixels
    if pixels.size == 0:
        return _NO_SAMPLES
    if selection is not None and selection.coverage is not None:
        return _weighted_samples(pixels, selection, document.rect, limit)
    samples = pixels.reshape(-1, pixels.shape[-1])
    keep = samples[:, 3] > 0
    if selection is not None:
        keep &= selection.to_mask(document.size).ravel()
    return samples[_kept(keep, limit)], None


def _weighted_samples(pixels: np.ndarray, selection, doc_rect: Rect, limit):
    """A feathered selection's samples, each weighted by its coverage / 255;
    a caller rounds per level, so its dtype stays int64."""
    rect = selection.bounds.intersect(doc_rect)
    if rect.is_empty:
        return _NO_SAMPLES
    coverage = selection.coverage_window(rect)
    region = pixels[rect.slices()]
    keep = _kept((coverage > 0) & (region[:, :, 3] > 0), limit)
    return region[keep], coverage[keep].astype(np.float64) / 255.0


def _kept(keep: np.ndarray, limit: int | None) -> np.ndarray | tuple:
    """`keep`, or with more than `limit` entries set, a fixed random `limit`
    of them as an index."""
    if limit is None or np.count_nonzero(keep) <= limit:
        return keep
    where = np.flatnonzero(keep)
    picks = np.random.default_rng(_PICK_SEED).integers(0, where.size, limit)
    return np.unravel_index(where[picks], keep.shape)


def _level_counts(samples: np.ndarray, weights, rows: int) -> np.ndarray:
    """`rows` float64 tallies of `samples` (`(N, >=3)` uint8), each sample
    counting its weight, or 1 when `weights` is None: red, green and blue,
    then luma if `rows` asks for it."""
    out = np.zeros((rows, 256), dtype=np.float64)
    for channel in range(3):
        out[channel] = np.bincount(samples[:, channel], weights=weights, minlength=256)[:256]
    if rows > LUMA_ROW:
        for start in range(0, len(samples), _LUMA_CHUNK):
            stop = start + _LUMA_CHUNK
            out[LUMA_ROW] += np.bincount(
                luma_levels(samples[start:stop, :3]),
                weights=None if weights is None else weights[start:stop],
                minlength=256,
            )[:256]
    return out


def percentile_level(channel_hist: np.ndarray, fraction: float) -> int | None:
    """The level at `fraction` of one channel's samples, or None when the
    channel has no samples at all.

    The smallest level `j` whose cumulative count is **strictly greater**
    than `fraction` of the total, which is Pinta's rule. It is asymmetric on
    purpose: at 0.5 % the bottom may clip up to 0.5 % of the samples and the
    top clips strictly less.
    """
    counts = np.asarray(channel_hist, dtype=np.int64)
    total = int(counts.sum())
    if total <= 0:
        return None
    cumulative = np.cumsum(counts)
    level = int(np.searchsorted(cumulative, fraction * total, side="right"))
    return min(level, len(counts) - 1)


def mean_level(channel_hist: np.ndarray) -> int | None:
    """One channel's mean level, rounded half up to a level, or None when the
    channel has no samples at all.

    The mean Auto Level and Midtones balances on: it sets each channel's
    gamma so this level lands on middle grey. Every sample counts, including
    the faint ends the stretch clips.
    """
    counts = np.asarray(channel_hist, dtype=np.float64)
    total = counts.sum()
    if total <= 0:
        return None
    mean = float(np.dot(np.arange(len(counts), dtype=np.float64), counts) / total)
    return int(np.floor(mean + 0.5))


def mapped_histogram(histogram: np.ndarray, lut: np.ndarray) -> np.ndarray:
    """One channel's counts pushed through `lut`, as the output histogram.

    256 operations regardless of image size, measured at under a microsecond,
    which is what keeps the output histogram out of the per-drag budget.
    Recomputing `channel_histograms` on every marker move is the obvious wrong
    implementation and costs 120 to 212 ms a move at 5000x5000.
    """
    return np.bincount(
        np.asarray(lut, dtype=np.intp), weights=np.asarray(histogram, dtype=np.float64),
        minlength=256,
    )[:256].astype(np.int64)
