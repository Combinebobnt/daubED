"""Measure a region's hue, saturation and lightness, and solve Hue /
Saturation amounts that move a chosen statistic onto a target.

Shift to Target stores the target, not an amount, so every run measures the
image it is given and searches for the amounts here. The search runs against
the caller's own `shift(rgb, hue=, saturation=, lightness=, midtones=)`, the
transform that will be applied, so a solved amount cannot drift from what the
search saw.

**The numbers.** Hue is HLS hue in degrees; saturation is chroma, max minus
min channel, as a percent, not HLS saturation (which reads 100 % on a
near-black and lets a dark outline drag the average); lightness is HLS
lightness as a percent. These are `palette_ops.measure_colours`' figures,
the ones Hue / Saturation's bands read. Hue is a circular statistic, each
colour weighted by its share times `palette_ops.chroma_gate`, so a grey has
no say in it.

**Samples.** An indexed image gives its opaque palette entries in use,
weighted by pixel count: at most 256, exact. A truecolour image gives the
active layer's visible pixels within the selection, weighted by coverage,
read in row bands. Up to `EXACT_COLOURS` distinct colours are kept exactly.
Above that, colours are pooled to `POOL_BITS` bits per channel (at most
32,768 bins), each bin standing for its weighted mean colour rounded to 8
bits. **Pooling is biased**: chroma is convex, so a bin's mean colour reads
less chroma than its members' average, by up to about one bin width (8
levels, about 3 % chroma) on noisy or dithered content; a smooth gradient
stays within 1 %. Hue and lightness move by much less. The preview and the
committed run pool identically, so they cannot disagree.

**The search.** Saturation, then hue, then lightness, re-measuring after
each, for up to `MAX_PASSES` passes: the knobs move each other's statistics
(Perceptual Saturation moves HLS lightness, the Lightness blend moves
chroma). The amounts kept are the pass whose worst figure, in units of its
tolerance, missed least: coupled knobs can swing a later pass past a
better one. Saturation and lightness use a bracketed false-position search on
-100..100 (Illinois variant, which is bisection's guarantee at a fraction of
its evaluations); hue is seeded with the wrapped difference, which holds
because rotation, the chroma scale and Midtones all keep HLS hue, then
nudged for rounding. A statistic already within `DEAD_BAND` of its target
(`HUE_DEAD_BAND` for hue) is left alone, so targets equal to the rounded
current figures solve to exactly zero amounts.

**A hue range** (`hue_search="bracket"`, for a dialog aiming one of Hue /
Saturation's ranges) turns its falloff colours by only part of the knob, so
the seed undershoots: secant steps on the wrapped error follow it, then, if
the hue is still off, one scan of the knob per solve in 15-degree steps and
a bracketed search from the best sign change. `start` and `integer` serve
the same dialogs: they search from the sliders' current values through a
closure over the rest of the edit, and land on whole numbers.

Measured on this machine (2026-12-04): one uncached solve with all three
targets on 32,768 pooled colours takes 0.11 to 0.22 s over both methods,
both measures and both lightness knobs (budget 0.3 s). `gather` over a
5000x5000 truecolour layer takes about 0.5 s pooled (noise) and 0.7 s on
the exact path (16,000 colours), budget 1.5 s. Aiming a hue range on the
same 32,768 colours with all three targets: 0.22 s when the secant lands
it (19 evaluations), 0.37 s (Average) to 0.67 s (Median) when the target is
out of reach and the scan runs (32 to 46), budgets 0.5 s and 1.5 s.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from daubed.core.histogram import plot_samples
from daubed.core.palette_ops import CHROMA_RAMP, chroma_gate, measure_colours
from daubed.core.progress import check_cancelled

#: Distinct colours a truecolour region keeps exactly before it is pooled.
EXACT_COLOURS = 16_384
#: Bits per channel a pooled colour keeps. Not below 5: coarser bins bias
#: chroma by more than a slider step.
POOL_BITS = 5
#: Levels per channel one pooled bin spans.
POOL_STEP = 1 << (8 - POOL_BITS)
#: Pixels read per band, bounding the scratch memory of a large layer.
_BAND_PIXELS = 1 << 16

MEAN = "mean"
MEDIAN = "median"

#: A statistic this close to its target (percent) is not searched further.
DEAD_BAND = 0.5
#: The same for hue, in degrees.
HUE_DEAD_BAND = 1.0
#: How far off (percent, degrees for hue) `after` may land before a note says so.
OFF_TARGET = 1.0
HUE_OFF_TARGET = 2.0
#: Below this resultant length (0..1) the hues are too spread to average usefully.
SPREAD_RESULTANT = 0.3
MAX_PASSES = 3
#: A pass in which no amount moves by this much ends the search.
SETTLED = 0.05
AMOUNT_LIMIT = 100.0
_MAX_SEARCH_STEPS = 24
_MIN_INTERVAL = 0.01
#: How far past the seed a hue nudge may go, in degrees.
HUE_NUDGE = 2.0
_HUE_OFFSETS = (-1.0, 1.0, -HUE_NUDGE, HUE_NUDGE)

NO_HUE_NOTE = "Nothing here has a hue to shift. Colorize sets one."
SPREAD_NOTE = "These colours are spread round the colour wheel, so their average hue says little."


@dataclass(frozen=True)
class Samples:
    """`rgb` `(N, 3)` uint8 colours and their `weights` `(N,)` float64.
    `pooled` says each colour is a bin's mean, so its members can sit up to
    half a bin (`POOL_STEP / 2` levels per channel) away from it."""

    rgb: np.ndarray
    weights: np.ndarray
    pooled: bool = False

    @property
    def is_empty(self) -> bool:
        return len(self.weights) == 0 or not float(self.weights.sum()) > 0.0


EMPTY = Samples(np.zeros((0, 3), dtype=np.uint8), np.zeros(0, dtype=np.float64))


@dataclass(frozen=True)
class Stats:
    """A region's figures. `hue` is None when nothing in it has a hue;
    `resultant` (0..1) is how tightly the hues agree, `hue_weight` the total
    weight that had a say in hue."""

    kind: str
    hue: float | None
    saturation: float
    lightness: float
    resultant: float = 0.0
    hue_weight: float = 0.0


@dataclass(frozen=True)
class Target:
    """What to aim at; None leaves that figure unaimed."""

    kind: str = MEAN
    hue: float | None = None
    saturation: float | None = None
    lightness: float | None = None

    @property
    def is_empty(self) -> bool:
        return self.hue is None and self.saturation is None and self.lightness is None


ZERO_AMOUNTS = {"hue": 0.0, "saturation": 0.0, "lightness": 0.0, "midtones": 0.0}


@dataclass(frozen=True)
class Solution:
    amounts: dict = field(default_factory=lambda: dict(ZERO_AMOUNTS))
    before: Stats | None = None
    after: Stats | None = None
    notes: tuple[str, ...] = ()

    @property
    def is_identity(self) -> bool:
        return not any(self.amounts.values())


def _region(document):
    """`(pixels, coverage or None)` of the active layer within the selection's
    bounds, or None when the selection misses the image."""
    pixels = document.active_layer.pixels
    selection = document.selection
    if selection is None:
        return pixels, None
    rect = selection.bounds.intersect(document.rect)
    if rect.is_empty:
        return None
    return pixels[rect.slices()], selection.coverage_window(rect)


def _bands(pixels, coverage):
    """Per band of rows: the visible pixels' `(n, 3)` rgb and float weights."""
    height, width = pixels.shape[:2]
    if height == 0 or width == 0:
        return
    rows = max(1, _BAND_PIXELS // width)
    for top in range(0, height, rows):
        check_cancelled()
        band = pixels[top:top + rows]
        keep = band[:, :, 3] > 0
        if coverage is not None:
            cover = coverage[top:top + rows]
            keep &= cover > 0
            weights = cover[keep].astype(np.float64) / 255.0
        else:
            weights = None
        rgb = band[keep][:, :3]
        if len(rgb):
            yield rgb, (np.ones(len(rgb)) if weights is None else weights)


def _pack(rgb: np.ndarray) -> np.ndarray:
    rgb = rgb.astype(np.int64)
    return (rgb[:, 0] << 16) | (rgb[:, 1] << 8) | rgb[:, 2]


def _unpack(keys: np.ndarray) -> np.ndarray:
    return np.stack([(keys >> 16) & 255, (keys >> 8) & 255, keys & 255], axis=1).astype(np.uint8)


def _distinct(keys: np.ndarray, weights: np.ndarray):
    """`keys` collapsed to distinct values with summed weights. Runs are
    merged first, which makes a flat-shaded band nearly free to sort."""
    if len(keys) > 1:
        heads = np.flatnonzero(np.concatenate(([True], keys[1:] != keys[:-1])))
        if len(heads) < len(keys):
            weights = np.add.reduceat(weights, heads)
            keys = keys[heads]
    unique, inverse = np.unique(keys, return_inverse=True)
    return unique, np.bincount(inverse, weights=weights, minlength=len(unique))


#: Above this many pixels, the exact path looks colours up in a table (32 MB)
#: instead of sorting every band: 5000x5000 at 16,000 colours went from
#: 2.4 s to well under the 1.5 s budget.
_TABLE_PIXELS = 1 << 20


class _Exact:
    """Distinct colours and their summed weights, until there are more than
    `EXACT_COLOURS` of them."""

    def __init__(self, *, large: bool) -> None:
        self.keys = np.zeros(0, dtype=np.int64)
        self.weights = np.zeros(0)
        # Slot + 1 per packed colour, 0 for unseen; uint16 holds the cap.
        self.table = np.zeros(1 << 24, dtype=np.uint16) if large else None

    def add(self, keys: np.ndarray, weights: np.ndarray) -> bool:
        """Count a band; False once the cap is passed."""
        if self.table is None:
            band_keys, band_w = _distinct(keys, weights)
            self.keys, self.weights = _distinct(
                np.concatenate((self.keys, band_keys)), np.concatenate((self.weights, band_w))
            )
            return len(self.keys) <= EXACT_COLOURS
        slots = self.table[keys]
        fresh_mask = slots == 0
        if fresh_mask.any():
            fresh = np.unique(keys[fresh_mask])
            known = len(self.keys)
            if known + len(fresh) > EXACT_COLOURS:
                return False
            self.table[fresh] = np.arange(known + 1, known + len(fresh) + 1)
            self.keys = np.concatenate((self.keys, fresh))
            self.weights = np.concatenate((self.weights, np.zeros(len(fresh))))
            slots = self.table[keys]
        self.weights += np.bincount(
            slots.astype(np.intp) - 1, weights=weights, minlength=len(self.keys)
        )
        return True

    def slots(self, keys: np.ndarray) -> np.ndarray:
        """Each of `keys`' slot in `self.keys`, all of them already added;
        table mode only, where a slot never moves."""
        return self.table[keys].astype(np.intp) - 1

    def samples(self) -> Samples:
        order = np.argsort(self.keys)
        return Samples(_unpack(self.keys[order]), self.weights[order].astype(np.float64))


def _truecolour_samples(document) -> Samples:
    region = _region(document)
    if region is None:
        return EMPTY
    shift = 8 - POOL_BITS
    bins = 1 << (3 * POOL_BITS)
    pooled_w = np.zeros(bins)
    pooled_sum = np.zeros((bins, 3))
    pixels = region[0]
    exact = _Exact(large=pixels.shape[0] * pixels.shape[1] > _TABLE_PIXELS)
    for rgb, weights in _bands(*region):
        if exact is not None and not exact.add(_pack(rgb), weights):
            exact = None
        coarse = rgb >> shift
        bin_of = (coarse[:, 0].astype(np.intp) << (2 * POOL_BITS)) | (
            coarse[:, 1].astype(np.intp) << POOL_BITS) | coarse[:, 2]
        pooled_w += np.bincount(bin_of, weights=weights, minlength=bins)
        for channel in range(3):
            pooled_sum[:, channel] += np.bincount(
                bin_of, weights=weights * rgb[:, channel], minlength=bins
            )
    if exact is not None:
        return exact.samples()
    used = pooled_w > 0
    means = pooled_sum[used] / pooled_w[used][:, None]
    rgb = np.clip(np.floor(means + 0.5), 0, 255).astype(np.uint8)
    return Samples(rgb, pooled_w[used], pooled=True)


def _indexed_samples(document) -> Samples:
    entries, counts = plot_samples(document)
    if counts is None or len(counts) == 0:
        return EMPTY
    used = np.asarray(counts) > 0
    return Samples(entries[used, :3].copy(), np.asarray(counts)[used].astype(np.float64))


def gather(document) -> Samples:
    """The colours Shift to Target will rewrite, with their weights: see the
    module docstring."""
    if document.palette is not None:
        return _indexed_samples(document)
    return _truecolour_samples(document)


def gather_reached(document) -> tuple[Samples, np.ndarray]:
    """A truecolour document's visible pixels within its selection as
    distinct (colour, coverage) pairs: `Samples` weighted by pixel count
    times reach, and each sample's reach (coverage over 255) in a second
    array. `gather` merges one colour's different coverages, which a caller
    modelling the blend through a soft selection cannot use.

    Above `EXACT_COLOURS` pairs, colours pool as `gather` pools them, each
    bin's colour the mean weighted by count times reach and its reach the
    mean of reach weighted the same way: right to first order, since a
    figure moves about linearly with the reach it is blended by."""
    region = _region(document)
    if region is None:
        return EMPTY, np.zeros(0)
    # Always the table: its slots keep their order as colours arrive, so a
    # pair is counted at slot * 256 + coverage without sorting every band.
    colours = _Exact(large=True)
    pairs = np.zeros(0)
    for rgb, weights in _bands(*region):
        keys = _pack(rgb)
        if not colours.add(keys, weights):
            return _pooled_reached(region)
        cover = np.rint(weights * 255.0).astype(np.intp)
        size = len(colours.keys) * 256
        if len(pairs) < size:
            pairs = np.concatenate((pairs, np.zeros(size - len(pairs))))
        pairs += np.bincount(colours.slots(keys) * 256 + cover, minlength=size)
        if np.count_nonzero(pairs) > EXACT_COLOURS:
            return _pooled_reached(region)
    found = np.flatnonzero(pairs)
    packed, cover = colours.keys[found >> 8], found & 255
    order = np.lexsort((cover, packed))
    reach = cover[order] / 255.0
    return Samples(_unpack(packed[order]), pairs[found][order] * reach), reach


def _pooled_reached(region) -> tuple[Samples, np.ndarray]:
    """`gather_reached` above `EXACT_COLOURS` pairs: a second pass, pooling."""
    shift = 8 - POOL_BITS
    bins = 1 << (3 * POOL_BITS)
    used = np.zeros(bins)
    reach_sum = np.zeros(bins)
    colour_sum = np.zeros((bins, 3))
    for rgb, weights in _bands(*region):
        coarse = rgb >> shift
        bin_of = (coarse[:, 0].astype(np.intp) << (2 * POOL_BITS)) | (
            coarse[:, 1].astype(np.intp) << POOL_BITS) | coarse[:, 2]
        used += np.bincount(bin_of, weights=weights, minlength=bins)
        reach_sum += np.bincount(bin_of, weights=weights * weights, minlength=bins)
        for channel in range(3):
            colour_sum[:, channel] += np.bincount(
                bin_of, weights=weights * rgb[:, channel], minlength=bins
            )
    kept = used > 0
    means = colour_sum[kept] / used[kept][:, None]
    rgb = np.clip(np.floor(means + 0.5), 0, 255).astype(np.uint8)
    return Samples(rgb, used[kept]), reach_sum[kept] / used[kept]


def has_visible(document) -> bool:
    """Whether `gather` would return any sample, stopping at the first one."""
    if document.palette is not None:
        lut = np.asarray(document.palette.opaque_lut, dtype=bool)[:256]
        opaque = np.zeros(256, dtype=bool)
        opaque[: len(lut)] = lut
        for layer in document.layers:
            pixels = layer.pixels
            if not pixels.size:
                continue
            rows = max(1, _BAND_PIXELS // max(1, pixels.shape[1]))
            for top in range(0, pixels.shape[0], rows):
                if np.any(opaque[pixels[top:top + rows]]):
                    return True
        return False
    region = _region(document)
    if region is None:
        return False
    for _ in _bands(*region):
        return True
    return False


def measure(rgb: np.ndarray):
    """`(hue_degrees, chroma_percent, lightness_percent)` of `(..., 3)` uint8."""
    hue, chroma, lightness = measure_colours(rgb)
    return hue, chroma * 100.0, lightness * 100.0


def targets_from_colour(rgba) -> dict | None:
    """`{"hue", "saturation", "lightness"}` whole-number targets taken from one
    colour, hue None when the colour is too grey to have one (`CHROMA_RAMP`),
    or None for a transparent colour, which has nothing to aim at."""
    if len(rgba) > 3 and rgba[3] == 0:
        return None
    colour = np.array([rgba[:3]], dtype=np.uint8)
    hue, chroma, lightness = (float(v[0]) for v in measure(colour))
    return {
        "hue": round(hue) % 360 if chroma / 100.0 >= CHROMA_RAMP else None,
        "saturation": round(chroma),
        "lightness": round(lightness),
    }


def _weighted_median(values: np.ndarray, weights: np.ndarray) -> float:
    """The value where the cumulative weight first passes half: the upper
    value on an exactly even split."""
    order = np.argsort(values, kind="stable")
    cumulative = np.cumsum(weights[order])
    position = int(np.searchsorted(cumulative, cumulative[-1] / 2.0, side="right"))
    return float(values[order][min(position, len(values) - 1)])


def _wrap(degrees: float) -> float:
    """`degrees` wrapped to -180..180."""
    return (degrees + 180.0) % 360.0 - 180.0


def statistics(samples: Samples, kind: str = MEAN) -> Stats:
    """The region's figures, `kind` `MEAN` or `MEDIAN`."""
    if samples.is_empty:
        return Stats(kind, None, 0.0, 0.0)
    weights = samples.weights
    hue, chroma, lightness = measure(samples.rgb)
    total = weights.sum()
    hue_w = weights * chroma_gate(chroma / 100.0)
    hue_total = float(hue_w.sum())
    mean_hue = None
    resultant = 0.0
    if hue_total > 0.0:
        radians = np.radians(hue)
        sin = float(np.dot(hue_w, np.sin(radians)))
        cos = float(np.dot(hue_w, np.cos(radians)))
        resultant = math.hypot(sin, cos) / hue_total
        mean_hue = math.degrees(math.atan2(sin, cos)) % 360.0
    if kind == MEDIAN:
        saturation = _weighted_median(chroma, weights)
        light = _weighted_median(lightness, weights)
        if mean_hue is not None:
            gated = hue_w > 0
            offsets = (hue[gated] - mean_hue + 180.0) % 360.0 - 180.0
            mean_hue = (mean_hue + _weighted_median(offsets, hue_w[gated])) % 360.0
    else:
        saturation = float(np.dot(weights, chroma) / total)
        light = float(np.dot(weights, lightness) / total)
    return Stats(kind, mean_hue, float(saturation), float(light), resultant, hue_total)



_NAMES = {"hue": "Hue", "saturation": "Saturation", "lightness": "Lightness"}


class _Search:
    """Evaluates amounts against the samples, counting evaluations. `exact`
    says all-zero amounts leave the samples untouched, which a caller's
    closure over other edits does not."""

    def __init__(self, samples, kind, shift, *, exact=True):
        self.samples = samples
        self.kind = kind
        self.shift = shift
        self.exact = exact
        self.evaluations = 0

    def __call__(self, amounts) -> Stats:
        self.evaluations += 1
        if self.exact and not any(amounts.values()):
            return statistics(self.samples, self.kind)
        rgb = self.shift(self.samples.rgb, **amounts)
        return statistics(Samples(rgb, self.samples.weights), self.kind)


def _figure(stats: Stats, name: str) -> float:
    return stats.saturation if name == "saturation" else stats.lightness


def _search_knob(evaluate, amounts, knob, figure_name, target, stats):
    """Move `amounts[knob]` until the figure lands within `DEAD_BAND` of
    `target`, assuming the figure rises with the amount. Returns the new
    amounts and their stats."""
    start = amounts[knob]
    error = _figure(stats, figure_name) - target
    if abs(error) <= DEAD_BAND:
        return amounts, stats
    end = AMOUNT_LIMIT if error < 0 else -AMOUNT_LIMIT
    if start == end:
        return amounts, stats
    trial = {**amounts, knob: end}
    end_stats = evaluate(trial)
    end_error = _figure(end_stats, figure_name) - target
    if abs(end_error) <= DEAD_BAND or (end_error < 0) == (error < 0):
        # Reached, or the limit still falls short: the closest there is.
        if abs(end_error) <= abs(error):
            return trial, end_stats
        return amounts, stats
    lo, lo_err = start, error
    hi, hi_err = end, end_error
    side = 0
    best = (abs(error), start, stats)
    if abs(end_error) < best[0]:
        best = (abs(end_error), end, end_stats)
    for _ in range(_MAX_SEARCH_STEPS):
        if abs(hi - lo) < _MIN_INTERVAL:
            break
        guess = hi - hi_err * (hi - lo) / (hi_err - lo_err)
        if not min(lo, hi) < guess < max(lo, hi):
            guess = (lo + hi) / 2.0
        guess_stats = evaluate({**amounts, knob: guess})
        guess_err = _figure(guess_stats, figure_name) - target
        if abs(guess_err) < best[0]:
            best = (abs(guess_err), guess, guess_stats)
        if abs(guess_err) <= DEAD_BAND:
            break
        if (guess_err < 0) == (hi_err < 0):
            hi, hi_err = guess, guess_err
            if side == 1:
                lo_err /= 2.0
            side = 1
        else:
            lo, lo_err = guess, guess_err
            if side == -1:
                hi_err /= 2.0
            side = -1
    return {**amounts, knob: best[1]}, best[2]


def _hue_miss(stats, target) -> float:
    return math.inf if stats.hue is None else abs(_wrap(target - stats.hue))


def _search_hue(evaluate, amounts, target, stats):
    """Rotate so the hue lands within `HUE_DEAD_BAND` of `target`: one seed
    by the whole difference, then nudges of at most `HUE_NUDGE` degrees
    either side of it, since past the seed only rounding is left to fix and
    a median can jump when a whole re-seed is taken."""
    if stats.hue is None or _hue_miss(stats, target) <= HUE_DEAD_BAND:
        return amounts, stats
    seed = _wrap(amounts["hue"] + _wrap(target - stats.hue))
    seeded = {**amounts, "hue": seed}
    best = seeded, evaluate(seeded)
    for offset in _HUE_OFFSETS:
        if _hue_miss(best[1], target) <= HUE_DEAD_BAND:
            break
        trial = {**amounts, "hue": _wrap(seed + offset)}
        trial_stats = evaluate(trial)
        if _hue_miss(trial_stats, target) < _hue_miss(best[1], target):
            best = trial, trial_stats
    if _hue_miss(best[1], target) >= _hue_miss(stats, target):
        return amounts, stats
    return best


#: Hue's knob range, which a bracketed hue search clamps to and never wraps.
HUE_LIMIT = 180.0
#: Secant steps after the seed, then the scan's spacing in degrees, then the
#: cap on one bracketed hue search's evaluations per pass.
_HUE_SECANT_STEPS = 12
_HUE_SCAN_STEP = 15.0
_HUE_BRACKET_CAP = 48
#: A sign change whose ends both miss by more than this is the error wrapping
#: round the circle, not a root.
_HUE_WRAP_MISS = 90.0


def _hue_error(stats, target):
    return None if stats.hue is None else _wrap(stats.hue - target)


def _clamp_hue(value: float) -> float:
    return max(-HUE_LIMIT, min(HUE_LIMIT, value))


class _HueTrials:
    """One bracketed hue search's evaluations, its budget and its best."""

    def __init__(self, evaluate, amounts, target, stats):
        self.evaluate = evaluate
        self.amounts = amounts
        self.target = target
        self.left = _HUE_BRACKET_CAP
        self.best = (_hue_miss(stats, target), amounts["hue"], stats)

    def __call__(self, value):
        """`(value, error or None)` at a clamped knob value, or None once spent."""
        if self.left <= 0:
            return None
        self.left -= 1
        value = _clamp_hue(value)
        stats = self.evaluate({**self.amounts, "hue": value})
        miss = _hue_miss(stats, self.target)
        if miss < self.best[0]:
            self.best = (miss, value, stats)
        return value, _hue_error(stats, self.target)

    @property
    def done(self) -> bool:
        return self.best[0] <= HUE_DEAD_BAND or self.left <= 0


def _hue_secant(trials, first, second) -> None:
    """Secant steps on the wrapped error from two `(value, error)` points; a
    flat pair halves toward the best point instead of dividing by zero."""
    points = [first, second]
    for _ in range(_HUE_SECANT_STEPS):
        if trials.done:
            return
        (x0, e0), (x1, e1) = points[-2], points[-1]
        if e1 is None or e0 is None or e0 == e1:
            guess = (x1 + trials.best[1]) / 2.0
        else:
            guess = x1 - e1 * (x1 - x0) / (e1 - e0)
        guess = _clamp_hue(guess)
        if abs(guess - x1) < _MIN_INTERVAL:
            return
        point = trials(guess)
        if point is None:
            return
        points.append(point)


def _hue_bracket(trials, low, high) -> None:
    """False position between two scan points whose errors differ in sign."""
    (lo, lo_err), (hi, hi_err) = low, high
    side = 0
    while not trials.done and abs(hi - lo) >= _MIN_INTERVAL:
        guess = hi - hi_err * (hi - lo) / (hi_err - lo_err)
        if not min(lo, hi) < guess < max(lo, hi):
            guess = (lo + hi) / 2.0
        point = trials(guess)
        if point is None or point[1] is None:
            return
        if (point[1] < 0) == (hi_err < 0):
            hi, hi_err = point
            if side == 1:
                lo_err /= 2.0
            side = 1
        else:
            lo, lo_err = point
            if side == -1:
                hi_err /= 2.0
            side = -1


def _search_hue_bracket(evaluate, amounts, target, stats, *, scanned=None):
    """Hue for a range, which rotates its falloff colours only partly, so the
    seed undershoots: seed, secant on the wrapped error, and if that still
    misses, a scan of the whole knob then a bracketed search from its best.
    The knob is clamped, never wrapped: for a range 200 and -160 differ.
    `scanned`, a list shared across passes, keeps the scan to one per solve:
    a later pass would scan the same points again."""
    if stats.hue is None or _hue_miss(stats, target) <= HUE_DEAD_BAND:
        return amounts, stats
    trials = _HueTrials(evaluate, amounts, target, stats)
    start = (amounts["hue"], _hue_error(stats, target))
    seeded = trials(amounts["hue"] + _wrap(target - stats.hue))
    if seeded[0] != start[0]:
        _hue_secant(trials, start, seeded)
    if trials.best[0] > HUE_OFF_TARGET and not scanned:
        if scanned is not None:
            scanned.append(True)
        scan = []
        value = -HUE_LIMIT
        while value <= HUE_LIMIT and trials.left > 0:
            scan.append(trials(value))
            value += _HUE_SCAN_STEP
        brackets = [
            (a, b) for a, b in zip(scan, scan[1:])
            if a[1] is not None and b[1] is not None and (a[1] < 0) != (b[1] < 0)
            and min(abs(a[1]), abs(b[1])) <= _HUE_WRAP_MISS
        ]
        if brackets:
            low, high = min(brackets, key=lambda pair: min(abs(pair[0][1]), abs(pair[1][1])))
            _hue_bracket(trials, low, high)
    _miss, value, best_stats = trials.best
    if value == amounts["hue"]:
        return amounts, stats
    return {**amounts, "hue": value}, best_stats


def _rounded(amounts) -> dict:
    return {name: round(float(value), 2) + 0.0 for name, value in amounts.items()}


def _knob_miss(stats, name, target) -> float:
    wanted = getattr(target, name)
    if name == "hue":
        return _hue_miss(stats, wanted)
    return abs(_figure(stats, name) - wanted)


def _whole_numbers(evaluate, amounts, target, aimed_knobs) -> dict:
    """Each aimed knob, in solve order, set to whichever of its floor and
    ceiling lands its figure nearer, the others held."""
    amounts = dict(amounts)
    for name, knob in aimed_knobs:
        value = amounts[knob]
        limit = HUE_LIMIT if knob == "hue" else AMOUNT_LIMIT
        low = max(-limit, float(math.floor(value)))
        high = min(limit, float(math.ceil(value)))
        if low == high:
            amounts[knob] = low
            continue
        trials = [({**amounts, knob: choice}) for choice in (low, high)]
        misses = [_knob_miss(evaluate(trial), name, target) for trial in trials]
        amounts = trials[0] if misses[0] <= misses[1] else trials[1]
    return {name: float(value) + 0.0 for name, value in amounts.items()}


def solve(
    samples: Samples,
    target: Target,
    shift,
    *,
    lightness_knob: str = "lightness",
    start: dict | None = None,
    integer: bool = False,
    hue_search: str = "seed",
    passes: int | None = None,
) -> Solution:
    """The amounts that move `samples`' figures onto `target` under `shift`:
    see the module docstring. `lightness_knob` is `"lightness"` or
    `"midtones"`.

    `start` is the amounts to search from (a missing knob reads 0); given,
    all-zero amounts are not assumed to leave the samples untouched, since a
    caller's `shift` may close over other edits. `integer` lands every aimed
    knob on a whole number. `hue_search` `"bracket"` is for a hue range, which
    turns its falloff colours only partly: the seed alone undershoots there.
    `passes` caps the passes, `MAX_PASSES` when None; a search through a
    soft-edged region's blend couples the figures more tightly and can need
    more.
    """
    origin = dict(ZERO_AMOUNTS)
    if start is not None:
        origin.update({name: float(value) for name, value in start.items()})
    evaluate = _Search(samples, target.kind, shift, exact=start is None)
    if samples.is_empty or target.is_empty:
        if start is None or samples.is_empty:
            before = statistics(samples, target.kind)
        else:
            before = evaluate(origin)
        return Solution(origin, before, before, ())
    before = evaluate(dict(origin))
    amounts = dict(origin)
    stats = before
    no_hue = False
    if hue_search == "bracket":
        scanned: list = []

        def search_hue(*args):
            return _search_hue_bracket(*args, scanned=scanned)
    else:
        search_hue = _search_hue
    best = (_worst_miss(before, target), dict(amounts), before)
    for _ in range(MAX_PASSES if passes is None else passes):
        previous = dict(amounts)
        if target.saturation is not None:
            amounts, stats = _search_knob(
                evaluate, amounts, "saturation", "saturation", target.saturation, stats
            )
        if target.hue is not None:
            if stats.hue is None:
                no_hue = True
            else:
                no_hue = False
                amounts, stats = search_hue(evaluate, amounts, target.hue, stats)
        if target.lightness is not None:
            amounts, stats = _search_knob(
                evaluate, amounts, lightness_knob, "lightness", target.lightness, stats
            )
        miss = _worst_miss(stats, target)
        if miss < best[0]:
            best = (miss, dict(amounts), stats)
        if all(abs(amounts[k] - previous[k]) < SETTLED for k in amounts):
            break
    # Coupled knobs can swing a later pass past an earlier, better one.
    _miss, amounts, stats = best
    unpolished = None
    if integer:
        unpolished = stats
        aimed_knobs = [
            (name, knob)
            for name, knob in (("saturation", "saturation"), ("hue", "hue"),
                               ("lightness", lightness_knob))
            if getattr(target, name) is not None
        ]
        amounts = _whole_numbers(evaluate, amounts, target, aimed_knobs)
    else:
        amounts = _rounded(amounts)
    if start is not None or any(amounts.values()):
        after = evaluate(amounts)
    else:
        after = before
    notes = _notes(target, amounts, after, no_hue, lightness_knob, unpolished,
                   clamped_hue=hue_search == "bracket")
    return Solution(amounts, before, after, notes)


def _worst_miss(stats, target) -> tuple[bool, float]:
    """`(hue aimed but unmeasurable, the measurable aimed figure furthest
    off in units of its own tolerance)`, compared in that order, so a region
    with no hue at all is still judged on its other figures."""
    worst = 0.0
    no_hue = target.hue is not None and stats.hue is None
    if target.hue is not None and not no_hue:
        worst = _hue_miss(stats, target.hue) / HUE_OFF_TARGET
    for name in ("saturation", "lightness"):
        wanted = getattr(target, name)
        if wanted is not None:
            worst = max(worst, abs(_figure(stats, name) - wanted) / OFF_TARGET)
    return no_hue, worst


def _notes(target, amounts, after, no_hue, lightness_knob, unpolished=None,
           clamped_hue=False) -> tuple[str, ...]:
    """`unpolished` is the figures before `integer` rounding: a miss it did
    not have is the whole-number grid's, not the targets'. `clamped_hue`
    says the hue knob was a range's, held to -180..180 rather than wrapped."""
    notes = []
    aimed = sum(value is not None for value in (target.hue, target.saturation, target.lightness))
    if target.hue is not None:
        if no_hue or after.hue is None:
            notes.append(NO_HUE_NOTE)
        else:
            if after.resultant < SPREAD_RESULTANT:
                notes.append(SPREAD_NOTE)
            if abs(_wrap(target.hue - after.hue)) > HUE_OFF_TARGET:
                reached = round(after.hue) % 360
                if unpolished is not None and _hue_miss(unpolished, target.hue) <= HUE_OFF_TARGET:
                    notes.append(_grid_note("hue", f"{reached} deg"))
                else:
                    # A range turned all the way is a limit, not the targets' pull.
                    # A seeded (whole-image) hue wraps, so +-180 is no limit there.
                    at_limit = clamped_hue and abs(amounts.get("hue", 0.0)) >= HUE_LIMIT
                    notes.append(_hue_note(reached, 1 if at_limit else aimed))
    for name, knob in (("saturation", "saturation"), ("lightness", lightness_knob)):
        wanted = getattr(target, name)
        if wanted is None:
            continue
        reached = _figure(after, name)
        if abs(reached - wanted) > OFF_TARGET:
            if unpolished is not None and abs(_figure(unpolished, name) - wanted) <= OFF_TARGET:
                notes.append(_grid_note(name, f"{round(reached)} %"))
                continue
            at_limit = abs(amounts[knob]) >= AMOUNT_LIMIT
            notes.append(_off_note(name, f"{round(reached)} %", at_limit, aimed))
    return tuple(notes)


def _grid_note(name, reached) -> str:
    return f"{_NAMES[name]} reached {reached}, the nearest whole-number setting."


def _hue_note(reached, aimed) -> str:
    """Hue has no limit to reach, so its miss is rounding or the other targets."""
    if aimed == 1:
        return f"Hue reached {reached} deg, the nearest these colours land."
    return f"Hue reached {reached} deg; the targets pull against each other."


def _off_note(name, reached, at_limit, aimed) -> str:
    if at_limit or aimed == 1:
        return f"{_NAMES[name]} reached {reached}, the closest this can get."
    return f"{_NAMES[name]} reached {reached}; the targets pull against each other."


__all__ = [
    "DEAD_BAND",
    "EMPTY",
    "EXACT_COLOURS",
    "HUE_DEAD_BAND",
    "MEAN",
    "MEDIAN",
    "NO_HUE_NOTE",
    "POOL_BITS",
    "SPREAD_NOTE",
    "Samples",
    "Solution",
    "Stats",
    "Target",
    "gather",
    "gather_reached",
    "has_visible",
    "measure",
    "solve",
    "statistics",
    "targets_from_colour",
]
