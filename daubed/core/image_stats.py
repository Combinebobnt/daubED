"""Numbers about the image as a whole: per-channel minimum, maximum, mean,
median and spread, and the colours at its extremes.

Read-only and Qt-free: nothing here edits a document, so there is no history
command, and the Image Statistics dialog is the only reader.

**What is sampled is what will be saved**, `save_flatten`'s output (hidden
layers dropped, blend modes applied, exact), not the active layer the
adjustments' histograms (`core/histogram.py`) count. The one exception is a
`frame=` layer index, which samples that layer alone: under Frame View the
canvas shows one layer, and the composite would describe an image nobody is
looking at.

**The selection narrows it, on both document kinds**, and a feathered one
weights each pixel by its coverage / 255, the same rule as the adjustments'
histograms. **Fully transparent pixels are left out** (alpha 0; on an indexed
document, any index whose palette entry has alpha 0, or which lies past the
palette's end), since their RGB is arbitrary and names nothing visible; their
count is still reported.

**Medians take the upper level on an even split**: the level where the
cumulative weight first exceeds half, `histogram.percentile_level`'s rule,
recomputed here over float histograms because that one casts to int64 and
would round feathered weights away.

**Indexed documents count by index.** The flattened index plane is binned per
index, so every statistic runs over at most 256 weighted samples. Duplicate
RGB entries stay separate samples, which changes nothing for the means but
matters for "most common", reported as an index. The extremes there break
ties to the lowest palette index, since the samples are palette entries; on
truecolour they break ties to the lowest flat pixel position.

**The work runs in row bands and accumulates**, since a layered truecolour
`save_flatten` is the float64 reference compositor and costs hundreds of MB
in one piece at 5000x5000. Every statistic folds band by band, and the bands
cover only the selection's bounds, so a small selection on a huge image is
cheap. `BAND_PIXELS` keeps a band's float64 flatten near 64 MiB.

**Distinct colours and most common count RGB, unweighted**: each visible
pixel counts once whatever its coverage, and alpha is ignored (packing RGBA
would need 2^32 bins). At or under `SMALL_COUNT_PIXELS` the packed values are
gathered and counted once; above it a `1 << 24` int32 accumulator (64 MiB)
takes each band's counts, so no band allocates a second full-size array.

Measured 2026-11-27 at 5000x5000 random content, whole image, load average
about 4: truecolour one layer 3.1 s and 188 MiB peak growth, three layers
(Normal, Multiply, Screen) 6.4 s and 264 MiB, both with the colour
accumulator; indexed one layer 0.04 s and 7 MiB. Hence the dialog's
estimate-then-ask refresh rather than a recompute after every edit.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from daubed.core.document import PixelKind, save_flatten
from daubed.core.geometry import Rect
from daubed.core.hsv import rgb_to_hsv
from daubed.core.layer_tree import effectively_visible
from daubed.core.palette_ops import luma_values
from daubed.core.progress import NULL_PROGRESS

#: The per-channel table's rows, in order.
STAT_ROWS = ("red", "green", "blue", "alpha", "luma")

#: Pixels per band. About 96 bytes of float64 working set a pixel in the
#: reference compositor, so this keeps one band's flatten near 64 MiB.
BAND_PIXELS = 700_000

#: At or under this many scope pixels, colours are counted in one pass.
SMALL_COUNT_PIXELS = 65_536

_LEVELS = np.arange(256, dtype=np.float64)


class _UseDocumentSelection:
    def __repr__(self) -> str:
        return "DOCUMENT_SELECTION"


#: `compute`'s default `selection`: whatever the document holds.
DOCUMENT_SELECTION = _UseDocumentSelection()


@dataclass(frozen=True)
class ChannelStats:
    minimum: int
    maximum: int
    mean: float
    median: int
    std: float


@dataclass(frozen=True)
class Found:
    """A colour the statistics name: its RGBA as Python ints, and its palette
    index on an indexed document (None on truecolour, or for a per-channel
    colour no palette entry holds)."""

    rgba: tuple[int, int, int, int]
    index: int | None = None


@dataclass(frozen=True)
class ImageStats:
    scope: str  # "image" or "selection"
    feathered: bool
    #: Pixels in scope with coverage and alpha above 0.
    visible: int
    #: Pixels in scope left out for being fully transparent.
    transparent: int
    #: One `ChannelStats` per `STAT_ROWS` entry, in that order.
    channels: tuple[ChannelStats, ...]
    #: Per-channel means, unrounded.
    mean_rgba: tuple[float, float, float, float]
    #: Per-channel medians.
    median_rgba: tuple[int, int, int, int]
    darkest: Found
    brightest: Found
    most_saturated: Found
    most_common: Found
    #: Distinct RGB among visible pixels; None on an indexed document.
    distinct: int | None
    #: Indexed only: palette entries used by visible pixels, and the size.
    palette_used: int | None = None
    palette_size: int | None = None
    #: The layer index sampled alone, or None for the composite.
    frame: int | None = None

    @property
    def is_indexed(self) -> bool:
        return self.palette_size is not None

    def channel(self, name: str) -> ChannelStats:
        return self.channels[STAT_ROWS.index(name)]


def scope_rect(document, selection) -> Rect:
    """The canvas region `compute` reads: the selection's bounds clipped to
    the canvas, or the whole canvas without one."""
    canvas = Rect.from_size(document.size)
    if selection is None:
        return canvas
    return selection.bounds.intersect(canvas)


def composite_layer_count(document) -> int:
    """Count effectively visible layers for a cost estimate, with a minimum
    of one to account for sampling even an all-hidden composite."""
    return max(1, sum(effectively_visible(document, layer) for layer in document.layers))


def cost_units(document, *, selection=DOCUMENT_SELECTION, frame=None) -> int:
    """Scope pixels times the layers that composite, for a caller estimating
    how long `compute` will take from a rate it measured."""
    if selection is DOCUMENT_SELECTION:
        selection = document.selection
    rect = scope_rect(document, selection)
    if rect.is_empty:
        return 0
    layers = 1 if frame is not None else composite_layer_count(document)
    return rect.w * rect.h * layers


def compute(
    document, *, selection=DOCUMENT_SELECTION, frame=None, progress=NULL_PROGRESS
) -> ImageStats | None:
    """The statistics of `document`, or None with no visible pixel in scope.

    `selection` defaults to the document's own; pass None for the whole
    image. `frame` is a layer index to sample alone. `progress` hears one
    report per band, and a `Cancelled` it raises propagates.
    """
    if selection is DOCUMENT_SELECTION:
        selection = document.selection
    if selection is not None and selection.is_empty:
        return None
    if frame is not None:
        document.check_index(frame)
    rect = scope_rect(document, selection)
    if rect.is_empty:
        return None
    indexed = document.kind is PixelKind.INDEX8
    acc = _IndexedAccumulator(document.palette) if indexed else _TruecolourAccumulator(rect)
    rows = max(1, BAND_PIXELS // rect.w)
    total = -(-rect.h // rows)
    feathered = selection is not None and selection.coverage is not None
    for number, y in enumerate(range(rect.y, rect.y + rect.h, rows)):
        band = Rect(rect.x, y, rect.w, min(rows, rect.y + rect.h - y))
        if frame is not None:
            pixels = document.layers[frame].pixels[band.slices()]
        else:
            pixels = save_flatten(document, rect=band)
        if selection is None:
            coverage = None
        else:
            coverage = selection.filled_coverage_window(band)
        acc.add(pixels, coverage, feathered, band, document.size.w)
        progress.report(number + 1, total)
    return acc.result(
        scope="image" if selection is None else "selection",
        feathered=feathered,
        frame=frame,
    )


def _channel_stats(hist: np.ndarray) -> ChannelStats:
    total = hist.sum()
    used = np.flatnonzero(hist > 0)
    mean = float((hist * _LEVELS).sum() / total)
    variance = float((hist * (_LEVELS - mean) ** 2).sum() / total)
    return ChannelStats(
        minimum=int(used[0]),
        maximum=int(used[-1]),
        mean=mean,
        median=_median_level(hist),
        std=float(np.sqrt(max(variance, 0.0))),
    )


def _median_level(hist: np.ndarray) -> int:
    """The level where the cumulative weight first exceeds half."""
    cumulative = np.cumsum(hist)
    level = int(np.searchsorted(cumulative, hist.sum() * 0.5, side="right"))
    return min(level, 255)


def _luma_levels(lumas: np.ndarray) -> np.ndarray:
    return np.clip(np.floor(lumas + 0.5), 0, 255).astype(np.intp)


def _ints(values) -> tuple[int, ...]:
    return tuple(int(v) for v in values)


class _Best:
    """A running extreme: replaced only by a strictly better key, so the
    first candidate seen wins a tie."""

    def __init__(self) -> None:
        self.key = None
        self.found: Found | None = None

    def offer(self, key, found_of) -> None:
        if self.key is None or key > self.key:
            self.key = key
            self.found = found_of()


class _Stats:
    """The parts both accumulators share: the five weighted histograms and
    luma's float sums."""

    def __init__(self) -> None:
        self.hist = np.zeros((len(STAT_ROWS), 256), dtype=np.float64)
        self.luma_sum = 0.0
        self.luma_squares = 0.0
        self.weight = 0.0
        self.visible = 0
        self.transparent = 0

    def add_samples(self, samples: np.ndarray, weights, lumas: np.ndarray) -> None:
        for channel in range(4):
            self.hist[channel] += np.bincount(
                samples[:, channel], weights=weights, minlength=256
            )[:256]
        self.hist[4] += np.bincount(_luma_levels(lumas), weights=weights, minlength=256)[:256]
        w = np.ones(len(lumas)) if weights is None else weights
        self.luma_sum += float((w * lumas).sum())
        self.luma_squares += float((w * lumas * lumas).sum())
        self.weight += float(w.sum())

    def channels(self) -> tuple[ChannelStats, ...]:
        rows = [_channel_stats(self.hist[row]) for row in range(4)]
        luma = _channel_stats(self.hist[4])
        mean = self.luma_sum / self.weight
        variance = self.luma_squares / self.weight - mean * mean
        rows.append(
            ChannelStats(
                luma.minimum, luma.maximum, mean, luma.median,
                float(np.sqrt(max(variance, 0.0))),
            )
        )
        return tuple(rows)


class _TruecolourAccumulator(_Stats):
    def __init__(self, rect: Rect) -> None:
        super().__init__()
        self.darkest = _Best()
        self.brightest = _Best()
        self.saturated = _Best()
        self.small = rect.w * rect.h <= SMALL_COUNT_PIXELS
        self.packed_parts: list[np.ndarray] = []
        self.colour_counts = None if self.small else np.zeros(1 << 24, dtype=np.int32)

    def add(self, pixels, coverage, feathered, band: Rect, canvas_width: int) -> None:
        alpha = pixels[:, :, 3]
        covered = np.ones(alpha.shape, dtype=bool) if coverage is None else coverage > 0
        keep = covered & (alpha > 0)
        self.transparent += int(np.count_nonzero(covered & (alpha == 0)))
        count = int(np.count_nonzero(keep))
        if count == 0:
            return
        self.visible += count
        samples = pixels[keep]
        weights = coverage[keep].astype(np.float64) / 255.0 if feathered else None
        lumas = luma_values(samples[:, :3])
        self.add_samples(samples, weights, lumas)

        local_y, local_x = np.nonzero(keep)
        positions = (local_y + band.y) * canvas_width + (local_x + band.x)

        def found(i):
            return lambda: Found(_ints(samples[i]))

        # Keys negate the position so `>` prefers the earlier pixel on a tie.
        i = int(np.argmin(lumas))
        self.darkest.offer((-lumas[i], -positions[i]), found(i))
        i = int(np.argmax(lumas))
        self.brightest.offer((lumas[i], -positions[i]), found(i))
        _, saturation, value = rgb_to_hsv(samples[:, :3].astype(np.float64) / 255.0)
        top = saturation.max()
        candidates = np.flatnonzero(saturation == top)
        i = int(candidates[np.argmax(value[candidates])])
        self.saturated.offer((top, value[i], -positions[i]), found(i))

        packed = (
            samples[:, 0].astype(np.uint32) << 16
            | samples[:, 1].astype(np.uint32) << 8
            | samples[:, 2].astype(np.uint32)
        )
        if self.small:
            self.packed_parts.append(packed)
        else:
            values, counts = np.unique(packed, return_counts=True)
            self.colour_counts[values] += counts.astype(np.int32)

    def _colours(self) -> tuple[int, int]:
        """Distinct RGB, and the most common one packed (lowest on a tie)."""
        if self.small:
            values, counts = np.unique(np.concatenate(self.packed_parts), return_counts=True)
            return len(values), int(values[np.argmax(counts)])
        return int(np.count_nonzero(self.colour_counts)), int(np.argmax(self.colour_counts))

    def result(self, **header) -> ImageStats | None:
        if self.visible == 0:
            return None
        channels = self.channels()
        distinct, common = self._colours()
        return ImageStats(
            visible=self.visible,
            transparent=self.transparent,
            channels=channels,
            mean_rgba=tuple(row.mean for row in channels[:4]),
            median_rgba=tuple(row.median for row in channels[:4]),
            darkest=self.darkest.found,
            brightest=self.brightest.found,
            most_saturated=self.saturated.found,
            most_common=Found((common >> 16 & 255, common >> 8 & 255, common & 255, 255)),
            distinct=distinct,
            **header,
        )


class _IndexedAccumulator(_Stats):
    def __init__(self, palette) -> None:
        super().__init__()
        self.palette_size = len(palette.entries)
        # Padded to 256 with alpha 0, so a stray index counts as transparent.
        self.entries = np.zeros((256, 4), dtype=np.uint8)
        self.entries[: self.palette_size] = palette.entries
        self.weights = np.zeros(256, dtype=np.float64)
        self.hits = np.zeros(256, dtype=np.int64)

    def add(self, pixels, coverage, feathered, band, canvas_width) -> None:
        indices = pixels.ravel()
        if coverage is None:
            self.hits += np.bincount(indices, minlength=256)[:256]
            self.weights += np.bincount(indices, minlength=256)[:256]
            return
        cov = coverage.ravel()
        covered = cov > 0
        self.hits += np.bincount(indices[covered], minlength=256)[:256]
        weights = cov[covered].astype(np.float64) / 255.0 if feathered else None
        self.weights += np.bincount(indices[covered], weights=weights, minlength=256)[:256]

    def result(self, **header) -> ImageStats | None:
        opaque = self.entries[:, 3] > 0
        used = opaque & (self.hits > 0)
        self.visible = int(self.hits[opaque].sum())
        self.transparent = int(self.hits[~opaque].sum())
        if self.visible == 0:
            return None
        where = np.flatnonzero(used)
        samples = self.entries[where]
        lumas = luma_values(samples[:, :3])
        self.add_samples(samples, self.weights[where], lumas)
        channels = self.channels()

        def found(i):
            return Found(_ints(samples[i]), int(where[i]))

        # `where` ascends, so argmin/argmax already take the lowest index.
        _, saturation, value = rgb_to_hsv(samples[:, :3].astype(np.float64) / 255.0)
        top = np.flatnonzero(saturation == saturation.max())
        return ImageStats(
            visible=self.visible,
            transparent=self.transparent,
            channels=channels,
            mean_rgba=tuple(row.mean for row in channels[:4]),
            median_rgba=tuple(row.median for row in channels[:4]),
            darkest=found(int(np.argmin(lumas))),
            brightest=found(int(np.argmax(lumas))),
            most_saturated=found(int(top[np.argmax(value[top])])),
            most_common=found(int(np.argmax(self.weights[where]))),
            distinct=None,
            palette_used=len(where),
            palette_size=self.palette_size,
            **header,
        )


def _hex(rgba) -> str:
    return "#{:02X}{:02X}{:02X}".format(*rgba[:3])


def scope_line(stats: ImageStats) -> str:
    """The header line: what was sampled and how many pixels counted."""
    if stats.frame is not None:
        what = "Frame, selection" if stats.scope == "selection" else "Frame"
    elif stats.scope == "selection":
        what = "Selection"
    else:
        what = "Whole image"
    line = f"{what}, {stats.visible:,} visible pixels"
    if stats.feathered:
        line += " (feathered)"
    return line


def colour_rows(stats: ImageStats) -> list[tuple[str, Found, str]]:
    """The named colours in display order, each with a short note."""
    mean = Found(tuple(int(np.floor(v + 0.5)) for v in stats.mean_rgba))
    return [
        ("Mean colour", mean, "per channel"),
        ("Median colour", Found(stats.median_rgba), "per channel"),
        ("Darkest", stats.darkest, "by luma"),
        ("Brightest", stats.brightest, "by luma"),
        ("Most saturated", stats.most_saturated, "HSV saturation"),
        ("Most common", stats.most_common, "palette index" if stats.is_indexed else "RGB"),
    ]


def describe_colour(found: Found) -> str:
    text = f"{_hex(found.rgba)}  {', '.join(str(c) for c in found.rgba)}"
    if found.index is not None:
        text += f"  (index {found.index})"
    return text


def count_lines(stats: ImageStats) -> list[str]:
    lines = []
    if stats.transparent:
        lines.append(f"{stats.transparent:,} transparent pixels not counted")
    if stats.is_indexed:
        lines.append(f"Palette entries used: {stats.palette_used} of {stats.palette_size}")
    else:
        lines.append(f"Distinct colours: {stats.distinct:,}")
    return lines


def format_value(column: str, value) -> str:
    """Whole numbers for min, max and median; one decimal for mean and std."""
    if column in ("mean", "std"):
        return f"{value:.1f}"
    return str(value)


#: The table's columns: (heading, `ChannelStats` attribute).
COLUMNS = (
    ("Min", "minimum"),
    ("Max", "maximum"),
    ("Mean", "mean"),
    ("Median", "median"),
    ("Std dev", "std"),
)


def report_text(stats: ImageStats, header: str | None = None) -> str:
    """The whole report as plain text, for the clipboard. `header` replaces
    `scope_line` when the caller knows more (a frame's position)."""
    lines = [header or scope_line(stats), ""]
    lines.append("\t".join(["Channel"] + [heading for heading, _ in COLUMNS]))
    for name, row in zip(STAT_ROWS, stats.channels):
        values = [format_value(attr, getattr(row, attr)) for _, attr in COLUMNS]
        lines.append("\t".join([name.capitalize()] + values))
    lines.append("")
    for label, found, note in colour_rows(stats):
        lines.append(f"{label} ({note}): {describe_colour(found)}")
    lines.append("")
    lines.extend(count_lines(stats))
    return "\n".join(lines) + "\n"


__all__ = [
    "BAND_PIXELS",
    "COLUMNS",
    "DOCUMENT_SELECTION",
    "STAT_ROWS",
    "SMALL_COUNT_PIXELS",
    "ChannelStats",
    "Found",
    "ImageStats",
    "colour_rows",
    "composite_layer_count",
    "compute",
    "cost_units",
    "count_lines",
    "describe_colour",
    "format_value",
    "report_text",
    "scope_line",
]
