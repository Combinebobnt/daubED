"""Threshold classification and active-layer input histograms.

Both paths read the same stored channel bytes or rounded luma. Indexed writes
are a table of literal index positions, never a lookup by output colour, so
identical palette entries can still name distinct outputs. The histogram counts
active-layer index bytes before folding them through the palette: changing the
source must not scan those pixels again or count other layers' pixels.
"""

from __future__ import annotations

from operator import index

import numpy as np

from daubed.core.geometry import Rect
from daubed.core.histogram import luma_levels
from daubed.core.palette import LUT_SIZE, Palette

_SOURCE_CHANNELS = {"red": 0, "green": 1, "blue": 2, "alpha": 3}
AUTO_INDEX = -1
_COUNT_TILE = 256
_PLOT_SEED = 384


def source_levels(rgba: np.ndarray, source: str) -> np.ndarray:
    """One integer level per straight RGBA sample, in the same leading shape."""
    if source == "luma":
        return luma_levels(rgba[..., :3])
    return rgba[..., _SOURCE_CHANNELS[source]]


def _eligible(rgba, source):
    return None if source == "alpha" else rgba[..., 3] != 0


def _at_or_above(rgba, source, cutoff):
    return source_levels(rgba, source) >= cutoff


def resolve_indexed_endpoints(palette: Palette, low_index: int, high_index: int) -> tuple[int, int]:
    """Resolve Auto for this palette, or refuse a missing literal index.

    Prefer fully opaque entries, then partially opaque, then all real entries.
    Ties in rounded luma go to the lowest position for either endpoint.
    """
    indices = []
    for label, wanted in (("Below cutoff", low_index), ("At or above cutoff", high_index)):
        try:
            position = index(wanted)
        except TypeError:
            position = None
        if position is None or not AUTO_INDEX <= position < len(palette):
            raise ValueError(
                f"{label} index {wanted} is not in this palette. "
                f"Use Auto or an index from 0 to {len(palette) - 1}."
            )
        indices.append(position)
    low, high = indices
    if AUTO_INDEX in indices:
        candidates = np.flatnonzero(palette.alphas == 255)
        if candidates.size == 0:
            candidates = np.flatnonzero(palette.alphas > 0)
        if candidates.size == 0:
            candidates = np.arange(len(palette))
        levels = luma_levels(palette.entries[candidates, :3])
        if low == AUTO_INDEX:
            low = int(candidates[levels.argmin()])
        if high == AUTO_INDEX:
            high = int(candidates[levels.argmax()])
    return low, high


def indexed_lookup(palette: Palette, source: str, cutoff: int, low: int, high: int) -> np.ndarray:
    """A read-only byte LUT keeping protected and out-of-table indices intact."""
    lookup = np.arange(LUT_SIZE, dtype=np.uint8)
    eligible = _eligible(palette.entries, source)
    real = lookup[: len(palette)]
    outputs = np.where(_at_or_above(palette.entries, source, cutoff), high, low)
    if eligible is None:
        real[:] = outputs
    else:
        real[eligible] = outputs[eligible]
    lookup.flags.writeable = False
    return lookup


def threshold_rgba(rgba: np.ndarray, source: str, cutoff: int, colours: np.ndarray) -> np.ndarray:
    """Threshold one RGBA tile without modifying it; `colours` is (2, 3) uint8."""
    rgb = colours[_at_or_above(rgba, source, cutoff).astype(np.uint8)]
    out = rgba.copy()
    eligible = _eligible(rgba, source)
    if eligible is None:
        out[..., :3] = rgb
    else:
        np.copyto(out[..., :3], rgb, where=eligible[..., None])
    if source == "alpha":
        out[..., 3] = 255
    return out


def _active_region(document) -> Rect:
    selection = document.selection
    return document.rect if selection is None else document.rect.intersect(selection.bounds)


def _active_tiles(document):
    pixels = document.active_layer.pixels
    selection = document.selection
    region = _active_region(document)
    if region.is_empty:
        return

    for y in range(region.y, region.bottom, _COUNT_TILE):
        for x in range(region.x, region.right, _COUNT_TILE):
            rect = Rect(
                x, y, min(_COUNT_TILE, region.right - x), min(_COUNT_TILE, region.bottom - y)
            )
            coverage = None if selection is None else selection.sampled_coverage_inside(rect, 1)
            yield pixels[rect.slices()], coverage


def count_active_indices(document) -> np.ndarray:
    """Count the selected active layer's index bytes, before palette filtering."""
    counts = np.zeros(LUT_SIZE, dtype=np.int64)
    for indices, mask in _active_tiles(document):
        samples = indices.ravel() if mask is None else indices[mask]
        counts += np.bincount(samples, minlength=LUT_SIZE)
    return counts


def fold_index_counts(palette: Palette, index_counts: np.ndarray, source: str) -> np.ndarray:
    """Fold index counts into source bins, excluding padding and protected samples."""
    counts = index_counts[: len(palette)]
    levels = source_levels(palette.entries, source)
    eligible = _eligible(palette.entries, source)
    if eligible is not None:
        levels, counts = levels[eligible], counts[eligible]
    return np.bincount(levels, weights=counts, minlength=LUT_SIZE)


def count_truecolour_levels(document, source: str, *, max_samples: int | None = None) -> np.ndarray:
    """Count active-layer source levels in bounded tiles, keeping feather weights.

    For a large plot, partition the tiled pixel stream into a fixed number
    of strata, then pick one position per stratum. Jitter prevents stripe
    aliasing, and the stratum size weights the sample it contributes. A
    stratum may cross a tile boundary, so even a small edge tile can be sampled.
    """
    selection = document.selection
    feathered = selection is not None and selection.coverage is not None
    counts = np.zeros(LUT_SIZE, dtype=np.float64)
    region = _active_region(document)
    area = region.w * region.h
    if max_samples is not None and max_samples < area:
        rng = np.random.default_rng(_PLOT_SEED)
        strata = np.arange(max_samples + 1, dtype=np.int64) * area // max_samples
        picks = rng.integers(strata[:-1], strata[1:])
        sizes = np.diff(strata)
        seen = start = 0
    else:
        max_samples = None
    for rgba, coverage in _active_tiles(document):
        populations = None
        if max_samples is not None:
            h, w = rgba.shape[:2]
            size = h * w
            stop = int(picks.searchsorted(seen + size))
            local = picks[start:stop] - seen
            populations = sizes[start:stop]
            seen, start = seen + size, stop
            if not local.size:
                continue
            yy, xx = np.divmod(local, w)
            rgba = rgba[yy, xx]
            if coverage is not None:
                coverage = coverage[yy, xx]
        keep = _eligible(rgba, source)
        if coverage is not None:
            selected = coverage > 0
            keep = selected if keep is None else keep & selected
        samples = rgba.reshape(-1, 4) if keep is None else rgba[keep]
        weights = coverage[keep] if feathered else None
        if populations is not None:
            if keep is not None:
                populations = populations[keep]
            weights = populations if weights is None else populations * weights
        counts += np.bincount(source_levels(samples, source), weights=weights, minlength=LUT_SIZE)
    # Sum exact byte weights before dividing, rather than accumulating roundoff per pixel.
    if feathered:
        counts /= 255
    if max_samples is not None:
        counts *= max_samples / area
    return counts


class ThresholdHistogramCache:
    """Read-only 256-bin histograms of one unchanged document: a modal
    dialog's, or the Effect Brush's window until the image moves under it,
    when it builds a new cache."""

    def __init__(self, document, *, max_samples: int | None = None):
        self._document = document
        self._by_source: dict[str, np.ndarray] = {}
        self._index_counts: np.ndarray | None = None
        if max_samples is not None and max_samples < 1:
            raise ValueError("max_samples must be positive")
        region = _active_region(document)
        self._sample_limit = (
            max_samples if document.palette is None and max_samples is not None
            and region.w * region.h > max_samples else None
        )

    @property
    def sampled(self) -> bool:
        """Whether this plot uses a bounded sample, never the write path."""
        return self._sample_limit is not None

    def counts(self, source: str) -> np.ndarray:
        """First access counts a source; later accesses do not read pixels again."""
        if source not in self._by_source:
            document = self._document
            if document.palette is None:
                counts = count_truecolour_levels(document, source, max_samples=self._sample_limit)
            else:
                if self._index_counts is None:
                    self._index_counts = count_active_indices(document)
                counts = fold_index_counts(document.palette, self._index_counts, source)
            counts.flags.writeable = False
            self._by_source[source] = counts
        return self._by_source[source]
