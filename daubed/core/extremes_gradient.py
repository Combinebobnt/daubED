"""The selection-wide distance fields and sampled ramp for Extremes Gradient.

Adapted from the author's own Paint.NET plugin ``Extremes Gradient.cs`` v2.3
(CC0-1.0, https://creativecommons.org/publicdomain/zero/1.0/), including the HSV
conversions it shares with a companion plugin. Distances converge exactly
rather than stopping at the plugin's 64 sweep pairs. Only the distance
fields and sampled endpoints survive analysis; renderers can map a band at
a time without retaining full-image luma, scalar or HSV buffers.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from math import prod

import numpy as np

from daubed.core.progress import check_cancelled

_F = np.float32
_BAND_PIXELS = 1 << 16
_SWEEP_ROWS = 64
_RASTER_PAIRS = 2
_INF32 = 1 << 30
_INF64 = 1 << 60
_Report = Callable[[float, str], None]


def _report(report: _Report | None, fraction: float, message: str) -> None:
    if report is not None:
        report(fraction, message)
    check_cancelled()


def _luma(rgb: np.ndarray) -> np.ndarray | np.float32:
    r, g, b = np.moveaxis(rgb, -1, 0)
    return _F(0.299) * r + _F(0.587) * g + _F(0.114) * b


def _rgb_to_hs(rgb: np.ndarray) -> tuple[np.float32, np.float32]:
    r, g, b = rgb.astype(np.float32) / _F(255)
    top = max(r, g, b)
    delta = top - min(r, g, b)
    if delta == 0:
        return _F(0), _F(0)
    if top == r:
        h = _F(60) * np.fmod((g - b) / delta, _F(6))
    elif top == g:
        h = _F(60) * ((b - r) / delta + _F(2))
    else:
        h = _F(60) * ((r - g) / delta + _F(4))
    return (h + _F(360) if h < 0 else h), delta / top


def _hsv_bytes(h: np.ndarray, s: np.ndarray, v: np.ndarray | np.float32) -> np.ndarray:
    h = np.fmod(np.fmod(h, _F(360)) + _F(360), _F(360)) / _F(60)
    c = v * np.clip(s, _F(0), _F(1))
    x = c * (_F(1) - np.abs(np.fmod(h, _F(2)) - _F(1)))
    m = v - c
    sector = h.astype(np.uint8)
    out = np.empty((h.size, 3), dtype=np.uint8)
    for channel, (full0, full1, part0, part1) in enumerate(
        ((0, 5, 1, 4), (1, 2, 0, 3), (3, 4, 2, 5))
    ):
        level = np.where(
            (sector == full0) | (sector == full1), c,
            np.where((sector == part0) | (sector == part1), x, _F(0)),
        )
        out[:, channel] = np.rint((level + m) * _F(255)).astype(np.uint8)
    return out


@dataclass(frozen=True, eq=False)
class ExtremesAnalysis:
    """Distances (-1 for unreachable), finite maxima, and mean RGB endpoints."""

    dist_low: np.ndarray
    dist_high: np.ndarray
    max_low: int
    max_high: int
    low_rgb: np.ndarray
    high_rgb: np.ndarray

    def scalar_rows(
        self, start: int, stop: int, ramp_rate: int, dark_anchor: int, radial_source: int,
        *, precise: bool = False,
    ) -> np.ndarray:
        """Shaped ramp positions, with -1 for no write.

        Keep the plugin's float32 arithmetic for sampled RGB. The other ramps
        have abrupt boundaries, so use float64 and avoid cancelling two radial
        terms at full anchoring where it can displace an exact stop.
        """
        width = self.dist_low.shape[1]
        rows = max(1, _BAND_PIXELS // width)
        number = np.float64 if precise else _F
        out = np.empty((stop - start, width), dtype=number)
        gamma = np.power(number(4), number(100 - ramp_rate) / number(50))
        for row in range(start, stop, rows):
            check_cancelled()
            end = min(row + rows, stop)
            dl, dh = self.dist_low[row:end], self.dist_high[row:end]
            t = out[row - start:end - start]
            high = dh >= 0
            low = dl >= 0
            t.fill(-1)
            t[low] = 0
            if precise:
                t[high] = (self.max_high - dh[high]).astype(number) / number(self.max_high)
            else:
                t[high] = number(1) - dh[high].astype(number) / number(self.max_high)
            both = high & low
            overlap = both & (dl == 0) & (dh == 0)
            dual = both & ~overlap
            t[overlap] = 1
            if np.any(dual):
                lo, hi = dl[dual], dh[dual]
                lo_f = lo.astype(number)
                # Add as integers before converting, as the source does.
                anchored = lo_f / np.add(lo, hi, dtype=np.int64).astype(number)
                if precise and dark_anchor == 100:
                    t[dual] = anchored
                else:
                    radial = t[dual]
                    if radial_source:
                        radial_low = lo_f / number(self.max_low) if self.max_low else number(0)
                        radial += (radial_low - radial) * (number(radial_source) / number(100))
                    t[dual] = radial + (anchored - radial) * (number(dark_anchor) / number(100))
            np.minimum(t, 1, out=t)
            reachable = high | low
            np.maximum(t, 0, out=t, where=reachable)
            np.power(t, gamma, out=t, where=reachable)
        check_cancelled()
        return out

    def linear_samples(
        self, band: slice, use: np.ndarray, dark_anchor: int, radial_source: int,
        scale: int, *, ranks: bool = False,
    ) -> np.ndarray:
        """Scale linear positions before dividing, so exact stops stay exact."""
        low = self.dist_low[band][use].astype(np.int64, copy=False)
        high = self.dist_high[band][use].astype(np.int64, copy=False)
        both = (low >= 0) & (high >= 0)
        overlap = both & (low == 0) & (high == 0)
        high_only = low < 0  # `use` contains only reachable pixels.
        middle = both & ~overlap
        dtype = np.intp if ranks else np.float64
        samples = np.zeros(len(low), dtype=dtype)
        samples[overlap] = scale

        def scaled(numerator, denominator):
            if ranks:
                return numerator * scale // denominator
            return numerator * scale / denominator

        samples[high_only] = scaled(self.max_high - high[high_only], self.max_high)
        if middle.any():
            lo, hi = low[middle], high[middle]
            weights = (
                (100 - dark_anchor) * (100 - radial_source),
                (100 - dark_anchor) * radial_source,
                100 * dark_anchor,
            )
            terms = [(weight, num, den, bound) for weight, num, den, bound in zip(
                weights, (self.max_high - hi, lo, lo),
                (self.max_high, max(1, self.max_low), lo + hi),
                (self.max_high, max(1, self.max_low), self.max_high + self.max_low),
                strict=True,
            ) if weight]
            if len(terms) == 1:
                _, numerator, denominator, _ = terms[0]
            else:
                # Keep the products exact through integer floor or conversion to float64.
                limit = np.iinfo(np.int64).max if ranks else 1 << 53
                wide = 10000 * scale * prod(term[3] for term in terms) > limit
                numerator, denominator = 0, 1
                for weight, num, den, _ in terms:
                    if wide:
                        num = num.astype(object)
                        if isinstance(den, np.ndarray):
                            den = den.astype(object)
                    numerator = numerator * den + weight * num * denominator
                    denominator = denominator * den
                denominator *= 10000
            samples[middle] = scaled(numerator, denominator)
        if ranks:
            np.minimum(samples, scale - 1, out=samples)
        return samples

    def sampled_rgb(self, u: np.ndarray) -> np.ndarray:
        """Sample the v2.3 luma-directed HSV ramp at reached 1D positions."""
        u = np.asarray(u, dtype=np.float32)
        if u.ndim != 1:
            raise ValueError("sampled ramp positions must be one-dimensional")
        h_low, s_low = _rgb_to_hs(self.low_rgb)
        h_high, s_high = _rgb_to_hs(self.high_rgb)
        if s_low < _F(0.001):
            h_low = h_high
        elif s_high < _F(0.001):
            h_high = h_low
        dh = h_high - h_low
        if dh > 180:
            dh -= _F(360)
        elif dh < -180:
            dh += _F(360)
        l_low, l_high = _luma(self.low_rgb), _luma(self.high_rgb)

        out = np.empty((len(u), 3), dtype=np.uint8)
        for start in range(0, len(u), _BAND_PIXELS):
            check_cancelled()
            t = u[start:start + _BAND_PIXELS]
            if not np.all((t >= 0) & (t <= 1)):
                raise ValueError("sampled ramp positions must be reached values in [0, 1]")
            band = out[start:start + len(t)]
            low, high = t == 0, t == 1
            band[low] = self.low_rgb
            band[high] = self.high_rgb
            interior = ~(low | high)
            t = t[interior]
            hue = h_low + t * dh
            hue[hue < 0] += _F(360)
            hue[hue >= 360] -= _F(360)
            saturation = s_low + t * (s_high - s_low)
            target = l_low + t * (l_high - l_low)
            unit = _hsv_bytes(hue, saturation, _F(1))
            # V is solved against *byte-rounded* unit HSV, not ideal float RGB.
            value = np.clip(target / _luma(unit), _F(0), _F(1))
            band[interior] = _hsv_bytes(hue, saturation, value)
        check_cancelled()
        return out


def _neighbour_row(best: np.ndarray, adjacent: np.ndarray) -> None:
    np.minimum(best, adjacent + 3, out=best)
    np.minimum(best[1:], adjacent[:-1] + 4, out=best[1:])
    np.minimum(best[:-1], adjacent[1:] + 4, out=best[:-1])


def _forward_row(best: np.ndarray, mask: np.ndarray, offset: np.ndarray, inf: int) -> None:
    """Close the left-to-right recurrence within each eligible run."""
    if mask.all():
        best -= offset
        np.minimum.accumulate(best, out=best)
        best += offset
        return

    best[~mask] = inf
    edges = np.flatnonzero(np.diff(mask, prepend=False, append=False))
    if len(edges) > 16 and best.dtype == np.int32:
        # Widen to encode run boundaries: each hole resets the prefix minimum
        # by outweighing the largest possible change in distance minus offset.
        bias = np.cumsum(~mask, dtype=np.int64) * (inf + int(offset[-1]) + 1)
        work = best - offset - bias
        np.minimum.accumulate(work, out=work)
        best[:] = work + bias + offset
        best[~mask] = inf
        return
    for i, (start, stop) in enumerate(zip(edges[::2], edges[1::2])):
        if i and i % _SWEEP_ROWS == 0:
            check_cancelled()
        run = best[start:stop]
        x = offset[:len(run)]
        run -= x
        np.minimum.accumulate(run, out=run)
        run += x


def _flood(
    dist: np.ndarray, mask: np.ndarray, inf: int, report: _Report | None,
    begin: float, end: float, message: str,
) -> int:
    """Finish a seed-initialized field in place and return its finite maximum."""
    h, w = mask.shape
    best = np.empty(w, dtype=dist.dtype)
    offset = np.arange(w, dtype=dist.dtype) * 3
    midpoint = (begin + end) / 2
    for pair in range(_RASTER_PAIRS):
        changed = False
        for direction, (d, m) in enumerate(((dist, mask), (dist[::-1, ::-1], mask[::-1, ::-1]))):
            for y in range(h):
                if y % _SWEEP_ROWS == 0:
                    fraction = (pair + (direction + y / h) / 2) / _RASTER_PAIRS
                    _report(report, begin + (midpoint - begin) * fraction, message)
                best[:] = d[y]
                if y:
                    _neighbour_row(best, d[y - 1])
                _forward_row(best, m[y], offset, inf)
                if not changed and np.any(best != d[y]):
                    changed = True
                d[y] = best
        if not changed:
            break
    else:
        # Raster passes handle open masks cheaply. On winding masks, finish
        # with a worklist instead of revisiting every row at every turn.
        pending = deque(range(h))
        queued = np.ones(h, dtype=bool)
        visits = 0
        while pending:
            if visits % _SWEEP_ROWS == 0:
                fraction = visits / (visits + h)
                _report(report, midpoint + (end - midpoint) * fraction, message)
            visits += 1
            y = pending.popleft()
            queued[y] = False
            best[:] = dist[y]
            if y:
                _neighbour_row(best, dist[y - 1])
            if y + 1 < h:
                _neighbour_row(best, dist[y + 1])
            _forward_row(best, mask[y], offset, inf)
            _forward_row(best[::-1], mask[y, ::-1], offset, inf)
            if np.any(best != dist[y]):
                dist[y] = best
                # The row is already closed horizontally in both directions.
                for adjacent in (y - 1, y + 1):
                    if 0 <= adjacent < h and not queued[adjacent]:
                        pending.append(adjacent)
                        queued[adjacent] = True

    maximum = 0
    rows = max(1, _BAND_PIXELS // w)
    for y in range(0, h, rows):
        check_cancelled()
        band = dist[y:y + rows]
        band[band == inf] = -1
        maximum = max(maximum, int(band.max()))
    _report(report, end, message)
    return maximum


def analyze(
    source: np.ndarray, coverage: np.ndarray | None, metric: str, tolerance: int, *,
    palette_rgba: np.ndarray | None = None, report: _Report | None = None,
) -> ExtremesAnalysis | None:
    """Analyze clipped uint8 RGBA or indexed pixels, without modifying inputs.

    The caller resolves the metric (``luma`` or ``alpha``) and clips coverage
    to the same rectangle. Boolean/byte coverage participates iff nonzero;
    selection feathering and Strength are render policy, not seed weights.
    """
    if metric not in ("luma", "alpha"):
        raise ValueError(f"unknown extremes metric {metric!r}")
    source = np.asarray(source)
    h, w = source.shape[:2]
    if not h or not w:
        _report(report, 1.0, "No pixels to analyze")
        return None
    indexed = palette_rgba is not None
    if indexed:
        palette = np.asarray(palette_rgba, dtype=np.uint8)
        levels = _luma(palette[:, :3]) if metric == "luma" else palette[:, 3]

    def measure(pixels: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if indexed:
            return levels[pixels], palette[:, 3][pixels]
        alpha = pixels[..., 3]
        return (_luma(pixels[..., :3]) if metric == "luma" else alpha), alpha

    mask = np.empty((h, w), dtype=bool)
    low, high = _F(np.inf), _F(-np.inf)
    eligible_count = horizontal_links = vertical_links = 0
    rows = max(1, _BAND_PIXELS // w)
    for y in range(0, h, rows):
        _report(report, 0.1 * y / h, "Finding extremes")
        band = slice(y, y + rows)
        level, alpha = measure(source[band])
        eligible = mask[band]
        np.not_equal(alpha, 0, out=eligible)
        if coverage is not None:
            eligible &= coverage[band] != 0
        eligible_count += int(np.count_nonzero(eligible))
        horizontal_links += int(np.count_nonzero(eligible[:, 1:] & eligible[:, :-1]))
        top, bottom = max(1, y), min(h, y + rows)
        vertical_links += int(np.count_nonzero(mask[top:bottom] & mask[top - 1:bottom - 1]))
        level = level.astype(np.float32, copy=False)
        low = min(low, level.min(where=eligible, initial=_F(np.inf)))
        high = max(high, level.max(where=eligible, initial=_F(-np.inf)))
    if high - low < _F(0.0001):
        _report(report, 1.0, "No metric contrast")
        return None

    # A shortest path visits at most h*w vertices; each edge costs at most 4.
    dtype, inf = (np.int32, _INF32) if 4 * (h * w - 1) < _INF32 else (np.int64, _INF64)
    d_low = np.empty((h, w), dtype=dtype)
    d_high = np.empty_like(d_low)
    sums = np.zeros((2, 3), dtype=np.int64)
    counts = [0, 0]
    low_threshold = low + _F(tolerance)
    high_threshold = high - _F(tolerance)
    for y in range(0, h, rows):
        _report(report, 0.1 + 0.15 * y / h, "Sampling extreme bands")
        band = slice(y, y + rows)
        pixels = source[band]
        level, _ = measure(pixels)
        masks = (mask[band] & (level <= low_threshold), mask[band] & (level >= high_threshold))
        for i, (seeds, d) in enumerate(zip(masks, (d_low, d_high))):
            d[band].fill(inf)
            d[band][seeds] = 0
            if indexed:
                # Count indices, not pixels converted to RGBA. Only the palette has RGB.
                hist = np.bincount(pixels[seeds], minlength=len(palette))
                sums[i] += hist @ palette[:, :3]
                counts[i] += int(hist.sum())
            else:
                sums[i] += pixels[..., :3][seeds].sum(axis=0, dtype=np.int64)
                counts[i] += int(np.count_nonzero(seeds))

    # A column-wise scan avoids fragmenting a mostly vertical path. A strong
    # preference is needed to give up contiguous memory access.
    transpose = eligible_count - horizontal_links > 2 * (eligible_count - vertical_links)
    flood_high, flood_low, flood_mask = (
        (d_high.T, d_low.T, mask.T) if transpose else (d_high, d_low, mask)
    )
    max_high = _flood(
        flood_high, flood_mask, inf, report, 0.25, 0.625, "Tracing paths from highlights"
    )
    if max_high == 0:
        _report(report, 1.0, "No paths from highlights")
        return None
    max_low = _flood(flood_low, flood_mask, inf, report, 0.625, 1.0, "Tracing paths from shadows")
    low_rgb, high_rgb = (sums // np.asarray(counts)[:, None]).astype(np.uint8)
    return ExtremesAnalysis(d_low, d_high, max_low, max_high, low_rgb, high_rgb)


__all__ = ["ExtremesAnalysis", "analyze"]
