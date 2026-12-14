"""Heap and scalar references for the Extremes Gradient numerical core."""

import heapq
import math
from ctypes import c_float
from fractions import Fraction

import numpy as np
import pytest

from daubed.core import extremes_gradient as core
from daubed.core.progress import Cancelled, CancelToken, cancel_scope


@pytest.mark.parametrize("stretch", [1, 10**6])
def test_linear_mapping_matches_rational_oracle_even_when_products_exceed_int64(stretch):
    distances = ((0, 0), (-1, 31), (43, -1), (16, 26), (33, 41), (56, 0))
    dl, dh = np.array([[d if d < 0 else d * stretch for d in pair] for pair in distances]).T
    analysis = core.ExtremesAnalysis(dl[None, :], dh[None, :], 56 * stretch, 41 * stretch,
                                    np.zeros(3, np.uint8), np.full(3, 255, np.uint8))
    positions = []
    for low, high in distances:
        if high < 0:
            positions.append(Fraction(0))
        elif low < 0:
            positions.append(Fraction(41 - high, 41))
        elif low == high == 0:
            positions.append(Fraction(1))
        else:
            radial = Fraction(41 - high, 41) * Fraction(39, 100) + Fraction(low, 56) * Fraction(
                61, 100
            )
            positions.append(
                radial * Fraction(63, 100) + Fraction(low, low + high) * Fraction(37, 100)
            )
    use = np.ones((1, len(distances)), dtype=bool)
    samples = analysis.linear_samples(slice(0, 1), use, 37, 61, 255)
    np.testing.assert_array_equal(samples, [float(value * 255) for value in positions])
    bins = analysis.linear_samples(slice(0, 1), use, 37, 61, 49, ranks=True)
    np.testing.assert_array_equal(bins, [min(48, int(value * 49)) for value in positions])


def _heap_distances(mask, seeds):
    h, w = mask.shape
    distances = np.full((h, w), -1, dtype=np.int64)
    queue = []
    for y, x in zip(*np.nonzero(seeds)):
        distances[y, x] = 0
        queue.append((0, int(y), int(x)))
    heapq.heapify(queue)
    while queue:
        distance, y, x = heapq.heappop(queue)
        if distance != distances[y, x]:
            continue
        for dy, dx, cost in (
            (-1, -1, 4), (-1, 0, 3), (-1, 1, 4), (0, -1, 3),
            (0, 1, 3), (1, -1, 4), (1, 0, 3), (1, 1, 4),
        ):
            yy, xx = y + dy, x + dx
            if not (0 <= yy < h and 0 <= xx < w and mask[yy, xx]):
                continue
            candidate = distance + cost
            if distances[yy, xx] < 0 or candidate < distances[yy, xx]:
                distances[yy, xx] = candidate
                heapq.heappush(queue, (candidate, yy, xx))
    return distances


def _gray(levels, alpha=255):
    levels = np.asarray(levels, dtype=np.uint8)
    out = np.empty((*levels.shape, 4), dtype=np.uint8)
    out[..., :3] = levels[..., None]
    out[..., 3] = alpha
    return out


def _winding_fixture():
    mask = np.zeros((418, 32), dtype=bool)
    mask[::3] = True
    for run in range(139):
        mask[run * 3 + 1:run * 3 + 3, -1 if run % 2 == 0 else 0] = True
    levels = np.full(mask.shape, 128, dtype=np.uint8)
    levels[0, 0] = 0
    levels[-1, 0] = 255
    return _gray(levels), mask


def test_winding_mask_matches_heap_past_64_sweep_pairs():
    source, mask = _winding_fixture()
    expected_low = _heap_distances(mask, mask & (source[..., 0] == 0))
    expected_high = _heap_distances(mask, mask & (source[..., 0] == 255))
    assert np.count_nonzero(expected_low >= 0) == 4758
    assert expected_low[417, 0] == 13715
    result = core.analyze(source, mask, "luma", 0)
    assert result is not None
    assert result.dist_low[417, 0] == 13715
    np.testing.assert_array_equal(result.dist_low, expected_low)
    np.testing.assert_array_equal(result.dist_high, expected_high)


def test_original_capped_raster_cannot_reach_the_winding_endpoint():
    _, mask = _winding_fixture()
    inf = 1 << 28  # The original sentinel and exactly 64 forward/backward pairs.
    d = np.full(mask.shape, inf, dtype=np.int32)
    d[0, 0] = 0
    best = np.empty(d.shape[1], dtype=np.int32)
    offset = np.arange(d.shape[1], dtype=np.int32) * 3
    for _ in range(64):
        for field, allowed in ((d, mask), (d[::-1, ::-1], mask[::-1, ::-1])):
            for y, row in enumerate(field):
                best[:] = row
                if y:
                    core._neighbour_row(best, field[y - 1])
                core._forward_row(best, allowed[y], offset, inf)
                row[:] = best
    assert d[417, 0] == inf
    assert np.count_nonzero(mask & (d == inf)) == 408


def _f(value):
    """Round after every C# single-precision operation, independent of NumPy."""
    return c_float(value).value


def _luma(rgb):
    weighted = [_f(c * _f(weight)) for c, weight in zip(rgb, (0.299, 0.587, 0.114))]
    return _f(_f(weighted[0] + weighted[1]) + weighted[2])


def _hs(rgb):
    rgb = tuple(_f(int(c) / 255) for c in rgb)
    r, g, b = rgb
    top = max(rgb)
    span = _f(top - min(rgb))
    if span == 0:
        return 0.0, 0.0
    sector = rgb.index(top)
    changes = (g - b, b - r, r - g)
    phase = _f(_f(changes[sector]) / span)
    phase = math.fmod(phase, 6) if sector == 0 else _f(phase + 2 * sector)
    h = _f(60 * phase)
    return (_f(h + 360) if h < 0 else h), _f(span / top)


def _hsv(h, s, v):
    p = _f(math.fmod(_f(math.fmod(h, 360) + 360), 360) / 60)
    c = _f(v * min(1, max(0, s)))
    x = _f(c * _f(1 - abs(_f(math.fmod(p, 2) - 1))))
    levels = ((c, x, 0), (x, c, 0), (0, c, x), (0, x, c), (x, 0, c), (c, 0, x))
    return tuple(round(_f(_f(level + _f(v - c)) * 255)) for level in levels[min(int(p), 5)])


def _lerp(a, b, f):
    return _f(a + _f(_f(b - a) * f))


def _reference_sample(u, low, high):
    if u == 0:
        return low
    if u == 1:
        return high
    hl, sl = _hs(low)
    hh, sh = _hs(high)
    if sl < _f(0.001):
        hl = hh
    if sh < _f(0.001):
        hh = hl
    travel = _f(hh - hl)
    if abs(travel) > 180:
        travel = _f(travel - math.copysign(360, travel))
    h = _f(hl + _f(u * travel))
    if h < 0 or h >= 360:
        h = _f(h + (360 if h < 0 else -360))
    s = _lerp(sl, sh, u)
    luma = _lerp(_luma(low), _luma(high), u)
    v = min(1, max(0, _f(luma / _luma(_hsv(h, s, 1)))))
    return _hsv(h, s, v)


def _reference_fields(source, coverage, tolerance, metric):
    mask = source[..., 3] != 0
    if coverage is not None:
        mask &= coverage != 0
    if not np.any(mask):
        return None
    levels = np.array([
        int(a) if metric == "alpha" else _luma((int(r), int(g), int(b)))
        for r, g, b, a in source.reshape(-1, 4)
    ]).reshape(mask.shape)
    low, high = levels[mask].min(), levels[mask].max()
    if _f(high - low) < _f(0.0001):
        return None
    seeds = (mask & (levels <= _f(low + tolerance)), mask & (levels >= _f(high - tolerance)))
    dists = tuple(_heap_distances(mask, band) for band in seeds)
    maxima = tuple(int(field.max()) for field in dists)
    if not maxima[1]:
        return None
    means = [tuple(sum(map(int, channel)) // len(channel) for channel in source[seed, :3].T)
             for seed in seeds]
    return dists, maxima, means


def _reference_positions(dists, maxima, ramp_rate, dark_anchor, radial_source):
    ml, mh = maxima
    u = np.full(dists[0].shape, -1, dtype=np.float32)
    gamma = _f(4 ** _f((100 - ramp_rate) / 50))
    for pos in np.ndindex(u.shape):
        lo, hi = (int(field[pos]) for field in dists)
        if min(lo, hi) < 0:
            if hi >= 0:
                t = _f(1 - _f(_f(hi) / _f(mh)))
            elif lo >= 0:
                t = 0.0
            else:
                continue
        elif lo == hi == 0:
            t = 1.0
        else:
            radial = _lerp(_f(1 - _f(_f(hi) / _f(mh))), _f(_f(lo) / _f(ml)) if ml else 0,
                           _f(radial_source / 100))
            t = _lerp(radial, _f(_f(lo) / _f(lo + hi)), _f(dark_anchor / 100))
        u[pos] = _f(min(1, max(0, t)) ** gamma)
    return u


def _mix_for_comparison(src, rgb, strength):
    """C# hard-selection Strength compositor, not the daubED adapter."""
    a = src.astype(np.float32)
    return np.rint(a + (rgb.astype(np.float32) - a) * np.float32(strength / 100)).astype(np.uint8)


def test_literal_grayscale_default_ramp():
    source = _gray([[0, 30, 31, 220, 255]])
    result = core.analyze(source, None, "luma", 4)
    u = result.scalar_rows(0, 1, 100, 100, 0)
    assert u.dtype == np.float32
    np.testing.assert_array_equal(u, [[0, .25, .5, .75, 1]])
    np.testing.assert_array_equal(result.sampled_rgb(u[0]), _gray([0, 64, 128, 191, 255])[..., :3])


@pytest.mark.parametrize("rgb, midpoint", [
    ([(0, 0, 0), (12, 12, 12), (0, 0, 255)], (13, 13, 26)),
    ([(100, 0, 25), (50, 50, 50), (240, 40, 0)], (211, 0, 9)),
    ([(0, 0, 0), (40, 40, 40), (253, 253, 253)], (126, 126, 126)),
], ids=["black-to-blue", "short-arc-over-red", "half-even"])
def test_literal_sampled_endpoints_and_middle(rgb, midpoint):
    source = np.array([[(*c, 255) for c in rgb]], dtype=np.uint8)
    result = core.analyze(source, None, "luma", 0)
    u = result.scalar_rows(0, 1, 100, 100, 0)
    expected = [rgb[0], midpoint, rgb[-1]]
    assert [_reference_sample(x, rgb[0], rgb[-1]) for x in u[0]] == expected
    np.testing.assert_array_equal(result.sampled_rgb(u[0]), expected)


def test_csharp_float32_rounding_differs_from_double_at_gray_45():
    # The sibling double simulation gives 22 at the midpoint. Rec.601 and HSV
    # in the scalar single-precision reading land just above the half-even tie.
    source = _gray([[0, 1, 45]])
    result = core.analyze(source, None, "luma", 0)
    assert _reference_sample(.5, (0, 0, 0), (45, 45, 45)) == (23, 23, 23)
    u = result.scalar_rows(0, 1, 100, 100, 0)
    np.testing.assert_array_equal(result.sampled_rgb(u[0]), [[0, 0, 0], [23, 23, 23], [45, 45, 45]])


def test_independent_inclusive_bands_and_means_ignore_weights():
    source = np.array([[(10, 17, 28, 11), (17, 20, 19, 19), (55, 60, 65, 21),
                        (27, 5, 75, 29), (32, 5, 69, 31), (255, 0, 0, 0)]], dtype=np.uint8)
    coverage = np.array([[255, 1, 2, 4, 255, 255]], dtype=np.uint8)
    result = core.analyze(source, coverage, "alpha", 10)
    np.testing.assert_array_equal(result.dist_low, [[0, 0, 0, 3, 6, -1]])
    np.testing.assert_array_equal(result.dist_high, [[6, 3, 0, 0, 0, -1]])
    np.testing.assert_array_equal(result.low_rgb, [27, 32, 37])
    np.testing.assert_array_equal(result.high_rgb, [38, 23, 69])
    for options in ((100, 100, 0), (30, 0, 100), (165, 27, 64)):
        u = result.scalar_rows(0, 1, *options)
        assert u[0, 2] == 1  # Belongs to both bands, independent of radial/anchor.
        assert u[0, 5] == -1


def test_unrounded_luma_and_diagonal_contact_without_corner_pixels():
    source = _gray([[0, 150, 150], [150, 0, 150], [150, 150, 0]])
    source[1, 1, :3] = [0, 0, 1]  # Luma 0.114, not a low seed at tolerance 0.
    source[2, 2, :3] = [0, 0, 255]
    coverage = np.array([[255, 0, 0], [0, 1, 0], [0, 0, 255]], dtype=np.uint8)
    result = core.analyze(source, coverage, "luma", 0)
    np.testing.assert_array_equal(result.dist_low, [[0, -1, -1], [-1, 4, -1], [-1, -1, 8]])
    np.testing.assert_array_equal(result.dist_high, [[8, -1, -1], [-1, 4, -1], [-1, -1, 0]])


def test_disjoint_islands_distinguish_unreachable_and_reached_zero():
    source = _gray([[0, 72, 255, 123, 0, 80, 123, 255, 190, 170, 160, 123, 100, 110]])
    coverage = np.ones(source.shape[:2], dtype=bool)
    coverage[:, [3, 6, 11]] = False
    result = core.analyze(source, coverage, "luma", 0)
    assert (result.max_low, result.max_high) == (6, 9)
    for anchor, radial, first in [(100, 0, 0), (0, 100, 0), (0, 0, 1 / 3)]:
        u = result.scalar_rows(0, 1, 100, anchor, radial)
        assert u[0, 0] == pytest.approx(first)
        np.testing.assert_allclose(u[0, 3:], [-1, 0, 0, -1, 1, 2 / 3, 1 / 3, 0, -1, -1, -1],
                                   rtol=0, atol=1e-7)


def test_thin_dark_line_needs_its_own_radial_normalisation():
    levels = np.full((5, 7), 245, dtype=np.uint8)
    levels[2] = 10
    result = core.analyze(_gray(levels), None, "luma", 4)
    assert (result.max_low, result.max_high) == (6, 3)
    for radial, expected in [(0, [1, 1, 0, 1, 1]), (100, [1, .5, 0, .5, 1]),
                             (50, [1, .75, 0, .75, 1])]:
        np.testing.assert_array_equal(result.scalar_rows(0, 5, 100, 0, radial)[:, 3], expected)


def test_indexed_lookup_keeps_alpha_barriers_and_agrees_with_rgba_analysis():
    palette = np.array([(70, 80, 90, 255), (1, 2, 3, 127), (1, 2, 3, 0),
                        (80, 80, 80, 1), (240, 240, 240, 255)], dtype=np.uint8)
    source = np.array([[1, 0, 2, 4, 3, 0]], dtype=np.uint8)
    indexed = core.analyze(source, None, "luma", 4, palette_rgba=palette)
    rgba = core.analyze(palette[source], None, "luma", 4)
    np.testing.assert_array_equal(indexed.dist_low, [[0, 3, -1, -1, -1, -1]])
    np.testing.assert_array_equal(indexed.dist_high, [[-1, -1, -1, 0, 3, 6]])
    for field in ("dist_low", "dist_high", "low_rgb", "high_rgb"):
        np.testing.assert_array_equal(getattr(indexed, field), getattr(rgba, field))


@pytest.mark.parametrize("source,coverage,metric,tolerance", [
    (_gray(np.empty((0, 2))), None, "luma", 0),
    (_gray([[0, 255]], alpha=0), None, "luma", 0),
    (_gray([[0, 255]]), np.zeros((1, 2), dtype=np.uint8), "luma", 0),
    (_gray([[15, 15]], alpha=[70, 88]), None, "luma", 0),
    (_gray([[0, 255]], alpha=90), None, "alpha", 0),
    (_gray([[0, 3, 4]], alpha=[30, 100, 200]), None, "luma", 5),
    (_gray([[0, 99, 255]], alpha=[255, 0, 255]), None, "luma", 0),
], ids=["empty-rect", "transparent", "unselected", "flat-luma", "flat-alpha", "all-high",
        "isolated-high"])
def test_analysis_no_ops(source, coverage, metric, tolerance):
    assert core.analyze(source, coverage, metric, tolerance) is None


def test_tiny_positive_metric_span_is_still_a_no_op():
    dim, bright = (23, 0, 89), (0, 29, 0)
    assert 0 < _luma(bright) - _luma(dim) < .0001
    source = np.array([[(*dim, 255), (*bright, 255)]], dtype=np.uint8)
    assert core.analyze(source, None, "luma", 0) is None


@pytest.mark.parametrize("options", [(100, 100, 4, 100, 0), (75, 57, 14, 68, 81),
                                     (175, 36, 0, 0, 100), (0, 0, 32, 15, 10),
                                     (200, 77, 8, 95, 5)])
def test_pdn_hard_mask_output_against_scalar_float32_reference(options):
    rng = np.random.default_rng(876342)
    rgba = rng.integers(15, 240, (9, 11, 4), dtype=np.uint8)
    rgba[1, 1] = [12, 18, 78, 204]
    rgba[6, 8] = [235, 238, 88, 55]
    rgba[3, 5] = [255, 255, 255, 0]  # A hard alpha gap, not a highlight.
    mask = np.ones(rgba.shape[:2], dtype=bool)
    mask[0, 0] = mask[-1, -1] = False
    mask[2:6, 3:6] = False
    mask[3, 3:6] = True
    rate, strength, tolerance, anchor, radial = options
    result = core.analyze(rgba, mask, "luma", tolerance)
    fields, maxima, means = _reference_fields(rgba, mask, tolerance, "luma")
    np.testing.assert_array_equal(result.dist_low, fields[0])
    np.testing.assert_array_equal(result.dist_high, fields[1])
    np.testing.assert_array_equal(result.low_rgb, means[0])
    np.testing.assert_array_equal(result.high_rgb, means[1])
    assert (result.max_low, result.max_high) == maxima
    u = _reference_positions(fields, maxima, rate, anchor, radial)
    actual_u = np.vstack((result.scalar_rows(0, 4, rate, anchor, radial),
                          result.scalar_rows(4, 9, rate, anchor, radial)))
    np.testing.assert_array_equal(actual_u < 0, u < 0)
    np.testing.assert_allclose(actual_u, u, rtol=2e-7, atol=0)
    reached = u >= 0
    sampled = [_reference_sample(float(x), *means) for x in u[reached]]
    expected = rgba.copy()
    for (y, x), colour in zip(zip(*np.where(reached)), sampled):
        expected[y, x, :3] = [round(_lerp(int(a), b, _f(strength / 100)))
                              for a, b in zip(rgba[y, x, :3], colour)]
    actual = rgba.copy()
    rgb = result.sampled_rgb(actual_u[reached])
    np.testing.assert_array_equal(rgb, sampled)
    actual[reached, :3] = _mix_for_comparison(actual[reached, :3], rgb, strength)
    np.testing.assert_array_equal(actual, expected)


def test_random_tiny_masks_match_heap_including_strided_and_fragmented_rows():
    rng = np.random.default_rng(208665)
    for width in (1, 2, 6, 35):
        for i in range(30):
            height = int(rng.integers(1, 10))
            palette = np.array([(3, 3, 3, 127), (0, 0, 0, 0), (42, 7, 19, 1), (99, 90, 14, 255),
                                (65, 66, 67, 75), (255, 200, 230, 15)], dtype=np.uint8)
            src = palette[rng.integers(0, len(palette), (height, width * 2))][:, ::2]
            mask = rng.choice([0, 1, 127, 255], (height, width)).astype(np.uint8)
            original, original_mask = src.copy(), mask.copy()
            metric = "alpha" if i % 2 else "luma"
            tolerance = i % 12
            expected = _reference_fields(src, mask, tolerance, metric)
            actual = core.analyze(src, mask, metric, tolerance)
            if expected is None:
                assert actual is None
            else:
                dists, maxima, means = expected
                np.testing.assert_array_equal(actual.dist_low, dists[0])
                np.testing.assert_array_equal(actual.dist_high, dists[1])
                np.testing.assert_array_equal(actual.low_rgb, means[0])
                np.testing.assert_array_equal(actual.high_rgb, means[1])
                assert (actual.max_low, actual.max_high) == maxima
            np.testing.assert_array_equal(src, original)
            np.testing.assert_array_equal(mask, original_mask)


def test_transposed_winding_is_exact():
    source, mask = _winding_fixture()
    original = core.analyze(source, mask, "luma", 0)
    turned = core.analyze(source.transpose(1, 0, 2), mask.T, "luma", 0)
    np.testing.assert_array_equal(turned.dist_low, original.dist_low.T)
    np.testing.assert_array_equal(turned.dist_high, original.dist_high.T)


def test_progress_is_monotone_and_worker_can_cancel_mid_traversal():
    source, mask = _winding_fixture()
    steps = []
    core.analyze(source, mask, "luma", 0, report=lambda f, note: steps.append((f, note)))
    assert steps[0][0] == 0 and steps[-1][0] == 1
    assert steps == sorted(steps, key=lambda step: step[0])
    first_paths = next(i for i, (f, _) in enumerate(steps) if f >= .25)
    token = CancelToken()
    stopped = []

    def report(fraction, note):
        stopped.append((fraction, note))
        if len(stopped) == first_paths + 3:
            token.cancel()

    with cancel_scope(token), pytest.raises(Cancelled):
        core.analyze(source, mask, "luma", 0, report=report)
    assert .25 < stopped[-1][0] < .625
