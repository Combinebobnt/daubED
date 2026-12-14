"""Byte-level contracts for truecolour dithering, without document or Qt state."""

import math

import numpy as np
import pytest

from daubed.core._blue_noise import BLUE_NOISE_RANKS
from daubed.core.dither import dither_rgba
from daubed.core.progress import (
    CancelAfter,
    Cancelled,
    CancelToken,
    RecordingProgress,
    cancel_scope,
)
from daubed.core.stamp import blend_through

METHODS = ("bayer2", "bayer4", "bayer8", "blue_noise", "dots", "lines",
           "floyd-steinberg", "atkinson")


def _run(src, eligible=None, **kwargs):
    params = dict(method="bayer2", target="rgb", levels=2, palette=None,
                  strength=100, period=8, angle=0, binary_alpha=False)
    return dither_rgba(src, eligible, **(params | kwargs))


def _grey(values, alpha=255):
    values = np.asarray(values, dtype=np.uint8)
    out = np.empty((*values.shape, 4), dtype=np.uint8)
    out[..., :3] = values[..., None]
    out[..., 3] = alpha
    return out


def _levels(n):
    return [math.floor(255 * k / (n - 1) + 0.5) for k in range(n)]


def test_literal_bayer2_midgrey_checker_and_one_threshold_for_all_channels():
    got = _run(_grey(np.full((2, 2), 128)))
    np.testing.assert_array_equal(got, _grey([[255, 0], [0, 255]]))


@pytest.mark.parametrize("size", [2, 4, 8])
def test_bayer_ranks_are_the_same_recursion_and_orientation(size):
    ranks = np.array([[0, 2], [3, 1]])
    while len(ranks) < size:
        ranks = np.block([[4 * ranks, 4 * ranks + 2],
                          [4 * ranks + 3, 4 * ranks + 1]])
    for n in range(size * size + 1):
        tone = round(255 * n / (size * size))
        got = _run(_grey(np.full(ranks.shape, tone)), method=f"bayer{size}")
        np.testing.assert_array_equal(got[..., 0] == 255, ranks < n)


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("count", [2, 7, 64])
def test_strength_zero_quantizes_to_nearest_actual_byte_codes(method, count):
    ramp = np.arange(256)[None, :]
    codes = _levels(count)
    expected = [min(codes, key=lambda code: (abs(v - code), -code)) for v in range(256)]
    got = _run(_grey(ramp), levels=count, method=method, strength=0)
    np.testing.assert_array_equal(got, _grey([expected]))


@pytest.mark.parametrize("method", METHODS[:6])
def test_ordered_actual_codes_stay_put_and_move_monotonically_with_strength(method):
    codes = np.array(_levels(7))
    exact = _grey(np.tile(codes, (128, 13)))
    np.testing.assert_array_equal(_run(exact, method=method, levels=7, angle=27), exact)
    low = _grey(np.full((64, 64), 18))  # Fractions 18/43 and 26/43 cross
    high = _grey(np.full((64, 64), 26))  # distinct ranks even in a 2x2 cell.
    # For each sample on one side of the midpoint, greater strength can only
    # move it away from its nearest code, never bring it back.
    for src, nearest in [(low, 0), (high, 43)]:
        changed = [
            _run(src, method=method, levels=7, strength=s, angle=27)[..., 0] != nearest
            for s in (0, 50, 100)
        ]
        assert not changed[0].any()
        assert (changed[1] <= changed[2]).all()
        assert 0 < changed[1].sum() < changed[2].sum()


@pytest.mark.parametrize("method", METHODS)
def test_one_usable_palette_colour_and_first_entry_ties(method):
    src = np.array([[[50, 50, 50, 191]]], dtype=np.uint8)
    # The transparent exact match is unusable. Partial entry alpha is ignored.
    palette = [(50, 50, 50, 0), (100, 50, 50, 90), (0, 50, 50, 255)]
    got = _run(src, method=method, target="palette", palette=palette, strength=0)
    np.testing.assert_array_equal(got, [[[100, 50, 50, 191]]])
    got = _run(src, method=method, target="palette", palette=palette[:2])
    np.testing.assert_array_equal(got, [[[100, 50, 50, 191]]])


def test_palette_pair_is_distinct_and_ties_for_second_resolve_in_input_order():
    src = np.tile(np.array([28, 21, 0, 255], dtype=np.uint8), (2, 2, 1))
    # Black is nearest. The other two are tied for second (both squared distance
    # 3145). The pair with red 80 has projection 28/80, above rank zero.
    got = _run(src, target="palette", palette=[(0, 0, 0), (0, 0, 0),
                                               (80, 0, 0), (49, 73, 0)])
    np.testing.assert_array_equal(got[..., :3], [[[80, 0, 0], [0, 0, 0]],
                                                [[0, 0, 0], [0, 0, 0]]])


def test_palette_fraction_equal_to_threshold_stays_on_the_first_entry():
    src = _grey([[10]])
    got = _run(src, target="palette", palette=[(0, 0, 0), (80, 80, 80)])
    np.testing.assert_array_equal(got, _grey([[0]]))


def test_halftone_density_and_rotation():
    src = _grey(np.full((128, 128), 91))
    lines = _run(src, method="lines", period=64)[..., 0] == 255
    turned = _run(src, method="lines", period=64, angle=90)[..., 0] == 255
    dots = _run(src, method="dots", period=64)[..., 0] == 255
    assert lines.all(axis=1).any() and not lines.all(axis=0).any()
    np.testing.assert_array_equal(lines.T, turned)
    assert not dots.all(axis=1).any() and not dots.all(axis=0).any()
    assert not np.array_equal(dots, lines)
    for mask in (lines, dots):
        assert mask.mean() == pytest.approx(91 / 255, abs=0.02)
    # A high tone samples radii beyond the inscribed circle; the corners matter.
    high_dots = _run(_grey(np.full((64, 64), 239)), method="dots", period=64)
    assert (high_dots[..., 0] == 255).mean() == pytest.approx(239 / 255, abs=0.01)


def test_blue_noise_is_a_permutation_with_tone_coverage_and_a_64px_repeat():
    np.testing.assert_array_equal(np.sort(BLUE_NOISE_RANKS, axis=None), np.arange(4096))
    src = _grey(np.full((64, 128), 64))
    got = _run(src, method="blue_noise")[..., 0] == 255
    np.testing.assert_array_equal(got[:, :64], got[:, 64:])
    assert got[:, :64].sum() == round(4096 * 64 / 255)


@pytest.mark.parametrize("count", [1024, 2048, 3072], ids=["25%", "50%", "75%"])
def test_blue_noise_has_less_low_frequency_energy_than_shuffled_ranks(count):
    shuffled = np.random.default_rng(362).permutation(4096).reshape(64, 64)
    fy, fx = np.meshgrid(np.fft.fftfreq(64) * 64, np.fft.fftfreq(64) * 64)
    low = (0 < fx**2 + fy**2) & (fx**2 + fy**2 <= 8**2)

    def energy(ranks, count):
        mask = ranks < count
        power = abs(np.fft.fft2(mask - mask.mean())) ** 2
        return power[low].sum()

    assert energy(BLUE_NOISE_RANKS, count) < 0.5 * energy(shuffled, count)


def _luma(rgb):
    r, g, b = rgb
    return 0.299 * int(r) + 0.587 * int(g) + 0.114 * int(b)


def _rescale(rgb, target):
    luma = _luma(rgb)
    if not luma:
        return [target] * 3
    return [min(255, math.floor(int(c) * (target / luma) + 0.5)) for c in rgb]


def test_luma_rounds_before_quantizing_but_rescales_by_unrounded_luma():
    src = np.array([[[55, 100, 60, 160], [255, 0, 0, 255], [0, 0, 0, 128],
                     [160, 115, 104, 255]]], dtype=np.uint8)
    rgb = src[0, :, :3]
    got = _run(src, target="luma", levels=4, strength=0)
    expected = [_rescale(p, code) for p, code in zip(rgb, (85, 85, 0, 85))]
    np.testing.assert_array_equal(got[0, :, :3], expected)
    np.testing.assert_array_equal(got[..., 3], src[..., 3])
    # At this phase, 1/8 of 255 is 31.875, above the luma but below its rounded code.
    just_below = np.array([[[34, 31, 30, 255]]], dtype=np.uint8)
    assert 31.5 < _luma(just_below[0, 0, :3]) < 31.875
    got = _run(just_below, target="luma", method="lines", y=3)
    np.testing.assert_array_equal(got[0, 0, :3], _rescale(just_below[0, 0, :3], 255))


@pytest.mark.parametrize("method", METHODS[:6])
def test_pointwise_phase_agrees_for_global_stepped_crops(method):
    src = _grey(np.full((43, 51), 127))
    params = dict(method=method, x=3, y=7, period=11, angle=31)
    full = _run(src, **params)
    ys, xs = slice(4, 37, 3), slice(5, 47, 3)
    crop = _run(src[ys, xs], **(params | dict(x=8, y=11, step=3)))
    np.testing.assert_array_equal(crop, full[ys, xs])


# Independent raster oracle: explicit denominators, tap endpoints, and scalar
# RGB distances. No production constants, index scheduling or level LUTs.
_TAPS = {
    "floyd-steinberg": (16, [(0, 1, 7), (1, -1, 3), (1, 0, 5), (1, 1, 1)]),
    "atkinson": (8, [(0, 1, 1), (0, 2, 1), (1, -1, 1), (1, 0, 1), (1, 1, 1), (2, 0, 1)]),
}


def _serial(src, live, method, strength, pick):
    h, w, channels = src.shape
    denominator, taps = _TAPS[method]
    scale = denominator * 100
    errors = np.zeros(src.shape, dtype=np.int64)
    result = src.copy()
    for y in range(h):
        for x in range(w):
            if not live[y, x]:
                continue
            want = [max(0, min(255, int(src[y, x, c]) +
                              math.floor(errors[y, x, c] / scale + 0.5)))
                    for c in range(channels)]
            chosen = pick(want)
            result[y, x] = chosen
            for dy, dx, n in taps:
                oy, ox = y + dy, x + dx
                if 0 <= oy < h and 0 <= ox < w and live[oy, ox]:
                    for c in range(channels):
                        errors[oy, ox, c] += (want[c] - chosen[c]) * n * strength
    return result


@pytest.mark.parametrize("method", list(_TAPS))
@pytest.mark.parametrize("strength", [0, 37, 100])
@pytest.mark.parametrize("shape", [(9, 13), (15, 1)])
@pytest.mark.parametrize("target", ["rgb", "luma", "palette"])
def test_diffusion_matches_independent_raster(method, strength, shape, target):
    rng = np.random.default_rng(82)
    src = rng.integers(0, 256, (*shape, 4), dtype=np.uint8)
    src[2::3, 0, 3] = 0
    src[::4, :, 3] = 255
    coverage = rng.choice(np.array([0, 1, 191, 255], dtype=np.uint8), size=shape)
    live = (coverage > 0) & (src[..., 3] > 0)
    codes = _levels(7)
    palette = [(121, 220, 41), (80, 31, 90), (220, 180, 225), (100, 120, 200)]

    def levels_pick(want):
        return [min(codes, key=lambda v: (abs(v - c), -v)) for c in want]

    def palette_pick(want):
        return min(palette, key=lambda rgb: sum((a - b) ** 2 for a, b in zip(rgb, want)))

    expected = src.copy()
    if target == "luma":
        greys = np.array([[math.floor(_luma(pixel[:3]) + 0.5) for pixel in row]
                          for row in src], dtype=np.uint8)[..., None]
        q = _serial(greys, live, method, strength, levels_pick)
        for y, x in zip(*np.nonzero(live)):
            expected[y, x, :3] = _rescale(src[y, x, :3], int(q[y, x, 0]))
    else:
        pick = palette_pick if target == "palette" else levels_pick
        expected[..., :3] = _serial(src[..., :3], live, method, strength, pick)
    alpha = _serial(src[..., 3:], live & (src[..., 3] < 255), method, strength,
                    lambda want: [255 if want[0] >= 128 else 0])
    expected[..., 3:] = alpha
    expected[alpha[..., 0] == 0, :3] = src[alpha[..., 0] == 0, :3]
    got = _run(src, coverage, method=method, strength=strength, target=target,
               palette=palette, levels=7, binary_alpha=True)
    np.testing.assert_array_equal(got, expected)


def test_floyd_steinberg_forward_tap_changes_90_to_white():
    src = _grey([[100, 90]])
    got = _run(src, method="floyd-steinberg")
    np.testing.assert_array_equal(got, _grey([[0, 255]]))


def test_floyd_steinberg_can_move_an_originally_exact_level():
    src = _grey([[21, 12, 12], [10, 128, 0]])
    got = _run(src, method="floyd-steinberg", levels=7)
    np.testing.assert_array_equal(got[1, 1], [170, 170, 170, 255])


@pytest.mark.parametrize("vertical", [False, True])
def test_atkinson_long_tap_lands_beyond_one_ineligible_pixel(vertical):
    src = _grey([[120, 99, 120]])
    eligible = np.array([[1, 0, 1]], dtype=np.uint8)
    expected = _grey([[0, 99, 255]])
    if vertical:
        src, eligible, expected = src.transpose(1, 0, 2), eligible.T, expected.transpose(1, 0, 2)
    np.testing.assert_array_equal(_run(src, eligible, method="atkinson"), expected)


@pytest.mark.parametrize("method", METHODS)
def test_hidden_rgb_cannot_affect_visible_output(method):
    # Allowing the alpha-zero pixel to diffuse would send 53 or 4 through the
    # forward FS tap (15 or 1 for Atkinson); the second pixel would disagree.
    a = _grey([[121, 116]], alpha=[[0, 255]])
    b = _grey([[9, 116]], alpha=[[0, 255]])
    got_a, got_b = _run(a, method=method), _run(b, method=method)
    np.testing.assert_array_equal(got_a[:, 1:], got_b[:, 1:])
    np.testing.assert_array_equal(got_a[:, :1], a[:, :1])
    np.testing.assert_array_equal(got_b[:, :1], b[:, :1])


@pytest.mark.parametrize("method", METHODS)
def test_coverage_is_eligibility_then_blends_in_premultiplied_space(method):
    src = np.array([[[234, 123, 215, 24], [31, 209, 91, 230], [45, 25, 105, 0],
                     [200, 199, 198, 255]]], dtype=np.uint8)
    coverage = np.array([[128, 1, 255, 255]], dtype=np.uint8)
    params = dict(method=method, binary_alpha=True, strength=100 if method in _TAPS else 0)
    candidate = _run(src, coverage, **params)
    np.testing.assert_array_equal(candidate, _run(src, **params))
    np.testing.assert_array_equal(_run(src, np.zeros_like(coverage), **params), src)
    np.testing.assert_array_equal(candidate[0, 0], [234, 123, 215, 0])
    np.testing.assert_array_equal(candidate[..., 3], [[0, 255, 0, 255]])
    np.testing.assert_array_equal(candidate[0, 2], src[0, 2])
    blended = blend_through(src, candidate, coverage)
    np.testing.assert_array_equal(blended[0, 0], [234, 123, 215, 12])


def test_binary_alpha_does_not_change_later_rgb_error_and_255_is_a_barrier():
    src = _grey([[100, 90, 140]], alpha=[[100, 255, 120]])
    binary = _run(src, method="floyd-steinberg", binary_alpha=True)
    keep = _run(src, method="floyd-steinberg")
    np.testing.assert_array_equal(binary[..., 3], [[0, 255, 0]])
    np.testing.assert_array_equal(binary[0, 1], keep[0, 1])
    assert binary[0, 1, 0] == 255


def test_binary_alpha_uses_the_colour_phase_and_preserves_exact_endpoints():
    src = _grey([[127, 127], [127, 127]], alpha=[[127, 127], [0, 255]])
    got = _run(src, binary_alpha=True)
    np.testing.assert_array_equal(got, _grey([[255, 127], [127, 255]],
                                           alpha=[[255, 0], [0, 255]]))
    # At the center of an odd-period dot cell the threshold is exactly zero.
    exact = _grey([[43, 0]], alpha=[[255, 0]])
    np.testing.assert_array_equal(_run(exact, method="dots", period=3, x=1, y=1,
                                       levels=7, binary_alpha=True), exact)


@pytest.mark.parametrize("method", ["bayer8", "atkinson"])
def test_progress_is_monotone_and_cancel_can_stop_even_at_final_report(method):
    src = _grey(np.full((137, 161), 127), alpha=127)
    progress = RecordingProgress()
    _run(src, method=method, binary_alpha=True, progress=progress)
    done = [call[0] for call in progress.calls]
    totals = {call[1] for call in progress.calls}
    assert done == sorted(done)
    assert totals == {done[-1]}
    assert done[0] == 0 < done[1] <= done[-1]
    assert len(done) > 3
    for stop in (1, 3, len(done)):
        with pytest.raises(Cancelled):
            _run(src, method=method, binary_alpha=True, progress=CancelAfter(stop))
    np.testing.assert_array_equal(src, _grey(np.full((137, 161), 127), alpha=127))


@pytest.mark.parametrize("method", ["bayer8", "atkinson"])
def test_preview_token_is_polled_even_with_null_progress(method):
    token = CancelToken()
    token.cancel()
    with cancel_scope(token), pytest.raises(Cancelled):
        _run(_grey([[127]]), method=method)
