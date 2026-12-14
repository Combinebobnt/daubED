"""`core/stamp.py` against slow, obviously-correct references.

The compositor rule in `AGENTS.md` applies here for the same reason it applies
there: every pixel defect this project has found was invisible to timing and
looked fine on screen. Each vectorised function below is checked against a
per-pixel loop written from the definition, not against a recorded output.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from daubed.core import geometry as geometry_module
from daubed.core import stamp as stamp_module
from daubed.core.geometry import SUBPIXEL, MirrorAxes, PatternLattice, Rect, Size, Symmetry
from daubed.core.layer import BlendMode
from daubed.core.selection import Selection, clip_coverage, pack_mask
from daubed.core.stamp import (
    _AA_RADIUS_SIDE_1,
    BAYER_8,
    TIP_FULL_ROUND,
    TIP_ROUND,
    TIP_SHAPES,
    TIP_SQUARE,
    blend_in_place,
    blend_through,
    composite_blend,
    composite_erase,
    composite_over,
    composite_overwrite,
    composite_source,
    dab_coverage,
    dab_coverage_at,
    dab_coverage_phases,
    dab_mask,
    phase_kernel,
    stipple_mask,
)
from daubed.tools.pencil import disc_mask
from daubed.tools.stroke import StrokeTool
from tests.test_flatten import oracle_blend

# ----------------------------------------------------------------------
# Slow references
# ----------------------------------------------------------------------


#: Subsamples per axis in the anti-aliased reference. Matches what
#: `dab_coverage` uses, because the value is part of the definition rather than
#: an implementation detail: a different count is a different kernel.
AA_SUBSAMPLES = 8


def rim_radius(side: int) -> float:
    """Where the rim window crosses 50%: half the side, widened at size 1."""
    return _AA_RADIUS_SIDE_1 if side == 1 else side / 2


def binning_bound(side: int) -> float:
    """How far the code's 8x8 kernel may sit from the 16x16 reference: under
    0.001 measured from size 2 up, 0.0022 at size 1's sharper centre, both
    under one 8-bit step."""
    return 0.0025 if side == 1 else 0.002


def slow_ramp(distance: float, radius: int, inner: float) -> float:
    """The hardness ramp alone, no rim cutoff, one distance at a time."""
    if distance <= inner:
        return 1.0
    edge = radius + 1.0
    t = min(1.0, max(0.0, (edge - distance) / (edge - inner)))
    return t * t * (3.0 - 2.0 * t)


def slow_kernel(radius: int, hardness: int, antialias: bool = False) -> np.ndarray:
    """Coverage from the definition, one pixel at a time, for side `2r + 1`.

    Anti-aliased, the box is a ring wider (`2r + 3`) and the rim window sits
    at `rim_radius`, `r + 0.5` above size 1, while the hardness ramp keeps
    radius `r`."""
    if radius == 0 and not antialias:
        return np.ones((1, 1), dtype=np.float32)
    rim_at = rim_radius(2 * radius + 1)
    reach = radius + 1 if antialias else radius
    size = 2 * reach + 1
    out = np.zeros((size, size), dtype=np.float32)
    inner = radius * (hardness / 100.0)
    offsets = [(i + 0.5) / AA_SUBSAMPLES - 0.5 for i in range(AA_SUBSAMPLES)]
    for row in range(size):
        for col in range(size):
            dy = row - reach
            dx = col - reach
            if antialias:
                # The hard indicator becomes a one-pixel window, and the
                # smaller of it and the ramp is averaged over the subsamples.
                total = 0.0
                for sub_y in offsets:
                    for sub_x in offsets:
                        distance = math.hypot(dx + sub_x, dy + sub_y)
                        rim = min(1.0, max(0.0, rim_at + 0.5 - distance))
                        # At 100 there is no ramp at all, so the rim's outer
                        # half, past `radius`, is not capped by one.
                        ramp = 1.0 if inner >= radius else slow_ramp(distance, radius, inner)
                        total += min(ramp, rim)
                value = total / (AA_SUBSAMPLES * AA_SUBSAMPLES)
            else:
                distance = math.hypot(dx, dy)
                value = 0.0 if distance > radius else slow_ramp(distance, radius, inner)
            out[row, col] = value
    return out


def reference_aa_dab(
    side: int, hardness: int, cx: float, cy: float, left: int, top: int, box: int,
    subsamples: int = 16,
) -> np.ndarray:
    """An anti-aliased Round dab from the definition, in document terms: the
    true centre `(cx, cy)` (pixel `i`'s centre at `i`), painted into the
    `box`-square window whose top-left pixel is `(left, top)`.

    Shares nothing with the code but the definition: the rim window
    `clip(rim_radius(side) + 0.5 - d, 0, 1)` capped by the smoothstep ramp at radius
    `(side - 1) / 2`, supersampled finer than the code's 8x8 so a shared
    binning mistake cannot cancel out."""
    falloff = (side - 1) / 2
    inner = falloff * (hardness / 100.0)
    offsets = (np.arange(subsamples) + 0.5) / subsamples - 0.5
    xs = (np.arange(left, left + box)[:, None] + offsets[None, :]).ravel() - cx
    ys = (np.arange(top, top + box)[:, None] + offsets[None, :]).ravel() - cy
    dy, dx = np.meshgrid(ys, xs, indexing="ij")
    distance = np.hypot(dx, dy)
    rim = np.clip(rim_radius(side) + 0.5 - distance, 0.0, 1.0)
    if inner >= falloff:
        ramp = np.ones_like(distance)
    else:
        edge = falloff + 1.0
        t = np.clip((edge - distance) / (edge - inner), 0.0, 1.0)
        ramp = np.where(distance <= inner, 1.0, t * t * (3.0 - 2.0 * t))
    covered = np.minimum(ramp, rim)
    return covered.reshape(box, subsamples, box, subsamples).mean(axis=(1, 3))


def reference_aa_kernel(side: int, hardness: int) -> np.ndarray:
    """`reference_aa_dab` for a dab whose centre is pixel `(0, 0)`'s on an odd
    side and the corner up-left of it on an even one, as `_clipped_rect`
    anchors a dab at `(0, 0)`, in the `side + 2` box around that centre."""
    centre = 0.0 if side % 2 else -0.5
    start = -(side // 2) - 1
    return reference_aa_dab(side, hardness, centre, centre, start, start, side + 2)


def slow_stipple(
    coverage: np.ndarray, origin_x: int, origin_y: int, pattern=None, step: int = 1
) -> np.ndarray:
    """One pixel at a time, each looked up where `pattern` puts it. The
    lattice's own correctness is `test_geometry.py`'s; this checks the
    threshold gather and both of `stipple_mask`'s paths through it."""
    height, width = coverage.shape
    out = np.zeros((height, width), dtype=bool)
    for row in range(height):
        for col in range(width):
            doc_y, doc_x = row * step + origin_y, col * step + origin_x
            untiled = pattern is not None and (pattern.period_x, pattern.period_y) == (None, None)
            if untiled:
                # Mirror alone: the fold written out, independent of the lattice.
                if pattern.mirror_x:
                    doc_x = min(doc_x, pattern.x2 - 1 - doc_x)
                if pattern.mirror_y:
                    doc_y = min(doc_y, pattern.y2 - 1 - doc_y)
            elif pattern is not None:
                xs, ys = pattern.points(np.array([doc_x]), np.array([doc_y]))
                doc_x, doc_y = int(xs[0]), int(ys[0])
            threshold = (BAYER_8[doc_y % 8, doc_x % 8] + 0.5) / 64.0
            out[row, col] = coverage[row, col] > threshold
    return out


def slow_composite(before: np.ndarray, colour, coverage: np.ndarray) -> np.ndarray:
    height, width = coverage.shape
    out = before.copy()
    for row in range(height):
        for col in range(width):
            fraction = float(coverage[row, col])
            if fraction <= 0.0:
                continue
            src_a = (colour[3] / 255.0) * fraction
            dst_a = before[row, col, 3] / 255.0
            out_a = src_a + dst_a * (1.0 - src_a)
            for channel in range(3):
                src_c = colour[channel] / 255.0
                dst_c = before[row, col, channel] / 255.0
                if out_a <= 0.0:
                    value = 0.0
                else:
                    value = (
                        src_c * src_a + dst_c * dst_a * (1.0 - src_a)
                    ) / out_a
                out[row, col, channel] = round(min(max(value, 0.0), 1.0) * 255.0)
            out[row, col, 3] = round(min(max(out_a, 0.0), 1.0) * 255.0)
    return out


# ----------------------------------------------------------------------
# dab_coverage
# ----------------------------------------------------------------------


@pytest.mark.parametrize("antialias", [False, True])
@pytest.mark.parametrize("radius", [0, 1, 2, 3, 5, 8, 13])
@pytest.mark.parametrize("hardness", [0, 1, 25, 50, 75, 99, 100])
def test_the_kernel_matches_a_per_pixel_reference(radius, hardness, antialias):
    assert np.allclose(
        dab_coverage(2 * radius + 1, hardness, antialias),
        slow_kernel(radius, hardness, antialias),
    )


@pytest.mark.parametrize("radius", [0, 1, 2, 3, 5, 8, 13, 32])
def test_full_hardness_is_the_pencils_disc_exactly(radius):
    """The short-circuit the brush takes at hardness 100 has to be the same
    pixels as the path it skips, or the equivalence test it enables is
    meaningless. Anti-aliasing off: with it on the rim is fractional by
    design, which is why the Brush does not take the short-circuit there."""
    assert np.array_equal(dab_coverage(2 * radius + 1, 100), disc_mask(radius).astype(np.float32))


def test_a_soft_kernel_is_not_the_hard_one():
    """The positive control for every falloff assertion below: if the ramp were
    never applied, this is the test that goes red."""
    soft = dab_coverage(17, 50)
    hard = dab_coverage(17, 100)
    assert not np.array_equal(soft, hard)
    interior = soft[(soft > 0.0) & (soft < 1.0)]
    assert interior.size > 0


@pytest.mark.parametrize("hardness", [0, 30, 60, 99])
def test_the_falloff_never_rings_moving_outward_from_the_centre(hardness):
    """A visible ring at the rim (the eyes-on ask this pins) is what a
    non-monotonic falloff looks like: coverage dipping and climbing back up
    along the way out, rather than a single smooth ramp down to zero.

    No independent mutation was found that this test catches and
    `test_the_kernel_matches_a_per_pixel_reference` does not: both `dab_coverage`
    and its from-scratch `slow_kernel` reference encode the same monotonic
    closed-form ramp, so any ring is already a deviation the reference test
    would also flag. Kept anyway as an explicit, honestly-named check for the
    specific claim the eyes-on item asks about."""
    radius = 8
    kernel = dab_coverage(2 * radius + 1, hardness)
    centre = radius
    for dy in range(-radius, radius + 1):
        for dx in range(-radius, radius + 1):
            distance = math.hypot(dx, dy)
            if distance < 1e-9:
                continue
            row, col = centre + dy, centre + dx
            near_row = centre + int(round(dy * (distance - 1) / distance))
            near_col = centre + int(round(dx * (distance - 1) / distance))
            assert kernel[row, col] <= kernel[near_row, near_col] + 1e-6


@pytest.mark.parametrize("hardness", [0, 30, 60, 99])
def test_coverage_stays_inside_the_disc(hardness):
    """A soft edge must not paint outside the radius it was asked for.

    Anti-aliasing off. With it on this is false by design: at radius 3 the
    pixel at `(3, 1)` sits at `d = 3.16` and takes about a third of the rim
    window, which is the whole point of the option."""
    radius = 7
    kernel = dab_coverage(2 * radius + 1, hardness)
    assert np.all(kernel[~disc_mask(radius)] == 0.0)
    assert kernel[radius, radius] == pytest.approx(1.0)


def test_the_falloff_is_flat_at_both_ends():
    """What a smoothstep ramp has and a linear one does not: zero slope where
    the core meets the ramp and again at the rim, so neither end reads as a
    crease. Phrased as ring-to-ring differences rather than literal values, so
    it survives a radius change; the margin is what makes it discriminating,
    since a linear ramp gives every ring the same difference exactly and a
    strict inequality would then be decided by float32 noise."""
    radius = 16
    kernel = dab_coverage(2 * radius + 1, 0)
    values = [float(kernel[radius, radius + k]) for k in range(1, radius + 1)]
    steps = [values[i] - values[i + 1] for i in range(len(values) - 1)]
    middle = steps[len(steps) // 2]
    assert steps[0] < 0.6 * middle
    assert steps[-1] < 0.6 * middle


def test_the_kernel_is_frozen():
    """A cached array handed to every caller: a mutation would change the brush
    shape for the rest of the session."""
    kernel = dab_coverage(9, 50)
    with pytest.raises(ValueError):
        kernel[0, 0] = 1.0


def test_the_cache_is_bounded():
    """65 sides x 101 hardnesses x 4 tip and antialias settings at up to 65x65
    float32 is tens of megabytes if a user sweeps the spin box, which is why
    this one is bounded where `dab_mask`'s is not."""
    assert dab_coverage.cache_info().maxsize == 128


# ----------------------------------------------------------------------
# dab_coverage, anti-aliased
# ----------------------------------------------------------------------


#: Odd and even, the smallest anti-aliased sizes, and one large one.
AA_REFERENCE_SIDES = [1, 2, 3, 4, 5, 6, 7, 8, 9, 33]


@pytest.mark.parametrize("side", AA_REFERENCE_SIDES)
def test_the_antialiased_kernel_matches_a_finer_reference_placed_on_its_own_terms(side):
    """The kernel against `reference_aa_dab` at 16x16, centred where a dab
    anchored at a pixel sits in document coordinates rather than by any
    radius the code computes. The 8x8 and 16x16 binnings differ by under
    0.001 from size 2 (measured 0.00094), so the bound is 0.002, and
    `binning_bound` widens it at size 1.

    Controls: the rim back at `(side - 1) / 2` is red here; so is
    `aa_box_side = side`, which also loses ink (next test)."""
    for hardness in (0, 50, 100):
        kernel = dab_coverage(side, hardness, True)
        expected = reference_aa_kernel(side, hardness)
        assert kernel.shape == expected.shape, (side, hardness)
        assert np.abs(kernel - expected).max() < binning_bound(side), (side, hardness)


@pytest.mark.parametrize("side", list(range(1, 66)))
def test_the_antialiased_box_is_a_ring_wider_and_holds_the_whole_dab(side):
    """The rim reaches into the ring of pixels whose centres sit at
    `side / 2 + 0.5`, so the box is `side + 2`: the outer ring paints, and
    total ink at hardness 100 is `pi * (rim_radius**2 + 1/12)` (largest
    deviation measured 0.0049 px^2 over sides 2..65), which a box cut at
    `side` would lose 0.7 to 1.2 px^2 of. `side + 1` would not do as a
    control: it flips the parity, re-centres the dab and keeps the ink."""
    kernel = dab_coverage(side, 100, True)
    assert kernel.shape == (side + 2, side + 2)
    middle = (kernel.shape[0] - 1) // 2
    assert kernel[0, middle] > 0.0 and kernel[-1, middle] > 0.0
    assert kernel[middle, 0] > 0.0 and kernel[middle, -1] > 0.0
    expected = math.pi * (rim_radius(side) ** 2 + 1 / 12)
    assert abs(float(kernel.sum()) - expected) < 0.01


@pytest.mark.parametrize("side", [2, 3, 4, 5, 8, 17, 33])
def test_the_antialiased_corners_are_empty(side):
    """A corner pixel of the `side + 2` box sits about `sqrt(2)` times the
    rim's reach out, so it is past the window at every side from 2: the disc
    being rounder than the box, not ink escaping it. Size 1's widened rim
    reaches its corners faintly (0.017), inside the box."""
    kernel = dab_coverage(side, 100, True)
    assert kernel[0, 0] == kernel[0, -1] == kernel[-1, 0] == kernel[-1, -1] == 0.0


@pytest.mark.parametrize("hardness", [0, 50, 100])
def test_the_antialiased_falloff_never_rings(hardness):
    """Same claim as the aliased one above, on the path that replaces the
    cutoff: coverage must not dip and climb back on the way out."""
    reach = 9
    kernel = dab_coverage(17, hardness, True)
    for dy in range(-reach, reach + 1):
        for dx in range(-reach, reach + 1):
            distance = math.hypot(dx, dy)
            if distance < 1e-9:
                continue
            near_row = reach + int(round(dy * (distance - 1) / distance))
            near_col = reach + int(round(dx * (distance - 1) / distance))
            assert kernel[reach + dy, reach + dx] <= kernel[near_row, near_col] + 1e-6


@pytest.mark.parametrize("side", [3, 4, 5, 8, 9, 16, 17, 32, 33, 65])
def test_the_antialiased_rim_crosses_half_on_the_hard_masks_edge(side):
    """The discriminating control for the width.

    The rim window crosses 50% at `d == side / 2`, the boundary between the
    hard mask's last on-axis pixel and the next one out, which is what makes
    an anti-aliased stroke as wide as the hard one. So the last pixel the hard
    mask paints carries most of a pixel (7/8 in the flat-edge limit) and the
    one past it the rest (1/8), the two summing to about one. The old window
    at `(side - 1) / 2` put that last pixel under a half and nothing past it,
    and with anti-aliasing off it is 1.0 and nothing past it, so these two
    values separate all three. Measured 0.819 / 0.092 at side 4 (the most
    curved edge here), 0.874 / 0.124 at side 65."""
    kernel = dab_coverage(side, 100, True)
    row = (kernel.shape[0] - 1) // 2
    edge, outside = float(kernel[row, -2]), float(kernel[row, -1])
    assert 0.80 < edge < 0.90, (side, edge)
    assert 0.08 < outside < 0.13, (side, outside)
    hard = dab_coverage(side, 100)
    assert hard[(side - 1) // 2, -1] == 1.0


# Control: `aa_radius(1)` back at 0.5 sums to 0.82: red.
def test_an_antialiased_size_one_line_is_one_pixel_wide():
    """Dabs in a stroke combine by max, so a straight line's cross-section is
    one dab's middle column. At size 1 that sums to a pixel, as at every
    other size, and hardness has no ramp to apply there."""
    for hardness in (0, 50, 100):
        kernel = dab_coverage(1, hardness, True)
        assert kernel.shape == (3, 3)
        assert abs(float(kernel[:, 1].sum()) - 1.0) < 0.01, hardness
        assert np.array_equal(kernel, dab_coverage(1, 100, True))
    assert np.array_equal(dab_coverage(1, 100), np.ones((1, 1), dtype=np.float32))


# ----------------------------------------------------------------------
# dab_coverage and dab_mask, by tip
# ----------------------------------------------------------------------


def _frozen_falloff(distance, radius, inner):
    if inner >= radius:
        return np.ones_like(distance)
    edge = radius + 1.0
    ramp = np.clip((edge - distance) / (edge - inner), 0.0, 1.0)
    ramp = ramp * ramp * (3.0 - 2.0 * ramp)
    ramp[distance <= inner] = 1.0
    return ramp


def _frozen_round_kernel(radius, hardness, antialias):
    """The coverage kernel as it was before tips existed, instruction for instruction:
    Euclidean distance, the float `distance > radius` cutoff on the plain
    path, and no cutoff at all on the anti-aliased one."""
    radius = max(0, int(radius))
    hardness = max(0, min(100, int(hardness)))
    if radius == 0:
        return np.ones((1, 1), dtype=np.float32)
    inner = radius * (hardness / 100.0)
    if antialias:
        steps = AA_SUBSAMPLES
        offsets = (np.arange(steps, dtype=np.float32) + 0.5) / steps - 0.5
        span = np.arange(-radius, radius + 1, dtype=np.float32)
        samples = (span[:, None] + offsets[None, :]).ravel()
        dy, dx = np.meshgrid(samples, samples, indexing="ij")
        distance = np.sqrt(dx * dx + dy * dy)
        rim = np.clip(radius + 0.5 - distance, 0.0, 1.0)
        covered = np.minimum(_frozen_falloff(distance, radius, inner), rim)
        size = 2 * radius + 1
        return covered.reshape(size, steps, size, steps).mean(axis=(1, 3)).astype(
            np.float32
        )
    span = np.arange(-radius, radius + 1, dtype=np.float32)
    dy, dx = np.meshgrid(span, span, indexing="ij")
    distance = np.sqrt(dx * dx + dy * dy)
    kernel = _frozen_falloff(distance, radius, inner).astype(np.float32)
    kernel[distance > radius] = 0.0
    return kernel


def test_the_round_tip_is_byte_identical_to_the_kernel_before_tips():
    """Round is every existing stroke, so the tip seam must not move one byte
    of it, at any radius or hardness, whether the tip is named or left to its
    default. Byte-exact rather than `allclose`: a cutoff taken from the
    integer mask instead of the float distance, or a scale factor that
    promoted the array to float64, would each move values that `allclose`
    forgives. Anti-aliasing off only: the anti-aliased kernel was redefined
    on purpose (a ring wider, its rim at half the side, so a stroke is as
    wide as the hard one), and the finer reference above pins it instead.
    `_frozen_round_kernel`'s anti-aliased leg stays as the record of what it
    replaced."""
    failures = []
    for radius in range(33):
        for hardness in (0, 1, 50, 75, 99, 100):
            expected = _frozen_round_kernel(radius, hardness, False).tobytes()
            for kernel in (
                dab_coverage(2 * radius + 1, hardness, False),
                dab_coverage(2 * radius + 1, hardness, False, tip=TIP_ROUND),
            ):
                if kernel.dtype != np.float32 or kernel.tobytes() != expected:
                    failures.append((radius, hardness))
    assert failures == []


def _frozen_tip_mask(radius, tip):
    """The odd-side mask as it was before even sides existed, by radius."""
    if radius <= 0:
        return np.ones((1, 1), dtype=bool)
    if tip == TIP_SQUARE:
        return np.ones((2 * radius + 1, 2 * radius + 1), dtype=bool)
    span = np.arange(-radius, radius + 1)
    dy, dx = np.meshgrid(span, span, indexing="ij")
    limit = radius * radius + (radius if tip == TIP_FULL_ROUND else 0)
    return (dx * dx + dy * dy) <= limit


def _frozen_tip_distance(dx, dy, radius, tip):
    if tip == TIP_SQUARE:
        return np.maximum(np.abs(dx), np.abs(dy))
    distance = np.sqrt(dx * dx + dy * dy)
    if tip == TIP_FULL_ROUND:
        distance = distance * (radius / (radius * radius + radius) ** 0.5)
    return distance


def _frozen_tip_kernel(radius, hardness, tip):
    """The non-anti-aliased coverage kernel as it was before even sides
    existed, every tip, instruction for instruction: the tip's distance, the
    shared ramp and the integer mask as the cutoff."""
    radius = max(0, int(radius))
    hardness = max(0, min(100, int(hardness)))
    if radius == 0:
        return np.ones((1, 1), dtype=np.float32)
    inner = radius * (hardness / 100.0)
    span = np.arange(-radius, radius + 1, dtype=np.float32)
    dy, dx = np.meshgrid(span, span, indexing="ij")
    distance = _frozen_tip_distance(dx, dy, radius, tip)
    kernel = _frozen_falloff(distance, radius, inner).astype(np.float32)
    kernel[~_frozen_tip_mask(radius, tip)] = 0.0
    return kernel


def test_every_odd_side_is_byte_identical_to_the_kernel_before_even_sides():
    """Every odd dab, every tip, must keep every byte it painted when only
    radii existed: radius 0..32 at hardness {0, 1, 50, 75, 99, 100}, with
    anti-alias off. Byte-exact for the same reason as the Round test above: a
    mathematically equal rewrite of a scale factor can move the last bit.
    The anti-aliased leg is gone for the reason that test gives.

    Control: adding `1e-6` to Round's distance turns this red. Routing odd
    sides through the even branch's Full round factor `(s-1) / sqrt(s^2 - 1)`
    does not, and cannot: with `s = 2r + 1` that is `2r / sqrt(4(r^2 + r))`,
    and scaling by 4 under a square root is exact in binary floating point,
    so the factor is bit-identical to `r / sqrt(r^2 + r)` at every radius
    (measured, 1..32)."""
    failures = []
    for radius in range(33):
        for tip in TIP_SHAPES:
            mask = dab_mask(2 * radius + 1, tip)
            if mask.dtype != bool or not np.array_equal(mask, _frozen_tip_mask(radius, tip)):
                failures.append(("mask", radius, tip))
            for hardness in (0, 1, 50, 75, 99, 100):
                expected = _frozen_tip_kernel(radius, hardness, tip)
                kernel = dab_coverage(2 * radius + 1, hardness, False, tip)
                if kernel.dtype != np.float32 or kernel.tobytes() != expected.tobytes():
                    failures.append((radius, hardness, tip))
    assert failures == []


#: Pixels in each tip's mask, by radius from 0.
TIP_PIXEL_COUNTS = {
    TIP_ROUND: (1, 5, 13, 29, 49),
    TIP_FULL_ROUND: (1, 9, 21, 37, 69, 97),
    TIP_SQUARE: (1, 9, 25, 49, 81, 121),
}


def test_each_tip_mask_has_its_measured_pixel_count():
    """Round is the plus at radius 1; Full round is the whole 3x3 box there and
    a 5x5 circle at radius 2; Square is always the whole box. The lattice
    points lying exactly on Full round's edge (`dx^2 + dy^2 == r^2 + r`) are
    inside it, which is why the mask is integer arithmetic."""
    for tip, counts in TIP_PIXEL_COUNTS.items():
        for radius, count in enumerate(counts):
            mask = dab_mask(2 * radius + 1, tip)
            assert mask.shape == (2 * radius + 1, 2 * radius + 1), (tip, radius)
            assert int(mask.sum()) == count, (tip, radius)
    one = dab_mask(3, TIP_FULL_ROUND)
    assert one[1 + 1, 1 + 1]
    four = dab_mask(9, TIP_FULL_ROUND)
    assert four[4 + 2, 4 + 4] and four[4 + 4, 4 + 2]
    assert dab_mask(7, TIP_SQUARE) is dab_mask(7, TIP_SQUARE)
    assert not dab_mask(7, TIP_SQUARE).flags.writeable


@pytest.mark.parametrize("tip", TIP_SHAPES)
def test_full_hardness_is_each_tips_mask_and_round_is_the_disc(tip):
    """True by construction once the cutoff is the mask, so there is no
    control to claim: this guards a later edit that splits the kernel's
    cutoff from the mask the hard path and the footprint stamp."""
    for radius in range(33):
        assert np.array_equal(dab_mask(2 * radius + 1, TIP_ROUND), disc_mask(radius))
        kernel = dab_coverage(2 * radius + 1, 100, False, tip)
        assert kernel.dtype == np.float32
        assert np.array_equal(kernel, dab_mask(2 * radius + 1, tip).astype(np.float32))


@pytest.mark.parametrize("radius", [0, 3])
def test_an_unknown_tip_or_a_non_round_antialias_raises(radius):
    """Both are programming errors, since the option clamps its value and the
    Brush only ever asks for anti-alias with Round (at size 2 it passes Round
    whatever its tip, all three being the same 2x2), so they are loud
    rather than painting the wrong shape or a rim that spills past the box."""
    with pytest.raises(ValueError):
        dab_mask(2 * radius + 1, "diamond")
    with pytest.raises(ValueError):
        dab_coverage(2 * radius + 1, 50, False, "diamond")
    for tip in (TIP_FULL_ROUND, TIP_SQUARE):
        with pytest.raises(ValueError):
            dab_coverage(2 * radius + 1, 50, True, tip)


def test_a_soft_square_fades_in_square_rings():
    """Chebyshev distance, so a corner is as far out as an edge's middle and
    takes the same coverage, and the outer ring still carries some."""
    kernel = dab_coverage(11, 40, tip=TIP_SQUARE)
    assert kernel[0, 0] == kernel[0, 5]
    assert kernel[0, 0] > 0.0
    assert kernel[5, 5] == 1.0


def test_a_soft_full_round_measures_hardness_against_its_own_edge():
    """Full round's distance is scaled so its edge sits at `radius`. At radius
    4, hardness 55 (inner 2.2), every pixel with `dx^2 + dy^2 <= 5` scales to
    at most 2.0 and is solid, `(2, 1)` included; unscaled it would sit at
    2.236, past the solid core."""
    radius = 4
    kernel = dab_coverage(2 * radius + 1, 55, tip=TIP_FULL_ROUND)
    span = np.arange(-radius, radius + 1)
    dy, dx = np.meshgrid(span, span, indexing="ij")
    solid = (dx * dx + dy * dy) <= 5
    assert np.all(kernel[solid] == 1.0)
    assert kernel[radius + 1, radius + 2] == 1.0


# ----------------------------------------------------------------------
# dab_mask and dab_coverage, even sides
# ----------------------------------------------------------------------


#: Pixels in each tip's mask, by side from 1, measured.
SIDE_PIXEL_COUNTS = {
    TIP_ROUND: (1, 4, 5, 12, 13, 24, 29, 44, 49, 68, 81, 96),
    TIP_FULL_ROUND: (1, 4, 9, 12, 21, 32, 37, 52, 69, 80, 97, 112),
    TIP_SQUARE: (1, 4, 9, 16, 25, 36, 49, 64, 81, 100, 121, 144),
}


# Control: dropping the `+ 1` from the even Round limit leaves side 2 with no
# pixels and every even Round two pixels narrow: red.
def test_each_tip_mask_has_its_measured_pixel_count_at_every_side():
    """An even Round passes through the centres of its edge-middle pixels, so
    side 4 is the 4x4 box less its corners, equal to Full round there (as Full
    round equals Square at side 3). The odd counts are the radius table's."""
    for tip, counts in SIDE_PIXEL_COUNTS.items():
        for side, count in enumerate(counts, start=1):
            mask = dab_mask(side, tip)
            assert mask.shape == (side, side), (tip, side)
            assert int(mask.sum()) == count, (tip, side)
    expected_4 = ["0110", "1111", "1111", "0110"]
    expected_6 = ["001100", "011110", "111111", "111111", "011110", "001100"]
    for side, rows in ((4, expected_4), (6, expected_6)):
        literal = np.array([[c == "1" for c in row] for row in rows])
        assert np.array_equal(dab_mask(side, TIP_ROUND), literal), side
    assert np.array_equal(dab_mask(4, TIP_ROUND), dab_mask(4, TIP_FULL_ROUND))


@pytest.mark.parametrize("tip", TIP_SHAPES)
def test_every_mask_is_symmetric_and_reaches_all_four_edges_of_its_box(tip):
    """Symmetric under both flips about the box centre, which is what lets a
    mirrored dab of either parity stamp the unflipped mask; and touching all
    four edges, so the side the user sets is the width that paints. The
    `+ 1` control above reddens this too, at every even side."""
    for side in range(1, 66):
        mask = dab_mask(side, tip)
        assert np.array_equal(mask, mask[::-1]), side
        assert np.array_equal(mask, mask[:, ::-1]), side
        assert mask[0].any() and mask[-1].any(), side
        assert mask[:, 0].any() and mask[:, -1].any(), side


@pytest.mark.parametrize("tip", TIP_SHAPES)
def test_an_even_kernel_at_full_hardness_is_its_mask(tip):
    """The even branch's own short-circuit identity, the odd one being
    `test_full_hardness_is_each_tips_mask_and_round_is_the_disc`."""
    for side in (4, 8):
        kernel = dab_coverage(side, 100, tip=tip)
        assert kernel.dtype == np.float32
        assert np.array_equal(kernel, dab_mask(side, tip).astype(np.float32)), side


# Control: centring an even side on pixel `side // 2` rather than on the
# corner between its four middle pixels (dropping the half-pixel offset): red.
@pytest.mark.parametrize("tip", TIP_SHAPES)
def test_every_soft_even_kernel_is_exactly_symmetric_under_both_flips(tip):
    for side in range(4, 65, 2):
        for hardness in (0, 1, 40, 75, 99):
            kernel = dab_coverage(side, hardness, tip=tip)
            assert kernel.shape == (side, side)
            assert np.array_equal(kernel, kernel[::-1]), (side, hardness)
            assert np.array_equal(kernel, kernel[:, ::-1]), (side, hardness)


def test_a_soft_even_square_is_constant_on_each_chebyshev_ring():
    """Side 8 at hardness 40: four rings about the centre corner, each one
    value, fading outward, the outermost still painting."""
    kernel = dab_coverage(8, 40, tip=TIP_SQUARE)
    centre = np.arange(8) - 3.5
    ring = np.maximum(np.abs(centre)[:, None], np.abs(centre)[None, :])
    values = []
    for distance in (0.5, 1.5, 2.5, 3.5):
        on_ring = np.unique(kernel[ring == distance])
        assert on_ring.size == 1, distance
        values.append(float(on_ring[0]))
    assert values[0] == 1.0
    assert values == sorted(values, reverse=True) and len(set(values)) == 4
    assert values[-1] > 0.0


# Control: dropping the `side <= 2` clause puts side 2 at hardness 0 at 0.741
# (Round, Square) and 0.818 (Full round): red.
@pytest.mark.parametrize("tip", TIP_SHAPES)
def test_a_dab_under_three_pixels_is_solid_unless_antialiased(tip):
    """Every pixel of a 1x1 or 2x2 dab is the same distance from its centre,
    so there is no edge to fade: a uniformly fainter block would be Opacity's
    job. The strip shows the stored values at these sizes only because they
    paint the same kernel and every tip has Round's mask. Anti-aliased, each
    is the reference disc instead, its rim reaching the ring around it."""
    for side in (1, 2):
        expected = dab_coverage(side, 100, False, tip)
        np.testing.assert_array_equal(dab_mask(side, tip), dab_mask(side, TIP_ROUND))
        np.testing.assert_array_equal(expected, dab_mask(side, tip).astype(np.float32))
        for hardness in (0, 40, 100):
            for antialias in (False, True) if tip == TIP_ROUND else (False,):
                kernel = dab_coverage(side, hardness, antialias, tip)
                assert kernel.dtype == np.float32
                if antialias:
                    reference = reference_aa_kernel(side, hardness)
                    assert np.abs(kernel - reference).max() < binning_bound(side), hardness
                else:
                    assert np.array_equal(kernel, expected), (side, hardness, antialias)


def test_an_antialiased_round_is_symmetric_once_quantised():
    """After `np.rint(k * 255)`, the step the paint path takes. The float
    kernel itself is not exactly symmetric, at either parity: the subsample
    mean adds in a different order flipped, which moves the last bit."""
    for side in range(2, 66):
        for hardness in (0, 50, 100):
            steps = np.rint(dab_coverage(side, hardness, True) * 255)
            assert np.array_equal(steps, steps[::-1]), (side, hardness)
            assert np.array_equal(steps, steps[:, ::-1]), (side, hardness)


def _todays_even_kernel(side, hardness, tip):
    """The plain (not anti-aliased) even-side kernel as it was built before
    anti-aliased boxes grew, instruction for instruction."""
    if side <= 2:
        return dab_mask(side, tip).astype(np.float32)
    radius = (side - 1) / 2
    inner = radius * (hardness / 100.0)
    span = np.arange(side, dtype=np.float32) - np.float32(radius)
    dy, dx = np.meshgrid(span, span, indexing="ij")
    if tip == TIP_SQUARE:
        distance = np.maximum(np.abs(dx), np.abs(dy))
    else:
        distance = np.sqrt(dx * dx + dy * dy)
        if tip == TIP_FULL_ROUND:
            distance = distance * ((side - 1) / (side * side - 1) ** 0.5)
        else:
            distance = distance * ((side - 1) / ((side - 1) * (side - 1) + 1) ** 0.5)
    kernel = _frozen_falloff(distance, radius, inner).astype(np.float32)
    kernel[~dab_mask(side, tip)] = 0.0
    return kernel


def test_every_plain_even_kernel_is_byte_identical_to_before_the_rim_moved():
    """Only the anti-aliased kernel moved; every plain even one keeps its
    bytes, every tip, at hardness 0, 50, 75 and 100. The odd ones are the
    frozen-kernel tests above. Control: scaling the even Round factor by
    `1 + 1e-6` turns this red."""
    failures = []
    for side in range(2, 9, 2):
        for tip in TIP_SHAPES:
            for hardness in (0, 50, 75, 100):
                kernel = dab_coverage(side, hardness, False, tip)
                expected = _todays_even_kernel(side, hardness, tip)
                if kernel.dtype != np.float32 or kernel.tobytes() != expected.tobytes():
                    failures.append((side, tip, hardness))
    assert failures == []


# ----------------------------------------------------------------------
# Between-pixel phases
# ----------------------------------------------------------------------

#: Odd and even, the smallest anti-aliased sizes, and the two largest the brush offers.
PHASE_SIDES = [1, 2, 3, 4, 5, 6, 7, 8, 9, 64, 65]


def direct_phase_kernel(side: int, hardness: int, fx: float, fy: float) -> np.ndarray:
    """The anti-aliased Round dab supersampled directly at a centre `fx, fy`
    px right of and below its whole-pixel position, on the `side + 3` box, in
    float64 and from the definition rather than by re-binning.

    Three radii, kept apart as the definition keeps them: the box's first
    pixel centre sits `(side + 1) / 2` before the dab's, the rim window at
    `rim_radius(side)`, the hardness ramp at `(side - 1) / 2`."""
    placement = (side + 1) / 2
    falloff = (side - 1) / 2
    inner = falloff * (hardness / 100.0)
    box = side + 3
    offsets = (np.arange(AA_SUBSAMPLES) + 0.5) / AA_SUBSAMPLES - 0.5

    def axis(shift):
        return (np.arange(box)[:, None] + offsets[None, :]).ravel() - (placement + shift)

    dy, dx = np.meshgrid(axis(fy), axis(fx), indexing="ij")
    distance = np.hypot(dx, dy)
    edge = falloff + 1.0
    t = np.clip((edge - distance) / (edge - inner), 0.0, 1.0) if inner < falloff else 1.0
    ramp = np.where(distance <= inner, 1.0, t * t * (3.0 - 2.0 * t))
    rim = np.clip(rim_radius(side) + 0.5 - distance, 0.0, 1.0)
    covered = np.minimum(ramp, rim)
    return covered.reshape(box, AA_SUBSAMPLES, box, AA_SUBSAMPLES).mean(axis=(1, 3))


@pytest.mark.parametrize("side", PHASE_SIDES)
def test_the_direct_phase_kernel_at_phase_zero_is_the_kernel(side):
    """The test's own reference agrees with `dab_coverage` where the two
    describe the same dab, so the phase tests below compare like with like."""
    for hardness in (0, 75, 100):
        direct = direct_phase_kernel(side, hardness, 0.0, 0.0)
        exact = dab_coverage(side, hardness, True)
        assert np.abs(direct[: side + 2, : side + 2] - exact).max() < 1e-6, hardness
        assert not direct[-1].any() and not direct[:, -1].any()


@pytest.mark.parametrize("side", PHASE_SIDES)
def test_the_whole_pixel_phases_are_the_kernel_byte_for_byte(side):
    """A dab on a whole pixel paints exactly what it always painted, at each
    of the four corners of the phase square, the spare row and column zero."""
    box = side + 2
    for hardness in (0, 75, 100):
        phases = dab_coverage_phases(side, hardness)
        assert phases.shape == (9, 9, box + 1, box + 1)
        assert phases.dtype == np.float32
        exact = dab_coverage(side, hardness, True)
        for ky, kx in ((0, 0), (0, 8), (8, 0), (8, 8)):
            expected = np.zeros((box + 1, box + 1), dtype=np.float32)
            expected[ky // 8 : ky // 8 + box, kx // 8 : kx // 8 + box] = exact
            assert np.array_equal(phases[ky, kx], expected), (hardness, ky, kx)


@pytest.mark.parametrize("side", PHASE_SIDES)
def test_a_between_pixel_phase_is_the_kernel_built_at_its_centre(side):
    """Not true by construction, unlike the whole-pixel corners: each phase is
    a window cut from one shared grid, checked against a fresh supersample."""
    for hardness in (0, 75, 100):
        phases = dab_coverage_phases(side, hardness)
        for ky, kx in ((0, 1), (3, 5)):
            expected = direct_phase_kernel(side, hardness, kx / 8, ky / 8)
            assert np.abs(phases[ky, kx] - expected).max() < 1e-6, (hardness, ky, kx)


@pytest.mark.parametrize("side", PHASE_SIDES)
def test_every_phase_carries_the_same_ink(side):
    """Moving a dab must not change how much it paints. Control: a phase box
    of `side + 2` cuts the shifted rim off, red."""
    for hardness in (0, 75, 100):
        phases = dab_coverage_phases(side, hardness).astype(np.float64)
        ink = phases.sum(axis=(2, 3))
        assert np.abs(ink - ink[0, 0]).max() < 1e-6 * ink[0, 0] + 1e-5, hardness


@pytest.mark.parametrize("side", [2, 3, 4, 6, 7, 8, 15])
def test_a_phase_kernel_is_the_entry_on_an_eighth_and_close_between(side):
    """Exactly the cached entry on a multiple of 1/8, so a dab on a whole
    pixel stays byte for byte; bilinear between, within 0.006 of a dab
    supersampled at the exact centre, even sides included."""
    phases = dab_coverage_phases(side, 75)
    for ky in range(8):
        for kx in range(8):
            assert np.array_equal(phase_kernel(phases, kx / 8, ky / 8), phases[ky, kx])
    for fx, fy in ((1 / 16, 0.0), (0.0, 7 / 16), (3 / 16, 5 / 16), (0.53, 0.97)):
        blended = phase_kernel(phases, fx, fy)
        assert np.abs(blended - direct_phase_kernel(side, 75, fx, fy)).max() < 0.006


@pytest.mark.parametrize("side", AA_REFERENCE_SIDES)
def test_a_fine_dab_lands_where_its_true_centre_puts_it(side):
    """The whole between-pixels placement, end to end against the finer
    reference in document coordinates: a pointer centre, the box and phase
    `StrokeTool._fine_box` derives from it, and the kernel `dab_coverage_at`
    returns there, compared with the dab drawn at the true centre (the
    pointer's, or half a pixel up-left of it on an even side). Ink alone
    cannot see a half-pixel shift; this can. Off-eighth phases, so the
    bilinear blend is in the loop: 0.006 for it plus 0.002 for the binning.

    Control: placing the phase grid by the rim radius instead of the box's
    own middle is red here."""
    for hardness in (0, 50, 100):
        for cx, cy in (
            (3 * SUBPIXEL + 5, 7 * SUBPIXEL + 37),
            (11 * SUBPIXEL + 61, 2 * SUBPIXEL + 13),
        ):
            left, top, fx, fy = StrokeTool._fine_box(cx, cy, side + 2)
            kernel = dab_coverage_at(side, hardness, fx, fy)
            shift = 0.0 if side % 2 else 0.5
            expected = reference_aa_dab(
                side, hardness, cx / SUBPIXEL - shift, cy / SUBPIXEL - shift,
                left, top, side + 3,
            )
            assert kernel.shape == expected.shape
            assert np.abs(kernel - expected).max() < 0.008, (hardness, cx, cy)


def test_a_cached_dab_is_the_phase_kernel_and_never_pins_the_phases():
    """On an eighth `phase_kernel` hands back a view; the cache keeps a copy,
    or each entry would hold its whole phases array alive."""
    phases = dab_coverage_phases(9, 60)
    for fx, fy in ((0.25, 0.5), (0.0, 0.0), (3 / 16, 0.75), (0.53, 0.97)):
        cached = dab_coverage_at(9, 60, fx, fy)
        expected = phase_kernel(phases, fx, fy)
        assert cached.dtype == expected.dtype
        assert cached.tobytes() == expected.tobytes()
        assert cached.base is None and not cached.flags.writeable
        assert not np.shares_memory(cached, phases)


@pytest.mark.parametrize("side", [-1, 0])
def test_there_are_no_phases_below_side_one(side):
    with pytest.raises(ValueError):
        dab_coverage_phases(side, 75)


def test_the_phases_are_frozen():
    phases = dab_coverage_phases(5, 50)
    with pytest.raises(ValueError):
        phases[0, 0, 0, 0] = 1.0


# ----------------------------------------------------------------------
# stipple_mask
# ----------------------------------------------------------------------


@pytest.mark.parametrize("origin", [(0, 0), (1, 0), (0, 1), (5, 3), (8, 16), (13, 27)])
def test_the_stipple_matches_a_per_pixel_reference(origin):
    rng = np.random.default_rng(7)
    coverage = rng.random((17, 19), dtype=np.float32)
    assert np.array_equal(
        stipple_mask(coverage, *origin), slow_stipple(coverage, *origin)
    )


def test_full_coverage_stipples_everything_and_none_stipples_nothing():
    ones = np.ones((8, 8), dtype=np.float32)
    zeros = np.zeros((8, 8), dtype=np.float32)
    assert stipple_mask(ones, 0, 0).all()
    assert not stipple_mask(zeros, 0, 0).any()


def test_half_coverage_paints_half_a_bayer_cell():
    """Ordered dither's whole point: the fraction painted tracks the coverage
    asked for."""
    half = np.full((8, 8), 0.5, dtype=np.float32)
    assert stipple_mask(half, 0, 0).sum() == 32


def test_the_matrix_is_anchored_to_the_document_not_the_dab():
    """The defect this rules out is the pattern crawling with the pointer: the
    same document pixel must get the same threshold however the window that
    contains it is placed."""
    coverage = np.full((8, 8), 0.4, dtype=np.float32)
    whole = stipple_mask(np.full((16, 16), 0.4, dtype=np.float32), 0, 0)
    for origin_y in (0, 3, 8):
        for origin_x in (0, 5, 8):
            window = stipple_mask(coverage, origin_x, origin_y)
            expected = whole[origin_y : origin_y + 8, origin_x : origin_x + 8]
            assert np.array_equal(window, expected)


def mirrored(width=None, height=None) -> PatternLattice:
    """The lookup mirror painting latches, untiled: folded across the centre
    line of each axis given an extent, left alone on the other."""
    symmetry = Symmetry(horizontal=width is not None, vertical=height is not None)
    return PatternLattice.of(symmetry, Size(width or 1, height or 1))


@pytest.mark.parametrize("fold", [(19, None), (None, 17), (19, 17), (20, 18)])
@pytest.mark.parametrize("origin", [(0, 0), (3, 5), (11, 9)])
def test_the_folded_stipple_matches_a_per_pixel_reference(origin, fold):
    rng = np.random.default_rng(11)
    coverage = rng.random((9, 8), dtype=np.float32)
    pattern = mirrored(*fold)
    assert pattern.separable
    assert np.array_equal(
        stipple_mask(coverage, *origin, pattern=pattern),
        slow_stipple(coverage, *origin, pattern),
    )


@pytest.mark.parametrize("origin", [(0, 0), (9, 4)])
def test_a_stipple_folded_about_a_moved_line_matches_a_per_pixel_reference(origin):
    """Lines at x = 2.5 and y = 1.5 on 20x12: every pixel past them folds
    negative, and is looked up modulo 8 like any other."""
    size = Size(20, 12)
    pattern = PatternLattice.of(Symmetry(True, True, axes=MirrorAxes(5, 3, size)), size)
    assert (pattern.columns(np.arange(size.w)) < 0).any(), "the premise"
    coverage = np.random.default_rng(12).random((8, 11), dtype=np.float32)
    assert np.array_equal(
        stipple_mask(coverage, *origin, pattern=pattern),
        slow_stipple(coverage, *origin, pattern),
    )


#: Lattices taking each of `stipple_mask`'s two paths: separable (an interval,
#: with and without a mirror) and two dimensional (a shift, with and without).
LATTICE_CASES = {
    "interval": Symmetry(tile_horizontal=True, interval_horizontal=12),
    "interval-mirrored": Symmetry(
        horizontal=True, vertical=True, tile_horizontal=True, interval_horizontal=12
    ),
    "shift": Symmetry(
        tile_horizontal=True,
        tile_vertical=True,
        interval_horizontal=16,
        interval_vertical=8,
        shift=5,
    ),
    "shift-mirrored": Symmetry(
        horizontal=True,
        tile_horizontal=True,
        tile_vertical=True,
        interval_horizontal=16,
        interval_vertical=8,
        shift=4,
    ),
}


# Control: the gather path indexing `[cx % 8, cy % 8]`, axes swapped, red for
# both shifted cases.
@pytest.mark.parametrize("case", sorted(LATTICE_CASES))
@pytest.mark.parametrize("origin", [(0, 0), (3, 5), (21, 13)])
def test_a_lattice_stipple_matches_a_per_pixel_reference(origin, case):
    pattern = PatternLattice.of(LATTICE_CASES[case], Size(40, 30))
    assert pattern.separable == case.startswith("interval")
    rng = np.random.default_rng(13)
    coverage = rng.random((11, 9), dtype=np.float32)
    assert np.array_equal(
        stipple_mask(coverage, *origin, pattern=pattern),
        slow_stipple(coverage, *origin, pattern),
    )


# Control: a band's gather taking the region's first rows instead of its own
# (`rows[: band.stop - band.start]`), red for both cases.
@pytest.mark.parametrize("case", ["shift", "shift-mirrored"])
def test_a_banded_lattice_stipple_matches_the_reference_across_band_edges(monkeypatch, case):
    """Bands of 3 rows over a 23-row region starting at row 5: neither the
    region's height nor the lattice's 8-row period is a whole number of
    bands, so every band starts at a different place in a lattice row."""
    monkeypatch.setattr(geometry_module, "PATTERN_BAND_ROWS", 3)
    assert len(geometry_module.pattern_bands(23)) == 8, "the premise: banded"
    pattern = PatternLattice.of(LATTICE_CASES[case], Size(40, 30))
    coverage = np.random.default_rng(14).random((23, 9), dtype=np.float32)
    assert np.array_equal(
        stipple_mask(coverage, 21, 5, pattern=pattern),
        slow_stipple(coverage, 21, 5, pattern),
    )


# Control: a band's origin advanced by its start row alone, not times `step`,
# red for both cases.
@pytest.mark.parametrize("case", ["shift", "shift-mirrored"])
def test_a_banded_lattice_stipple_keeps_each_samples_phase_at_a_step(monkeypatch, case):
    """The same banding with `step` 2: each band's first sample sits
    `step` document rows per region row below the origin."""
    monkeypatch.setattr(geometry_module, "PATTERN_BAND_ROWS", 3)
    pattern = PatternLattice.of(LATTICE_CASES[case], Size(40, 30))
    coverage = np.random.default_rng(15).random((23, 9), dtype=np.float32)
    assert np.array_equal(
        stipple_mask(coverage, 21, 5, pattern=pattern, step=2),
        slow_stipple(coverage, 21, 5, pattern, step=2),
    )


@pytest.mark.parametrize("size", [(21, 19), (20, 18)])
def test_a_folded_stipple_is_its_own_mirror_across_each_folded_axis(size):
    """What mirror painting needs from the dither: a uniform coverage over the
    whole image stipples into a pattern symmetric about each folded centre
    line. Unfolded, the Bayer phase differs across the axis and it is not."""
    height, width = size
    coverage = np.full((height, width), 0.4, dtype=np.float32)
    across_w = stipple_mask(coverage, 0, 0, pattern=mirrored(width=width))
    assert np.array_equal(across_w, np.flip(across_w, axis=1))
    across_h = stipple_mask(coverage, 0, 0, pattern=mirrored(height=height))
    assert np.array_equal(across_h, np.flip(across_h, axis=0))
    both = stipple_mask(coverage, 0, 0, pattern=mirrored(width, height))
    assert np.array_equal(both, np.flip(both, axis=(0, 1)))
    assert not np.array_equal(
        stipple_mask(coverage, 0, 0), np.flip(stipple_mask(coverage, 0, 0), axis=1)
    ), "the premise: unfolded, the pattern is not symmetric"


def test_folding_leaves_the_near_half_exactly_as_it_was():
    """The fold only rewrites the far half, so painting with no mirror twin
    on the near side dithers exactly as it always did."""
    coverage = np.full((18, 21), 0.55, dtype=np.float32)
    plain = stipple_mask(coverage, 0, 0)
    folded = stipple_mask(coverage, 0, 0, pattern=mirrored(21, 18))
    assert np.array_equal(folded[:9, :11], plain[:9, :11])


@pytest.mark.parametrize(
    "pattern",
    [mirrored(21, 18), PatternLattice.of(LATTICE_CASES["shift-mirrored"], Size(21, 18))],
    ids=["folded", "shifted"],
)
def test_a_folded_window_is_still_anchored_to_the_document(pattern):
    """Folded or not, a pixel's threshold depends on where it is, never on
    the window it was stippled through."""
    whole = stipple_mask(np.full((18, 21), 0.4, dtype=np.float32), 0, 0, pattern=pattern)
    for origin_y, origin_x in ((0, 0), (3, 7), (10, 13)):
        window = stipple_mask(
            np.full((8, 8), 0.4, dtype=np.float32),
            origin_x,
            origin_y,
            pattern=pattern,
        )
        assert np.array_equal(
            window, whole[origin_y : origin_y + 8, origin_x : origin_x + 8]
        )


# ----------------------------------------------------------------------
# composite_over
# ----------------------------------------------------------------------


def _random_rgba(shape, seed):
    rng = np.random.default_rng(seed)
    return rng.integers(0, 256, size=(*shape, 4), dtype=np.uint8)


@pytest.mark.parametrize("colour", [(255, 0, 0, 255), (12, 200, 90, 128), (0, 0, 0, 0)])
def test_compositing_matches_a_per_pixel_reference(colour):
    before = _random_rgba((11, 13), seed=3)
    rng = np.random.default_rng(11)
    coverage = rng.random((11, 13), dtype=np.float32)
    assert np.array_equal(
        composite_over(before, colour, coverage),
        slow_composite(before, colour, coverage),
    )


def test_zero_coverage_copies_the_input_verbatim():
    before = _random_rgba((6, 6), seed=5)
    coverage = np.zeros((6, 6), dtype=np.float32)
    assert np.array_equal(composite_over(before, (9, 9, 9, 255), coverage), before)


def test_full_coverage_of_an_opaque_colour_replaces():
    before = _random_rgba((6, 6), seed=6)
    coverage = np.ones((6, 6), dtype=np.float32)
    out = composite_over(before, (10, 20, 30, 255), coverage)
    solid = np.broadcast_to(np.array([10, 20, 30, 255], np.uint8), out.shape)
    assert np.array_equal(out, solid)


def test_a_soft_edge_produces_partial_alpha_over_transparency():
    """The other half of the discriminating pair: a ramp that was never applied
    leaves only 0 and 255 here."""
    before = np.zeros((17, 17, 4), dtype=np.uint8)
    coverage = dab_coverage(17, 30)
    out = composite_over(before, (255, 255, 255, 255), coverage)
    alpha = out[:, :, 3]
    assert alpha.max() == 255
    assert ((alpha > 0) & (alpha < 255)).any()


def test_compositing_does_not_darken_the_edge():
    """A halo at the rim is what a premultiply convention slipping looks like:
    the colour of a barely-covered pixel over white must stay near white, not
    trend to black."""
    before = np.full((17, 17, 4), 255, dtype=np.uint8)
    coverage = dab_coverage(17, 0)
    out = composite_over(before, (255, 0, 0, 255), coverage)
    corner = out[0, 0]  # outside the disc entirely, so untouched white
    assert coverage[0, 0] == 0.0
    assert tuple(corner) == (255, 255, 255, 255)
    faint = out[0, 8]  # the rim: the faintest pixel the dab does paint
    assert 0.0 < coverage[0, 8] < 0.2
    assert faint[0] == 255
    assert faint[1] > 200 and faint[2] > 200


def test_the_input_is_not_mutated():
    before = _random_rgba((5, 5), seed=8)
    original = before.copy()
    composite_over(before, (1, 2, 3, 200), np.ones((5, 5), dtype=np.float32))
    assert np.array_equal(before, original)


# ----------------------------------------------------------------------
# composite_blend
# ----------------------------------------------------------------------


def slow_composite_blend(before, colour, coverage, mode):
    """`slow_composite` with the W3C blend step, one pixel at a time.

    The blended colour is weighted by the backdrop's alpha before the plain
    source-over, built on `test_flatten.oracle_blend`, which shares no code
    with `core.blend`.
    """
    height, width = coverage.shape
    out = before.copy()
    for row in range(height):
        for col in range(width):
            fraction = float(coverage[row, col])
            if fraction <= 0.0:
                continue
            src_a = (colour[3] / 255.0) * fraction
            dst_a = before[row, col, 3] / 255.0
            out_a = src_a + dst_a * (1.0 - src_a)
            for channel in range(3):
                cs = colour[channel] / 255.0
                cb = before[row, col, channel] / 255.0
                mixed = (1.0 - dst_a) * cs + dst_a * oracle_blend(mode, cb, cs)
                if out_a <= 0.0:
                    value = 0.0
                else:
                    value = (mixed * src_a + cb * dst_a * (1.0 - src_a)) / out_a
                out[row, col, channel] = round(min(max(value, 0.0), 1.0) * 255.0)
            out[row, col, 3] = round(min(max(out_a, 0.0), 1.0) * 255.0)
    return out


#: Backdrop alpha x coverage, one row each: transparent, partial and opaque
#: backdrops under no, partial and full coverage.
BLEND_ROWS = [
    (alpha, fraction)
    for alpha in (0, 97, 255)
    for fraction in (0.0, 0.43, 1.0)
]


def _blend_fixture(seed):
    """Random backdrop RGB, every BLEND_ROWS case, plus the 0 and 255 channel
    values dodge and burn special-case."""
    rng = np.random.default_rng(seed)
    width = 40
    before = rng.integers(0, 256, size=(len(BLEND_ROWS), width, 4), dtype=np.uint8)
    before[:, :2, :3] = 0
    before[:, 2:4, :3] = 255
    coverage = np.zeros((len(BLEND_ROWS), width), dtype=np.float32)
    for row, (alpha, fraction) in enumerate(BLEND_ROWS):
        before[row, :, 3] = alpha
        coverage[row] = fraction
    return before, coverage


@pytest.mark.parametrize("mode", list(BlendMode), ids=lambda m: m.value)
@pytest.mark.parametrize(
    "colour", [(255, 0, 128, 255), (40, 200, 255, 140), (0, 255, 64, 255)]
)
def test_blend_compositing_matches_a_per_pixel_reference(mode, colour):
    """Within one step: the vectorised path is float32 and the reference
    float64, and a value landing on a rounding boundary can go either way.
    The same allowance the truecolour display takes against its reference."""
    before, coverage = _blend_fixture(seed=17)
    got = composite_blend(before, colour, coverage, mode).astype(np.int16)
    want = slow_composite_blend(before, colour, coverage, mode).astype(np.int16)
    assert np.abs(got - want).max() <= 1
    # Coverage 0 is copied verbatim, never round-tripped.
    untouched = coverage == 0.0
    assert np.array_equal(got[untouched], before[untouched].astype(np.int16))


def test_normal_blend_is_composite_over_byte_for_byte():
    before = _random_rgba((11, 13), seed=3)
    coverage = np.random.default_rng(11).random((11, 13), dtype=np.float32)
    colour = (12, 200, 90, 128)
    assert np.array_equal(
        composite_blend(before, colour, coverage, BlendMode.NORMAL),
        composite_over(before, colour, coverage),
    )


def test_blend_reads_the_backdrop_as_cb_and_the_colour_as_cs(monkeypatch):
    """Overlay is Hard Light with the arguments swapped, so a swap inside
    `composite_blend` turns one into the other. The reference catches it."""
    before, coverage = _blend_fixture(seed=5)
    colour = (40, 200, 230, 255)
    want = slow_composite_blend(before, colour, coverage, BlendMode.OVERLAY)
    got = composite_blend(before, colour, coverage, BlendMode.OVERLAY)
    assert np.abs(got.astype(np.int16) - want).max() <= 1

    real = stamp_module.blend_separable
    monkeypatch.setattr(
        stamp_module, "blend_separable", lambda mode, cb, cs: real(mode, cs, cb)
    )
    swapped = composite_blend(before, colour, coverage, BlendMode.OVERLAY)
    assert np.abs(swapped.astype(np.int16) - want).max() > 1


def test_blend_input_is_not_mutated():
    before = _random_rgba((5, 5), seed=9)
    kept = before.copy()
    composite_blend(before, (9, 90, 200, 255), np.ones((5, 5), np.float32), BlendMode.MULTIPLY)
    assert np.array_equal(before, kept)


# ----------------------------------------------------------------------
# composite_erase
# ----------------------------------------------------------------------


def slow_erase(before: np.ndarray, coverage: np.ndarray) -> np.ndarray:
    height, width = coverage.shape
    out = before.copy()
    for row in range(height):
        for col in range(width):
            fraction = float(coverage[row, col])
            if fraction <= 0.0:
                continue
            dst_a = before[row, col, 3] / 255.0
            out_a = dst_a * (1.0 - fraction)
            out[row, col, 3] = round(min(max(out_a, 0.0), 1.0) * 255.0)
    return out


def test_erasing_matches_a_per_pixel_reference():
    before = _random_rgba((11, 13), seed=21)
    rng = np.random.default_rng(23)
    coverage = rng.random((11, 13), dtype=np.float32)
    assert np.array_equal(composite_erase(before, coverage), slow_erase(before, coverage))


def test_zero_coverage_erase_copies_the_input_verbatim():
    before = _random_rgba((6, 6), seed=24)
    coverage = np.zeros((6, 6), dtype=np.float32)
    assert np.array_equal(composite_erase(before, coverage), before)


def test_full_coverage_erase_zeroes_alpha_and_leaves_rgb():
    """The positive control `composite_over(before, (0, 0, 0, 0), coverage)`
    cannot pass: a colour whose alpha is zero is a no-op on *alpha* through
    source-over, since `src_a` is zero everywhere and `out_a == dst_a` on
    every pixel. Only `composite_erase`'s own destination-out arithmetic
    actually zeroes it."""
    before = _random_rgba((6, 6), seed=25)
    # Alpha 255 everywhere, so `composite_over`'s own RGB-zeroing at
    # `out_a <= 0.0` (a pixel already fully transparent) cannot mask the
    # comparison: only `composite_erase` moves this alpha channel at all.
    before[:, :, 3] = 255
    coverage = np.ones((6, 6), dtype=np.float32)
    out = composite_erase(before, coverage)
    assert np.array_equal(out[:, :, :3], before[:, :, :3])
    assert np.all(out[:, :, 3] == 0)
    no_op_alpha = composite_over(before, (0, 0, 0, 0), coverage)[:, :, 3]
    assert np.array_equal(no_op_alpha, before[:, :, 3])
    assert not np.array_equal(out[:, :, 3], no_op_alpha)


def test_partial_coverage_erase_scales_alpha_and_leaves_rgb():
    before = np.full((5, 5, 4), 255, dtype=np.uint8)
    coverage = np.full((5, 5), 0.5, dtype=np.float32)
    out = composite_erase(before, coverage)
    assert np.array_equal(out[:, :, :3], before[:, :, :3])
    assert np.all(out[:, :, 3] == 128)


def test_erase_input_is_not_mutated():
    before = _random_rgba((5, 5), seed=26)
    original = before.copy()
    composite_erase(before, np.ones((5, 5), dtype=np.float32))
    assert np.array_equal(before, original)


# ----------------------------------------------------------------------
# composite_overwrite
# ----------------------------------------------------------------------


def slow_overwrite(before: np.ndarray, colour, coverage: np.ndarray) -> np.ndarray:
    """The premultiplied lerp from each pixel toward `colour`, one pixel at a
    time in float64. Full coverage is the colour verbatim, alpha included, and
    a pixel the lerp leaves fully transparent keeps its old bytes."""
    height, width = coverage.shape
    out = before.copy()
    for row in range(height):
        for col in range(width):
            t = float(coverage[row, col])
            if t <= 0.0:
                continue
            if t >= 1.0:
                out[row, col] = colour
                continue
            src_a = (colour[3] / 255.0) * t
            dst_a = (before[row, col, 3] / 255.0) * (1.0 - t)
            out_a = src_a + dst_a
            if out_a <= 0.0:
                continue
            for channel in range(3):
                cs = colour[channel] / 255.0
                cb = before[row, col, channel] / 255.0
                value = (cs * src_a + cb * dst_a) / out_a
                out[row, col, channel] = round(min(max(value, 0.0), 1.0) * 255.0)
            out[row, col, 3] = round(min(max(out_a, 0.0), 1.0) * 255.0)
    return out


#: Backdrop alpha x coverage step `k`, one row each: the coverages are the
#: `k / 255` values a stroke's uint8 buffer holds, ends and near-ends included.
OVERWRITE_ROWS = [
    (alpha, step) for alpha in (0, 1, 128, 255) for step in (0, 1, 128, 254, 255)
]


def _overwrite_fixture(seed):
    rng = np.random.default_rng(seed)
    before = rng.integers(0, 256, size=(len(OVERWRITE_ROWS), 24, 4), dtype=np.uint8)
    coverage = np.zeros((len(OVERWRITE_ROWS), 24), dtype=np.float32)
    for row, (alpha, step) in enumerate(OVERWRITE_ROWS):
        before[row, :, 3] = alpha
        coverage[row] = np.float32(step) / np.float32(255.0)
    return before, coverage


@pytest.mark.parametrize("colour_alpha", [0, 1, 128, 255])
def test_overwrite_matches_a_per_pixel_premultiplied_lerp(colour_alpha):
    """Within one step: the vectorised path is float32 and the reference
    float64, and a value landing on a rounding boundary can go either way.

    A straight-alpha lerp in place of the premultiplied one fails this at
    every colour alpha, which is checked by doing it."""
    before, coverage = _overwrite_fixture(seed=31)
    colour = (40, 210, 90, colour_alpha)
    got = composite_overwrite(before, colour, coverage).astype(np.int16)
    want = slow_overwrite(before, colour, coverage).astype(np.int16)
    assert np.abs(got - want).max() <= 1


def _every_step_fixture(seed):
    """One row per coverage step `k / 255`, k = 0..255, over random RGB, with
    transparent, opaque and random-alpha columns."""
    rng = np.random.default_rng(seed)
    before = rng.integers(0, 256, size=(256, 20, 4), dtype=np.uint8)
    before[:, :4, 3] = 0
    before[:, 4:8, 3] = 255
    steps = np.arange(256, dtype=np.float32) / np.float32(255.0)
    coverage = np.repeat(steps[:, None], 20, axis=1)
    return before, coverage


def test_an_opaque_overwrite_is_composite_over_byte_for_byte():
    before, coverage = _every_step_fixture(seed=41)
    colour = (40, 210, 90, 255)
    assert np.array_equal(
        composite_overwrite(before, colour, coverage),
        composite_over(before, colour, coverage),
    )


def test_a_clear_overwrite_at_partial_coverage_is_composite_erase_byte_for_byte():
    """RGB kept and alpha scaled by `1 - coverage`, over every step strictly
    between 0 and 255. Not at 255, where Overwrite writes the colour itself."""
    before, coverage = _every_step_fixture(seed=43)
    colour = (40, 210, 90, 0)
    partial = slice(1, 255)
    got = composite_overwrite(before, colour, coverage)[partial]
    assert np.array_equal(got, composite_erase(before, coverage)[partial])


@pytest.mark.parametrize("alpha", [0, 128, 255])
def test_full_overwrite_is_the_colour_verbatim_and_none_is_the_input(alpha):
    before, coverage = _every_step_fixture(seed=47)
    colour = (40, 210, 90, alpha)
    out = composite_overwrite(before, colour, coverage)
    assert (out[255] == colour).all()
    assert np.array_equal(out[0], before[0])


def test_overwrite_input_is_not_mutated():
    before = _random_rgba((5, 5), seed=48)
    original = before.copy()
    composite_overwrite(before, (1, 2, 3, 0), np.full((5, 5), 0.5, dtype=np.float32))
    assert np.array_equal(before, original)


# ----------------------------------------------------------------------
# clip_coverage
# ----------------------------------------------------------------------


def test_clip_coverage_hands_back_the_array_with_no_selection():
    coverage = dab_coverage(7, 50)
    assert clip_coverage(coverage, None, Rect(0, 0, 7, 7)) is coverage


def test_clip_coverage_zeroes_what_the_selection_excludes():
    mask = np.zeros((10, 10), dtype=bool)
    mask[0:5, :] = True
    selection = Selection(bounds=Rect(0, 0, 10, 10), packed=pack_mask(mask))
    coverage = np.ones((10, 10), dtype=np.float32)
    clipped = clip_coverage(coverage, selection, Rect(0, 0, 10, 10))
    assert clipped is not None
    assert np.all(clipped[0:5, :] == 1.0)
    assert np.all(clipped[5:, :] == 0.0)


def test_clip_coverage_returns_none_when_nothing_is_left():
    mask = np.zeros((10, 10), dtype=bool)
    mask[8:, 8:] = True
    selection = Selection(bounds=Rect(0, 0, 10, 10), packed=pack_mask(mask))
    coverage = np.zeros((10, 10), dtype=np.float32)
    coverage[0:3, 0:3] = 1.0
    assert clip_coverage(coverage, selection, Rect(0, 0, 10, 10)) is None


def test_clip_coverage_keeps_partial_values_rather_than_flattening_them():
    """The reason this is not `clip_window` with a cast: a soft dab that
    survives a selection must still be soft."""
    mask = np.ones((7, 7), dtype=bool)
    selection = Selection(bounds=Rect(0, 0, 7, 7), packed=pack_mask(mask))
    coverage = dab_coverage(7, 0)
    clipped = clip_coverage(coverage, selection, Rect(0, 0, 7, 7))
    assert clipped is not None
    assert ((clipped > 0.0) & (clipped < 1.0)).any()


def test_clip_coverage_scales_a_stroke_by_a_feathered_selections_coverage():
    """What makes Brush, Eraser, Spray and Text feather with no change of their
    own: a unit stroke comes back as the selection's coverage over 255, not as
    its 50% mask."""
    coverage = np.array(
        [[40, 90, 128], [200, 255, 255], [127, 60, 10]], dtype=np.uint8
    )
    selection = Selection.from_coverage(Rect(2, 1, 3, 3), coverage)
    stroke = np.ones((5, 6), dtype=np.float32)
    clipped = clip_coverage(stroke, selection, Rect(0, 0, 6, 5))
    assert clipped is not None
    expected = np.zeros((5, 6), dtype=np.float32)
    expected[1:4, 2:5] = coverage.astype(np.float32) / np.float32(255.0)
    assert np.array_equal(clipped, expected)


# ----------------------------------------------------------------------
# blend_through
#
# Fixture rule: every fully transparent pixel carries non-zero RGB, or a
# straight-alpha lerp that mixes it in passes unseen.
# ----------------------------------------------------------------------


def slow_blend_through(original, candidate, coverage):
    """The premultiplied lerp from its definition, one pixel at a time."""
    height, width = coverage.shape
    out = original.copy()
    for row in range(height):
        for col in range(width):
            level = int(coverage[row, col])
            if level == 0:
                continue
            if level == 255:
                out[row, col] = candidate[row, col]
                continue
            t = level / 255.0
            dst_a = original[row, col, 3] / 255.0
            src_a = candidate[row, col, 3] / 255.0
            out_a = src_a * t + dst_a * (1.0 - t)
            if out_a == 0.0:
                continue
            for channel in range(3):
                premultiplied = (candidate[row, col, channel] / 255.0) * src_a * t + (
                    original[row, col, channel] / 255.0
                ) * dst_a * (1.0 - t)
                value = premultiplied / out_a if out_a > 0.0 else 0.0
                out[row, col, channel] = round(min(max(value, 0.0), 1.0) * 255.0)
            out[row, col, 3] = round(min(max(out_a, 0.0), 1.0) * 255.0)
    return out


def _transparent_with_colour(shape) -> np.ndarray:
    pixels = np.zeros((*shape, 4), dtype=np.uint8)
    pixels[:, :, :3] = (17, 23, 29)
    return pixels


def test_blend_through_matches_a_per_pixel_reference():
    """Within one unit: the float32 arithmetic `composite_over` also uses lands
    on the other side of a rounding half from float64 about once in 10^4."""
    original = _random_rgba((11, 13), seed=21)
    candidate = _random_rgba((11, 13), seed=22)
    original[::3, ::2, 3] = 0
    candidate[1::3, ::2, 3] = 0
    coverage = np.random.default_rng(23).integers(0, 256, (11, 13), dtype=np.uint8)
    coverage[0, :4] = (0, 1, 254, 255)
    got = blend_through(original, candidate, coverage)
    want = slow_blend_through(original, candidate, coverage)
    assert np.abs(got.astype(int) - want.astype(int)).max() <= 1


def test_blend_through_at_zero_coverage_returns_the_input_byte_for_byte():
    """Including the RGB under alpha 0, which the arithmetic would zero."""
    original = _random_rgba((6, 7), seed=31)
    original[:, :3, 3] = 0
    original[:, :3, :3] = (17, 23, 29)
    candidate = _random_rgba((6, 7), seed=32)
    coverage = np.zeros((6, 7), dtype=np.uint8)
    assert np.array_equal(blend_through(original, candidate, coverage), original)


def test_blend_through_of_an_unchanged_transparent_pixel_is_a_no_op():
    """At every partial coverage, a transparent pixel the edit left alone keeps
    its hidden RGB. Revert: zero `out_rgb` where the blended alpha is 0."""
    original = np.zeros((1, 256, 4), dtype=np.uint8)
    original[:, :, :3] = (200, 100, 50)
    coverage = np.arange(256, dtype=np.uint8)[None, :]
    assert np.array_equal(blend_through(original, original.copy(), coverage), original)


def test_blend_through_at_full_coverage_is_the_candidate_exactly():
    original = _random_rgba((6, 7), seed=33)
    candidate = _random_rgba((6, 7), seed=34)
    candidate[:, :2, 3] = 0
    coverage = np.full((6, 7), 255, dtype=np.uint8)
    assert np.array_equal(blend_through(original, candidate, coverage), candidate)


def test_blend_through_over_transparency_keeps_the_candidates_colour():
    """An opaque edit at 50% over an alpha-0 pixel carrying real RGB shows the
    edit's colour at half alpha, not a mix with the colour nobody could see,
    and lands on exactly what a brush of that colour composites."""
    colour = (200, 40, 90, 255)
    original = _transparent_with_colour((3, 4))
    candidate = np.empty_like(original)
    candidate[:] = colour
    coverage = np.full((3, 4), 128, dtype=np.uint8)
    blended = blend_through(original, candidate, coverage)
    assert (blended[:, :, :3] == colour[:3]).all()
    assert (blended[:, :, 3] == 128).all()
    brush = composite_over(original, colour, coverage.astype(np.float32) / np.float32(255.0))
    assert np.array_equal(blended, brush)


@pytest.mark.parametrize("colour", [(255, 0, 0, 255), (12, 200, 90, 255)])
def test_an_opaque_candidate_blends_exactly_as_a_brush_composites(colour):
    """The Pencil and a full-hardness Brush must agree through a feather, so
    for an opaque candidate the bytes match `composite_over` everywhere."""
    original = _random_rgba((11, 13), seed=41)
    original[::2, ::3, 3] = 0
    candidate = np.empty_like(original)
    candidate[:] = colour
    coverage = np.random.default_rng(42).integers(0, 256, (11, 13), dtype=np.uint8)
    brush = composite_over(original, colour, coverage.astype(np.float32) / np.float32(255.0))
    assert np.array_equal(blend_through(original, candidate, coverage), brush)


def _full_array_blend_through(original, candidate, coverage):
    """`blend_through` as it was before it gathered the partial pixels: the
    same float32 arithmetic run over every pixel of the window."""
    out = original.copy()
    t = coverage.astype(np.float32) / np.float32(255.0)
    src_rgb = candidate[:, :, :3].astype(np.float32) / 255.0
    src_a = (candidate[:, :, 3].astype(np.float32) / 255.0) * t
    dst_rgb = original[:, :, :3].astype(np.float32) / 255.0
    dst_a = original[:, :, 3].astype(np.float32) / 255.0
    inv = 1.0 - t
    out_a = src_a + dst_a * inv
    safe_a = np.where(out_a > 0.0, out_a, 1.0)
    numerator = src_rgb * src_a[:, :, None] + dst_rgb * (dst_a * inv)[:, :, None]
    out_rgb = numerator / safe_a[:, :, None]
    touched = (coverage > 0) & (out_a > 0.0)
    rgb8 = np.rint(np.clip(out_rgb, 0.0, 1.0) * 255.0).astype(np.uint8)
    a8 = np.rint(np.clip(out_a, 0.0, 1.0) * 255.0).astype(np.uint8)
    out[:, :, :3][touched] = rgb8[touched]
    out[:, :, 3][touched] = a8[touched]
    full = coverage == 255
    out[full] = candidate[full]
    return out


def test_blend_through_is_byte_identical_to_the_full_array_formula():
    """Blending only the partial pixels changes no byte anywhere. Bands of
    opaque, transparent (hidden RGB, some unchanged) and mixed alpha, each
    crossed by coverage 0, 255 and partial levels."""
    rng = np.random.default_rng(51)
    shape = (48, 60)
    original = _random_rgba(shape, seed=52)
    candidate = _random_rgba(shape, seed=53)
    original[:16, :, 3] = 255
    candidate[:16, :, 3] = 255
    original[16:32, :, 3] = 0
    candidate[16:32, :, 3] = 0
    original[16:32, :, :3] |= 1
    candidate[16:32, :, :3] |= 1
    candidate[16:32, :20] = original[16:32, :20]
    original[32:, ::3, 3] = 0
    original[32:, ::3, :3] |= 1
    candidate[32:, 1::4, 3] = 0
    candidate[32:, 1::4, :3] |= 1
    coverage = rng.integers(1, 255, shape, dtype=np.uint8)
    coverage[rng.random(shape) < 0.3] = 0
    coverage[rng.random(shape) < 0.3] = 255
    for level in (0, 255):
        assert (coverage == level).sum() > 100
    got = blend_through(original, candidate, coverage)
    want = _full_array_blend_through(original, candidate, coverage)
    assert got.dtype == want.dtype and got.shape == want.shape
    assert np.array_equal(got, want)


def test_blend_through_refuses_a_fractional_coverage():
    """A 0..1 float would read as almost no coverage at all."""
    pixels = _random_rgba((2, 2), seed=1)
    with pytest.raises(TypeError, match="uint8"):
        blend_through(pixels, pixels, np.ones((2, 2), dtype=np.float32))


# ----------------------------------------------------------------------
# blend_in_place
# ----------------------------------------------------------------------


def test_blend_in_place_writes_the_blend_and_returns_what_it_moved():
    """Semi-transparent over semi-transparent, where swapping the operands
    lands tens of units away. Columns: partial, zero, a faint tail too weak to
    move a byte, and a candidate equal to the region."""
    region = np.empty((2, 4, 4), dtype=np.uint8)
    region[:] = (100, 150, 200, 128)
    candidate = np.empty_like(region)
    candidate[:] = (20, 220, 60, 64)
    candidate[:, 3] = region[:, 3]
    coverage = np.empty((2, 4), dtype=np.uint8)
    coverage[:] = (64, 0, 1, 200)
    before = region.copy()
    want = slow_blend_through(before, candidate, coverage)

    written = blend_in_place(region, candidate, coverage)

    assert np.abs(region.astype(int) - want.astype(int)).max() <= 1
    assert written is not None
    changed, original = written
    assert np.array_equal(changed, (want != before).any(axis=2))
    assert changed[:, 0].all() and not changed[:, 1:].any()
    assert np.array_equal(original, before[changed])
    assert np.array_equal(region[~changed], before[~changed])


def test_blend_in_place_that_moves_nothing_returns_none_and_writes_nothing():
    region = _random_rgba((3, 5), seed=61)
    coverage = np.random.default_rng(62).integers(0, 256, (3, 5), dtype=np.uint8)
    before = region.copy()
    assert blend_in_place(region, region.copy(), coverage) is None
    assert np.array_equal(region, before)


@pytest.mark.parametrize("step", [2, 3, 8])
def test_a_stepped_stipple_is_the_stride_of_the_full_one(step):
    coverage = np.random.default_rng(43).random((41, 53)).astype(np.float32)
    assert np.array_equal(
        stipple_mask(coverage[::step, ::step], 3, 5, step=step),
        stipple_mask(coverage, 3, 5)[::step, ::step],
    )


def _mixed_backdrop(seed: int) -> np.ndarray:
    """Opaque, partial and alpha-0 rows, the alpha-0 ones with nonzero RGB."""
    before = _random_rgba((6, 7), seed=seed)
    before[0, :, 3] = 255
    before[1, :, 3] = 0
    before[1, :, :3] = 200
    return before


@pytest.mark.parametrize("mode", list(BlendMode))
@pytest.mark.parametrize("alpha", [1, 128, 255])
def test_a_uniform_source_composites_as_composite_blend_at_full_coverage(mode, alpha):
    before = _mixed_backdrop(seed=282)
    colour = (200, 30, 90, alpha)
    source = np.empty_like(before)
    source[...] = colour
    full = np.ones(before.shape[:2], dtype=np.float32)
    assert np.array_equal(
        composite_source(before, source, mode), composite_blend(before, colour, full, mode)
    )


@pytest.mark.parametrize("mode", [BlendMode.NORMAL, BlendMode.MULTIPLY])
def test_a_clear_source_pixel_leaves_the_backdrop_verbatim(mode):
    before = _mixed_backdrop(seed=283)
    source = _random_rgba(before.shape[:2], seed=284)
    source[:, :3, 3] = 0
    out = composite_source(before, source, mode)
    assert np.array_equal(out[:, :3], before[:, :3])
    assert not np.array_equal(out[:, 3:], before[:, 3:])
