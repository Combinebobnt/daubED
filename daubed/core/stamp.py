"""Dab kernels, ordered stipple and straight-alpha compositing for a brush.

The pixel pipeline a soft-edged tool needs, kept out of `tools/` for the same
reason the rest of `core/` is: it is testable headless, and the three questions
here are answerable without knowing that a tool or a widget exists: what shape
a dab is, how a coverage fraction becomes indexed pixels, and how a covered
pixel blends.

**A dab is coverage, not pixels.** `dab_coverage` returns a float array in 0..1;
what that becomes depends on the document. A truecolour one blends through
`composite_over` (or `composite_blend`, for a brush set to a blend mode, which
weights the blended colour by the backdrop's alpha as a blended layer does, so
a stroke equals the same stroke on an empty layer in that mode), an indexed
one thresholds through `stipple_mask` and writes a palette index.
Neither invents a colour, which is what lets soft painting exist at all on a
document whose indices are authoritative. Erasing a truecolour
document takes alpha away instead, through `composite_erase`, which is
destination-out rather than source-over and so has no colour to invent either.
A brush set to Overwrite goes through `composite_overwrite`, which moves the
pixel toward the colour as-is, alpha included, so a clear colour erases.
A source carrying its own colour and alpha per pixel (a gradient's ramp)
composites at full coverage through `composite_source`, which skips every
pixel whose source alpha is 0. A hard-edged edit under a feathered selection
goes through `blend_through`, which lerps from the old pixel to the edited one
by the selection's coverage.

**The stipple matrix is anchored to the document, never to the dab.** A
dab-anchored matrix re-phases wherever the pointer happens to be, so the
pattern crawls under the cursor and two overlapping dabs disagree about the
same pixel. Anchoring to document coordinates makes a repeated stroke
reproduce itself exactly.

**Hardness 100 is the boolean mask, exactly, with anti-aliasing off.** For
each tip and side, `dab_coverage(side, 100, tip=tip)` is `dab_mask(side, tip)`
as floats (the odd Round one being `stroke.disc_mask(side // 2)`), so for an
opaque colour a caller that
short-circuits the whole coverage path at 100 and one that runs it produce the
same pixels. That is what makes "the brush at full hardness equals a hard stroke"
a cross-check rather than a claim. Asking for
`antialias=True` is asking for the opposite: a rim that carries a fraction
whatever the hardness, so the short-circuit is not available there and the
caller must not take it. Nor is it for a colour with alpha below 255, which
`composite_over` blends at coverage 1.0 where the disc write would overwrite.

**A dab is measured by its side, the pixels it spans, so even widths exist.**
An odd side `2r + 1` centres on a pixel and is the dab every stroke painted
when only radii existed, computed by the same instructions, since a
mathematically equal rewrite of a scale factor can move a coverage value's
last bit. An even side centres on the corner between its four middle pixels,
so its offsets from the centre are half-integers: in doubled offsets
`u = 2 * col - (side - 1)` they are odd integers and each tip is still an
integer comparison. Round keeps `u^2 + v^2 <= (side - 1)^2 + ((side - 1) mod
2)`, the circle through the centres of the edge-middle pixels: on an odd side
that is `dx^2 + dy^2 <= r^2`, and on an even one the `+ 1` is what lets the
edge-middle pair in (without it a side-2 Round is empty and every even Round is
two pixels narrow). Full round is `u^2 + v^2 <= side^2 - 1`, Square the whole
box. Every mask is symmetric under both flips about the box centre, so a
mirrored dab of either parity needs no flip of its own. Below side 3 every tip
is the same solid block with no edge to fade, so without anti-aliasing
hardness changes nothing there.

**An anti-aliased dab is as wide as the hard one, so its box is two pixels
wider.** The rim window sits at `aa_radius(side) = side / 2`, half the width
the user set, so a stroke's coverage summed across it comes to the size at
every side from 2 up (an odd side 2r + 1 measured 2r wide while the window
sat at `(side - 1) / 2`). The window reaches zero at `side / 2 + 0.5`, which
is the centre of the next pixel out, so the kernel's box is `aa_box_side(side)
= side + 2`: the same parity as the side, so the same centre and anchor, and
every subsample outside it still sits where the window is zero. Size 2 has a
rim now for the same reason: a radius-1 disc on the corner between four pixels
covers its outer ring by fractions, where the old `(side - 1) / 2` window
would have been a uniform faint 2x2. Size 1 has one too, a soft dot, but at
`side / 2` its stroke would sum to 0.82 across, since dabs in a stroke combine
by max and a disc that small covers its own pixel only partly; its window
sits at 0.59 instead, which sums to a pixel and reaches zero at 1.09, still
inside the 3x3 box. The hardness falloff keeps its own radius,
`falloff_radius(side) = (side - 1) / 2`, whose ramp already ends at
`side / 2 + 0.5`; only the rim moved.

**An anti-aliased dab can also sit between pixels**, for a Brush placing dabs
at real-valued centres. `dab_coverage_phases` caches the kernel at every
eighth of a pixel of offset on each axis, on a box one pixel wider and taller
than the anti-aliased one, and `phase_kernel` blends the four nearest bilinearly, which
stays within about one 8-bit step of a kernel supersampled at the exact
centre. An eighth is exactly one of the `_AA_SUBSAMPLES` subsamples, so every
phase is a re-binning of one supersampled grid rather than a fresh one, and
the four whole-pixel phases are pinned to `dab_coverage` itself, so a dab
landing on a whole pixel paints today's kernel byte for byte.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np

from daubed.core.blend import blend_separable
from daubed.core.geometry import SUBPIXEL, PatternLattice, pattern_bands
from daubed.core.layer import BlendMode

#: The ordered 8x8 Bayer matrix, 0..63. Ordered rather than error-diffused
#: because a dither that depends on its neighbours cannot be evaluated per dab:
#: the same pixel would take a different value depending on which dab reached
#: it first, and a stroke drawn twice would not repeat.
BAYER_8 = np.array(
    [
        [0, 32, 8, 40, 2, 34, 10, 42],
        [48, 16, 56, 24, 50, 18, 58, 26],
        [12, 44, 4, 36, 14, 46, 6, 38],
        [60, 28, 52, 20, 62, 30, 54, 22],
        [3, 35, 11, 43, 1, 33, 9, 41],
        [51, 19, 59, 27, 49, 17, 57, 25],
        [15, 47, 7, 39, 13, 45, 5, 37],
        [63, 31, 55, 23, 61, 29, 53, 21],
    ],
    dtype=np.float32,
)

#: Bayer cell centres in 0..1. Centred rather than starting at zero so that the
#: fraction of a large area that paints tracks the coverage it was asked for.
_BAYER_THRESHOLD = (BAYER_8 + 0.5) / 64.0


#: Subsamples per axis when anti-aliasing a dab, so 64 per pixel. High enough
#: that the rim reads smooth at every size the brush offers and cheap enough
#: to pay once per cache key: at side 65 it is one 520x520 float array, and
#: at a line's largest Dot cap (side 260) about 17 MB of temporaries.
_AA_SUBSAMPLES = 8

#: The disc every stroke tool stamped before tips existed, `dx^2 + dy^2 <= r^2`
#: on an odd side: a plus at side 3. The default.
TIP_ROUND = "round"

#: The fuller circle, `dx^2 + dy^2 <= r^2 + r` on an odd side: a 5x5 circle at
#: side 5, and the whole 3x3 box at side 3.
TIP_FULL_ROUND = "full-round"

#: The whole `side x side` box.
TIP_SQUARE = "square"

TIP_SHAPES = (TIP_ROUND, TIP_FULL_ROUND, TIP_SQUARE)


def _check_tip(tip) -> None:
    if tip not in TIP_SHAPES:
        raise ValueError(f"unknown brush tip {tip!r}")


@lru_cache(maxsize=None)
def dab_mask(side: int, tip: str) -> np.ndarray:
    """A `(side, side)` boolean mask of `tip`'s shape, True where a dab paints.

    Integer arithmetic only, so a lattice point lying exactly on the Full round
    boundary (`dx^2 + dy^2 == r^2 + r`, at sides 3, 9 and 17) is kept rather
    than left to a float comparison. An odd side runs the code it always ran,
    by `r = side // 2`; an even one compares doubled offsets, which are odd
    integers (the module docstring has the two formulas). Side 1 is the single
    True for every tip, side 2 the whole 2x2 block, and a side below 1 is 1.

    Cached, because a stroke asks for the same mask hundreds of times, and
    frozen, because the cache hands the same array to every caller: a mutation
    would change the brush shape for the rest of the session and read as a
    drawing bug.
    """
    _check_tip(tip)
    side = max(1, int(side))
    if side % 2:
        radius = side // 2
        if radius <= 0:
            mask = np.ones((1, 1), dtype=bool)
        elif tip == TIP_SQUARE:
            mask = np.ones((2 * radius + 1, 2 * radius + 1), dtype=bool)
        else:
            span = np.arange(-radius, radius + 1)
            dy, dx = np.meshgrid(span, span, indexing="ij")
            limit = radius * radius + (radius if tip == TIP_FULL_ROUND else 0)
            mask = (dx * dx + dy * dy) <= limit
    elif tip == TIP_SQUARE:
        mask = np.ones((side, side), dtype=bool)
    else:
        span = 2 * np.arange(side) - (side - 1)
        v, u = np.meshgrid(span, span, indexing="ij")
        if tip == TIP_FULL_ROUND:
            limit = side * side - 1
        else:
            limit = (side - 1) * (side - 1) + 1
        mask = (u * u + v * v) <= limit
    mask.flags.writeable = False
    return mask


def _distance(dx: np.ndarray, dy: np.ndarray, side: int, tip: str) -> np.ndarray:
    """Each pixel's distance from the centre under `tip`'s metric, scaled so
    the tip's own edge sits at the falloff radius (`side // 2` odd,
    `(side - 1) / 2` even) and hardness means the same fraction of it for
    every tip."""
    if tip == TIP_SQUARE:
        return np.maximum(np.abs(dx), np.abs(dy))
    distance = np.sqrt(dx * dx + dy * dy)
    # Each factor a Python float, so the float32 array stays float32: an
    # np.float64 scalar would promote it and move values sitting exactly on
    # `inner`.
    if side % 2:
        if tip == TIP_FULL_ROUND:
            radius = side // 2
            distance = distance * (radius / (radius * radius + radius) ** 0.5)
    elif tip == TIP_FULL_ROUND:
        distance = distance * ((side - 1) / (side * side - 1) ** 0.5)
    else:
        distance = distance * ((side - 1) / ((side - 1) * (side - 1) + 1) ** 0.5)
    return distance


def _falloff(distance: np.ndarray, radius: int, inner: float) -> np.ndarray:
    """The radial hardness ramp alone, with no cutoff at the rim.

    Separated out because anti-aliasing replaces the hard cutoff with a
    one-pixel rim window rather than dropping it, so the two paths need the
    same ramp but different edges.
    """
    if inner >= radius:
        return np.ones_like(distance)
    # The ramp reaches zero one pixel *past* the rim, not at it. Ending it at
    # `d == radius` is the obvious reading and is wrong twice over: the
    # outermost ring of the disc would then be empty at every hardness below
    # 100, so the radius the user set would not be the radius that paints, and
    # hardness would jump discontinuously in extent between 99 and 100. It also
    # leaves too thin a band for any pixel to land in near the top of the
    # range. Measured, hardness 99 at radius 4 or 6 produces no partial
    # coverage at all, which would make a soft dab there indistinguishable
    # from a hard one.
    edge = radius + 1.0
    ramp = np.clip((edge - distance) / (edge - inner), 0.0, 1.0)
    # Smoothstep rather than a linear ramp: zero slope at both ends, so the
    # shoulder where the core meets the ramp and the toe at the rim both
    # soften, and the rim ring comes out fainter at low hardness than the
    # linear ramp left it. Clip first, since an unclipped `t > 1` makes
    # `3t^2 - 2t^3` turn back down and the falloff would ring.
    ramp = ramp * ramp * (3.0 - 2.0 * ramp)
    ramp[distance <= inner] = 1.0
    return ramp


@lru_cache(maxsize=128)
def dab_coverage(
    side: int, hardness: int, antialias: bool = False, tip: str = TIP_ROUND
) -> np.ndarray:
    """A `(side, side)` float32 coverage kernel in 0..1, or
    `(aa_box_side(side),) * 2` when anti-aliased.

    The inner `hardness` percent of the falloff radius (`side // 2` on an odd
    side, `(side - 1) / 2` on an even one) is solid, then a smoothstep ramp
    that would reach zero one pixel past the rim, so the rim itself is faint
    rather than empty, and the dab is still cut off at the tip's mask. At
    `hardness == 100` every pixel of the mask is 1.0 and everything outside it
    is 0.0, which is `dab_mask(side, tip)` exactly, and the ramp approaches
    that continuously rather than jumping to it. Below side 3 the kernel is
    the mask as 1.0 at every hardness: every pixel of a 1x1 or 2x2 dab is the
    same distance from its centre, so there is no edge to fade, and a
    uniformly fainter block would be Opacity's job. Anti-aliased, both are
    the exception, since the rim reaches the ring outside them.

    **A tip is a distance metric plus its integer mask.** Round measures
    Euclidean distance, Full round the same scaled so its own edge sits at
    the falloff radius, Square the Chebyshev distance, and `_falloff` is the
    same ramp for all three, so a soft Square fades in square rings. The
    cutoff is the mask rather than `distance > radius` because the mask is
    exact where a float is not: Full round has lattice points lying exactly on
    its edge, which a scaled float distance could put either side of it. On an
    odd side Round's two are the same set; an even Round is scaled by
    `(side - 1) / sqrt((side - 1)^2 + 1)`, and an even Full round by
    `(side - 1) / sqrt(side^2 - 1)`, so each one's mask edge sits at
    `(side - 1) / 2`. An even side's offsets are half-integers about the box
    centre, exact in float32. **Anti-alias is Round only**, and asking for it
    with another tip raises: a Square's rim window is a uniform half-strength
    border rather than a smoothed edge, and a Full round's spills past even
    the `aa_box_side(side)` box an anti-aliased caller assumes holds the whole
    dab. (The Brush asks for Round at sides 1 and 2, where every tip is the
    same block.) The tip is
    part of the cache key, and the bound below still holds.

    **`antialias` softens the rim independently of hardness.** The hard
    mask becomes a one-pixel-wide window `clip(aa_radius + 0.5 - d, 0, 1)` at
    `aa_radius(side)`, `side / 2` above size 1, and the smaller of that and
    the ramp is supersampled 8x8 per pixel. The window crosses 50% at half the
    side, so the dab keeps the hard brush's width, and total ink at hardness
    100 comes to `pi * (aa_radius**2 + 1/12)`. The box is `aa_box_side(side)`, two
    pixels wider than the hard one and centred where it is, since the window
    reaches into the ring of pixels whose centres sit at `side / 2 + 0.5`
    and is zero from there out (from 1.09 at size 1, still inside those
    pixels). The module docstring has why.

    **Bounded cache, unlike `dab_mask`'s unbounded one.** That one has a few
    hundred integer keys (sides up to 65 for a pen, 260 for a line's Dot cap,
    times 3 tips); this has 101 hardnesses and 4 tip variants (Round twice,
    with and without anti-alias, then the other two tips) on top, at up to
    262x262 float32, which is tens of megabytes if a user sweeps the spin box.
    The compute is a couple of microseconds, so the bound costs nothing worth
    measuring.
    """
    # Before the small-dab return, so a bad tip fails at every size alike.
    _check_tip(tip)
    if antialias and tip != TIP_ROUND:
        raise ValueError(f"anti-alias smooths the round tip only, not {tip!r}")
    side = max(1, int(side))
    hardness = max(0, min(100, int(hardness)))
    if antialias:
        kernel = _antialiased_kernel(side, hardness)
    elif side <= 2:
        kernel = dab_mask(side, tip).astype(np.float32)
    elif side % 2:
        radius = side // 2
        inner = radius * (hardness / 100.0)
        span = np.arange(-radius, radius + 1, dtype=np.float32)
        dy, dx = np.meshgrid(span, span, indexing="ij")
        distance = _distance(dx, dy, side, tip)
        kernel = _falloff(distance, radius, inner).astype(np.float32)
        kernel[~dab_mask(side, tip)] = 0.0
    else:
        radius = (side - 1) / 2
        inner = radius * (hardness / 100.0)
        span = np.arange(side, dtype=np.float32) - np.float32(radius)
        dy, dx = np.meshgrid(span, span, indexing="ij")
        distance = _distance(dx, dy, side, tip)
        kernel = _falloff(distance, radius, inner).astype(np.float32)
        kernel[~dab_mask(side, tip)] = 0.0
    # Frozen for the reason `dab_mask` gives: the cache hands the same
    # array to every caller, so a mutation would change the brush shape for the
    # rest of the session and read as a drawing bug.
    kernel.flags.writeable = False
    return kernel


def aa_box_side(side: int) -> int:
    """The box an anti-aliased dab `side` wide is painted in: `side + 2`, a
    ring wider than the hard one, so the rim at `aa_radius` fits inside."""
    return int(side) + 2


#: The size-1 rim radius: a straight stroke's cross-section sums to 0.999 px
#: here, where half the side (0.5) gives 0.82, since dabs combine by max.
_AA_RADIUS_SIDE_1 = 0.59


def aa_radius(side: int) -> float:
    """Where an anti-aliased dab's rim window crosses 50%: half its side, so
    an anti-aliased stroke is as wide as the hard one. Size 1 is widened to
    `_AA_RADIUS_SIDE_1`, still inside the 3x3 box."""
    side = int(side)
    return _AA_RADIUS_SIDE_1 if side == 1 else side / 2


def _aa_coverage(distance: np.ndarray, side: int, hardness: int) -> np.ndarray:
    """Coverage at each subsample `distance` from an anti-aliased dab's centre:
    the rim window at `aa_radius`, capped by the hardness ramp at
    `falloff_radius`. Two radii on purpose; the module docstring has why."""
    falloff = falloff_radius(side)
    inner = falloff * (hardness / 100.0)
    rim = np.clip(aa_radius(side) + 0.5 - distance, 0.0, 1.0)
    return np.minimum(_falloff(distance, falloff, inner), rim)


def _antialiased_kernel(side: int, hardness: int) -> np.ndarray:
    """The dab supersampled in its `aa_box_side` box, centred on the middle
    pixel of an odd side and on the middle corner of an even one."""
    steps = _AA_SUBSAMPLES
    box = aa_box_side(side)
    # Pixel 0's centre sits this far before the dab's: the box's own middle.
    placement = (box - 1) / 2
    offsets = (np.arange(steps, dtype=np.float32) + 0.5) / steps - 0.5
    span = np.arange(box, dtype=np.float32) - np.float32(placement)
    samples = (span[:, None] + offsets[None, :]).ravel()
    dy, dx = np.meshgrid(samples, samples, indexing="ij")
    covered = _aa_coverage(np.sqrt(dx * dx + dy * dy), side, hardness)
    return covered.reshape(box, steps, box, steps).mean(axis=(1, 3)).astype(
        np.float32
    )


def falloff_radius(side: int) -> float:
    """The falloff radius `R` of a dab `side` pixels wide: `side // 2` on an
    odd side, `(side - 1) / 2` on an even one, the distance at which the hard
    mask's edge-middle pixel centres sit. The hardness ramp is measured
    against it, anti-aliased or not."""
    side = int(side)
    return side // 2 if side % 2 else (side - 1) / 2


@lru_cache(maxsize=8)
def dab_coverage_phases(side: int, hardness: int) -> np.ndarray:
    """The anti-aliased Round kernel at every eighth of a pixel of offset, as
    a frozen `(9, 9, side + 3, side + 3)` float32 array.

    Entry `[ky, kx]` is the dab whose centre sits `kx / 8` px right of and
    `ky / 8` px down from where `dab_coverage`'s would, on a box one pixel
    wider and taller than its `aa_box_side`. A centre `c` (pixel `i`'s centre
    being `i`) therefore takes the phase `frac(c - P)`, `P = (side + 1) / 2`
    being how far the anti-aliased box's first pixel centre sits before the
    dab's, and its box starts at `floor(c - P)`; a phase in `[0, 1]` keeps
    every covered pixel inside that box, since the rim window is zero from
    `P` out (from 1.09 at size 1, where `P` is 1, still short of the box
    edge at 1.5).

    One supersampled grid `side + 4` pixels across is cut into every entry:
    an eighth of a pixel is one subsample, so moving the dab by a phase moves
    the binning window by one sample. Entries `[0, 0]`, `[0, 8]`, `[8, 0]`
    and `[8, 8]` are then overwritten with `dab_coverage` at its offset,
    because re-binning agrees with it only to about 2e-7 and a dab on a whole
    pixel must paint exactly what it always painted.

    **Bounded at 8**, where `dab_coverage` keeps 128: one entry at side 65 is
    81 x 68 x 68 float32, 1.5 MB, so a spin-box sweep stays near 12 MB.
    Below side 1 there is no dab to place, so it raises.
    """
    side = int(side)
    if side < 1:
        raise ValueError(f"no anti-aliased kernel exists at side {side}")
    hardness = max(0, min(100, int(hardness)))
    steps = _AA_SUBSAMPLES
    placement = (aa_box_side(side) - 1) / 2
    box = aa_box_side(side) + 1

    # Subsample n sits at (n + 0.5) / steps - 0.5 - P from the unshifted centre,
    # for n from -steps (the pixel before the box) to the end of its spare one.
    n = np.arange(-steps, box * steps, dtype=np.float32)
    samples = (n + np.float32(0.5)) / np.float32(steps) - np.float32(0.5 + placement)
    dy, dx = np.meshgrid(samples, samples, indexing="ij")
    covered = _aa_coverage(np.sqrt(dx * dx + dy * dy), side, hardness)

    # Phase k reads pixel i's subsamples from grid index i * steps + steps - k:
    # the dab moved right by k samples is the window moved left by k.
    span = box * steps
    columns = [
        covered[:, steps - k : steps - k + span]
        .reshape(covered.shape[0], box, steps)
        .sum(axis=2, dtype=np.float64)
        for k in range(steps + 1)
    ]
    phases = np.empty((steps + 1, steps + 1, box, box), dtype=np.float32)
    for ky in range(steps + 1):
        for kx, summed in enumerate(columns):
            rows = summed[steps - ky : steps - ky + span].reshape(box, steps, box)
            phases[ky, kx] = rows.sum(axis=1) / (steps * steps)

    exact = dab_coverage(side, hardness, True)
    span = exact.shape[0]
    for ky, kx in ((0, 0), (0, steps), (steps, 0), (steps, steps)):
        entry = phases[ky, kx]
        entry[:] = 0.0
        oy, ox = ky // steps, kx // steps
        entry[oy : oy + span, ox : ox + span] = exact
    phases.flags.writeable = False
    return phases


def phase_kernel(phases: np.ndarray, fx: float, fy: float) -> np.ndarray:
    """The kernel for a dab at phase `(fx, fy)`, each in `[0, 1]`, from
    `dab_coverage_phases`: the bilinear blend of the four nearest entries,
    and exactly the entry (the cached, frozen array) at a multiple of 1/8.

    Bilinear between eighths stays within 0.005 of a kernel supersampled at
    the exact centre over sides 2 to 65; the nearest eighth alone is ten
    times further off.
    """
    steps = phases.shape[0] - 1
    tx, ty = fx * steps, fy * steps
    kx, ky = int(tx), int(ty)
    wx, wy = tx - kx, ty - ky
    if not wy:
        if not wx:
            return phases[ky, kx]
        return phases[ky, kx] * np.float32(1.0 - wx) + phases[ky, kx + 1] * np.float32(wx)
    # Both rows blended across in one pass: a dab costs a few microseconds per
    # numpy call at small sides, and the arithmetic per element is unchanged.
    if wx:
        rows = phases[ky : ky + 2, kx] * np.float32(1.0 - wx)
        rows += phases[ky : ky + 2, kx + 1] * np.float32(wx)
    else:
        rows = phases[ky : ky + 2, kx]
    return rows[0] * np.float32(1.0 - wy) + rows[1] * np.float32(wy)


@lru_cache(maxsize=256)
def dab_coverage_at(side: int, hardness: int, fx: float, fy: float) -> np.ndarray:
    """`phase_kernel` of `dab_coverage_phases(side, hardness)` at `(fx, fy)`,
    cached and frozen, the same values to the bit.

    A stroke along a straight line at a fixed step revisits a handful of
    phases, and the blend is most of what a between-pixels dab costs in
    Python. Bounded at 256: an entry at side 65 is 18 KB, so 4.7 MB at most.
    """
    kernel = phase_kernel(dab_coverage_phases(side, hardness), fx, fy)
    # At an exact eighth that is a view, which would pin the whole phases array.
    if kernel.base is not None:
        kernel = kernel.copy()
    kernel.flags.writeable = False
    return kernel


def continuous_step(side: int) -> float:
    """The step between dab centres on a between-pixels path, in pixels: half
    a pixel up to side 6, a whole one above. A small dab stepped a whole pixel
    still wobbles a twentieth of a pixel along a straight line; a larger one
    is already under a seventieth there."""
    return 0.5 if side <= 6 else 1.0


def fine_box(cx: int, cy: int, box_side: int) -> tuple[int, int, float, float]:
    """`(left, top, fx, fy)` for a dab whose whole-pixel box is `box_side`
    wide (`aa_box_side`'s answer for an anti-aliased dab), at the pointer
    centre `(cx, cy)` in `SUBPIXEL` units: its `box_side + 1` box's top-left
    pixel and the phase `dab_coverage_phases` takes.

    The box starts at `floor(c - P)` for the dab's true centre `c`, `P` being
    how far the box's first pixel centre sits before it, `(box_side - 1) / 2`.
    An odd box's centre is the pointer centre and `P` is `box_side // 2`; an
    even one's is half a pixel up-left, so either way the box starts
    `box_side // 2` before the pointer centre, and the phase is what is left
    over.
    """
    px = cx - (box_side // 2) * SUBPIXEL
    py = cy - (box_side // 2) * SUBPIXEL
    left, top = px // SUBPIXEL, py // SUBPIXEL
    return (
        left,
        top,
        (px - left * SUBPIXEL) / SUBPIXEL,
        (py - top * SUBPIXEL) / SUBPIXEL,
    )


def stipple_mask(
    coverage: np.ndarray,
    origin_x: int,
    origin_y: int,
    *,
    pattern: PatternLattice | None = None,
    step: int = 1,
) -> np.ndarray:
    """`coverage` thresholded against the Bayer matrix, document-anchored.

    `origin_x`/`origin_y` are the document coordinates of `coverage[0, 0]`, so
    the matrix phase is a property of where a pixel *is* rather than of which
    dab reached it. `step` says `coverage` is sampled every `step` document
    pixels from that origin, so each sample keeps its own pixel's phase.

    `pattern`, when given, is where each pixel looks its threshold up
    (`geometry.PatternLattice`), so a pixel and every copy of it a mirror or
    tiling stroke stamps share one, and a copied soft dab dithers as the
    exact image of the dab it copies. The default looks up every pixel where
    it is. A separable lattice keeps the outer-product lookup; only a
    shifted one pays for a gather per pixel, taken `pattern_bands` rows at a
    time in int32 so a region-sized mask (a gradient, a tiled text's window)
    never holds the gather's temporaries at full size.
    """
    height, width = coverage.shape[:2]
    if pattern is None or pattern.separable:
        return coverage > bayer_threshold(
            height, width, origin_x, origin_y, pattern=pattern, step=step
        )
    mask = np.empty((height, width), dtype=bool)
    for band in pattern_bands(height):
        mask[band] = coverage[band] > bayer_threshold(
            band.stop - band.start,
            width,
            origin_x,
            int(origin_y) + band.start * step,
            pattern=pattern,
            step=step,
        )
    return mask


def bayer_threshold(
    height: int,
    width: int,
    origin_x: int,
    origin_y: int,
    *,
    pattern: PatternLattice | None = None,
    step: int = 1,
) -> np.ndarray:
    """The `(height, width)` Bayer thresholds, in 0..1, that `stipple_mask`
    compares coverage against, with the same origin, `pattern` and `step`.

    For a caller that wants the thresholds themselves rather than a mask, such
    as the Spray's anti-aliased band. A shifted `pattern` gathers per pixel
    over the whole window, so a region-sized caller bands it as
    `stipple_mask` does.
    """
    xs = np.arange(width) * step + int(origin_x)
    ys = np.arange(height) * step + int(origin_y)
    if pattern is None or pattern.separable:
        if pattern is not None:
            xs, ys = pattern.columns(xs), pattern.rows(ys)
        return _BAYER_THRESHOLD[np.ix_(ys % 8, xs % 8)]
    cx, cy = pattern.points(xs.astype(np.int32)[None, :], ys.astype(np.int32)[:, None])
    return _BAYER_THRESHOLD[cy % 8, cx % 8]


def composite_over(
    before: np.ndarray,
    colour,
    coverage: np.ndarray,
) -> np.ndarray:
    """`colour` composited over `before` at `coverage`, straight-alpha uint8.

    `before` is `(h, w, 4)` straight (not premultiplied) RGBA; `colour` is an
    RGBA 4-tuple in 0..255; `coverage` is `(h, w)` in 0..1 and scales the
    source alpha.

    The rounding convention matches `core/flatten.py`'s, deliberately: two
    places that turn the same float into the same byte must not disagree by a
    unit, or a stroke and a save would produce different pixels for the same
    colour.

    Where coverage is zero the input is copied verbatim rather than run through
    the arithmetic, so an untouched pixel is untouched rather than
    round-tripped.
    """
    before = np.asarray(before)
    coverage = np.asarray(coverage, dtype=np.float32)
    src_rgb = np.asarray(colour, dtype=np.float32)[:3] / 255.0
    src_a = (float(colour[3]) / 255.0) * coverage
    return _source_over(before, src_rgb[None, None, :], src_a, coverage > 0.0)


def composite_blend(
    before: np.ndarray,
    colour,
    coverage: np.ndarray,
    mode: BlendMode,
) -> np.ndarray:
    """`colour` blended onto `before` by `mode`, then composited at `coverage`.

    The same arguments and conventions as `composite_over`, which this *is*
    for `BlendMode.NORMAL`: that call is returned as-is, so a Normal stroke
    stays byte-exact with every stroke painted before blend modes existed.

    **The blended colour is weighted by the backdrop's alpha**, the W3C rule
    `core/flatten.py` applies to a layer: where `before` is transparent there
    is nothing to blend against and the colour goes on as-is. That is what
    makes a Multiply stroke equal to the same stroke painted Normal on an
    empty layer above, set to Multiply, and flattened.
    """
    if mode is BlendMode.NORMAL:
        return composite_over(before, colour, coverage)
    before = np.asarray(before)
    coverage = np.asarray(coverage, dtype=np.float32)
    cs = np.asarray(colour, dtype=np.float32)[:3] / 255.0
    cb = before[:, :, :3].astype(np.float32) / 255.0
    ab = before[:, :, 3].astype(np.float32) / 255.0
    # Dodge and burn compute in float64; everything here is float32.
    blended = blend_separable(mode, cb, cs[None, None, :]).astype(np.float32)
    mixed = (1.0 - ab)[:, :, None] * cs[None, None, :] + ab[:, :, None] * blended
    src_a = (float(colour[3]) / 255.0) * coverage
    return _source_over(before, mixed, src_a, coverage > 0.0)


def composite_source(before: np.ndarray, source: np.ndarray, mode: BlendMode) -> np.ndarray:
    """A per-pixel `source` composited over `before` at full coverage in `mode`.

    `source` is `(h, w, 4)` straight RGBA uint8, a colour per pixel where
    `composite_blend` takes one colour for the whole array; with a uniform
    source the two give the same bytes. Everything is float32, as there: a
    bare `/ 255` would be float64 and move results by a unit.

    **The touched mask is the source's own alpha here, where it is the
    coverage there.** A source pixel with alpha 0 paints nothing, so it must
    leave `before` verbatim, the RGB hidden under a transparent pixel
    included; run through the arithmetic, a fully transparent result would
    have its RGB zeroed. That is what lets a gradient fade to a clear colour
    leave the layer exactly as it was at the clear end.
    """
    before = np.asarray(before)
    source = np.asarray(source)
    src_a = source[:, :, 3].astype(np.float32) / np.float32(255.0)
    touched = source[:, :, 3] > 0
    cs = source[:, :, :3].astype(np.float32) / np.float32(255.0)
    if mode is BlendMode.NORMAL:
        return _source_over(before, cs, src_a, touched)
    cb = before[:, :, :3].astype(np.float32) / np.float32(255.0)
    ab = before[:, :, 3].astype(np.float32) / np.float32(255.0)
    # Dodge and burn compute in float64; everything here is float32.
    blended = blend_separable(mode, cb, cs).astype(np.float32)
    mixed = (1.0 - ab)[:, :, None] * cs + ab[:, :, None] * blended
    return _source_over(before, mixed, src_a, touched)


def _source_over(before, src_rgb, src_a, touched) -> np.ndarray:
    """Straight source-over of `src_rgb` (broadcast to `(h, w, 3)`, 0..1) at
    alpha `src_a` (`(h, w)`), writing only the `touched` pixels. Shared so
    Normal, every blend mode and a per-pixel source round and skip untouched
    pixels identically."""
    out = before.copy()
    dst_rgb = before[:, :, :3].astype(np.float32) / 255.0
    dst_a = before[:, :, 3].astype(np.float32) / 255.0

    inv = 1.0 - src_a
    out_a = src_a + dst_a * inv
    # Where the result is fully transparent the colour is meaningless; dividing
    # by one keeps it deterministic instead of leaving whatever 0/0 produced.
    safe_a = np.where(out_a > 0.0, out_a, 1.0)
    numerator = src_rgb * src_a[:, :, None] + (
        dst_rgb * (dst_a * inv)[:, :, None]
    )
    out_rgb = numerator / safe_a[:, :, None]
    out_rgb[out_a <= 0.0] = 0.0

    rgb8 = np.rint(np.clip(out_rgb, 0.0, 1.0) * 255.0).astype(np.uint8)
    a8 = np.rint(np.clip(out_a, 0.0, 1.0) * 255.0).astype(np.uint8)
    out[:, :, :3][touched] = rgb8[touched]
    out[:, :, 3][touched] = a8[touched]
    return out


def composite_erase(before: np.ndarray, coverage: np.ndarray) -> np.ndarray:
    """`before` with `coverage` of its alpha taken away. RGB is left alone.

    Straight-alpha uint8 in and out, `coverage` in 0..1, the same conventions
    as `composite_over`. Destination-out, which `composite_over` cannot
    express: a colour whose alpha is zero is a no-op through it, since
    `src_a` is zero everywhere and `out_a == dst_a` on every pixel. There is
    no colour argument, because destination-out does not have one, and taking
    a `value` it ignored would be a parameter that silently does nothing.

    **RGB survives a partial erase on purpose.** At `coverage` below 1.0 the
    pixel is still partly opaque, so its colour is still visible, and zeroing
    it the way transparent black does would make hardness 100 and hardness 99
    disagree about more than their edge.

    Where coverage is zero the input is copied verbatim rather than run
    through the arithmetic, matching `composite_over`'s own convention.
    """
    before = np.asarray(before)
    coverage = np.asarray(coverage, dtype=np.float32)
    out = before.copy()

    dst_a = before[:, :, 3].astype(np.float32) / 255.0
    out_a = dst_a * (1.0 - coverage)

    touched = coverage > 0.0
    a8 = np.rint(np.clip(out_a, 0.0, 1.0) * 255.0).astype(np.uint8)
    out[:, :, 3][touched] = a8[touched]
    return out


def composite_overwrite(before: np.ndarray, colour, coverage: np.ndarray) -> np.ndarray:
    """`before` moved toward `colour` by `coverage`, alpha included.

    The same arguments and conventions as `composite_over`. The arithmetic is
    `blend_through`'s premultiplied lerp, against a candidate filled with
    `colour`, with `coverage` turned back into the 0..255 steps that function
    takes: exact for the `k / 255` values a stroke's coverage buffer holds.

    Three identities hold, byte for byte over all 256 coverages. An opaque
    colour gives `composite_over`'s pixels, so Overwrite and Normal agree
    wherever there is no alpha to replace. A colour whose alpha is 0 gives
    `composite_erase`'s at partial coverage: RGB kept, alpha scaled by
    `1 - coverage`, since the pixel is still partly visible. Full coverage
    writes `colour` verbatim, alpha included, which is what the Pencil writes.

    Not a straight-alpha lerp: that mixes in RGB stored under an alpha-0
    backdrop, which nobody could see, and toward a clear colour it darkens a
    soft edge (half coverage of `(200, 50, 50, 255)` toward `(0, 0, 0, 0)`
    would give `(100, 25, 25, 128)`).
    """
    before = np.asarray(before)
    fraction = np.clip(np.asarray(coverage, dtype=np.float32), 0.0, 1.0)
    steps = np.rint(fraction * 255.0).astype(np.uint8)
    candidate = np.empty_like(before)
    candidate[...] = np.asarray(colour, dtype=np.uint8)
    return blend_through(before, candidate, steps)


def blend_through(
    original: np.ndarray,
    candidate: np.ndarray,
    coverage: np.ndarray,
) -> np.ndarray:
    """`original` moved toward `candidate` by `coverage / 255`: a feathered
    selection acting as a layer mask on an edit.

    `original` and `candidate` are `(h, w, 4)` straight RGBA uint8, the
    candidate being what the edit would have written with no feather.
    `coverage` is `(h, w)` uint8 in 0..255, as `Selection.coverage_window`
    returns it; a 0..1 float would read as almost nothing, so it is refused.

    **The lerp is in premultiplied space.** A straight-alpha lerp mixes the
    RGB stored under an alpha-0 original into the result, a colour nobody
    could see before the edit, and a hard write through a feather would then
    disagree with a full-hardness brush at every edge over transparency. For
    an opaque candidate the arithmetic is `composite_over`'s at the same
    coverage, operation for operation, so the two land on the same bytes.

    Coverage 0 copies `original` verbatim, as `composite_over` does, and
    coverage 255 copies `candidate` verbatim, so a fully selected pixel is
    exactly the unfeathered edit rather than a round trip through floats.
    Between the two, a pixel whose blended alpha is zero (both sides fully
    transparent) keeps `original` verbatim too, so an edit that leaves a
    transparent pixel alone does not wipe the RGB hidden under it.

    Only the partial pixels run the float arithmetic, gathered into a flat
    list: a feather's soft band is usually a thin rim of a mostly hard window,
    and since each pixel's operations are unchanged, so are its bytes.
    """
    if coverage.dtype != np.uint8:
        raise TypeError(f"blend coverage must be uint8 0..255, got {coverage.dtype}")
    original = np.asarray(original)
    candidate = np.asarray(candidate)
    if (
        original.ndim != 3
        or candidate.shape != original.shape
        or coverage.shape != original.shape[:2]
    ):
        raise ValueError(
            f"blend shapes disagree: original {original.shape}, "
            f"candidate {candidate.shape}, coverage {coverage.shape}"
        )
    out = original.copy()

    # Integer row indices, not boolean masks: a boolean gather over (h, w, 4)
    # measured several times slower. A fresh copy is C-contiguous, so `rows` is a view.
    channels = out.shape[2]
    rows = out.reshape(-1, channels)
    candidate_rows = candidate.reshape(-1, channels)
    full = np.flatnonzero(coverage == 255)
    rows[full] = candidate_rows.take(full, axis=0)
    partial = np.flatnonzero((coverage > 0) & (coverage < 255))
    if partial.size == 0:
        return out
    dst = rows.take(partial, axis=0)
    src = candidate_rows.take(partial, axis=0)

    t = coverage.reshape(-1).take(partial).astype(np.float32) / np.float32(255.0)
    src_rgb = src[:, :3].astype(np.float32) / 255.0
    src_a = (src[:, 3].astype(np.float32) / 255.0) * t
    dst_rgb = dst[:, :3].astype(np.float32) / 255.0
    dst_a = dst[:, 3].astype(np.float32) / 255.0

    inv = 1.0 - t
    out_a = src_a + dst_a * inv
    safe_a = np.where(out_a > 0.0, out_a, 1.0)
    numerator = src_rgb * src_a[:, None] + dst_rgb * (dst_a * inv)[:, None]
    out_rgb = numerator / safe_a[:, None]

    # A blend of two transparent pixels stays the original, hidden RGB included.
    touched = out_a > 0.0
    rgb8 = np.rint(np.clip(out_rgb, 0.0, 1.0) * 255.0).astype(np.uint8)
    a8 = np.rint(np.clip(out_a, 0.0, 1.0) * 255.0).astype(np.uint8)
    # `dst` is a gathered copy; "unsafe" is plain assignment's casting rule.
    np.copyto(dst[:, :3], rgb8, casting="unsafe", where=touched[:, None])
    np.copyto(dst[:, 3], a8, casting="unsafe", where=touched)
    rows[partial] = dst
    return out


def blend_in_place(
    region: np.ndarray, candidate: np.ndarray, coverage: np.ndarray
) -> tuple[np.ndarray, np.ndarray] | None:
    """Write `candidate` into `region` through a feather's `coverage`.

    Returns the changed-pixel mask and those pixels' prior values, the pair
    an undo record wants, or None when the blend moves nothing. The mask is
    what changed, never the coverage: that includes the faint tail.
    """
    blended = blend_through(region, candidate, coverage)
    changed = (blended != region).any(axis=2)
    if not changed.any():
        return None
    original = region[changed].copy()
    region[changed] = blended[changed]
    return changed, original
