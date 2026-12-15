"""Zoom and overscroll arithmetic. Pure math: **no Qt import in this
module**, deliberately, so it is testable as plain Python and cannot start
depending on a live widget.

**Zoom is a ladder, not a float.** Every step is either a reciprocal integer
(below 100%) or an integer (at or above), so at every step whole image pixels
map onto whole device pixels in one direction or the other. A free-floating
scale factor puts a fractional transform in the view, and at 7.3x some pixel
cells are 7 device pixels wide and some are 8, visibly uneven ruling, which
is the defect in this area most likely to read as "looks wrong" to a human
before they can say why.

**The ladder index is the single source of truth**; the view transform derives
from it. Nothing stores a scale factor as authoritative state, so the view can
never sit between two steps.

**Clamp at the ends, never early-return.** Returning early when already at the
last step makes that step unreachable from a request that overshoots, a real
bug in an earlier prototype of this view.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from fractions import Fraction

from daubed.core.geometry import Rect, Size

#: Display height of one image pixel over its width. Square is every view
#: until the aspect-corrected view is turned on.
PIXEL_ASPECT_SQUARE = Fraction(1)

#: A 320x200 game shown on a 4:3 screen draws each pixel 1.2 times taller than
#: wide: (3/200) / (4/320) is exactly 6/5. Doom, Heretic, Hexen, Strife and the
#: Build games all run at that mode.
PIXEL_ASPECT_TALL = Fraction(6, 5)

#: The range a chosen pixel aspect may take, inclusive. Past 4:1 either way a
#: pixel is a stripe, and no screen mode anyone draws for is that far out.
MIN_PIXEL_ASPECT = Fraction(1, 4)
MAX_PIXEL_ASPECT = Fraction(4)


@dataclass(frozen=True)
class PixelAspectPreset:
    """A pixel shape named by the screen mode it comes from."""

    #: The mode, as `"320x200 on 4:3"`.
    mode: str
    #: Height over width; under 1 is wide.
    aspect: Fraction
    #: Who draws at this mode, for a sentence like "as <shown_by> show them".
    shown_by: str


#: The shapes offered by name. Height over width, each the mode's pixel on a
#: 4:3 screen: (3 / rows) / (4 / columns).
PIXEL_ASPECT_PRESETS: tuple[PixelAspectPreset, ...] = (
    PixelAspectPreset("320x200 on 4:3", PIXEL_ASPECT_TALL, "Doom and other 320x200 games"),
    PixelAspectPreset("256x224 on 4:3", Fraction(6, 7), "256x224 consoles"),
    PixelAspectPreset("160x200 on 4:3", Fraction(3, 5), "160x200 modes"),
)


def axis_factors(aspect: Fraction) -> tuple[Fraction, Fraction]:
    """How much each axis is stretched, `(across, down)`, relative to the zoom.

    **The zoom names the pixel's short side.** A tall pixel keeps the zoom
    across and stretches down, `(1, aspect)`; a wide one keeps it down and
    stretches across, `(1 / aspect, 1)`. Both factors are therefore at least
    1, so the smaller axis scale is always the zoom itself and everything that
    reads one scale (the 1:1 threshold, overlays sized in screen pixels, a
    tool's reach) keeps its meaning for either shape.
    """
    if aspect <= 0:
        raise ValueError(f"aspect must be positive, got {aspect}")
    if aspect >= 1:
        return Fraction(1), Fraction(aspect)
    return 1 / Fraction(aspect), Fraction(1)


def pixel_aspect_terms(aspect: Fraction) -> tuple[str, str]:
    """`aspect` as its long side over its short one and the word for the long
    side: `("1.2", "tall")`, `("1.67", "wide")`.

    The number has two decimals with trailing zeros stripped. Two, not one:
    rounded to one, 256x224's `1.17 wide` would read as `1.2`, the same number
    as the 320x200 preset beside it.
    """
    tall = aspect >= 1
    ratio = Fraction(aspect) if tall else 1 / Fraction(aspect)
    number = f"{float(ratio):.2f}".rstrip("0").rstrip(".")
    return number, "tall" if tall else "wide"


def describe_pixel_aspect(aspect: Fraction) -> str:
    """`"1.2 tall"`, `"1.67 wide"`, or `""` for square."""
    if aspect == PIXEL_ASPECT_SQUARE:
        return ""
    return " ".join(pixel_aspect_terms(aspect))


_PIXEL_ASPECT_TEXT = re.compile(r"[0-9]{1,2}(?:/[0-9]{1,2})?")


def parse_pixel_aspect(text: str) -> Fraction | None:
    """A stored pixel aspect (`"6/5"`, height over width) as a `Fraction`, or
    `None` for anything the view would not show: text that does not parse,
    square, or a shape outside `MIN_PIXEL_ASPECT` to `MAX_PIXEL_ASPECT`.

    Only `n` or `n/d` with one- or two-digit terms is read, before `Fraction`
    sees it: `Fraction("1e100000000")` computes the power and hangs, and a
    settings file is outside text. Two digits hold every shape the Custom
    dialog makes (terms 1 to 16) and keep a near-square like 1000/999 out."""
    if not isinstance(text, str) or _PIXEL_ASPECT_TEXT.fullmatch(text) is None:
        return None
    try:
        value = Fraction(text)
    except ZeroDivisionError:
        return None
    if value == PIXEL_ASPECT_SQUARE or not MIN_PIXEL_ASPECT <= value <= MAX_PIXEL_ASPECT:
        return None
    return value

#: The steps, ascending. **Integers at and above 1.0; small rationals below.**
#:
#: The rule above 1.0 is strict and load-bearing: an integer scale maps every
#: image pixel onto exactly N by N device pixels, which is what keeps sprite
#: work crisp and evenly ruled.
#:
#: Below 1.0 the rule is deliberately looser. It was originally "reciprocal
#: integers only", which left 2.0x gaps at the top of that range. Steps like
#: 2/3, 3/4 and 2/5 map q image pixels onto p device pixels exactly and repeat
#: with period q, and it costs nothing here because **smoothing is already on
#: below 1.0** (see `SmoothPixmapTransform`, set per paint): pixels are being
#: resampled either way, so per-cell evenness is not a property the range has
#: or needs.
#:
#: 1/32 at the bottom shows a 5000px canvas whole with room to spare.
#:
#: **Top extended from 32x to 64x on 2026-08-14**, on the first hands-on look:
#: 3200% was not enough for real sprite work. 40, 48 and 64 continue the
#: existing spacing (16, 20, 24, 32 steps by 4 then 8), so the top of the ladder
#: keeps the same feel rather than jumping straight to a doubling.
#:
#: **9, 14, 28 and 56 added the same day**, for finer control high up. 9 was
#: asked for directly; the other three fill the only three 1.33x gaps left above
#: 8x (12->16, 24->32, 48->64), which stood out against the 1.2-1.25x steps
#: either side of them. Every step at or above 1:1 is still an integer, so
#: whole-pixel mapping is untouched.
#:
#: **1/2 -> 1 -> 2 was the largest jump** (2.0x, against 1.2-1.5x everywhere
#: else), closed on 2026-09-01 by 1.25, 1.5 and 1.75: uniform 25% spacing,
#: matching the ladder's existing feel. Rendered under a nearest-neighbour-vs-
#: smoothed **setting** rather than decided per step, since a fractional step
#: above 1:1 still cannot map image pixels onto whole device pixels and would
#: ship periodic uneven cells (2,1,2,1 at 150%) under forced nearest-neighbour.
#: `daubed.ui.settings.zoom_interpolation` is that setting; `FRACTIONAL_STEPS`
#: below names the steps it governs.
#:
#: **2.5 and 3.5 added the same day**, closing the two next-largest gaps
#: (2.0->3.0 at 1.5x, 3.0->4.0 at 1.33x) the same way: `FRACTIONAL_STEPS`
#: covers these two as well, so they smooth under the setting's default and
#: "smooth" modes exactly like the three between 1.0 and 2.0.
ZOOM_STEPS: tuple[float, ...] = (
    1 / 32,
    1 / 24,
    1 / 20,
    1 / 16,
    1 / 12,
    1 / 10,
    1 / 8,
    1 / 6,
    1 / 5,
    1 / 4,
    1 / 3,
    2 / 5,
    1 / 2,
    2 / 3,
    3 / 4,
    1.0,
    1.25,
    1.5,
    1.75,
    2.0,
    2.5,
    3.0,
    3.5,
    4.0,
    5.0,
    6.0,
    7.0,
    8.0,
    9.0,
    10.0,
    12.0,
    14.0,
    16.0,
    20.0,
    24.0,
    28.0,
    32.0,
    40.0,
    48.0,
    56.0,
    64.0,
)

#: Index of 1.0 in ZOOM_STEPS. Derived, not written down twice: an edit to
#: the ladder that forgot to update a hardcoded 7 would silently change what
#: "Actual Size" means.
ACTUAL_SIZE_INDEX = ZOOM_STEPS.index(1.0)

#: The steps at or above 1:1 that break the "integer" rule on purpose.
#: Rendered smoothed under the default `zoom_interpolation` setting (the
#: resampling that ruling exists to avoid, accepted deliberately for these)
#: and rendered nearest, uneven ruling and all, when that setting is forced
#: to "nearest". `daubed.ui.settings` owns the setting itself; this tuple is
#: the ladder's own record of which of its steps the setting applies to.
FRACTIONAL_STEPS: tuple[float, ...] = (1.25, 1.5, 1.75, 2.5, 3.5)


@dataclass
class ZoomLadder:
    """A position on the ladder. Mutable; `index` is the only state."""

    index: int = ACTUAL_SIZE_INDEX

    def __post_init__(self) -> None:
        self.index = self.clamp(self.index)

    @staticmethod
    def clamp(index: int) -> int:
        return max(0, min(int(index), len(ZOOM_STEPS) - 1))

    @property
    def scale(self) -> float:
        return ZOOM_STEPS[self.index]

    @property
    def at_minimum(self) -> bool:
        return self.index == 0

    @property
    def at_maximum(self) -> bool:
        return self.index == len(ZOOM_STEPS) - 1

    def step(self, delta: int) -> bool:
        """Move `delta` steps, clamping. Returns whether the index changed.

        The return value is what lets a caller skip the (not free) work of
        rebuilding a transform when a wheel notch at the end of the ladder
        would not move anything.
        """
        new_index = self.clamp(self.index + delta)
        if new_index == self.index:
            return False
        self.index = new_index
        return True

    def zoom_in(self) -> bool:
        return self.step(1)

    def zoom_out(self) -> bool:
        return self.step(-1)

    def to_actual_size(self) -> bool:
        return self.set_index(ACTUAL_SIZE_INDEX)

    def set_index(self, index: int) -> bool:
        new_index = self.clamp(index)
        if new_index == self.index:
            return False
        self.index = new_index
        return True

    def set_nearest(self, scale: float) -> bool:
        """Snap to the ladder step closest to `scale` in log space.

        Log space, not linear: linearly, 1.5 is closer to 2.0 than to 1.0,
        which is not how zoom reads to a person. Perceptually 1.5 is halfway.
        """
        return self.set_index(nearest_index(scale))


def nearest_index(scale: float) -> int:
    """The ladder index whose step is closest to `scale`, measured in log
    space. Values outside the ladder clamp to its ends."""
    if scale <= ZOOM_STEPS[0]:
        return 0
    if scale >= ZOOM_STEPS[-1]:
        return len(ZOOM_STEPS) - 1
    target = math.log(scale)
    return min(
        range(len(ZOOM_STEPS)), key=lambda i: abs(math.log(ZOOM_STEPS[i]) - target)
    )


def parse_zoom_text(text: str) -> float | None:
    """A typed zoom level as a scale (`8.0` for `"800%"`), or `None`.

    Accepts a positive number with an optional trailing `%`, or a trailing
    `x` read as a multiplier (`"8x"`), whitespace ignored. Anything else,
    including zero, a negative, `nan` and `inf`, is `None`. The result is not
    snapped: `nearest_index` puts it on the ladder.
    """
    body = "".join(text.split()).lower()
    multiplier = 0.01
    if body.endswith("%"):
        body = body[:-1]
    elif body.endswith("x"):
        body = body[:-1]
        multiplier = 1.0
    # `float` alone would take "nan", "inf" and "1e3"; a bare decimal is the
    # only form anyone types into a zoom box.
    if not body or not all(c.isdigit() or c == "." for c in body):
        return None
    try:
        value = float(body)
    except ValueError:
        return None
    # Checked as a percentage too: a finite `1e307x` overflows once shown as one.
    if value <= 0 or not math.isfinite(value * multiplier * 100):
        return None
    return value * multiplier


def largest_fitting(image: Size, viewport: Size) -> int:
    """The largest ladder index at which `image` fits entirely in `viewport`.

    Snaps to a ladder step rather than computing an exact fractional fit, for
    the same reason the ladder exists at all: an exact fit is almost always a
    fractional scale, and a fractional scale rules the pixel grid unevenly.
    "Fit" therefore means "the biggest step that still fits", not "fill the
    window".

    A zero-extent image or viewport gives the bottom of the ladder: there is
    no scale at which nothing fits, and returning the minimum is the only
    answer that does not require the caller to handle a None.
    """
    if image.is_empty or viewport.is_empty:
        return 0
    best = 0
    for index, scale in enumerate(ZOOM_STEPS):
        if image.w * scale <= viewport.w and image.h * scale <= viewport.h:
            best = index
    return best


def displayed_size(size: Size, aspect: Fraction = PIXEL_ASPECT_SQUARE) -> Size:
    """`size` as it is shown at 100% under a pixel aspect: each side stretched
    by its `axis_factors` term and rounded up, so the long side of the pixel
    grows and the short side stays as is.

    Fit is asked of this rather than of `size`, so a stretched view never
    picks a step whose image spills past the edge of the viewport.
    """
    fx, fy = axis_factors(aspect)
    return Size(math.ceil(size.w * fx), math.ceil(size.h * fy))


def row_prescale(device_sy: float) -> int | None:
    """The whole-number enlargement that sharp rows (or columns) draw from,
    along one axis, or `None` when that axis's device scale is already whole
    and a plain blit is exact.

    Rounded up, so the remaining scale from the enlarged rows down to the
    screen is at most 1 and bilinear sampling only ever blends the one device
    row that straddles a join between two image rows. The same holds column by
    column when it is the width that is stretched.
    """
    nearest = round(device_sy)
    if abs(device_sy - nearest) < 1e-9:
        return None
    return math.ceil(device_sy)


def overscroll_margin(
    viewport: Size, scale: float, aspect: Fraction = PIXEL_ASPECT_SQUARE
) -> tuple[int, int]:
    """Overscroll in **scene** units per side: `ceil(viewport / scale)` on
    each axis, where a pixel aspect multiplies the stretched axis's scale by
    its `axis_factors` term (the height of a tall pixel, the width of a wide
    one). Still whole scene units either way.

    Overscroll is what lets any image pixel be scrolled under any position in
    the viewport, including a corner pixel under the opposite corner. Defined
    in viewport terms rather than as a fraction of the image on purpose: a
    fixed image fraction is a fractional number of scene units, which puts a
    fractional translation into the view transform and produces exactly the
    uneven pixel ruling the ladder exists to avoid.

    **Scope, measured rather than assumed.** The margin shrinks as
    scale grows (50 scene units at 8x, 13 at 32x). That is correct for what it
    guarantees (any *image* pixel reachable at any viewport position, exact to
    within half a device pixel), but it means a point out in the blank margin
    can be outside the scene rect at the next zoom step and become unreachable.
    Anchoring on empty space beyond the image is not something this promises,
    and correcting the scroll twice does not recover it (also measured).
    """
    if scale <= 0.0:
        raise ValueError(f"scale must be positive, got {scale}")
    fx, fy = axis_factors(aspect)
    # A factor of 1 divides by `scale` alone, so square keeps its exact floats.
    horizontal = scale if fx == 1 else scale * float(fx)
    vertical = scale if fy == 1 else scale * float(fy)
    return (
        math.ceil(viewport.w / horizontal),
        math.ceil(viewport.h / vertical),
    )


def tiled_extent(
    size: Size, rings: int = 1, axes: tuple[bool, bool] = (True, True)
) -> Rect:
    """The scene-space extent of `size` surrounded by `rings` rings of copies.

    One ring on both axes is a 3x3 block whose centre cell is the document
    itself, so the extent starts at `(-w, -h)` and is three documents across.
    `axes` is `(horizontal, vertical)`: one alone gives a 1x3 row or a 3x1
    column, neither the plain image rect. An empty size has no ring to draw,
    so it gives the plain image rect too.

    `rings` is a parameter rather than a constant so a ring count above 1
    costs an argument rather than a rewrite. Nothing passes anything but the
    default today.

    `core.geometry.ring_pixel` names the image pixel shown at each point of it.
    """
    if size.is_empty:
        return Rect.from_size(size)
    rx = rings if axes[0] else 0
    ry = rings if axes[1] else 0
    return Rect(-rx * size.w, -ry * size.h, (2 * rx + 1) * size.w, (2 * ry + 1) * size.h)


def tile_origins(
    size: Size, rings: int = 1, axes: tuple[bool, bool] = (True, True)
) -> tuple[tuple[int, int], ...]:
    """Every copy's scene-space origin, **`(0, 0)` first**, over the extent
    `tiled_extent` gives for the same `axes`.

    Origin-first is not cosmetic: it lets a caller draw the real document and
    its ghosts from one loop while still being able to slice the ghosts off.
    An empty size, or no axis, gives the origin alone.
    """
    if size.is_empty:
        return ((0, 0),)
    rx = rings if axes[0] else 0
    ry = rings if axes[1] else 0
    origins = [(0, 0)]
    for row in range(-ry, ry + 1):
        for column in range(-rx, rx + 1):
            if row == 0 and column == 0:
                continue
            origins.append((column * size.w, row * size.h))
    return tuple(origins)


#: Cells of clearance added to the outline's traced window before quantising.
#: One full dash period (`SELECTION_ANT_DASH * 2`), so every clip seam is off
#: screen by construction. A dash pattern restarts at every subpath, so a run
#: cut at a visible window edge would restart its dash there and show as a
#: stutter in an otherwise continuous line of ants.
ANTS_WINDOW_MARGIN = 8

#: The outline window is rounded outward to this grid, so a pan only rebuilds
#: the traced path when it crosses a tile line. On a 1000x800 viewport that is
#: about 1.3x the visible cells. Making the quantum do the growing beats a
#: generous fixed margin, which measures nearer 2.5x.
ANTS_WINDOW_TILE = 256


def cell_window(
    left: float,
    top: float,
    right: float,
    bottom: float,
    bounds,
    *,
    margin: int = 0,
    tile: int = 1,
):
    """The whole-cell window of `bounds` covering a scene-space rectangle.

    Rounded **outward** with `floor`/`ceil` rather than by `int()`, which
    truncates toward zero and is therefore wrong for the negative scene
    coordinates the canvas overscroll margin makes reachable: `int(-0.5)` is 0,
    which drops the cell the rectangle actually touches.

    `margin` grows the window before quantising and `tile` rounds it outward to
    a grid, which together are how the traced outline gets its off-screen seam
    clearance and its pan stability. Both default to "no growth".

    Returns a `Rect` clipped to `bounds`, empty when the two do not overlap.
    """
    window_left = math.floor(left) - margin
    window_top = math.floor(top) - margin
    window_right = math.ceil(right) + margin
    window_bottom = math.ceil(bottom) + margin

    if tile > 1:
        window_left = (window_left // tile) * tile
        window_top = (window_top // tile) * tile
        window_right = -((-window_right) // tile) * tile
        window_bottom = -((-window_bottom) // tile) * tile

    window = Rect(
        window_left,
        window_top,
        max(0, window_right - window_left),
        max(0, window_bottom - window_top),
    )
    return bounds.intersect(window)


def trace_reduction(scale: float) -> int:
    """How many mask cells collapse into one traced cell, per axis.

    `1` at every scale at or above 1:1, so this cannot affect the zooms sprite
    work actually lives at (400-800%). Below 1:1 the whole document is exposed
    however far out you go, so clipping alone bounds nothing and the grid
    itself has to get coarser: at 1/32 a 5000x5000 noise mask costs 11.1
    seconds to trace unreduced and 10.3 ms reduced.
    """
    if scale >= 1.0:
        return 1
    return max(1, math.ceil(1.0 / scale))


def align_to_grid(rect, step: int):
    """`rect` grown outward until both its origin and its extent sit on `step`.

    The reduction below 1:1 collapses `step` by `step` blocks of mask into one
    traced cell, and which cells fall in which block has to be a property of
    where they are in some fixed frame rather than of the window asked for.
    Reducing a window whose origin is not on the grid re-phases the blocks as
    the view scrolls, so the outline would shimmer under a pan and the wash
    would disagree with it by up to a cell.

    The grid runs through the origin of whatever frame `rect` is given in.
    The tracer hands it rects relative to the selection's bounds, so the grid
    is the selection's own and a drag moves it along with the shape; a pan
    moves neither.
    """
    if step <= 1:
        return rect
    left = (rect.x // step) * step
    top = (rect.y // step) * step
    right = -((-(rect.x + rect.w)) // step) * step
    bottom = -((-(rect.y + rect.h)) // step) * step
    return Rect(left, top, right - left, bottom - top)
