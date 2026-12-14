"""Shared geometry primitives: points, rects and transforms used across
core/render/tools.

Coordinate convention, stated once and relied on everywhere else: **integer
pixel coordinates, y increasing downward, `x`/`y` are the inclusive top-left
corner, `w`/`h` are extents, and `right`/`bottom` are exclusive.** Extents are
never negative: operations that would produce one clamp to zero instead, so
"empty" always means exactly zero-extent.

`Rect.slices()` is the load-bearing member: it makes `pixels[rect.slices()]`
the one way to address a region, so flattening, dirty rectangles and the
eventual pixel-diff scratch cannot disagree about half-open-ness.

Offset (grAb) transforms live here as free functions rather than on Rect,
since they operate on a document's offset pair rather than on any rectangle.
The offset is a point, not a pixel: the engine draws the sprite starting `x`
pixels left of the actor, so the actor sits on the grid line at the left edge
of column `x`. A flip mirrors that point, `width - x`, not the pixel beside it.
Measured against the engines: the GL renderers of UZDoom and Zandronum mirror
a sprite's offset exactly this way (the software renderers use
`width - 1 - x`, one pixel over).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import NamedTuple

import numpy as np


def clamp_indices(coords: np.ndarray, size: int) -> np.ndarray:
    """`coords` remapped into `[0, size)` by repeating the nearest edge.

    Lives here rather than beside its first caller because two unrelated
    consumers now need the *same* answer to "what is past the edge": the
    separable convolution in `ops/kernel.py`, whose `EdgeBehaviour.CLAMP` this
    defines, and `core/scale3x.py`'s neighbour gather, which has to agree with
    it or a tiled run would disagree with an untiled one at every boundary.
    A second copy would be a second opinion.
    """
    return np.clip(coords, 0, size - 1)


def stride(array: np.ndarray, step: int) -> np.ndarray:
    """`array` sampled every `step`, contiguous, since a stride view is
    slower to read than the copy is to make. The same object at step 1."""
    return array if step == 1 else np.ascontiguousarray(array[::step, ::step])


@dataclass(frozen=True)
class Point:
    """An integer pixel position. y increases downward."""

    x: int
    y: int

    def translated(self, dx: int, dy: int) -> Point:
        return Point(self.x + dx, self.y + dy)


@dataclass(frozen=True)
class Size:
    """Integer pixel extents. Neither dimension may be negative."""

    w: int
    h: int

    def __post_init__(self) -> None:
        if self.w < 0 or self.h < 0:
            raise ValueError(
                f"Size extents must not be negative, got {self.w}x{self.h}"
            )

    @property
    def area(self) -> int:
        return self.w * self.h

    @property
    def is_empty(self) -> bool:
        return self.w == 0 or self.h == 0


@dataclass(frozen=True)
class Rect:
    """A half-open integer pixel rectangle: [x, x+w) x [y, y+h)."""

    x: int
    y: int
    w: int
    h: int

    def __post_init__(self) -> None:
        if self.w < 0 or self.h < 0:
            raise ValueError(
                f"Rect extents must not be negative, got {self.w}x{self.h}"
            )

    @classmethod
    def from_bounds(cls, left: int, top: int, right: int, bottom: int) -> Rect:
        """Build from inclusive top-left and *exclusive* bottom-right bounds.
        A reversed pair yields an empty rect rather than a negative extent."""
        return cls(left, top, max(0, right - left), max(0, bottom - top))

    @classmethod
    def from_size(cls, size: Size) -> Rect:
        return cls(0, 0, size.w, size.h)

    @property
    def right(self) -> int:
        """Exclusive."""
        return self.x + self.w

    @property
    def bottom(self) -> int:
        """Exclusive."""
        return self.y + self.h

    @property
    def size(self) -> Size:
        return Size(self.w, self.h)

    @property
    def top_left(self) -> Point:
        return Point(self.x, self.y)

    @property
    def area(self) -> int:
        return self.w * self.h

    @property
    def is_empty(self) -> bool:
        return self.w == 0 or self.h == 0

    def slices(self) -> tuple[slice, slice]:
        """(row_slice, col_slice) for indexing an (h, w[, c]) array. The one
        sanctioned way to address a region: see the module docstring."""
        return (slice(self.y, self.y + self.h), slice(self.x, self.x + self.w))

    def intersect(self, other: Rect) -> Rect:
        """Overlap of two rects. Disjoint rects give an empty rect with
        non-negative extents, never a negative-width one."""
        return Rect.from_bounds(
            max(self.x, other.x),
            max(self.y, other.y),
            min(self.right, other.right),
            min(self.bottom, other.bottom),
        )

    def clipped_to(self, other: Rect) -> Rect:
        """Alias of intersect, read from the clipping side."""
        return self.intersect(other)

    def union(self, other: Rect) -> Rect:
        """Bounding box of both. An empty operand is ignored rather than
        dragging the result to the origin."""
        if self.is_empty:
            return other
        if other.is_empty:
            return self
        return Rect.from_bounds(
            min(self.x, other.x),
            min(self.y, other.y),
            max(self.right, other.right),
            max(self.bottom, other.bottom),
        )

    def translated(self, dx: int, dy: int) -> Rect:
        return Rect(self.x + dx, self.y + dy, self.w, self.h)

    def expanded(self, margin: int) -> Rect:
        """Grow on all four sides. A negative margin shrinks, clamping the
        extents at zero rather than raising."""
        return Rect(
            self.x - margin,
            self.y - margin,
            max(0, self.w + 2 * margin),
            max(0, self.h + 2 * margin),
        )

    def contains(self, point: Point) -> bool:
        return self.x <= point.x < self.right and self.y <= point.y < self.bottom


def align_to_grid(region: Rect, request: Rect, step: int) -> Rect:
    """Move the near edges up to the next sample on the request's stride grid."""
    x = region.x + (request.x - region.x) % step
    y = region.y + (request.y - region.y) % step
    return Rect.from_bounds(x, y, region.right, region.bottom)


def bounding_rect_of_mask(mask: np.ndarray) -> Rect:
    """Tightest Rect covering every True cell of a 2D boolean mask.

    An all-False mask gives Rect(0, 0, 0, 0): empty, at the origin, rather
    than a sentinel the caller has to remember to check for specially.
    """
    if mask.ndim != 2:
        raise ValueError(f"mask must be 2D, got {mask.ndim} dimensions")
    rows = np.flatnonzero(mask.any(axis=1))
    if rows.size == 0:
        return Rect(0, 0, 0, 0)
    cols = np.flatnonzero(mask.any(axis=0))
    return Rect.from_bounds(
        int(cols[0]), int(rows[0]), int(cols[-1]) + 1, int(rows[-1]) + 1
    )


def rect_between(anchor, x: int, y: int, *, square: bool = False) -> Rect:
    """The rect spanned by two pixels, both ends inclusive.

    Inclusive because the two points are *pixels* rather than corners:
    dragging from one pixel to the one beside it spans both, and an exclusive
    convention would span one and read as an off-by-one.

    **Unclipped, which is the whole reason it lives here** rather than on the
    tool that first needed it. A shape is inscribed in the rect the hand
    dragged: clipping to the canvas first and inscribing afterwards gives a
    narrower *whole* ellipse instead of a cropped one, plus a false straight
    edge along the boundary where its own curve was cut. A caller wanting
    document bounds intersects the result.

    `square` constrains to the larger of the two extents, keeping the drag's
    direction, so the constraint grows the shape the way the hand is already moving
    rather than snapping it back toward the anchor.
    """
    ax, ay = anchor
    if square:
        reach = max(abs(x - ax), abs(y - ay))
        x = ax + reach * (1 if x >= ax else -1)
        y = ay + reach * (1 if y >= ay else -1)
    return Rect.from_bounds(min(ax, x), min(ay, y), max(ax, x) + 1, max(ay, y) + 1)


def snap_line_end(anchor, x: int, y: int) -> tuple[int, int]:
    """`(x, y)` snapped to the nearest 45 degrees from `anchor`:
    `snap_angle` with a 45-degree step."""
    return snap_angle(anchor, x, y, 45)


def snap_angle(anchor, x: int, y: int, step_degrees: float) -> tuple[int, int]:
    """`(x, y)` snapped to the nearest ray at a multiple of `step_degrees`
    from `anchor`.

    The result is the point on the snapped ray nearest the pointer. On the
    eight 45-degree rays that is exact in integers: a shallow drag keeps its
    full horizontal reach, and a diagonal one takes the mean of the two
    extents rather than the larger, which would leave the diagonal alone
    overshooting the pointer while every other direction tracked it. Any
    other ray (15 or 30 degrees, say) passes through few integer points, so
    there the result is the pixel nearest the pointer's projection onto the
    ideal ray, not a point exactly on it.

    A zero-length drag returns the anchor rather than raising: pressing
    without moving is a gesture, not an error.
    """
    ax, ay = anchor
    dx, dy = x - ax, y - ay
    if dx == 0 and dy == 0:
        return (ax, ay)
    reach_x, reach_y = abs(dx), abs(dy)
    ray = round(math.degrees(math.atan2(dy, dx)) / step_degrees) * step_degrees
    folded = ray % 90
    if math.isclose(folded, 0, abs_tol=1e-9) or math.isclose(folded, 90, abs_tol=1e-9):
        return (x, ay) if reach_x >= reach_y else (ax, y)
    if math.isclose(folded, 45, abs_tol=1e-9):
        reach = (reach_x + reach_y) // 2
        return (ax + reach * (1 if dx >= 0 else -1), ay + reach * (1 if dy >= 0 else -1))
    cos_r, sin_r = math.cos(math.radians(ray)), math.sin(math.radians(ray))
    along = dx * cos_r + dy * sin_r
    return (ax + round(along * cos_r), ay + round(along * sin_r))


def line_points(x0: int, y0: int, x1: int, y1: int) -> list[tuple[int, int]]:
    """Every integer point from (x0,y0) to (x1,y1) inclusive, by Bresenham.

    Integer-only on purpose: a float-stepped line rounds inconsistently at the
    two ends, so drawing A to B and B to A leave different pixels set, and the
    difference only shows up as a one-pixel wobble when a user retraces a
    stroke.
    """
    dx = abs(x1 - x0)
    dy = -abs(y1 - y0)
    step_x = 1 if x0 < x1 else -1
    step_y = 1 if y0 < y1 else -1
    error = dx + dy
    points = []
    while True:
        points.append((x0, y0))
        if x0 == x1 and y0 == y1:
            return points
        doubled = 2 * error
        if doubled >= dy:
            error += dy
            x0 += step_x
        if doubled <= dx:
            error += dx
            y0 += step_y


@dataclass(frozen=True)
class MirrorAxes:
    """Where the two mirror lines sit, once either is moved off the image's
    centre.

    **Each line is held in half pixels**: `x2` puts the vertical line at
    scene `x = x2 / 2`, and `y2` the horizontal one at `y = y2 / 2`, so the
    pixel map stays the integer reflection `x2 - 1 - x` and a line sits
    either on a pixel edge (even) or through a pixel centre (odd), the two
    cases the centre line already has. None is the centre, where the value
    is the image's own extent.

    **A moved line belongs to the size it was placed at**, recorded as
    `size`; at any other size both lines read as centred. Crop, resize,
    canvas size and rotation each move content differently, and the lines
    are not in the history, so a line carried through each of them would
    still go wrong on undo. Resolved at every use instead, so undoing a crop
    brings a moved line back, and the overlay and the tools cannot disagree.
    """

    x2: int | None = None
    y2: int | None = None
    size: Size | None = None

    def lines(self, size: Size) -> tuple[int, int]:
        """`(x2, y2)` at `size`: each moved value where it was placed at this
        size, else the extent, which is the centre line."""
        if self.size != size:
            return size.w, size.h
        return (
            size.w if self.x2 is None else self.x2,
            size.h if self.y2 is None else self.y2,
        )

    def with_line(self, axis: str, line2: int, size: Size) -> MirrorAxes:
        """These axes with one line placed at `line2` half pixels at `size`:
        the vertical line for `axis` "x", the horizontal one for "y".

        Clamped to `1..2 * extent - 1`, so the line stays on the image. The
        other line keeps its moved value only if that was placed at `size`
        too; one placed at another size reads as centred there, and keeping
        it would bring it back off-centre at the wrong size. A line on the
        centre is stored as None and both as `CENTRED`, so a line dragged
        back to the middle compares equal to one never moved.
        """
        extent = size.w if axis == "x" else size.h
        line2 = max(1, min(2 * extent - 1, int(line2)))
        kept = self if self.size == size else CENTRED
        x2 = line2 if axis == "x" else kept.x2
        y2 = line2 if axis == "y" else kept.y2
        x2 = None if x2 == size.w else x2
        y2 = None if y2 == size.h else y2
        if x2 is None and y2 is None:
            return CENTRED
        return MirrorAxes(x2, y2, size)


#: Both lines on the image's centre, at every size.
CENTRED = MirrorAxes()


@dataclass(frozen=True)
class LatticeAnchor:
    """Where the tiling lattice's origin sits, once moved off the document's.

    The anchor moves no copy: a lattice of translations is a group, so a
    point's set of copies is the same wherever its origin is. What it moves
    is every choice of one representative per cell, so the overlay's lines,
    the dither and spray lookup and a gradient's wrap seam line up with art
    already in the image.

    **Size-bound for the same reason `MirrorAxes` is**: it marks a spot in
    the content, it is not in the history, and crop, resize, canvas size and
    rotation each move content their own way. At any size other than the one
    it was placed at it reads as the origin, so undoing a crop brings it back.
    """

    x: int = 0
    y: int = 0
    size: Size | None = None

    @classmethod
    def placed(cls, x: int, y: int, size: Size) -> LatticeAnchor:
        """An anchor at `(x, y)` on an image of `size`, stored as `ORIGIN` at
        `(0, 0)` so one typed back to the origin compares equal to one never
        set."""
        if x == 0 and y == 0:
            return ORIGIN
        return cls(int(x), int(y), size)

    def at(self, size: Size) -> tuple[int, int]:
        """`(x, y)` at `size`: where it was placed at this size, else `(0, 0)`."""
        if self.size != size:
            return 0, 0
        return self.x, self.y


#: The lattice anchored at the document origin, at every size.
ORIGIN = LatticeAnchor()


@dataclass(frozen=True)
class Symmetry:
    """Which lines a stroke is mirrored across, and the lattice it is tiled
    on.

    **Named the way Flip Horizontal is**: that command is `np.flip(axis=1)`, a
    left/right swap, so `horizontal` mirrors left/right across the vertical
    mirror line and `vertical` mirrors top/bottom across the horizontal one.
    Each line is the image's centre line unless `axes` moves it.

    Two formulas, one per question, and they differ on purpose. A *pixel*
    maps to `x2 - 1 - x` (and `y2 - 1 - y`) for either parity, where
    `(x2, y2)` is `axes.lines(size)`: `(w, h)` while centred, the pixel
    mirror `np.flip` itself performs. The *line* drawn to show the axis sits
    at `x = x2 / 2` in scene coordinates for either parity: through the
    middle of a column when `x2` is odd, which maps onto itself, and on the
    pixel edge between two columns when it is even.

    **Tiling repeats a stroke on a lattice of translations**, named the same
    way: `tile_horizontal` repeats left/right, `tile_vertical` up/down. The
    copies are every mirror image, each moved by every lattice vector, so
    mirroring and tiling together paint a symmetric seamless tile. Where the
    copies land does not depend on an origin, but a pattern looked up across
    them (the dither, a gradient's cell, the overlay's lines) needs one:
    `anchor`, the document origin unless moved, read through `lattice_anchor`.

    **The interval on each axis is the image's own extent unless set**, which
    is wrap: a stroke off one edge continues at the other. A narrower one
    repeats a stroke across the image, and `shift` moves each lattice row
    along by that many pixels more than the row above, a brick bond. The
    shift needs both axes tiled; with one it would tilt a row of copies into
    a diagonal nobody asked for, so it is ignored there. An interval below 1
    is refused at construction, the one place it is checked.

    **A count limits an axis to a run**: `count_horizontal` copies left to
    right and `count_vertical` top to bottom, each counting the dab itself,
    so 3 is the dab and the next two lattice steps right (or down) of it.
    None is unlimited, the whole lattice. The run counts from the dab, not
    from `anchor`, which still moves no copy. A mirror image's run goes the
    mirrored way, so Mirror with a run of 3 to the right gives the mirror
    image a run of 3 to the left, and its shifted rows lean the mirrored way
    too (`row_step`), an exact mirror of the primary's brick wall. A count
    of 1 is the dab alone, which is that axis untiled: `periods` gives None
    there, so gluing, the pattern lookup and the copy bound all treat it as
    off. A finite run is not a torus, so a finite axis never glues. The
    shift needs both axes alike, both finite or both unlimited: with one of
    each, every row's run would slide along and the copies would form a
    diagonal band, so it is ignored there too. A count below 1 is refused at
    construction, as an interval is.

    **`axes` comes last and defaults to `CENTRED`**, so every positional
    construction still builds and compares equal while the lines are
    centred. It is carried with the flags because every copy and every
    pattern lookup has to read the same lines the stroke latched. `anchor`
    follows it and defaults to `ORIGIN` for the same reason, and the two
    counts follow that and default to None, unlimited.
    """

    horizontal: bool = False
    vertical: bool = False
    tile_horizontal: bool = False
    tile_vertical: bool = False
    interval_horizontal: int | None = None
    interval_vertical: int | None = None
    shift: int = 0
    axes: MirrorAxes = CENTRED
    anchor: LatticeAnchor = ORIGIN
    count_horizontal: int | None = None
    count_vertical: int | None = None

    def __post_init__(self) -> None:
        for name in (
            "interval_horizontal",
            "interval_vertical",
            "count_horizontal",
            "count_vertical",
        ):
            value = getattr(self, name)
            if value is not None and value < 1:
                raise ValueError(f"{name} must be at least 1 or None, got {value}")

    @property
    def active(self) -> bool:
        return self.horizontal or self.vertical or self.tiling

    @property
    def tiling(self) -> bool:
        return self.tile_horizontal or self.tile_vertical

    def periods(self, size: Size) -> tuple[int | None, int | None]:
        """`(px, py)`, the lattice step on each axis, None where it does not tile.

        The interval set for that axis, else the image's own width or height,
        so a stroke off one edge continues at the other. The one place a
        period is decided: everything downstream (`glued`, `copy_bound`,
        `symmetry_copies`, `PatternLattice`) reads it from here. An empty
        extent has no period, since there is no canvas to repeat, and a zero
        step would divide by zero. Nor does an axis whose count is 1: a run
        of the dab alone is that axis untiled.
        """
        return (
            (self.interval_horizontal or size.w)
            if self.tile_horizontal and size.w and self.count_horizontal != 1
            else None,
            (self.interval_vertical or size.h)
            if self.tile_vertical and size.h and self.count_vertical != 1
            else None,
        )

    def counts(self, size: Size) -> tuple[int | None, int | None]:
        """`(nx, ny)`, the run length on each axis that tiles with a period,
        None where it is unlimited or does not tile (a count of 1 among
        them, since `periods` has none there). Every decision about runs
        reads this rather than the raw fields."""
        px, py = self.periods(size)
        return (
            None if px is None else self.count_horizontal,
            None if py is None else self.count_vertical,
        )

    def row_shift(self, size: Size) -> int:
        """How far each lattice row sits along from the row above, in
        `[0, px)`: `shift` reduced modulo the horizontal period when both
        axes tile and are both finite or both unlimited, else 0. Lattice row
        `k` (at `ty = k * py`) is moved `k * row_shift` in x. On a finite run
        too it is the brick meaning, so a shift of a whole period (16 at
        interval 16) stacks the rows straight, as it does unlimited."""
        px, py = self.periods(size)
        if px is None or py is None:
            return 0
        nx, ny = self.counts(size)
        if (nx is None) != (ny is None):
            return 0
        return self.shift % px

    def row_step(self, size: Size, flip_h: bool = False, flip_v: bool = False) -> int:
        """How far the mirror image flipped `flip_h`/`flip_v` moves its row
        `k` (at `ty = k * py`) along: `k * row_step` in x.

        `row_shift` on an unlimited lattice, where every image shares the
        lattice's translations. On a counted one each image has its own run,
        and an image flipped on one axis alone takes the shift negated, so
        its run is the exact mirror of the primary's: `(a * px + b *
        row_step, b * py)` over the image's own run indices `(a, b)`, which
        is the primary's `(i * px + j * shift, j * py)` with both components
        negated on each flipped axis. The
        lattice's own step would make it a different brick wall, and its
        doubling would carry the rows the other way from the steps across.
        The pattern lookup is unaffected: under a mirror its `step_x`
        divides `2 * shift`, the difference between the two steps.
        """
        shift = self.row_shift(size)
        if shift and flip_h != flip_v and self.counts(size) != (None, None):
            return -shift
        return shift

    def lattice_anchor(self, size: Size) -> tuple[int, int]:
        """`(ax, ay)`, the lattice origin at `size`: `anchor` resolved there,
        with 0 on an axis that does not tile. The one place this is decided.

        An untiled axis ignores its anchor because there the lookup is the
        mirror fold, and an anchor would only shift its dither with no lattice
        there to justify it."""
        ax, ay = self.anchor.at(size)
        px, py = self.periods(size)
        return (0 if px is None else ax), (0 if py is None else ay)

    def glued(self, size: Size) -> tuple[bool, bool]:
        """Per axis, whether the lattice holds the translation taking one edge
        onto the other: `(w, 0)` for left/right, `(0, h)` for top/bottom.

        Gluing is what lets a source read or a flood leaving the image on that
        axis come back in at the opposite edge; an unglued axis stays planar.
        It is a lattice question rather than the toggle. Left/right is glued
        when the horizontal period divides the width. Top/bottom needs the
        vertical period to divide the height and, with a shift, the shift
        gathered over the `h / py` rows between the edges to be whole
        horizontal periods, or the edge they join is offset sideways. At the
        image size with no shift both always hold, so there gluing is the
        toggle. An axis with a count (`counts`) is never glued, whatever its
        interval: a finite run is not a torus. The other axis keeps its rule,
        and with one axis finite the shift is 0, so `(0, h)` stays a step of
        whole rows inside an unlimited vertical run.
        """
        px, py = self.periods(size)
        nx, ny = self.counts(size)
        shift = self.row_shift(size)
        return (
            px is not None and nx is None and size.w % px == 0,
            py is not None
            and ny is None
            and size.h % py == 0
            and (shift == 0 or (size.h // py) * shift % px == 0),
        )

    def copy_bound(self, size: Size, reach: int) -> int:
        """An upper bound on how many copies `symmetry_copies` gives a dab of
        half-side `reach` anywhere, on the image or off it.

        Position-free, so a press can refuse before painting and a hover can
        decide before building ghosts. Per tiled axis the box sweeps
        `extent - 1 + 2 * reach` pixels, so it meets at most
        `floor((extent - 1 + 2 * reach) / p) + 1` lattice points, plus one for
        the untranslated copy, which is kept even when it lies outside them
        (a press out on the ring of tile copies); 1 on an axis that does not
        tile. Times the mirror image count. A shift does not change it: each
        lattice row is still one arithmetic progression of step `px`, merely
        started elsewhere, and meets the box as often. It overstates with
        both axes tiled, where the product counts that untranslated copy once
        per axis, and most on a tiny odd image, whose wrapped mirror images
        coincide and are deduplicated: erring high costs only an earlier
        refusal. On an axis with a count (`counts`) the run holds at most
        that many, the untranslated copy among them, so the smaller of the
        two; a short run lifts the refusal on a tiny image.
        """
        count = (2 if self.horizontal else 1) * (2 if self.vertical else 1)
        extents = (size.w, size.h)
        for extent, period, run in zip(extents, self.periods(size), self.counts(size)):
            if period is not None:
                along = (extent - 1 + 2 * reach) // period + 2
                count *= along if run is None else min(run, along)
        return count


#: Mirror nothing: what a context built without a symmetry setting carries.
NO_SYMMETRY = Symmetry()


def mirror_flips(symmetry: Symmetry) -> tuple[tuple[bool, bool], ...]:
    """The `(flip_h, flip_v)` pair of every mirror image `symmetry` makes,
    the identity `(False, False)` first, then left/right, top/bottom and
    both, as the flags allow.

    Reads `horizontal` and `vertical` only, never `active` or the tile flags,
    so a tiling-only setting gives the identity alone.
    """
    flips = [(False, False)]
    if symmetry.horizontal:
        flips.append((True, False))
    if symmetry.vertical:
        flips.append((False, True))
    if symmetry.horizontal and symmetry.vertical:
        flips.append((True, True))
    return tuple(flips)


def mirror_lines(size: Size, symmetry: Symmetry) -> tuple[int, int]:
    """`(x2, y2)`, the sums the pixel mirror `x2 - 1 - x` (and `y2 - 1 - y`)
    reflects through: `symmetry.axes` resolved at `size`, the image's own
    extents while the lines are centred. The one place every mirror helper
    reads them from."""
    return symmetry.axes.lines(size)


def _mirror_candidates(
    x: int, y: int, size: Size, symmetry: Symmetry, even: bool
) -> list[tuple[int, int, bool, bool]]:
    """`mirror_positions` before it deduplicates: one entry per mirror flip,
    in `mirror_flips` order, each at its parity position."""
    x2, y2 = mirror_lines(size, symmetry)
    # The pixel map `x2 - 1 - x`, or `x2 - x` for an even dab's anchor.
    back = 0 if even else 1
    return [
        (x2 - back - x if flip_h else x, y2 - back - y if flip_v else y, flip_h, flip_v)
        for flip_h, flip_v in mirror_flips(symmetry)
    ]


def mirror_positions(
    x: int, y: int, size: Size, symmetry: Symmetry, even: bool = False
) -> tuple[tuple[int, int, bool, bool], ...]:
    """`(x, y)` and its mirror images under `symmetry`, as
    `(x, y, flipped_h, flipped_v)`, the original always first.

    **`even` says the position anchors an even-sided dab**, whose box spans
    `x - side // 2` to `x - side // 2 + side - 1`, so the pointer pixel is
    the lower-right of its four middle pixels. The pixel mirror
    `p -> x2 - 1 - p` of that box is the same box anchored at `x2 - x`, not
    `x2 - 1 - x`: an odd box is centred on its anchor and an even one half a
    pixel before it, so the mirrored anchor moves by one. Every tip's mask is
    symmetric under both flips, so the unflipped mask stamped there is the
    exact mirror of the original. A single pixel, or an odd dab, takes the
    default.

    **Deduplicated on position, keeping the first**, and with the parity
    position that is exact for a dab of either parity: every copy stamps the
    same mask, so one position is one pixel set. A column on an odd `x2`
    maps onto itself, and a dab stamped there twice would, for a tool whose
    coverage adds rather than takes a maximum, lay down twice the ink the
    user asked for exactly on the axis. An even dab is its own twin only on
    an even `x2`, straddling the line; on an odd `x2` it never is, and its
    twin one column over is a distinct pixel set, kept.

    **A mirror image off the image is kept**, as an off-image press is: with
    a moved line one can land there, and a dab centred off the image can
    still reach it by its half-width.
    """
    seen: set[tuple[int, int]] = set()
    out = []
    for candidate in _mirror_candidates(x, y, size, symmetry, even):
        key = candidate[:2]
        if key in seen:
            continue
        seen.add(key)
        out.append(candidate)
    return tuple(out)


def mirror_rect(rect: Rect, size: Size, symmetry: Symmetry, flip_h: bool, flip_v: bool) -> Rect:
    """`rect`'s mirror image under the pixel map `mirror_positions` applies,
    flipped as `flip_h`/`flip_v` say: `x' = x2 - rect.right` on a flipped
    axis, the extent unchanged.

    Not built from `mirror_positions` on the corners: that deduplicates a
    corner on the centre column of an odd width, which a rect reaching past
    the centre column still needs mirrored.
    """
    x2, y2 = mirror_lines(size, symmetry)
    return Rect(
        x2 - rect.right if flip_h else rect.x,
        y2 - rect.bottom if flip_v else rect.y,
        rect.w,
        rect.h,
    )


def symmetry_source(rect: Rect, size: Size, symmetry: Symmetry) -> Rect:
    """`rect` cut to the part of a shape worth sampling, since some copy of
    it can land on the image.

    On an axis that does not tile, that is `rect` clipped to the bounding box
    of the document and its mirror images. With the centre lines every
    mirror image of the document is the document, so with tiling off this is
    `rect.intersect(document)` exactly. A moved line's mirror image of the
    document overhangs it, and a shape off the image there can still have a
    copy landing on it.

    **On a tiled axis the rect keeps its own extent**, since a lattice
    translation can bring a part off the image back onto it: a shape dragged
    half off the right edge with wrap lands its off-image half at the left.
    """
    document = Rect.from_size(size)
    bound = document
    for flip_h, flip_v in mirror_flips(symmetry)[1:]:
        bound = bound.union(mirror_rect(document, size, symmetry, flip_h, flip_v))
    px, py = symmetry.periods(size)
    bound = Rect.from_bounds(
        rect.x if px is not None else bound.x,
        rect.y if py is not None else bound.y,
        rect.right if px is not None else bound.right,
        rect.bottom if py is not None else bound.bottom,
    )
    return rect.intersect(bound)


#: How many lattice translates `symmetry_union` places one at a time before it
#: folds them, or doubles a finite run. Placing keeps a narrow rect per copy, worth
#: it for a shape across an edge or a corner (at most 4 translates); past that each
#: costs a whole shape, the fold one pass at any count and doubling about log2(N).
MAX_PLACED_COPIES = 16

#: Past this tiled window area (pixels) a preview shows the untranslated copies alone:
#: measured, the worst preview move (Mirror both plus wrap) stays under 31 ms below about 7.2M.
MAX_PREVIEW_WINDOW = 6_000_000


class SymmetryUnion(NamedTuple):
    """What `symmetry_union` returns.

    `window` is the bounding box of every copy clipped to the document;
    `arrays` holds each input combined over it, in the input's order and
    dtype; `rects` is each copy's clipped rect, deduplicated, the primary's
    first when it reaches the document, for invalidating each copy rather
    than the gap between them. Copies folded or doubled rather than placed
    give `(window,)`.
    """

    window: Rect
    arrays: tuple[np.ndarray, ...]
    rects: tuple[Rect, ...]


def symmetry_union(
    source: Rect,
    arrays,
    size: Size,
    symmetry: Symmetry,
    *,
    max_placed: int = MAX_PLACED_COPIES,
) -> SymmetryUnion | None:
    """Arrays built once over `source`, placed at every copy `symmetry` makes
    of it and combined by element-wise maximum over one window clipped to the
    document; None when no copy reaches the document.

    **Two stages, mirrors then the lattice**, because a copy is a mirror image
    moved by a lattice translation, and the mirror images are few while the
    translations are not bounded (interval 1 on a large image is one per
    pixel). The mirror stage places each array (bool, uint8 or float32,
    shaped `(source.h, source.w)`) at `source` and, for each non-identity
    entry of `mirror_flips`, `np.flip`ped on the matching axes at
    `mirror_rect(source, ...)`. Exact by construction, where rasterising again
    at the mirrored rect would be exact only if the rasteriser were itself
    reflection-symmetric. The maximum is the union of a set and its mirror,
    so the result is symmetric however the copies overlap, where a sum
    doubles the overlap and "last copy wins" depends on the order. Each copy
    is clipped to the document on an axis that does not tile, and kept whole
    on one that does, since a translation can bring it back.

    With tiling off that is the whole answer. With no mirror flag either,
    `window` is `source` clipped to the document and each array is that crop
    of its input, unchanged: the window and masks a tool built before
    mirroring existed.

    **The lattice stage then repeats the mirrored window** at every lattice
    translation that meets the document, rows stepped by `row_shift` as
    `symmetry_copies` steps them. Up to `max_placed` translates are placed
    one by one, keeping a rect per copy. Past that the mirrored window is
    folded by maximum into one lattice cell and the cell is tiled back over
    the document. The fold is exact, not an approximation: over an infinite
    lattice the union of the translates is periodic, so it is the periodic
    extension of the folded cell, and both paths give the same pixels. It
    costs one pass over the window and one over the document however small
    the interval. A live preview asks `preview_symmetry` first, which can
    leave the lattice out on a large image.

    **With a count (`Symmetry.counts`) the lattice is not infinite**, so
    neither shortcut holds: the mirror images no longer share one
    translation set, since each image's run goes its own way, and the union
    of a finite run is not periodic. The lattice stage then runs once per
    mirror image, each image moved by its own run as `symmetry_copies` moves
    a dab's, and the results combined by maximum over one window. Up to
    `max_placed` translates of an image are placed one by one; past that a
    finite axis is built by doubling, about `log2(N)` passes for a run of
    `N`, and an unlimited axis beside it folded as above (`_run_union`).
    `rects` keeps every placed rect while every image was placed, else
    `(window,)`. With no count none of this runs: the path above is
    unchanged.
    """
    arrays = tuple(arrays)
    for array in arrays:
        if array.shape[:2] != (source.h, source.w):
            raise ValueError(
                f"array shaped {array.shape} does not match a {source.w}x{source.h} source"
            )
    px, py = symmetry.periods(size)
    tiled = px is not None or py is not None
    copies = _mirror_copies(source, size, symmetry)
    if not copies:
        return None
    if symmetry.counts(size) != (None, None):
        return _counted_union(copies, arrays, size, symmetry, max_placed)
    window = _copies_window(copies)
    if tiled:
        count, _lattice_window = _box_translation_reach(window, size, symmetry, max_placed)
        if not count:
            return None
    combined = []
    for array in arrays:
        out = np.zeros((window.h, window.w) + array.shape[2:], dtype=array.dtype)
        for index, (placed, clipped, flip_h, flip_v) in enumerate(copies):
            axes = tuple(axis for axis, flip in ((1, flip_h), (0, flip_v)) if flip)
            piece = np.flip(array, axis=axes) if axes else array
            piece = piece[clipped.translated(-placed.x, -placed.y).slices()]
            target = out[clipped.translated(-window.x, -window.y).slices()]
            # The first copy is assigned, so a lone primary comes back bit for bit.
            if index == 0:
                target[...] = piece
            else:
                np.maximum(target, piece, out=target)
        combined.append(out)
    rects: list[Rect] = []
    for _placed, clipped, _h, _v in copies:
        if clipped not in rects:
            rects.append(clipped)
    if not tiled:
        return SymmetryUnion(window, tuple(combined), tuple(rects))
    if count <= max_placed:
        translations = _box_translations(window, size, symmetry)
        return _placed_union(window, combined, rects, translations, size)
    return _folded_union(window, combined, size, symmetry)


def preview_symmetry(rect: Rect, size: Size, symmetry: Symmetry) -> Symmetry:
    """What a live preview of a shape spanning `rect` copies it under:
    `symmetry` itself, or with the tile flags off once the tiled union's
    window would pass `MAX_PREVIEW_WINDOW`.

    Copies at opposite edges, or any fold, make that window the whole image,
    and building every copy over it on each mouse move is what a large image
    cannot afford. Off past the limit, the preview is exactly what it is with
    tiling off (the shape and its mirror images, clipped to the image), and
    the commit, which never asks, still lands every copy. Decided from rects
    alone, before the tool samples anything: `symmetry_source`'s whole rect
    on a tiled axis is itself worth sparing.

    **With a count the limit is on passes, not on one window.** The lattice
    stage then runs once per mirror image, and a doubled run costs about
    `log2(N)` passes over its working window where the fold costs one, so
    the sum over images of each `_RunPlan.cost` (window area for a placed
    image, working area times passes for a doubled one, plus the read-back
    where an axis is folded) is held to `MAX_PREVIEW_WINDOW`, which was
    measured on one fold.
    """
    if not symmetry.tiling:
        return symmetry
    source = symmetry_source(rect, size, symmetry)
    if source.is_empty:
        return symmetry
    copies = _mirror_copies(source, size, symmetry)
    if not copies:
        return symmetry
    if symmetry.counts(size) != (None, None):
        cost = 0
        for _placed, clipped, flip_h, flip_v in copies:
            plan = _run_plan(clipped, size, symmetry, flip_h, flip_v, MAX_PLACED_COPIES)
            cost += plan.cost if plan.count else 0
            if cost > MAX_PREVIEW_WINDOW:
                return replace(symmetry, tile_horizontal=False, tile_vertical=False)
        return symmetry
    count, window = _box_translation_reach(
        _copies_window(copies), size, symmetry, MAX_PLACED_COPIES
    )
    if count and window.area > MAX_PREVIEW_WINDOW:
        return replace(symmetry, tile_horizontal=False, tile_vertical=False)
    return symmetry


def _mirror_copies(source: Rect, size: Size, symmetry: Symmetry):
    """`symmetry_union`'s mirror copies of `source` as `(placed, clipped,
    flip_h, flip_v)`, each clipped to the document on an untiled axis and
    kept whole within the copies' bounding box on a tiled one; those that
    clip to nothing dropped."""
    px, py = symmetry.periods(size)
    placements = [
        (mirror_rect(source, size, symmetry, flip_h, flip_v), flip_h, flip_v)
        for flip_h, flip_v in mirror_flips(symmetry)
    ]
    bound = placements[0][0]
    for placed, _h, _v in placements[1:]:
        bound = bound.union(placed)
    clip = Rect.from_bounds(
        bound.x if px is not None else 0,
        bound.y if py is not None else 0,
        bound.right if px is not None else size.w,
        bound.bottom if py is not None else size.h,
    )
    copies = []
    for placed, flip_h, flip_v in placements:
        clipped = placed.intersect(clip)
        if not clipped.is_empty:
            copies.append((placed, clipped, flip_h, flip_v))
    return copies


def _copies_window(copies) -> Rect:
    window = copies[0][1]
    for _placed, clipped, _h, _v in copies[1:]:
        window = window.union(clipped)
    return window


def _box_run(
    box: Rect, size: Size, symmetry: Symmetry, flip_h: bool = False, flip_v: bool = False
) -> tuple[int, Rect, tuple[int, int]]:
    """`_box_translations`' length, the bounding box of its clipped
    translates, and how many lattice steps from `box` itself the farthest
    translate on each axis is, plus one: `(count, placed, (along_x,
    along_y))`, all without building the list.

    One step per lattice row, each row's run of translates taken from its
    offset range's ends, so the cost is the row count, not the translate
    count: a 2500-pixel box at interval 16 on 5000x5000 is ~220k translates
    over ~470 rows, and building that list cost 15 to 35 ms a call. With no
    row step every row has the same run, so only the first and last are
    visited and the count is that run times the rows. `along`
    counts from index 0 whether or not `box` itself meets the document, so
    on a finite axis it is the run cut short only at its far end; it is 1 on
    an axis that does not tile and means nothing on an unlimited one.
    """
    px, py = symmetry.periods(size)
    nx, ny = symmetry.counts(size)
    shift = symmetry.row_step(size, flip_h, flip_v)
    count = 0
    left, top, right, bottom = size.w, size.h, 0, 0
    a_low = a_high = b_low = b_high = 0
    rows = _run_box_offsets(box.y, box.bottom, size.h, py, ny, flip_v)
    ends = not shift and len(rows) > 2
    for ty in (rows[0], rows[-1]) if ends else rows:
        step = ty // py * shift if shift else 0
        run = _run_box_offsets(box.x + step, box.right + step, size.w, px, nx, flip_h)
        if not run:
            continue
        count += len(run)
        left = min(left, max(0, box.x + step + run[0]))
        right = max(right, min(size.w, box.right + step + run[-1]))
        top = min(top, max(0, box.y + ty))
        bottom = max(bottom, min(size.h, box.bottom + ty))
        if px is not None:
            a_low, a_high = min(a_low, run[0] // px), max(a_high, run[-1] // px)
        if py is not None:
            b_low, b_high = min(b_low, ty // py), max(b_high, ty // py)
    if ends:
        count = count // 2 * len(rows)
    along = (a_high - a_low + 1, b_high - b_low + 1)
    return count, Rect.from_bounds(left, top, right, bottom), along


def _unplaced_window(box: Rect, placed: Rect, size: Size, symmetry: Symmetry) -> Rect:
    """The window `symmetry_union`'s lattice stage returns when it does not
    place each translate: the document on an unlimited axis, `box` on an
    axis that does not tile, and on a finite axis `placed`, the bounding box
    of the run's clipped translates."""
    px, py = symmetry.periods(size)
    nx, ny = symmetry.counts(size)

    def span(lo, hi, placed_lo, placed_hi, period, count, extent):
        if period is None:
            return lo, hi
        return (0, extent) if count is None else (placed_lo, placed_hi)

    x0, x1 = span(box.x, box.right, placed.x, placed.right, px, nx, size.w)
    y0, y1 = span(box.y, box.bottom, placed.y, placed.bottom, py, ny, size.h)
    return Rect.from_bounds(x0, y0, x1, y1)


def _box_translation_reach(
    box: Rect,
    size: Size,
    symmetry: Symmetry,
    max_placed: int,
    flip_h: bool = False,
    flip_v: bool = False,
) -> tuple[int, Rect]:
    """`len(_box_translations(box, ...))` counted without building the list,
    and the window `symmetry_union`'s lattice stage returns for it: the
    bounding box of the clipped translates when there are `max_placed` or
    fewer, else `_unplaced_window` (with no count, the fold's: the document
    on a tiled axis, `box` on an untiled one). `flip_h`/`flip_v` say which
    way a mirror image's runs go, and mean nothing with no count."""
    count, placed, _along = _box_run(box, size, symmetry, flip_h, flip_v)
    if count > max_placed:
        return count, _unplaced_window(box, placed, size, symmetry)
    return count, placed


def _box_translations(
    box: Rect, size: Size, symmetry: Symmetry, flip_h: bool = False, flip_v: bool = False
) -> list[tuple[int, int]]:
    """Every lattice translation `(tx, ty)` moving `box` to meet the
    document, row by row (`ty`, then `tx`, each ascending), lattice row `k`
    stepped `k * row_step` along as `symmetry_copies` steps it. On an axis
    with a count only the run's, the mirrored way where `flip_h`/`flip_v`
    say the image is flipped, as `_run_offsets` cuts a dab's."""
    px, py = symmetry.periods(size)
    nx, ny = symmetry.counts(size)
    shift = symmetry.row_step(size, flip_h, flip_v)
    out = []
    for ty in _run_box_offsets(box.y, box.bottom, size.h, py, ny, flip_v):
        step = ty // py * shift if shift else 0
        for tx in _run_box_offsets(box.x + step, box.right + step, size.w, px, nx, flip_h):
            out.append((tx + step, ty))
    return out


def _placed_union(window, combined, rects, translations, size) -> SymmetryUnion:
    """`symmetry_union`'s lattice stage one translate at a time: each placed
    by maximum, and each mirror copy's rect under each translation kept,
    the untranslated ones first so the primary still leads."""
    document = Rect.from_size(size)
    pieces = []
    for tx, ty in translations:
        moved = window.translated(tx, ty)
        pieces.append((moved, moved.intersect(document)))
    out_window = pieces[0][1]
    for _moved, clipped in pieces[1:]:
        out_window = out_window.union(clipped)
    arrays = []
    for array in combined:
        out = np.zeros((out_window.h, out_window.w) + array.shape[2:], dtype=array.dtype)
        for moved, clipped in pieces:
            piece = array[clipped.translated(-moved.x, -moved.y).slices()]
            target = out[clipped.translated(-out_window.x, -out_window.y).slices()]
            np.maximum(target, piece, out=target)
        arrays.append(out)
    placed_rects: list[Rect] = []
    for tx, ty in sorted(translations, key=lambda t: t != (0, 0)):
        for rect in rects:
            clipped = rect.translated(tx, ty).intersect(document)
            if not clipped.is_empty and clipped not in placed_rects:
                placed_rects.append(clipped)
    return SymmetryUnion(out_window, tuple(arrays), tuple(placed_rects))


def _fold_max(array: np.ndarray, origin: int, period: int, axis: int) -> np.ndarray:
    """`array`, whose index `i` on `axis` sits at coordinate `origin + i`,
    folded by maximum onto `period` entries, entry `c` taking every index
    whose coordinate is `c` modulo `period`: zero padded out to whole periods
    aligned to coordinate 0, reshaped, and reduced."""
    before = origin - origin // period * period
    after = -(before + array.shape[axis]) % period
    pad = [(0, 0)] * array.ndim
    pad[axis] = (before, after)
    padded = np.pad(array, pad)
    shape = padded.shape[:axis] + (-1, period) + padded.shape[axis + 1 :]
    return padded.reshape(shape).max(axis=axis)


def _folded_union(window, combined, size, symmetry) -> SymmetryUnion:
    """`symmetry_union`'s lattice stage as a fold, for any number of
    translates.

    A point's canonical coordinates on the translation lattice are row
    `k = y // py`, `y' = y - k * py`, `x' = (x - k * shift) % px`, the
    identity on an axis that does not tile. Each array is folded into that
    one cell by maximum, then read back over the window, which is the
    document on a tiled axis and the mirrored window on an untiled one. No
    per-pixel index arrays: with no shift each axis is a pad, a reshape and a
    `max`, and the read-back an `np.tile`; with a shift the window is taken
    in bands of `py` rows, each folded at its own row's offset, and read back
    one rolled band per lattice row. This is the translation lattice alone:
    `PatternLattice`'s narrower `step_x` under a mirror is a property of the
    pattern lookup, not of where copies land.
    """
    px, py = symmetry.periods(size)
    shift = symmetry.row_shift(size)
    out_window = Rect.from_bounds(
        0 if px is not None else window.x,
        0 if py is not None else window.y,
        size.w if px is not None else window.right,
        size.h if py is not None else window.bottom,
    )
    arrays = []
    for array in combined:
        extra = array.shape[2:]
        if shift:
            cell = np.zeros((py, px) + extra, dtype=array.dtype)
            for k in range(window.y // py, (window.bottom - 1) // py + 1):
                top, bottom = max(window.y, k * py), min(window.bottom, (k + 1) * py)
                band = array[top - window.y : bottom - window.y]
                rows = cell[top - k * py : bottom - k * py]
                np.maximum(rows, _fold_max(band, window.x - k * shift, px, 1), out=rows)
            out = np.empty((size.h, size.w) + extra, dtype=array.dtype)
            across = -(-size.w // px)
            for k in range(-(-size.h // py)):
                top, bottom = k * py, min(size.h, (k + 1) * py)
                rolled = np.roll(cell[: bottom - top], k * shift % px, axis=1)
                tiled = np.tile(rolled, (1, across) + (1,) * len(extra))
                out[top:bottom] = tiled[:, : size.w]
        else:
            cell = array
            if px is not None:
                cell = _fold_max(cell, window.x, px, 1)
            if py is not None:
                cell = _fold_max(cell, window.y, py, 0)
            reps = (-(-out_window.h // py) if py else 1, -(-out_window.w // px) if px else 1)
            out = np.tile(cell, reps + (1,) * len(extra))[: out_window.h, : out_window.w]
        arrays.append(out)
    return SymmetryUnion(out_window, tuple(arrays), (out_window,))


class _RunPlan(NamedTuple):
    """How `symmetry_union` builds one mirror image's run: `count` translates
    meet the document; `window` is what it returns; `work` is the working
    window of the doubling, None when each translate is placed; `passes` is
    `(step_x, step_y, n)` per finite axis, rows first; `cost` estimates the
    pixels touched, for the preview's limit."""

    count: int
    window: Rect
    work: Rect | None
    passes: tuple[tuple[int, int, int], ...]
    cost: int


def _run_plan(
    box: Rect, size: Size, symmetry: Symmetry, flip_h: bool, flip_v: bool, max_placed: int
) -> _RunPlan:
    """The `_RunPlan` for the mirror image at `box`, flipped as
    `flip_h`/`flip_v` say, under a symmetry with a count.

    Up to `max_placed` translates are placed, costing their window once.
    Past that each finite axis is built by doubling from `box` itself, in
    the direction its run goes, over `along` steps (the run cut at its far
    end, past which nothing meets the document), and an unlimited axis is
    folded afterwards. With `T` the translations doubling makes, the
    working window is `bbox(box + T) & bbox(document - T)` on a finite axis,
    the reasoning in `_run_union`, and `box` itself on an unlimited one.
    Every step goes the run's way from `box`, and with `row_step` mirroring
    the shift the steps across and down point the same way in x, so a finite
    axis's working window is bounded by `box` and the document together.
    """
    count, placed, (along_x, along_y) = _box_run(box, size, symmetry, flip_h, flip_v)
    if count <= max_placed:
        return _RunPlan(count, placed, None, (), placed.area)
    px, py = symmetry.periods(size)
    nx, ny = symmetry.counts(size)
    shift = symmetry.row_step(size, flip_h, flip_v)
    window = _unplaced_window(box, placed, size, symmetry)
    passes = []
    if ny is not None:
        sign = -1 if flip_v else 1
        passes.append((sign * shift, sign * py, along_y))
    if nx is not None:
        sign = -1 if flip_h else 1
        passes.append((sign * px, 0, along_x))

    def span(lo, hi, extent, axis, unlimited):
        if unlimited:
            return lo, hi
        low = sum(min(0, step[axis] * (step[2] - 1)) for step in passes)
        high = sum(max(0, step[axis] * (step[2] - 1)) for step in passes)
        return max(lo + low, -high), min(hi + high, extent - low)

    unlimited_x = px is not None and nx is None
    unlimited_y = py is not None and ny is None
    x0, x1 = span(box.x, box.right, size.w, 0, unlimited_x)
    y0, y1 = span(box.y, box.bottom, size.h, 1, unlimited_y)
    work = Rect.from_bounds(x0, y0, x1, y1)
    doublings = sum((n - 1).bit_length() for _sx, _sy, n in passes)
    cost = work.area * doublings + (window.area if unlimited_x or unlimited_y else 0)
    return _RunPlan(count, window, work, tuple(passes), max(cost, window.area))


def _counted_union(copies, arrays, size, symmetry, max_placed) -> SymmetryUnion | None:
    """`symmetry_union`'s lattice stage under a count, once per mirror image.

    Each image has its own run (the mirrored way on a flipped axis), so the
    images cannot share one translation set as they do on an unlimited
    lattice: each is moved by its own, placed or doubled as `_run_plan`
    says, and the results combined by maximum over one window. `rects` is
    every placed rect, each image's untranslated one before its translates
    and the primary's first, while every image was placed; the one window as
    soon as any was not.
    """
    parts = []
    every_placed = True
    for placed, clipped, flip_h, flip_v in copies:
        plan = _run_plan(clipped, size, symmetry, flip_h, flip_v, max_placed)
        if not plan.count:
            continue
        axes = tuple(axis for axis, flip in ((1, flip_h), (0, flip_v)) if flip)
        crop = clipped.translated(-placed.x, -placed.y).slices()
        pieces = [(np.flip(array, axis=axes) if axes else array)[crop] for array in arrays]
        if plan.work is None:
            translations = _box_translations(clipped, size, symmetry, flip_h, flip_v)
            parts.append(_placed_union(clipped, pieces, [clipped], translations, size))
        else:
            every_placed = False
            parts.append(_run_union(clipped, pieces, plan, size, symmetry))
    if not parts:
        return None
    window = parts[0].window
    for part in parts[1:]:
        window = window.union(part.window)
    combined = parts[0].arrays
    if len(parts) > 1:
        combined = []
        for index, array in enumerate(arrays):
            out = np.zeros((window.h, window.w) + array.shape[2:], dtype=array.dtype)
            for part in parts:
                target = out[part.window.translated(-window.x, -window.y).slices()]
                np.maximum(target, part.arrays[index], out=target)
            combined.append(out)
    if not every_placed:
        return SymmetryUnion(window, tuple(combined), (window,))
    rects: list[Rect] = []
    for part in parts:
        for rect in part.rects:
            if rect not in rects:
                rects.append(rect)
    return SymmetryUnion(window, tuple(combined), tuple(rects))


def _run_union(box, pieces, plan, size, symmetry) -> SymmetryUnion:
    """One mirror image's run built by doubling: the image at `box`, then
    `U | (U + k * step)` along each finite axis (rows first) until the run's
    `n` steps are covered, for any `n` (`_double`), then any unlimited axis
    folded with `_fold_max` and tiled back over the document as
    `_folded_union` does it. Separable, since with one axis unlimited there
    is no shift, so the unlimited axis is never laid out as translates.

    **Exact in the working window** `bbox(box + T) & bbox(document - T)`,
    `T` every translation the doubling makes: a pixel matters at a step only
    if it lies in `box + T_done` and the steps still to come, a subset of
    `T`, can carry it onto the document. Clipping a pass to the document
    alone would be wrong: a source hanging off the left whose run carries
    it onto the image would lose its off-image part before a later step
    brings it in.
    """
    px, py = symmetry.periods(size)
    nx, ny = symmetry.counts(size)
    unlimited_x = px is not None and nx is None
    unlimited_y = py is not None and ny is None
    work, window = plan.work, plan.window
    keep = Rect.from_bounds(
        work.x if unlimited_x else window.x,
        work.y if unlimited_y else window.y,
        work.right if unlimited_x else window.right,
        work.bottom if unlimited_y else window.bottom,
    )
    start = box.intersect(work)
    arrays = []
    for piece in pieces:
        extra = piece.shape[2:]
        out = np.zeros((work.h, work.w) + extra, dtype=piece.dtype)
        out[start.translated(-work.x, -work.y).slices()] = piece[
            start.translated(-box.x, -box.y).slices()
        ]
        for step_x, step_y, n in plan.passes:
            _double(out, step_x, step_y, n)
        out = out[keep.translated(-work.x, -work.y).slices()]
        if unlimited_x:
            cell = _fold_max(out, keep.x, px, 1)
            out = np.tile(cell, (1, -(-size.w // px)) + (1,) * len(extra))[:, : size.w]
        if unlimited_y:
            cell = _fold_max(out, keep.y, py, 0)
            out = np.tile(cell, (-(-size.h // py), 1) + (1,) * len(extra))[: size.h]
        arrays.append(out)
    return SymmetryUnion(window, tuple(arrays), (window,))


def _double(array: np.ndarray, step_x: int, step_y: int, n: int) -> None:
    """`array` in place becomes the maximum of itself moved by `k * (step_x,
    step_y)` for `k` in `0..n-1`, within its own frame.

    Doubling, for any `n` rather than only a power of two: with `c` steps
    covered, one more pass moves the whole by `min(c, n - c)` steps, so
    `c` runs 1, 2, 4, ... up to the largest power of two not past `n` and
    then a last pass covers the remainder. Exact, since the maximum is
    idempotent where that last pass overlaps; `(n - 1).bit_length()` passes.
    """
    done = 1
    while done < n:
        k = min(done, n - done)
        _max_shifted(array, k * step_x, k * step_y)
        done += k


def _max_shifted(array: np.ndarray, dx: int, dy: int) -> None:
    """`array[y, x] = max(array[y, x], array[y - dy, x - dx])` in place,
    where both lie in the frame. NumPy buffers the overlapping operands."""
    h, w = array.shape[:2]
    if abs(dx) >= w or abs(dy) >= h:
        return
    target = array[max(dy, 0) : h + min(dy, 0), max(dx, 0) : w + min(dx, 0)]
    source = array[max(-dy, 0) : h + min(-dy, 0), max(-dx, 0) : w + min(-dx, 0)]
    np.maximum(target, source, out=target)


def mirror_fold(coords: np.ndarray, line2: int | None, *, far: bool = False) -> np.ndarray:
    """`coords` folded onto the near side of a mirror line at `line2 / 2`
    (`mirror_lines`' sum, the extent for a centred line), so a coordinate
    and its mirror `line2 - 1 - c` come out equal.

    What keeps a document-anchored pattern (the stipple matrix, the spray's
    position hash) symmetric under mirror painting: looked up through the
    fold, a pixel and its twin read the same threshold, and the near side
    reads exactly what it would unfolded. `far=True` folds onto the far side
    instead, which then reads exactly what it would unfolded: a field whose
    source lies on that side. `None` leaves `coords` alone.

    **A moved line can fold a pixel negative**, where its twin lies off the
    image. Every consumer takes that: the stipple's `% 8` is numpy's
    non-negative remainder, and the position hash masks to `0..255`.
    """
    if line2 is None:
        return coords
    if far:
        return np.maximum(coords, line2 - 1 - coords)
    return np.minimum(coords, line2 - 1 - coords)


def _fold_axis(coords, line2: int, period: int | None, mirrored: bool):
    """One axis of `PatternLattice`'s separable lookup: `coords` reduced
    modulo `period`, then on a mirrored axis the smaller of that and its
    mirror `line2 - 1 - coords` reduced the same way. With no period that
    is `mirror_fold` itself."""
    if period is None:
        return mirror_fold(coords, line2 if mirrored else None)
    reduced = coords % period
    if not mirrored:
        return reduced
    return np.minimum(reduced, (line2 - 1 - coords) % period)


#: Rows per band when a shifted `PatternLattice` maps a whole region (a
#: gradient's `home`, a stipple's gather), so its int32 temporaries stay about
#: 1 MB on a 5000-wide region rather than several region-sized arrays at once.
#: Measured at 5000x5000: 64 rows ran about 15% faster than 256, which beat
#: one band of the whole region.
PATTERN_BAND_ROWS = 64


def pattern_bands(height: int) -> list[slice]:
    """Row slices of at most `PATTERN_BAND_ROWS` covering `0..height`."""
    step = PATTERN_BAND_ROWS
    return [slice(top, min(top + step, height)) for top in range(0, height, step)]


@dataclass(frozen=True)
class PatternLattice:
    """Where a document-anchored pattern (the stipple matrix, the spray's
    position hash) is looked up, so that every copy a symmetry stamps reads
    the same entries as the dab it copies.

    A copy is the primary dab moved by a lattice translation, mirrored first
    when it is a mirror image, so the lookup has to be invariant under every
    one of those maps: a pixel and its image under any of them must come out
    at the same coordinates. Built from `(symmetry, size)` by `of`, at press,
    and latched with the setting.

    **The mirrors reflect through `x2` and `y2`**, `mirror_lines`' sums, so a
    moved line moves the lookup with it; each is the extent while centred.

    **With no shift it is separable**, one function per axis: `c = x % p`
    (left alone on an axis that does not tile), then on a mirrored axis the
    smaller of that and `(x2 - 1 - x) % p`. With no tiling that is
    `mirror_fold` exactly, and at the image size with the lines centred it
    is the identity on the canvas (or `mirror_fold`, mirrored), so wrap and
    mirror painting dither exactly as they did before intervals existed. A
    moved line's twin can leave the image and wrap; the reflection and every
    translation still map the lookup onto itself, so the copies still agree.

    **With a shift it is two dimensional.** A point is reduced onto the
    lattice `<(step_x, 0), (shift, period_y)>`: row `k = y // period_y`,
    `y' = y - k * period_y`, `x' = (x - k * shift) % step_x`; then the
    lexicographic minimum (row first) is taken over the reductions of its
    active mirror images. `step_x` is the horizontal period with no mirror.
    With one it is `gcd(period_x, 2 * shift)`, because reflecting the row
    step `(shift, period_y)` gives `(-shift, period_y)`, which differs from
    it by `(2 * shift, 0)`: a lookup invariant under both the shifted lattice
    and a reflection is forced to be invariant under that difference too. At
    shift 0 the minimum is the separable fold.

    **A moved anchor is a change of coordinates**, `(x - anchor_x, y -
    anchor_y)`, applied before any of the above. The mirror sums move by
    twice the anchor, `x2 - 2 * anchor_x`, because the reflection
    `x -> x2 - 1 - x` written in the moved coordinates is
    `x' -> (x2 - 2 * anchor_x) - 1 - x'`; moving the coordinates alone would
    reflect through the wrong line and the copies would stop agreeing. At the
    origin every method takes the unanchored path unchanged.
    """

    x2: int
    y2: int
    period_x: int | None = None
    period_y: int | None = None
    mirror_x: bool = False
    mirror_y: bool = False
    shift: int = 0
    step_x: int | None = None
    anchor_x: int = 0
    anchor_y: int = 0

    @classmethod
    def of(cls, symmetry: Symmetry, size: Size) -> PatternLattice:
        px, py = symmetry.periods(size)
        shift = symmetry.row_shift(size)
        step = px
        if shift and (symmetry.horizontal or symmetry.vertical):
            step = math.gcd(px, 2 * shift)
        x2, y2 = mirror_lines(size, symmetry)
        ax, ay = symmetry.lattice_anchor(size)
        return cls(x2, y2, px, py, symmetry.horizontal, symmetry.vertical, shift, step, ax, ay)

    @property
    def separable(self) -> bool:
        """Whether `columns` and `rows` answer alone, for an outer product."""
        return self.shift == 0

    @property
    def anchored(self) -> bool:
        return bool(self.anchor_x or self.anchor_y)

    def _unanchored(self) -> PatternLattice:
        """This lattice in the anchor's coordinates: the origin at the anchor,
        the mirror sums moved by twice it."""
        return replace(
            self,
            x2=self.x2 - 2 * self.anchor_x,
            y2=self.y2 - 2 * self.anchor_y,
            anchor_x=0,
            anchor_y=0,
        )

    def columns(self, xs: np.ndarray) -> np.ndarray:
        """The separable lookup's x for document columns `xs`."""
        if self.anchor_x:
            return _fold_axis(
                xs - self.anchor_x, self.x2 - 2 * self.anchor_x, self.period_x, self.mirror_x
            )
        return _fold_axis(xs, self.x2, self.period_x, self.mirror_x)

    def rows(self, ys: np.ndarray) -> np.ndarray:
        """The separable lookup's y for document rows `ys`."""
        if self.anchor_y:
            return _fold_axis(
                ys - self.anchor_y, self.y2 - 2 * self.anchor_y, self.period_y, self.mirror_y
            )
        return _fold_axis(ys, self.y2, self.period_y, self.mirror_y)

    def points(self, xs: np.ndarray, ys: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """`(x, y)` to look the pattern up at, for document coordinates `xs`
        and `ys` broadcast together, whichever shape the lattice takes."""
        if self.separable:
            return tuple(np.broadcast_arrays(self.columns(xs), self.rows(ys)))
        if self.anchored:
            return self._unanchored()._lexicographic(
                np.asarray(xs) - self.anchor_x, np.asarray(ys) - self.anchor_y
            )
        return self._lexicographic(xs, ys)

    def _reduce(self, xs, ys):
        """`(xs, ys)` reduced onto `<(step_x, 0), (shift, period_y)>`."""
        if self.period_y is None:
            row, ys_out = 0, ys
        else:
            row = ys // self.period_y
            ys_out = ys - row * self.period_y
        xs = xs - row * self.shift
        return (xs if self.step_x is None else xs % self.step_x), ys_out

    def _lexicographic(self, xs, ys):
        """The two dimensional lookup, valid at any shift: the row-first
        minimum of the reductions of every active mirror image."""
        xs, ys = np.broadcast_arrays(np.asarray(xs), np.asarray(ys))
        best_x, best_y = self._reduce(xs, ys)
        images = []
        if self.mirror_x:
            images.append((True, False))
        if self.mirror_y:
            images.append((False, True))
        if self.mirror_x and self.mirror_y:
            images.append((True, True))
        for flip_x, flip_y in images:
            cx, cy = self._reduce(
                self.x2 - 1 - xs if flip_x else xs,
                self.y2 - 1 - ys if flip_y else ys,
            )
            better = (cy < best_y) | ((cy == best_y) & (cx < best_x))
            best_x = np.where(better, cx, best_x)
            best_y = np.where(better, cy, best_y)
        return best_x, best_y

    def home(self, xs, ys, start) -> tuple[np.ndarray, np.ndarray]:
        """Each pixel's image in the fundamental domain holding `start`: where
        a field drawn from `start` (a gradient) is evaluated, so every copy of
        a pixel takes the same value and the domain itself is the field
        unchanged.

        `xs` and `ys` are a region's document columns and rows, 1D, and
        `start` is `(x, y)`. With no shift the map is separable and comes
        back as a 1D pair for an outer product; with one it comes back as
        arrays broadcastable to `(len(ys), len(xs))`.

        **Separable, per axis.** No mirror: the period cell holding the start
        (the identity with no period). A mirror and no period: `mirror_fold`
        toward the start's side, `far` when the start lies strictly past the
        line. A mirror and a period: in doubled coordinates `u = 2x - (x2 - 1)`
        the reflection lines sit at `u = k * p`, so `u` is reduced modulo
        `2p`, folded onto `[0, p]`, and laid into the bracket between the two
        lines holding the start, reflected when that bracket is an odd one. A
        start exactly on a line takes the lower bracket, as the fold does.

        **Not `points`' lexicographic domain**, which a mirror and an interval
        can leave disconnected (width 10, interval 6, mirrored: `points` over
        columns 0..5 gives 0, 1, 1, 0, 4, 4), so a ramp started inside it
        would jump right beside the start. **With a shift and no mirror** the
        domain is the brick holding the start. **With a shift and a mirror**
        it is the lexicographic one carried to the start: `g^-1(points(p))`,
        `g` the map that takes the start to its own lookup point. Exact under
        every copy, but not one connected brick, since the copies' own
        pattern repeats every `step_x` across.

        Both shifted maps are built `pattern_bands` rows at a time into int32
        arrays, so a region-sized gradient holds the two results and one
        band's temporaries, not every intermediate at full size.

        **An anchor conjugates the whole map**: the region and the start are
        moved into the anchor's coordinates, mapped there, and moved back. On
        a mirrored axis with no shift that cancels exactly, since the domain
        is the bracket between two reflection lines, which the anchor does not
        move; there the anchor moves the dither but not the gradient.
        """
        sx, sy = int(start[0]), int(start[1])
        xs, ys = np.asarray(xs), np.asarray(ys)
        if self.anchored:
            ax, ay = self.anchor_x, self.anchor_y
            hx, hy = self._unanchored().home(xs - ax, ys - ay, (sx - ax, sy - ay))
            # In place, so a region-sized result is not held twice; every path returns fresh arrays.
            hx += ax
            hy += ay
            return hx, hy
        if self.separable:
            return (
                _home_axis(xs, sx, self.x2, self.period_x, self.mirror_x),
                _home_axis(ys, sy, self.y2, self.period_y, self.mirror_y),
            )
        cols = xs.astype(np.int32).reshape(1, -1)
        rows = ys.astype(np.int32).reshape(-1, 1)
        out_x = np.empty((rows.shape[0], cols.shape[1]), dtype=np.int32)
        if not (self.mirror_x or self.mirror_y):
            px, py, shift = self.period_x, self.period_y, self.shift
            start_row = sy // py
            row = rows // py
            base = (sx - start_row * shift) // px * px + start_row * shift
            for band in pattern_bands(rows.shape[0]):
                part = out_x[band]
                np.subtract(cols, row[band] * shift, out=part)
                np.remainder(part, px, out=part)
                part += base
            return out_x, rows - (row - start_row) * py
        # The start's own image the lookup keeps, found the way `_lexicographic`
        # finds it: identity first, replaced only on a strict improvement.
        best = None
        for flip_x, flip_y in ((False, False), (True, False), (False, True), (True, True)):
            if (flip_x and not self.mirror_x) or (flip_y and not self.mirror_y):
                continue
            mx = self.x2 - 1 - sx if flip_x else sx
            my = self.y2 - 1 - sy if flip_y else sy
            cx, cy = self._reduce(mx, my)
            if best is None or (cy, cx) < (best[1], best[0]):
                best = (cx, cy, cx - mx, cy - my, flip_x, flip_y)
        _cx, _cy, tx, ty, flip_x, flip_y = best
        out_y = np.empty_like(out_x)
        for band in pattern_bands(rows.shape[0]):
            lx, ly = self._lexicographic(cols, rows[band])
            part_x, part_y = out_x[band], out_y[band]
            np.subtract(lx, tx, out=part_x)
            np.subtract(ly, ty, out=part_y)
            if flip_x:
                np.subtract(self.x2 - 1, part_x, out=part_x)
            if flip_y:
                np.subtract(self.y2 - 1, part_y, out=part_y)
        return out_x, out_y


def _home_axis(coords, start: int, line2: int, period: int | None, mirrored: bool):
    """One axis of `PatternLattice.home`'s separable map: `coords` sent to
    their images in the domain holding `start`."""
    if not mirrored:
        if period is None:
            return coords
        return coords % period + start // period * period
    if period is None:
        return mirror_fold(coords, line2, far=2 * start > line2 - 1)
    doubled = 2 * coords - (line2 - 1)
    reduced = doubled % (2 * period)
    folded = np.minimum(reduced, 2 * period - reduced)
    # The bracket `[k * p, (k + 1) * p]` holding the start, the lower one on a line.
    k = -(-(2 * start - (line2 - 1)) // period) - 1
    placed = (k + 1) * period - folded if k % 2 else k * period + folded
    return (placed + line2 - 1) // 2


def symmetry_pattern(size: Size, symmetry: Symmetry) -> PatternLattice | None:
    """The pattern lookup for a tool that builds a mask rather than stamping
    dabs: `PatternLattice.of(symmetry, size)`, the one a stroke latches, or
    None with nothing on.

    Passed to `stamp.stipple_mask` as `pattern=`, so every copy of a pixel
    dithers alike, through the same lookup a stroke's copies use. None there
    is the plain document-anchored matrix, so with no symmetry the dither is
    what it was before mirroring existed; at the image size the lattice lookup
    is the identity on the canvas, so wrap alone changes no dither either.
    """
    if not symmetry.active:
        return None
    return PatternLattice.of(symmetry, size)


#: The most copies one dab may make before a press refuses. A guard against a
#: freeze, not a comfort limit: each copy costs a whole dab, and a 1x1 image at
#: size 65 tiled both ways would make 65 x 65 = 4225 per mirror image.
MAX_SYMMETRY_COPIES = 256

#: The most seeds one fill may flood from, by `copy_bound` at reach 0, before
#: a press refuses: on 5000x5000, 3000 seeds each in its own region measured
#: about 250 ms of flooding and writing on top of the fill's own cost.
MAX_FILL_SEEDS = 3000


class SymmetryCopy(NamedTuple):
    """One position `symmetry_copies` stamps a dab at.

    `(x, y)` is where it lands: the mirror image `mirror_positions` gives,
    flipped as `flip_h`/`flip_v` say, then moved by the lattice translation
    `(tx, ty)`. The translation is reported apart because a wrapped copy
    shares its flips with the dab it wraps, so the flips alone cannot tell a
    dab beside one edge from its copy beside the other: two small regions,
    not one spanning the image.
    """

    x: int
    y: int
    flip_h: bool
    flip_v: bool
    tx: int
    ty: int


def _lattice_offsets(coord: int, extent: int, period: int | None, reach: int) -> range:
    """The multiples of `period`, ascending, that move `coord` to where a box
    of half-side `reach` around it still touches `[0, extent)`.

    Integer arithmetic throughout: `k` runs from `ceil((-reach - coord) / p)`
    to `floor((extent - 1 + reach - coord) / p)`. With no period only zero can
    qualify, and only when `coord` itself is in reach, so an axis that does
    not tile still bounds the box a translation on the other axis makes.
    """
    if period is None:
        return range(1) if -reach <= coord <= extent - 1 + reach else range(0)
    low = -((coord + reach) // period)
    high = (extent - 1 + reach - coord) // period
    return range(low * period, high * period + 1, period)


def _run_offsets(
    coord: int, extent: int, period: int | None, reach: int, count: int | None, flipped: bool
) -> range:
    """`_lattice_offsets` cut to a run of `count` steps counted from `coord`.

    With `count` None (unlimited) that is `_lattice_offsets` itself. Else
    only the multiples `k * period` with `k` in `0..count-1` qualify, or
    `-(count-1)..0` on a `flipped` axis, so a mirror image's run goes the
    mirrored way. Still ascending, and still without a translation whose
    reach box misses the canvas.
    """
    offsets = _lattice_offsets(coord, extent, period, reach)
    if count is None or period is None:
        return offsets
    first = 1 - count if flipped else 0
    low = max(offsets.start, first * period)
    high = min(offsets.stop - 1, (first + count - 1) * period)
    return range(low, high + 1, period)


def _lattice_box_offsets(lo: int, hi: int, extent: int, period: int | None) -> range:
    """The multiples of `period`, ascending, that move the span `[lo, hi)` to
    meet `[0, extent)`: `_lattice_offsets` for a box rather than a point and
    a reach.

    `t` qualifies when `lo + t < extent` and `hi + t > 0`, so `k` runs from
    `floor(-hi / p) + 1` to `ceil((extent - lo) / p) - 1`. With no period
    only zero can qualify, when the span already meets the extent; an empty
    span meets nothing.
    """
    if hi <= lo:
        return range(0)
    if period is None:
        return range(1) if lo < extent and hi > 0 else range(0)
    low = (-hi) // period + 1
    high = -((lo - extent) // period) - 1
    return range(low * period, high * period + 1, period)


def _run_box_offsets(
    lo: int, hi: int, extent: int, period: int | None, count: int | None, flipped: bool
) -> range:
    """`_lattice_box_offsets` cut to a run, as `_run_offsets` cuts
    `_lattice_offsets`: with `count` None that is the whole range, else only
    `k * period` for `k` in `0..count-1`, or `-(count-1)..0` on a `flipped`
    axis. Still ascending."""
    offsets = _lattice_box_offsets(lo, hi, extent, period)
    if count is None or period is None or not offsets:
        return offsets
    first = 1 - count if flipped else 0
    low = max(offsets.start, first * period)
    high = min(offsets[-1], (first + count - 1) * period)
    return range(low, high + 1, period)


def symmetry_copies(
    x: int, y: int, size: Size, symmetry: Symmetry, reach: int = 0, even: bool = False
) -> tuple[SymmetryCopy, ...]:
    """Every position a dab of half-side `reach` at `(x, y)` is stamped at.

    `even` is `mirror_positions`' own: the dab's side is even, so a mirror
    image anchors one pixel further along on each flipped axis. A caller
    passes `side // 2` as `reach`, which covers an even box with a column to
    spare; erring high costs only an extra off-canvas copy that clips to
    nothing.

    Each mirror image at `mirror_positions`' parity position, then each
    lattice translation of it whose box still touches the canvas: a
    translation that could write no pixel is dropped, since an unlimited
    lattice is infinite and a run can leave the canvas. Lattice row `k`
    (`ty = k * py`) is stepped `k * row_step` along in x, so with a shift
    the rows of copies stagger. On an axis with
    a count (`Symmetry.counts`) only the run qualifies: steps `0..N-1` from
    the mirror image, or `-(N-1)..0` where that image is flipped on the
    axis, so its run goes the mirrored way, its shifted rows too.

    **The original first, always, even off the image**, since callers take
    index 0 as the primary dab. Each mirror image's untranslated copy is kept
    unconditionally too, as `mirror_positions` keeps it; its translations
    follow row by row (`ty`, then `tx`, each ascending).

    **Deduplicated on position, keeping the first**, for `mirror_positions`'
    own reason. On an odd extent a translated mirror image can land on a
    translated original (on a 9-wide image column 13 mirrors to column -5,
    and wrapping either onto the image lands on column 4), and a tool whose
    coverage adds would lay double ink there. **Every mirror image is
    translated before deduplicating**, even one landing on the original (a
    dab on the centre column of an odd `x2`): with a count its run goes the
    other way, so it is not the original's run, and dropping it first would
    paint a dab on the axis one way only. With no count its translates all
    land on the original's, and this one set removes them.

    With tiling off this is `mirror_positions`, every translation zero.
    """
    px, py = symmetry.periods(size)
    nx, ny = symmetry.counts(size)
    seen: set[tuple[int, int]] = set()
    out = []
    for mx, my, flip_h, flip_v in _mirror_candidates(x, y, size, symmetry, even):
        shift = symmetry.row_step(size, flip_h, flip_v)
        translations = [(0, 0)]
        if px is not None or py is not None:
            for ty in _run_offsets(my, size.h, py, reach, ny, flip_v):
                step = ty // py * shift if shift else 0
                for tx in _run_offsets(mx + step, size.w, px, reach, nx, flip_h):
                    tx += step
                    if tx or ty:
                        translations.append((tx, ty))
        for tx, ty in translations:
            key = (mx + tx, my + ty)
            if key in seen:
                continue
            seen.add(key)
            out.append(SymmetryCopy(mx + tx, my + ty, flip_h, flip_v, tx, ty))
    return tuple(out)


#: Units per pixel a between-pixels dab centre is held in, so mirroring,
#: translating and deduplicating one stay exact integer arithmetic. Rounding a
#: centre to 1/256 px moves its coverage by at most about 0.002.
SUBPIXEL = 256


def symmetry_copies_fine(
    cx: int, cy: int, size: Size, symmetry: Symmetry, reach: int = 0, unit: int = SUBPIXEL
) -> tuple[SymmetryCopy, ...]:
    """`symmetry_copies` for a dab centred between pixels: `(cx, cy)` and
    every copy's `x, y` are the true centre in `unit`s of a pixel (pixel
    `i`'s centre being `i * unit`), while `tx, ty` stay whole pixels.

    Same tuple, same order and the same lattice rule as `symmetry_copies`.
    A mirror image is the pixel map `x2 - 1 - x` applied to the centre
    itself, `unit * (x2 - 1) - cx`, for a dab of either parity, since the
    centre already says where an even dab's middle corner is. The lattice
    translations are those of the pixel `floor(c / unit)` with half-side
    `reach`, so a caller passes enough reach to cover the dab's box from
    that pixel, and on an axis with a count only the mirror image's run, the
    mirrored way where it is flipped. Every mirror image is translated before
    deduplicating, as there.

    **Deduplicated on the unit position**, never on a whole pixel: on a
    mirror line through a pixel's centre, a dab a quarter pixel right of it
    and its twin a quarter pixel left are two dabs that both round to that
    pixel, and on a line between two pixels the pair a quarter either side of
    it floor to the same one. Either whole-pixel key would drop a twin.
    """
    x2, y2 = mirror_lines(size, symmetry)
    px, py = symmetry.periods(size)
    nx, ny = symmetry.counts(size)
    seen: set[tuple[int, int]] = set()
    out = []
    for flip_h, flip_v in mirror_flips(symmetry):
        shift = symmetry.row_step(size, flip_h, flip_v)
        mx = unit * (x2 - 1) - cx if flip_h else cx
        my = unit * (y2 - 1) - cy if flip_v else cy
        translations = [(0, 0)]
        if px is not None or py is not None:
            anchor_x, anchor_y = mx // unit, my // unit
            for ty in _run_offsets(anchor_y, size.h, py, reach, ny, flip_v):
                step = ty // py * shift if shift else 0
                for tx in _run_offsets(anchor_x + step, size.w, px, reach, nx, flip_h):
                    tx += step
                    if tx or ty:
                        translations.append((tx, ty))
        for tx, ty in translations:
            key = (mx + tx * unit, my + ty * unit)
            if key in seen:
                continue
            seen.add(key)
            out.append(SymmetryCopy(key[0], key[1], flip_h, flip_v, tx, ty))
    return tuple(out)


def ring_pixel(
    x: int,
    y: int,
    size: Size,
    rings: int = 1,
    axes: tuple[bool, bool] = (True, True),
) -> tuple[int, int] | None:
    """The image pixel the ring of tile copies shows at scene pixel `(x, y)`,
    or None where it shows nothing.

    The ring is whole copies of the image laid edge to edge from the origin,
    so a point on it shows pixel `(x mod w, y mod h)` at any zoom, and on the
    image itself that is the identity. `axes` is `(horizontal, vertical)`,
    which directions the ring extends in: one gives a 1x3 strip, neither the
    image alone. None past `rings` rings on a shown axis, outside the image
    on an unshown one, and on an empty size, which has no ring. The extent is
    `render/viewport.py`'s `tiled_extent`. Here rather than beside it because
    the eyedropper needs it and nothing in `tools/` imports `render/`.
    """
    if size.is_empty:
        return None
    w, h = size.w, size.h
    rx = rings if axes[0] else 0
    ry = rings if axes[1] else 0
    if not (-rx * w <= x < (rx + 1) * w and -ry * h <= y < (ry + 1) * h):
        return None
    # Python's `%` is non-negative for a positive modulus, so -1 wraps to w - 1.
    return x % w, y % h


def offset_after_crop(offset: Point, crop: Rect) -> Point:
    """Offset pair after cropping to `crop`, expressed in the new image's
    coordinates.

    Cropping removes `crop.x` columns and `crop.y` rows from the top-left, so
    the same visual pixel moves that far up and left. A negative result is
    legitimate and preserved: it means the anchor point now lies outside the
    cropped image, which is exactly what the engine's own offset semantics
    allow.
    """
    return Point(offset.x - crop.x, offset.y - crop.y)


def offset_after_resize(offset: Point, old: Size, new: Size) -> Point:
    """Offset pair after scaling an image from `old` to `new`.

    Scales proportionally on each axis independently. Rounding is pinned to
    half-up (toward positive infinity) so the result is deterministic across
    platforms and for negative offsets alike: Python's own round() is
    banker's rounding and would make 2.5 and 3.5 disagree.
    """
    if old.w == 0 or old.h == 0:
        raise ValueError("cannot scale an offset from a zero-extent size")
    return Point(
        int(math.floor(offset.x * new.w / old.w + 0.5)),
        int(math.floor(offset.y * new.h / old.h + 0.5)),
    )


def offset_after_flip_h(offset: Point, size: Size) -> Point:
    """Offset pair after a horizontal flip of an image `size` wide.

    The offset is a grid point, so it mirrors as `width - x`, which draws the
    flipped file exactly where an engine's GL renderer draws its own mirror of
    the original. Only a sprite with `x == width / 2` keeps its offset.
    """
    return Point(size.w - offset.x, offset.y)


def offset_after_flip_v(offset: Point, size: Size) -> Point:
    """`offset_after_flip_h`'s mirror on the vertical axis."""
    return Point(offset.x, size.h - offset.y)


def offset_after_wrap(offset: Point, size: Size, dx: int, dy: int) -> Point:
    """Offset pair after a modulo-wrapped roll of `(dx, dy)`.

    Modulo, unlike `offset_after_crop`'s plain translation. That one keeps a
    negative result deliberately, because a crop genuinely can push the
    anchor point outside the image; a roll cannot, since every pixel that
    leaves one edge arrives at the other. The offset names a pixel of the
    artwork and moves the way that pixel moves, which under a roll is modulo
    the size. One consequence worth knowing: an offset that was already out
    of bounds is pulled back in.
    """
    return Point((offset.x + dx) % size.w, (offset.y + dy) % size.h)


def offset_after_rotate_90(
    offset: Point, size: Size, *, clockwise: bool = True
) -> Point:
    """Offset pair after rotating a `size`-shaped image a quarter turn.

    `size` is the image's shape *before* the rotation. Same convention as the
    flips: the offset is a grid point, turned with the image's corners.
    """
    if clockwise:
        return Point(size.h - offset.y, offset.x)
    return Point(offset.y, size.w - offset.x)
