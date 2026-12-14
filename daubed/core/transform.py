"""Affine transforms of a selection: move, resize and rotate the outline.

**Its own module rather than more of `geometry.py`.** That file commits to
integer pixel coordinates in its own docstring, and every operation here needs
floats: a rotated corner does not land on a pixel boundary, and rounding it to
one before the resample would quantise the shape twice. `rasterise.py` was split
out on the same argument: turning a shape into pixels is a different subject
from addressing a rectangle.

**Sampling is at pixel centres**, `(x + 0.5, y + 0.5)`, the convention
`rasterise.py` already fixed and documents. A destination pixel takes the source
pixel that *contains* its inverse-mapped centre, which is what makes a
one-pixel-wide sliver survive a scale instead of falling between two samples.

**Not to be confused with the `grAb` offset transforms.** `geometry.py`'s
`offset_after_flip_h`/`_v`/`_rotate_90` move a sprite's anchor, a grid point
rather than a pixel, the way a flip or rotate moves the image's corners
(`width - x`, not `width - 1 - x`), which is a closed-form question about one
point. Nothing here touches a document's offsets: transforming a mask is a
resample under the pixel-centre convention above, a different subject with no
shared machinery. The two must not get conflated.

**Cost note: rotating or scaling a rectangle generally costs a mask.**
`selection.py` is built around a rectangle being free (`packed=None`, zero
bytes against the history stack's 512 MiB budget), and the rotation of a
rectangle is not a rectangle, so a selection that was free stops being so. A
rotation by a multiple of 90 degrees at unit scale is the exception and
normalises back to a bare rectangle on its own, through `_tighten`'s all-True
branch.

**Two resamplers over one gather.** `resample_mask` and `resample_pixels` take
bare arrays rather than a `Selection` or a `PixelBlock`, and share
`_banded_gather`, so the two can never disagree about which source pixel a
destination centre falls in. That gather takes several arrays at once and
finds each band's source cells a single time for all of them, so a caller
holding pixels and a mask pays for one lookup, not two. `_source_indices`
stays as the plain whole-rect statement of the same answer, which every
faster path is tested against cell for cell. Only the wrappers above them,
`transformed_selection` and `transformed_block`, know about either container
type. The interpolating filters (`resample_pixels` on RGBA only) keep that
same containment test for which pixels are sourced, and differ only in the
colour they give them.

**RotSprite is a third resampler, with a footprint of its own.** It lives in
`rotsprite.py`, which works on arrays and knows nothing of transforms; this
module owns the geometry it is sampled through (`resample_rotsprite` feeds it
`_continuous_source`'s coordinates, band by band). Unlike the interpolating
filters it decides which cells are sourced as well as what they hold: it
smooths the piece's outline, so its footprint is not the nearest one, and
`transformed_block` takes the mask from it. Every value it outputs is a copy
of one source value, which is why it is allowed on palette indices (see
`Resample.selects`). A whole-image resize uses `resample_rotsprite_edges_kept`
instead, which keeps the image edge square and fills every sourced cell.

That does mean this module imports both containers, where an earlier draft
imported neither. The alternative was a second copy of the gather living wherever blocks
are defined, and `selection.py`'s `clip_window` is this repo's own ruling on
that: two copies of the answer would disagree about the edge exactly once.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from enum import Enum

import numpy as np

from daubed.core import bands, rotsprite
from daubed.core.clipboard import PixelBlock
from daubed.core.geometry import Rect
from daubed.core.progress import NULL_PROGRESS, Progress
from daubed.core.selection import Selection


@dataclass(frozen=True)
class PointF:
    """A sub-pixel position. y increases downward, as everywhere else here."""

    x: float
    y: float


@dataclass(frozen=True)
class Quad:
    """Four corners, in order: top-left, top-right, bottom-right, bottom-left.

    What a rectangle becomes once it is rotated, and the shape the handle frame
    is drawn from. The names are the corners' identities *before* the transform:
    after a 180-degree rotation "top-left" is at the bottom right of the
    screen, and that is deliberate: a handle has to keep meaning the same corner
    of the selection while the frame turns, or dragging it would jump the moment
    the frame passed a quarter turn.
    """

    top_left: PointF
    top_right: PointF
    bottom_right: PointF
    bottom_left: PointF

    @property
    def corners(self) -> tuple[PointF, PointF, PointF, PointF]:
        return (self.top_left, self.top_right, self.bottom_right, self.bottom_left)

    @property
    def centre(self) -> PointF:
        xs = [corner.x for corner in self.corners]
        ys = [corner.y for corner in self.corners]
        return PointF(sum(xs) / 4.0, sum(ys) / 4.0)

    @property
    def edge_midpoints(self) -> tuple[PointF, PointF, PointF, PointF]:
        """Midpoints of the top, right, bottom and left edges, in that order."""
        corners = self.corners
        return tuple(  # type: ignore[return-value]
            PointF(
                (corners[index].x + corners[(index + 1) % 4].x) / 2.0,
                (corners[index].y + corners[(index + 1) % 4].y) / 2.0,
            )
            for index in range(4)
        )

    def contains(self, x: float, y: float) -> bool:
        """Whether `(x, y)` lies inside this quad, edges included.

        The sign of the cross product against each edge in turn, which is the
        whole test for a convex shape and needs no scanline machinery.
        **Either winding is accepted**: a negative scale mirrors the frame and
        flips every sign at once, and a frame the user has dragged inside out
        is still a frame they can grab.
        """
        corners = self.corners
        clockwise = anticlockwise = False
        for index in range(4):
            start, end = corners[index], corners[(index + 1) % 4]
            cross = (end.x - start.x) * (y - start.y) - (end.y - start.y) * (
                x - start.x
            )
            if cross > 0.0:
                clockwise = True
            elif cross < 0.0:
                anticlockwise = True
        return not (clockwise and anticlockwise)

    def bounding_rect(self) -> Rect:
        """The smallest integer rect covering every pixel this quad can reach.

        Outward to whole pixels (`floor` on the near edges, `ceil` on the far
        ones), so no pixel whose centre lies inside the quad can fall outside
        the result. Rounding to nearest would drop an edge column whenever a
        corner landed a hair inside it, and floating error alone puts a
        90-degree rotation's corners a few ulps either side of an integer. An
        extra empty row costs nothing: `Selection.from_mask` trims it.
        """
        xs = [corner.x for corner in self.corners]
        ys = [corner.y for corner in self.corners]
        return Rect.from_bounds(
            int(math.floor(min(xs))),
            int(math.floor(min(ys))),
            int(math.ceil(max(xs))),
            int(math.ceil(max(ys))),
        )


class Resample(Enum):
    """How a transformed block of pixels samples its source.

    **Every member is built for straight RGBA**, through `resample_pixels`.
    The members split two ways. `NEAREST` and `ROTSPRITE` **select**: every
    output value is a copy of one input value (`selects` is True). The other
    four **interpolate**: they compute new values from several inputs.

    **Palette indices refuse every interpolating member, permanently**, with
    their own sentence rather than through this enum: interpolating two index
    numbers is arithmetic on labels (see `resample_pixels`). A selecting
    member runs on indices, because copying an index never looks a colour up.

    **A boolean selection mask refuses every member but `NEAREST`**, also
    permanently: one bit per cell, so a filtered outline would be
    resample-then-threshold, which buys almost nothing, and RotSprite's
    outline comes out of its own pass over the pixels (see `resample_mask`).
    """

    NEAREST = "nearest"
    BILINEAR = "bilinear"
    BICUBIC = "bicubic"
    LANCZOS3 = "lanczos3"
    SUPERSAMPLE = "supersample"
    ROTSPRITE = "rotsprite"

    @property
    def selects(self) -> bool:
        """Whether every output value is a copy of one input value.

        The property that makes a mode safe on palette indices, and the one
        `resample_pixels`' indexed refusal reads, so a future selecting mode
        states it here rather than widening that check by hand.
        """
        return self in (Resample.NEAREST, Resample.ROTSPRITE)


#: The resampling modes a user picks from, in menu order, with their labels.
#: Here rather than in a dialog because Resize Image and the Move tool must
#: show identical labels, and plain strings keep this module Qt-free.
RESAMPLE_CHOICES: tuple[tuple[Resample, str], ...] = (
    (Resample.NEAREST, "Nearest Neighbor"),
    (Resample.BILINEAR, "Bilinear"),
    (Resample.BICUBIC, "Bicubic"),
    (Resample.LANCZOS3, "Lanczos"),
    (Resample.SUPERSAMPLE, "Supersampling"),
    (Resample.ROTSPRITE, "RotSprite"),
)

#: One line per mode, for a tooltip beside `RESAMPLE_CHOICES`' label.
RESAMPLE_TIPS: dict[Resample, str] = {
    Resample.NEAREST: (
        "Copies the nearest source pixel: hard pixel edges and no new colours."
    ),
    Resample.BILINEAR: (
        "Blends the nearest 2x2 source pixels when enlarging, a proportionally "
        "wider patch when shrinking: smooth, slightly soft."
    ),
    Resample.BICUBIC: (
        "Blends the nearest 4x4 source pixels when enlarging, a proportionally "
        "wider patch when shrinking: smooth, and sharper than Bilinear."
    ),
    Resample.LANCZOS3: (
        "Blends the nearest 6x6 source pixels when enlarging, a proportionally "
        "wider patch when shrinking: the sharpest smooth mode, with slight "
        "ringing beside hard edges."
    ),
    Resample.SUPERSAMPLE: (
        "Averages every source pixel a result pixel covers: the cleanest way "
        "to shrink, including while rotating. Acts as Bilinear when enlarging."
    ),
    Resample.ROTSPRITE: (
        "Pixel-art rotation and scaling: smooths stair-steps and keeps 1-pixel "
        "lines joined, using only colours already in the piece. Indexed images "
        "can use it. Reshapes the outline slightly."
    ),
}


@dataclass(frozen=True)
class Matrix2x3:
    """A plain affine matrix: `x' = a*x + b*y + c`, `y' = d*x + e*y + f`.

    **Separate from `AffineTransform` because an inverse is not of the same
    shape.** The parametric form below is "scale, then rotate, then translate",
    and its inverse is "translate back, rotate back, then *un*scale". Rotation
    and a non-uniform scale do not commute, so the inverse of a
    `dx/dy/sx/sy/angle` transform generally cannot be written as another one.
    Carrying a matrix for the arithmetic and the parameters for the tool keeps
    both honest; collapsing them would mean an `inverse()` that silently
    returned the wrong thing for every non-square scale.
    """

    a: float
    b: float
    c: float
    d: float
    e: float
    f: float

    @property
    def determinant(self) -> float:
        return self.a * self.e - self.b * self.d

    def inverse(self) -> Matrix2x3:
        """The inverse mapping.

        Raises on a singular matrix rather than returning something usable: a
        zero determinant means an axis was scaled to nothing, and there is no
        source pixel any destination pixel came from. Callers keep an extent
        floor precisely so this is unreachable from a drag.
        """
        det = self.determinant
        if det == 0.0:
            raise ValueError(
                "transform is singular (an extent was scaled to zero) and has "
                "no inverse"
            )
        a, b = self.e / det, -self.b / det
        d, e = -self.d / det, self.a / det
        return Matrix2x3(
            a,
            b,
            -(a * self.c + b * self.f),
            d,
            e,
            -(d * self.c + e * self.f),
        )

    def applied_to(self, x: float, y: float) -> PointF:
        return PointF(
            self.a * x + self.b * y + self.c, self.d * x + self.e * y + self.f
        )

    def applied_to_arrays(
        self, xs: np.ndarray, ys: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """`applied_to` over whole arrays, which is what the resampler needs."""
        return (
            self.a * xs + self.b * ys + self.c,
            self.d * xs + self.e * ys + self.f,
        )


#: The parametric identity's matrix, spelled out so the common case never goes
#: through the trigonometry.
IDENTITY_MATRIX = Matrix2x3(1.0, 0.0, 0.0, 0.0, 1.0, 0.0)


@dataclass(frozen=True)
class AffineTransform:
    """A move, resize and rotate, as the three numbers a drag actually produces.

    Applied in one fixed order (**scale about the pivot, then rotate about the
    pivot, then translate**) because the tool's handles produce exactly that:
    a corner handle changes the scale, the rotation handle changes the angle,
    and dragging the frame changes the translation, each without disturbing the
    others. Any other order would make one handle's effect depend on how much
    another had already been dragged.

    Frozen, like `Selection` and `Palette`: every gesture re-derives the whole
    transform from the source rather than accumulating onto the last frame, so a
    handle dragged out and back is lossless and a mask cannot be resampled twice.
    """

    dx: float = 0.0
    dy: float = 0.0
    sx: float = 1.0
    sy: float = 1.0
    #: Radians, clockwise on screen, which is what a positive angle looks like
    #: with y increasing downward.
    angle: float = 0.0
    pivot: PointF = PointF(0.0, 0.0)

    @property
    def is_identity(self) -> bool:
        return (
            self.dx == 0.0
            and self.dy == 0.0
            and self.sx == 1.0
            and self.sy == 1.0
            and self.angle == 0.0
        )

    @property
    def is_translation(self) -> bool:
        """Whether this only moves: no scale, no rotation.

        The question `transformed_selection`'s exact path asks, and it is not
        `is_identity`: a pure move is the whole of what dragging the frame
        produces, and it is the one transform that can be answered without
        touching a pixel.
        """
        return self.sx == 1.0 and self.sy == 1.0 and self.angle == 0.0

    @property
    def is_integral_translation(self) -> bool:
        return (
            self.is_translation
            and float(self.dx).is_integer()
            and float(self.dy).is_integer()
        )

    def matrix(self) -> Matrix2x3:
        if self.is_identity:
            return IDENTITY_MATRIX
        cos, sin = math.cos(self.angle), math.sin(self.angle)
        # Linear part is rotation applied after scale, per the class docstring.
        a, b = cos * self.sx, -sin * self.sy
        d, e = sin * self.sx, cos * self.sy
        px, py = self.pivot.x, self.pivot.y
        return Matrix2x3(
            a,
            b,
            px + self.dx - (a * px + b * py),
            d,
            e,
            py + self.dy - (d * px + e * py),
        )

    def inverse(self) -> Matrix2x3:
        """The mapping from destination back to source, as a matrix.

        A `Matrix2x3` rather than an `AffineTransform`: see that class's
        docstring for why the inverse cannot be written in this one's terms.
        """
        return self.matrix().inverse()

    def applied_to_rect(self, rect: Rect) -> Quad:
        """`rect`'s four corners after this transform.

        The rect's *outer* corners, `(x, y)` to `(right, bottom)`, not its
        pixel centres: the frame is drawn on the boundary of the selection, the
        same edge the marching ants trace.
        """
        matrix = self.matrix()
        left, top = float(rect.x), float(rect.y)
        right, bottom = float(rect.right), float(rect.bottom)
        return Quad(
            matrix.applied_to(left, top),
            matrix.applied_to(right, top),
            matrix.applied_to(right, bottom),
            matrix.applied_to(left, bottom),
        )

    def bbox_of(self, rect: Rect) -> Rect:
        """The integer rect covering `rect` after this transform."""
        if rect.is_empty:
            return Rect(0, 0, 0, 0)
        return self.applied_to_rect(rect).bounding_rect()


#: How far the rotation grip sits beyond the frame's top edge, in *screen*
#: pixels, and how wide the grip itself is.
#:
#: **Screen pixels in a Qt-free module, deliberately.** The frame is chrome: it
#: is drawn and grabbed at a fixed size on screen at every zoom, so the number
#: is in screen pixels wherever it lives. What decides that it lives *here* is
#: that two places need it (the tool, to hit-test the grip, and the canvas, to
#: paint it) and they are in different packages. Two copies would drift, and
#: the failure is a grip drawn where it cannot be grabbed.
ROTATION_STALK_PX = 16.0
ROTATION_GRIP_PX = 7.0

#: The largest share of a frame's smaller side one handle may claim, whether it
#: is being drawn or hit-tested.
#:
#: **Without this a small region has no middle, and its handles overlap each
#: other.** A handle sized in screen pixels is right at working zoom and wrong
#: on a small region at 1:1, where the corner and edge-midpoint squares run into
#: one another and every press inside the frame lands on one of them. Measured
#: at 100%, with a 7-pixel handle and a 6-pixel grab radius: the cap starts
#: binding at about 12x10 and below, and by 8x6 it has more than halved both.
#: A quarter per handle leaves the middle half of each axis, which is always
#: something to see and to grab.
#:
#: It does *not* declutter a merely smallish selection: a 20x16 region at 100%
#: is above the threshold and still shows eight handles around a region only
#: twice their width. That is inherent to screen-sized chrome on a small region
#: rather than something a cap can fix, and it is not the regime this program is
#: used in: sprite work lives at 400-800%, where the same frame is uncrowded.
HANDLE_SHARE_OF_FRAME = 0.25


def handle_extent(quad: Quad, preferred: float) -> float:
    """`preferred` handle half-size, capped to this frame's share.

    **Shared by the tool and the canvas on purpose.** They ask for different
    preferred sizes (the grab radius is deliberately more generous than the
    drawn square), but they must shrink *together*, or a handle is drawn where
    it cannot be grabbed, or worse, grabbable where nothing is drawn.

    **Not floored at a fraction of an image pixel.** A hit test used to be, back
    when a tool only saw whole pixel coordinates and a smaller reach had no
    coordinate inside it. The frame tools read the exact pointer now, so a
    handle is the same size on screen at every zoom.

    Measured against the frame's axis-aligned extent, so a rotated frame gets a
    looser cap than the same region unrotated, never a tighter one. Left as the
    simpler quantity deliberately: the cap exists to guarantee a middle
    survives, and erring loose cannot take that away.
    """
    extent = quad.bounding_rect()
    return min(preferred, HANDLE_SHARE_OF_FRAME * min(extent.w, extent.h))


def stalk_length(scale: float) -> float:
    """How far the rotation grip sits from the top edge, in image pixels.

    A constant `ROTATION_STALK_PX` on screen at every zoom. One function rather
    than the conversion written at both call sites, because the tool hit-tests
    the grip and the canvas paints it: a change applied in only one of them
    would put the grip somewhere it cannot be grabbed, or leave it grabbable
    where nothing is drawn.
    """
    return ROTATION_STALK_PX / max(scale, 1e-6)


def rotation_handle(quad: Quad, stalk: float) -> PointF:
    """Where the rotation grip sits: out past the top edge, by `stalk` pixels.

    **Along the frame's own "up" rather than the screen's.** The direction is
    from the frame's centre through its top edge's midpoint, which is the image
    of the region's up axis under whatever transform is in force, so the grip
    follows the frame around as it turns, and follows it *down* when a negative
    scale has flipped the region over. A grip pinned to screen-up would end up
    inside the frame the moment it was rotated past a right angle.

    `stalk` is in image pixels; use `stalk_length` to convert from
    `ROTATION_STALK_PX`, so the caller cannot forget the floor.
    """
    centre, top = quad.centre, quad.edge_midpoints[0]
    dx, dy = top.x - centre.x, top.y - centre.y
    length = math.hypot(dx, dy)
    if length == 0.0:
        # Unreachable from a drag (the tool floors every extent at one pixel,
        # so the top edge is never on the centre), but a degenerate quad
        # arriving from anywhere else must not divide by zero.
        return PointF(top.x, top.y - stalk)
    return PointF(top.x + dx / length * stalk, top.y + dy / length * stalk)


def resample_mask(
    mask: np.ndarray,
    src_rect: Rect,
    transform: AffineTransform,
    dst_rect: Rect,
    filter: Resample = Resample.NEAREST,
    *,
    progress: Progress = NULL_PROGRESS,
    progress_offset: int = 0,
    progress_total: int | None = None,
) -> np.ndarray:
    """`mask`, laid over `src_rect`, resampled into `dst_rect` under `transform`.

    Returns a `(dst_rect.h, dst_rect.w)` boolean array. Destination pixels whose
    source falls outside `src_rect` are False, which is what makes clipping fall
    out of the gather rather than needing a pass of its own.

    Banded over destination rows, reporting `progress_offset` plus the rows
    done of `progress_total` (by default the offset plus `dst_rect.h`) once
    per band, in band order, as `resample_pixels` does. `Cancelled` propagates.

    **Inverse-mapped, not forward-scattered.** Walking the source and marking
    where each pixel lands leaves holes the moment the scale is above 1 (the
    classic gap-riddled magnification), because a source pixel maps to a point
    rather than to an area. Walking the destination asks the only question with
    a single answer: which source pixel contains this destination centre.

    **Nearest only, refused permanently for every other filter.** A selection
    is one bit per cell, so a filtered outline could only be interpolate then
    threshold at 0.5, which moves the edge by at most a pixel and buys almost
    nothing; soft edges are a coverage question, not a filter one.

    RotSprite is refused with a sentence of its own: its outline is the
    footprint of its pass over the pixels (`resample_rotsprite`), never the
    result of resampling a mask.
    """
    if filter is Resample.ROTSPRITE:
        raise ValueError(
            "RotSprite cannot resample a selection mask on its own: a RotSprite "
            "outline is the footprint of its pass over the pixels, so it comes "
            "from resample_rotsprite, never from resampling a mask"
        )
    if filter is not Resample.NEAREST:
        raise ValueError(
            f"{filter.value} resampling cannot run on a selection mask: a mask "
            "is one bit per cell, so it is always resampled nearest-neighbour"
        )
    if mask.shape != (src_rect.h, src_rect.w):
        raise ValueError(
            f"mask is {mask.shape}, source rect is {(src_rect.h, src_rect.w)}"
        )
    out = np.zeros((dst_rect.h, dst_rect.w), dtype=bool)
    if dst_rect.is_empty or src_rect.is_empty:
        return out
    total = _total(progress_offset, progress_total, dst_rect)
    _banded_gather(
        [(mask, out)], src_rect, transform, dst_rect, progress, progress_offset, total
    )
    return out


def resample_coverage(
    coverage: np.ndarray,
    src_rect: Rect,
    transform: AffineTransform,
    dst_rect: Rect,
    filter: Resample = Resample.NEAREST,
    *,
    progress: Progress = NULL_PROGRESS,
    progress_offset: int = 0,
    progress_total: int | None = None,
) -> np.ndarray:
    """`resample_mask` for a feathered selection's uint8 coverage: the same
    nearest gather, so the coverage and the mask or pixels beside it cannot
    disagree by a cell. Unsourced destination cells are 0, not selected.
    Banded and reporting exactly as `resample_mask` is.

    Nearest only for now: a filtered coverage would soften a moved piece's rim
    into what lies under it, a change to what a committed move writes."""
    if filter is not Resample.NEAREST:
        raise NotImplementedError(
            f"{filter.value} resampling of selection coverage is not built: "
            "coverage is resampled nearest-neighbour, so a moved piece keeps "
            "a hard edge"
        )
    if coverage.dtype != np.uint8:
        raise TypeError(f"coverage must be uint8, got {coverage.dtype}")
    if coverage.shape != (src_rect.h, src_rect.w):
        raise ValueError(
            f"coverage is {coverage.shape}, source rect is {(src_rect.h, src_rect.w)}"
        )
    out = np.zeros((dst_rect.h, dst_rect.w), dtype=np.uint8)
    if dst_rect.is_empty or src_rect.is_empty:
        return out
    total = _total(progress_offset, progress_total, dst_rect)
    _banded_gather(
        [(coverage, out)], src_rect, transform, dst_rect, progress, progress_offset, total
    )
    return out


def resample_pixels(
    pixels: np.ndarray,
    src_rect: Rect,
    transform: AffineTransform,
    dst_rect: Rect,
    filter: Resample = Resample.NEAREST,
    weights_mask: np.ndarray | None = None,
    *,
    transparent_indices: tuple[int, ...] | None = None,
    progress: Progress = NULL_PROGRESS,
    progress_offset: int = 0,
    progress_total: int | None = None,
) -> np.ndarray:
    """`resample_mask` for colour: the same gather, over values instead of bits.

    Takes `(h, w)` indices or `(h, w, 4)` straight RGBA and returns the same
    shape over `dst_rect`, in the same dtype. Destination pixels whose source
    falls outside `src_rect` are **zero**, and that fill is load-bearing rather
    than incidental: see `transformed_block`, which is what keeps it from ever
    reaching a layer. For Nearest and every interpolating filter, which
    destination pixels count as sourced is decided by the nearest test, so a
    filtered piece's footprint is exactly the nearest one. RotSprite is the
    exception (below).

    **An interpolating filter on indices is refused permanently, not as
    unbuilt.** Interpolating between two palette indices is arithmetic on
    labels rather than on colour, and the obvious repair (interpolate in RGBA,
    then requantise) is the one operation this program exists to avoid: the
    transparent index (usually 247, which repeats the black at index 0) can duplicate an
    opaque colour, so a resampled pixel can land on it by proximity alone and punch a
    hole through the sprite. Checked before the filter is looked at, so an
    interpolating mode can never silently reach indices.

    **A selecting filter is not, because it never computes a value.** RotSprite
    decides each output pixel by comparing source pixels for equality and then
    copies one of them, so an index goes in and the same index comes out, and
    no colour is ever looked up and matched back to the palette. That lookup is
    the step that punches holes, and a selecting filter has none. Equality on
    indices is exact. The palette's transparent indices are passed in so that
    they compare as one class, and a transparent pixel still comes out as its
    own index, not a representative. `Resample.selects` names the property,
    and the check below reads it. RotSprite on indices with
    `transparent_indices` left as None is refused: collapsing the transparent
    class only changes the output where two or more transparent indices meet,
    so silently skipping it would be wrong in exactly the files that have
    them. `transparent_indices` is read by RotSprite only.

    **RotSprite through this function is a thin wrapper, and on its own a
    trap.** It returns `resample_rotsprite(...)`'s pixels and drops the
    footprint. RotSprite reshapes the outline, so cells inside the nearest
    footprint but outside RotSprite's hold the zero fill, and a caller that
    stamps them under the nearest mask paints index 0 into an indexed layer.
    A caller that writes pixels uses `resample_rotsprite` and its footprint,
    as `transformed_block` does. `weights_mask` is RotSprite's block mask
    here: cells outside it are never read.

    **Every other filter interpolates premultiplied, then clamps.** Blending
    straight RGBA drags the colour of a transparent pixel into its opaque
    neighbour: opaque red beside transparent black came out `(128, 0, 0, 128)`,
    a dark fringe round every sprite. Premultiplied, the transparent pixel
    contributes no colour at all. Cubic and Lanczos kernels overshoot, so
    alpha is clamped to 0..255 and each colour to 0..alpha before dividing
    back out; a result that ends up fully transparent gets RGB 0.

    **One edge rule for every filter: a tap outside the source, or outside
    `weights_mask`, carries no weight, and the rest are renormalised.** This is
    Pillow's own edge behaviour for a resize. For a lifted lasso piece
    (`weights_mask` is its mask) it is what keeps the unselected cells' colour
    from bleeding into the piece. Where the surviving weight is near zero, which
    Lanczos's negative lobes can arrange, the pixel takes its nearest sample.

    **A downscaled axis widens the kernel by the scale factor**, as every real
    resampler does, so shrinking averages what it drops rather than
    point-sampling it. That holds on the axis-aligned path, which is every
    resize and every unrotated scale. A rotation instead takes the kernel at
    unit support around each sample (2x2 for Bilinear, 4x4 Bicubic, 6x6
    Lanczos), so **a rotated downscale aliases under those three**, and
    Supersampling, which averages a grid of bilinear sub-samples sized to each
    pixel's footprint, is the mode for it.

    Interpolation is in sRGB, like Pillow's, not in linear light.

    **Progress is in destination rows.** Nearest and both interpolating
    paths, axis-aligned and rotated, work in bands of rows, several at once
    on `core/bands.py`'s pool, and report `progress_offset` plus the rows done,
    of `progress_total` (by default the offset plus `dst_rect.h`), once per
    band, so a caller resampling several layers can report them as one run.
    Every report is made from the calling thread, in band order, so the rows
    done never go backwards. **They arrive in bursts**, not evenly: the
    caller waits on the earliest unfinished band while later ones complete,
    then reports those back to back, which a throttled progress dialog draws
    as one step. `Cancelled` raised by `report` propagates once the bands
    already running have finished, the queued ones never start, and
    nothing is returned. This function's RotSprite branch
    (`resample_rotsprite`) never reports: it runs its bands one at a time on
    the calling thread, off the pool.
    """
    if not filter.selects and pixels.ndim == 2:
        raise ValueError(
            f"{filter.value} resampling cannot run on palette indices: "
            "interpolating between two index numbers is arithmetic on labels "
            "rather than on colour, and interpolating in RGBA and requantising "
            "punches holes, because a Doom palette's transparent index (usually 247, "
            "which repeats the black at index 0) can duplicate an opaque colour"
        )
    if filter is Resample.ROTSPRITE:
        return resample_rotsprite(
            pixels,
            src_rect,
            transform,
            dst_rect,
            weights_mask,
            transparent_indices,
        )[0]
    if pixels.shape[:2] != (src_rect.h, src_rect.w):
        raise ValueError(
            f"pixels are {pixels.shape[:2]}, source rect is "
            f"{(src_rect.h, src_rect.w)}"
        )
    if dst_rect.is_empty or src_rect.is_empty:
        return np.zeros((dst_rect.h, dst_rect.w) + pixels.shape[2:], dtype=pixels.dtype)

    total = _total(progress_offset, progress_total, dst_rect)
    if filter is Resample.NEAREST:
        out = np.zeros((dst_rect.h, dst_rect.w) + pixels.shape[2:], dtype=pixels.dtype)
        _banded_gather(
            [(pixels, out)], src_rect, transform, dst_rect, progress, progress_offset, total
        )
        return out
    if pixels.ndim != 3 or pixels.shape[2] != 4:
        raise ValueError(f"interpolation needs (h, w, 4) RGBA, got {pixels.shape}")
    if weights_mask is not None and weights_mask.shape != pixels.shape[:2]:
        raise ValueError(
            f"weights mask is {weights_mask.shape}, pixels are {pixels.shape[:2]}"
        )
    inverse = transform.inverse()
    if resamples_by_axis(inverse):
        return _resample_separable(
            pixels,
            src_rect,
            inverse,
            dst_rect,
            filter,
            weights_mask,
            progress=progress,
            progress_offset=progress_offset,
            progress_total=total,
        )
    return _resample_rotated(
        pixels,
        src_rect,
        transform,
        dst_rect,
        filter,
        weights_mask,
        progress=progress,
        progress_offset=progress_offset,
        progress_total=total,
    )


def _continuous_source(
    src_rect: Rect, transform: AffineTransform, dst_rect: Rect
) -> tuple[np.ndarray, np.ndarray]:
    """Each destination pixel centre, inverse-mapped into `src_rect`'s own
    pixel-index space, as floats (`(dst_rect.h, dst_rect.w)` each).

    Pixel `k`'s own centre sits at exactly `k + 0.5` in this space, matching
    the module's pixel-centre convention. Shared by the nearest gather (which
    floors this to the containing pixel) and the interpolating ones (which
    split it into an integer tap and a fractional weight), so all three agree
    exactly on where a destination pixel's centre landed.
    """
    inverse = transform.inverse()
    xs = np.arange(dst_rect.w, dtype=np.float64) + dst_rect.x + 0.5
    ys = np.arange(dst_rect.h, dtype=np.float64) + dst_rect.y + 0.5
    grid_x, grid_y = np.meshgrid(xs, ys)
    source_x, source_y = inverse.applied_to_arrays(grid_x, grid_y)
    return source_x - src_rect.x, source_y - src_rect.y


def _source_indices(
    src_rect: Rect, transform: AffineTransform, dst_rect: Rect
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Which source cell each destination cell came from, and whether it exists.

    `(row, column, inside)`, each `(dst_rect.h, dst_rect.w)`: the first two are
    indices into an array laid over `src_rect`, and are only meaningful where
    `inside` is True. Shared by both resamplers so a mask and the pixels under
    it cannot disagree by a cell about where they were sampled from.
    """
    source_x, source_y = _continuous_source(src_rect, transform, dst_rect)
    # `floor` rather than `round`: the source pixel a point falls in is the one
    # whose integer coordinate is its floor, under the pixel-centre convention
    # in the module docstring. Rounding would sample the neighbour for every
    # point in the lower half of a pixel.
    column = np.floor(source_x).astype(np.int64)
    row = np.floor(source_y).astype(np.int64)
    inside = (
        (column >= 0) & (column < src_rect.w) & (row >= 0) & (row < src_rect.h)
    )
    return row, column, inside


def _axis_aligned_source(
    src_rect: Rect, inverse: Matrix2x3, dst_rect: Rect
) -> tuple[np.ndarray, np.ndarray]:
    """`_continuous_source` for an inverse with no cross terms, as one vector
    per axis: `(source_x, source_y)`, of `dst_rect.w` and `dst_rect.h` floats.

    The same `applied_to_arrays` arithmetic, with the other axis fed zeros:
    the cross term is an exact zero either way, so each value is bit for bit
    the one `_continuous_source` gives every cell of that column or row, and
    a footprint test on these agrees with the nearest one exactly.
    """
    xs = np.arange(dst_rect.w, dtype=np.float64) + dst_rect.x + 0.5
    ys = np.arange(dst_rect.h, dtype=np.float64) + dst_rect.y + 0.5
    source_x = inverse.applied_to_arrays(xs, np.zeros_like(xs))[0] - src_rect.x
    source_y = inverse.applied_to_arrays(np.zeros_like(ys), ys)[1] - src_rect.y
    return source_x, source_y


def _total(progress_offset: int, progress_total: int | None, dst_rect: Rect) -> int:
    """The step count a resampler reports against: the caller's, or its own
    destination rows on top of the offset."""
    return progress_offset + dst_rect.h if progress_total is None else progress_total


def bands_in_flight(row_bytes: float, fixed_bytes: float = 0.0) -> int:
    """How many bands a resize runs at once: one per worker, or fewer when
    every band also holds `fixed_bytes` whatever its height.

    That fixed part is a filter's reach on a strong shrink: a Lanczos resize
    of 4000 rows to 32 reads 751 source rows for one destination row and only
    125 more for each row after it. One band at a time holds that reach once;
    four at once would hold it four times, measured at 1.9 times the peak. So
    no more run than one-row bands fit in what a single band on its own would
    hold.

    **Fewer still when that is faster.** Every band reads its reach again, so
    more and shorter bands spend more of their time on it: at 4000 to 32, two
    one-row bands at once took twice as long as one band of seven rows. The
    count is the one that turns out the most rows for the bytes it reads.
    """
    count = bands.workers()
    if not fixed_bytes:
        return count
    alone = max(_BAND_BYTES, row_bytes) + fixed_bytes
    fit = max(1, min(count, int(alone // (row_bytes + fixed_bytes))))

    def rate(flying: int) -> float:
        rows = _budget_rows(flying, row_bytes, fixed_bytes)
        return flying * rows / (fixed_bytes + rows * row_bytes)

    return max(range(1, fit + 1), key=rate)


def _budget_rows(flying: int, row_bytes: float, fixed_bytes: float) -> int:
    """Rows per band with `flying` bands at once: an equal share of
    `_BAND_BYTES` after the fixed bytes of every band past the first."""
    share = (_BAND_BYTES - (flying - 1) * fixed_bytes) // (flying * row_bytes)
    return max(1, int(share))


def resamples_by_axis(inverse: Matrix2x3) -> bool:
    """Whether a transform with this inverse resamples one axis at a time:
    no cross terms, so no turn. The one test every resampler and the Move
    tool's progress bar use to pick the unturned path, so they cannot drift."""
    return inverse.b == 0.0 and inverse.d == 0.0


def band_rows(height: int, row_bytes: float, fixed_bytes: float = 0.0) -> int:
    """Destination rows per band of a resize whose rows each cost `row_bytes`
    of transients: at most `height`, at least 1.

    `_BAND_BYTES` is split between the bands in flight (`bands_in_flight`),
    after the `fixed_bytes` each one past the first holds, so running them at
    once multiplies the speed and not the working set.
    """
    count = bands_in_flight(row_bytes, fixed_bytes)
    return min(height, _budget_rows(count, row_bytes, fixed_bytes))


def _run_banded(
    band,
    height: int,
    row_bytes: float,
    progress: Progress,
    progress_offset: int,
    progress_total: int,
    fixed_bytes: float = 0.0,
    max_rows: int | None = None,
) -> None:
    """Run `band(top, bottom)` over `height` destination rows in bands of
    `band_rows`, on `core/bands.py`'s pool, reporting `progress_offset` plus
    the rows done once per band.

    `max_rows` caps a band below what the byte budget allows, for a caller
    that runs faster on bands small enough to stay in cache. It changes the
    band height only: as many bands run at once as without it.

    `band` runs on a worker thread, so it only writes its own rows of the
    output. The reports are made here, on the calling thread and in band
    order, and are the only place `Cancelled` is raised.
    """
    rows = band_rows(height, row_bytes, fixed_bytes)
    if max_rows is not None:
        rows = max(1, min(rows, max_rows))
    bands.run_bands(
        band,
        [(top, min(height, top + rows)) for top in range(0, height, rows)],
        lambda top, bottom: progress.report(progress_offset + bottom, progress_total),
        limit=bands_in_flight(row_bytes, fixed_bytes),
    )


def _banded_gather(
    pairs: Sequence[tuple[np.ndarray, np.ndarray]],
    src_rect: Rect,
    transform: AffineTransform,
    dst_rect: Rect,
    progress: Progress,
    progress_offset: int,
    progress_total: int,
    inside_out: np.ndarray | None = None,
) -> None:
    """The nearest gather of each `(values, out)` pair into its `out`, in
    bands of destination rows, reporting `progress_offset` plus the rows done
    once per band, in band order.

    **One lookup per band serves every pair**, so the pixels of a block and
    its mask or coverage cost one set of index arithmetic between them, and
    `inside_out`, when given, receives the sourced cells from that same
    lookup instead of from gathering an all-True mask. Every `out` and
    `inside_out` must start zeroed: cells the gather never sources are left
    as they are. Each `out` is C-contiguous, as `np.zeros` makes it.

    Identical to one whole-rect gather, cell for cell, on both branches: the
    coordinates are elementwise in `_source_indices`' own operation order,
    and a band's rows start at `dst_rect.y + top`, which in float64 is the
    same number the whole rect gives them. Banded so a large enlargement
    never holds every destination pixel's coordinates at once, and so it can
    report and be cancelled part-way.

    **An axis-aligned transform gathers one axis at a time.** With no cross
    terms a destination row reads one source row and a destination column
    one source column, so the two index vectors say everything the
    coordinate grids would, and those grids are never built. The indices
    are `_source_indices`' own, cell for cell (see `_axis_aligned_source`).
    Every resize takes this branch, and so does a piece moved or scaled
    without being turned.

    **A rotation builds one band of coordinates at a time, trimmed to the
    columns the turned source can reach** (`_columns_reached`), and gathers
    each cell through one flat index into the source. Its bands are capped
    at `_GATHER_BAND_PIXELS` so a band's coordinates stay in cache: on one
    thread, a 1000-pixel piece scaled 1.3 and turned 20 degrees gathered its
    pixels in 7.3 ms in 89-row bands, against 24.4 ms in the 628-row bands
    the byte budget alone allows. The axis-aligned branch keeps the byte
    rule's bands, so a resize's band count does not move.
    """
    inverse = transform.inverse()
    # `np.take` would copy a non-contiguous source, and cast one of another
    # dtype, once per band: do both here, once.
    sources = [np.ascontiguousarray(values, dtype=out.dtype) for values, out in pairs]
    max_rows = None
    if resamples_by_axis(inverse):
        source_x, source_y = _axis_aligned_source(src_rect, inverse, dst_rect)
        # `floor`, for `_source_indices`' reason: the cell a point falls in.
        column = np.floor(source_x).astype(np.int64)
        row = np.floor(source_y).astype(np.int64)
        outside_x = (column < 0) | (column >= src_rect.w)
        outside_y = (row < 0) | (row >= src_rect.h)
        near_column = np.clip(column, 0, src_rect.w - 1)
        near_row = np.clip(row, 0, src_rect.h - 1)
        # Whichever axis shrinks harder goes first: the smaller intermediate.
        columns_first = abs(inverse.a) > abs(inverse.e)

        def band(top: int, bottom: int) -> None:
            rows = near_row[top:bottom]
            if columns_first:
                first = int(rows.min())
                stop = int(rows.max()) + 1
                rebased = rows - first
            for source, (_values, out) in zip(sources, pairs, strict=True):
                into = out[top:bottom]
                # The indices are clipped already, and "clip" writes unbuffered.
                if columns_first:
                    across = np.take(source[first:stop], near_column, axis=1)
                    np.take(across, rebased, axis=0, out=into, mode="clip")
                else:
                    down = np.take(source, rows, axis=0)
                    np.take(down, near_column, axis=1, out=into, mode="clip")
                into[outside_y[top:bottom]] = 0
                into[:, outside_x] = 0
            if inside_out is not None:
                inside_out[top:bottom] = ~outside_y[top:bottom, None] & ~outside_x

    else:
        quad = transform.applied_to_rect(src_rect)
        xs = np.arange(dst_rect.w, dtype=np.float64) + dst_rect.x + 0.5
        # The column terms of `applied_to_arrays`, once for every band.
        across_x, across_y = inverse.a * xs, inverse.d * xs
        index = np.int32 if src_rect.h * src_rect.w < 2**31 else np.intp
        # A view, never a copy: every source was made C-contiguous above.
        flat_sources = [_cells(source).reshape(-1) for source in sources]
        targets = [_cells(out) for _values, out in pairs]
        max_rows = max(1, _GATHER_BAND_PIXELS // dst_rect.w)

        def band(top: int, bottom: int) -> None:
            start, stop = _columns_reached(quad, dst_rect, top, bottom)
            if start >= stop:
                return
            ys = np.arange(top, bottom, dtype=np.float64) + dst_rect.y + 0.5
            # `applied_to_arrays`' order, then the rect's offset on its own,
            # as `_continuous_source` does: folding it in moves the last bit.
            source_x = across_x[None, start:stop] + (inverse.b * ys)[:, None]
            source_x += inverse.c
            source_x -= src_rect.x
            source_y = across_y[None, start:stop] + (inverse.e * ys)[:, None]
            source_y += inverse.f
            source_y -= src_rect.y
            # `floor`, for `_source_indices`' reason: the cell a point falls in.
            np.floor(source_x, out=source_x)
            np.floor(source_y, out=source_y)
            inside = source_x >= 0
            inside &= source_x < src_rect.w
            inside &= source_y >= 0
            inside &= source_y < src_rect.h
            # Clipped while still floats, so no out-of-range value is ever cast.
            np.clip(source_x, 0, src_rect.w - 1, out=source_x)
            np.clip(source_y, 0, src_rect.h - 1, out=source_y)
            flat = source_y.astype(index)
            flat *= src_rect.w
            flat += source_x.astype(index)
            outside = ~inside
            for source, target in zip(flat_sources, targets, strict=True):
                into = target[top:bottom, start:stop]
                np.take(source, flat, out=into, mode="clip")
                # A zero of the cell's own type: a raw-bytes cell refuses a plain 0.
                into[outside] = np.zeros((), into.dtype)
            if inside_out is not None:
                inside_out[top:bottom, start:stop] = inside

    _run_banded(
        band,
        dst_rect.h,
        dst_rect.w * _GATHER_PIXEL_BYTES,
        progress,
        progress_offset,
        progress_total,
        max_rows=max_rows,
    )


#: Unsigned integer types one cell's channels can be read as in one load.
_CELL_TYPES = {1: np.uint8, 2: np.uint16, 4: np.uint32, 8: np.uint64}


def _cells(array: np.ndarray) -> np.ndarray:
    """A C-contiguous `(h, w)` or `(h, w, c)` array as `(h, w)` cells, one
    value each: itself when 2D, else a view taking each cell's channels as one
    unsigned integer (an RGBA cell as one `uint32`), so a gather moves a whole
    cell per index. Raises rather than copies when the channels are strided."""
    if array.ndim == 2:
        return array
    width = array.shape[2] * array.itemsize
    return array.view(_CELL_TYPES.get(width, np.dtype((np.void, width))))[..., 0]


#: Columns `_columns_reached` adds each side of the turned source's extent.
#: The extent comes from the forward-mapped corners and the gather tests
#: inverse-mapped centres, which can disagree by a few ulps at an edge.
_SPAN_PAD = 2


def _columns_reached(
    quad: Quad, dst_rect: Rect, top: int, bottom: int
) -> tuple[int, int]:
    """`(start, stop)`: the columns of `dst_rect` that rows `top` to `bottom`
    of it can source from, given `quad`, the source rect's outline in
    destination space. Clamped to `dst_rect`; `start >= stop` when the rows
    miss the outline altogether.

    The outline is convex, so the part of it inside the rows' strip is
    bounded by the corners in the strip and the edges' crossings of its top
    and bottom lines; a cell whose centre is outside that x-extent cannot be
    sourced. Padded by `_SPAN_PAD` columns a side. The rotated nearest gather
    and the rotated interpolating path call this per band, so its only job is
    to never leave out a sourced cell.
    """
    low = dst_rect.y + top
    high = dst_rect.y + bottom
    reached = []
    corners = quad.corners
    for index, start in enumerate(corners):
        end = corners[(index + 1) % 4]
        if low <= start.y <= high:
            reached.append(start.x)
        for line in (low, high):
            if (start.y - line) * (end.y - line) < 0.0:
                share = (line - start.y) / (end.y - start.y)
                reached.append(start.x + share * (end.x - start.x))
    if not reached:
        return 0, 0
    first = math.floor(min(reached)) - dst_rect.x - _SPAN_PAD
    last = math.ceil(max(reached)) - dst_rect.x + _SPAN_PAD
    return max(0, first), min(dst_rect.w, last)


def _interpolation_inside(
    src_rect: Rect, source_x: np.ndarray, source_y: np.ndarray
) -> np.ndarray:
    """The same containment test `_source_indices` uses, over already-computed
    continuous coordinates: does the pixel a destination centre falls in exist
    in the source. An interpolating filter reaches taps past that pixel, and
    they must not widen the footprint beyond the nearest one."""
    column = np.floor(source_x).astype(np.int64)
    row = np.floor(source_y).astype(np.int64)
    return (column >= 0) & (column < src_rect.w) & (row >= 0) & (row < src_rect.h)


# ----------------------------------------------------------------------
# RotSprite
# ----------------------------------------------------------------------


#: Transient bytes per destination pixel sampling one RotSprite band: measured
#: 93 on RGBA and 80 on indices, every pixel sourced, rounded up.
_ROTSPRITE_PIXEL_BYTES = 96

#: How far from an exact 0 or 1 a matrix entry may be and still count as a
#: right angle: a Shift-snapped quarter turn is `6 * radians(15)`, not `pi / 2`.
_RIGHT_ANGLE_TOLERANCE = 1e-9


def _is_right_angle(transform: AffineTransform) -> bool:
    """Whether the linear part is a signed permutation: a multiple of 90
    degrees at unit scale, flips included, within `_RIGHT_ANGLE_TOLERANCE`."""
    matrix = transform.matrix()

    def near(value: float, target: float) -> bool:
        return abs(abs(value) - target) <= _RIGHT_ANGLE_TOLERANCE

    straight = near(matrix.a, 1.0) and near(matrix.e, 1.0)
    straight = straight and near(matrix.b, 0.0) and near(matrix.d, 0.0)
    swapped = near(matrix.b, 1.0) and near(matrix.d, 1.0)
    swapped = swapped and near(matrix.a, 0.0) and near(matrix.e, 0.0)
    return straight or swapped


def resample_rotsprite(
    pixels: np.ndarray,
    src_rect: Rect,
    transform: AffineTransform,
    dst_rect: Rect,
    mask: np.ndarray | None = None,
    transparent_indices: tuple[int, ...] | None = None,
    prepared: rotsprite.Intermediate | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """`pixels`, laid over `src_rect`, RotSprite-resampled into `dst_rect`.

    Returns `(pixels, footprint)`: the values in `pixels`' own shape and dtype
    over `dst_rect`, and a boolean `(dst_rect.h, dst_rect.w)` array saying
    which cells RotSprite sourced. **The footprint is not the nearest one.**
    RotSprite smooths the outline against everything outside `mask` (or
    outside `src_rect`), so it loses cells at convex corners and can gain
    them at concave notches, and every cell outside it holds zero. A caller
    that writes pixels must stamp them under this footprint. Every footprint
    cell holds a value copied from inside `mask`: cells outside `mask` are
    never read, so an unselected cell's value cannot reach the result.

    `transparent_indices` is read on indices only, and is required there
    unless `prepared` is given: the palette's transparent indices compare as
    one class. `prepared` is a `rotsprite.build` of these same pixels, mask
    and transparent indices, so a caller rendering one block under many
    transforms builds it once; only its shape can be checked here.

    **Right angles are Nearest.** When the linear part is a signed
    permutation (a multiple of 90 degrees at unit scale, flips included),
    this returns exactly what the nearest gather gives, pixels and footprint,
    without building anything. RotSprite's centre sample reads an off-centre
    sub-cell of its 8x image, and at a quarter turn that sub-cell can be a
    corner the smoothing has rounded, so it changes cells a quarter turn
    should carry over losslessly. The tolerance exists because a
    Shift-snapped quarter turn is `6 * radians(15)` in floating point.

    **Banded over destination rows**, each band sampling its own rows'
    coordinates: the sample is pointwise, so the bands are exact, and a large
    piece enlarged would otherwise hold gigabytes of per-pixel temporaries.
    The build is not banded: it is held whole, and `rotsprite.MAX_CELLS`
    bounds it.

    **No progress reporting**, and no pool: the bands run one at a time on the
    calling thread. This is the Move tool's piece resampler, whose other
    filters do report; Resize Image uses `resample_rotsprite_edges_kept`,
    which reports too.
    """
    indexed = pixels.ndim == 2
    if pixels.shape[:2] != (src_rect.h, src_rect.w):
        raise ValueError(
            f"pixels are {pixels.shape[:2]}, source rect is "
            f"{(src_rect.h, src_rect.w)}"
        )
    if mask is not None and mask.shape != pixels.shape[:2]:
        raise ValueError(f"mask is {mask.shape}, pixels are {pixels.shape[:2]}")
    if prepared is None and indexed and transparent_indices is None:
        raise ValueError(
            "RotSprite on palette indices needs the palette's transparent "
            "indices: they compare as one class, and read as distinct values, "
            "two of them meeting beside an opaque pixel would erode its corner"
        )
    if prepared is not None and prepared.shape != pixels.shape[:2]:
        raise ValueError(
            f"the prepared RotSprite build is for {prepared.shape}, pixels are "
            f"{pixels.shape[:2]}"
        )
    out = np.zeros((dst_rect.h, dst_rect.w) + pixels.shape[2:], dtype=pixels.dtype)
    footprint = np.zeros((dst_rect.h, dst_rect.w), dtype=bool)
    if dst_rect.is_empty or src_rect.is_empty:
        return out, footprint

    if _is_right_angle(transform):
        row, column, inside = _source_indices(src_rect, transform, dst_rect)
        out[inside] = pixels[row[inside], column[inside]]
        footprint[inside] = True if mask is None else mask[row[inside], column[inside]]
        return out, footprint

    if prepared is None:
        prepared = rotsprite.build(pixels, mask, transparent_indices or ())
    band = max(1, int(_BAND_BYTES // (dst_rect.w * _ROTSPRITE_PIXEL_BYTES)))
    for top in range(0, dst_rect.h, band):
        bottom = min(dst_rect.h, top + band)
        rows = Rect(dst_rect.x, dst_rect.y + top, dst_rect.w, bottom - top)
        source_x, source_y = _continuous_source(src_rect, transform, rows)
        out[top:bottom], footprint[top:bottom] = rotsprite.sample(
            prepared, source_x, source_y
        )
    return out, footprint


@dataclass(frozen=True, eq=False)
class RotSpritePrep:
    """A block and the RotSprite build of it, held across renders.

    The build depends only on the block (its pixels, mask and, on indices,
    its palette's transparent indices), never on the transform, so a piece
    being turned and nudged is built once. `transformed_block` refuses one
    whose `block` is not the block it was handed: a stale build is a bug to
    surface, and block identity is the whole invalidation.
    """

    block: PixelBlock
    intermediate: rotsprite.Intermediate


def _transparent_indices_of(block: PixelBlock) -> tuple[int, ...] | None:
    """The palette's transparent indices for an indexed block; None on RGBA."""
    if block.pixels.ndim != 2:
        return None
    assert block.palette is not None
    return block.palette.transparent_indices


def prepare_rotsprite(block: PixelBlock) -> RotSpritePrep:
    """Build `block` for RotSprite once, for `transformed_block(prepared=)`.

    Raises `ValueError` above `rotsprite.MAX_CELLS`, before allocating."""
    return RotSpritePrep(
        block,
        rotsprite.build(block.pixels, block.mask, _transparent_indices_of(block) or ()),
    )


#: Destination-to-source pixel ratio at or above which the edge-kept path
#: builds a slab per band: measured, the two paths cost the same near 0.3.
_ROTSPRITE_SLAB_RATIO = 0.3

#: Source rows either side of a band's slab: a wrong edge row at 1x corrupts
#: 14 of the 16 8x rows of the first two source rows, and no further.
_ROTSPRITE_HALO = 2

#: Transient bytes per destination pixel of one band, per path: measured at
#: most 194 pointwise and 50 for the slab's last pass, on RGBA.
_ROTSPRITE_POINTWISE_BYTES = 256
_ROTSPRITE_SLAB_PIXEL_BYTES = 64

#: Transient bytes per source cell of a band's slab: measured 133 on RGBA.
_ROTSPRITE_SLAB_CELL_BYTES = 160


def resample_rotsprite_edges_kept(
    pixels: np.ndarray,
    src_rect: Rect,
    transform: AffineTransform,
    dst_rect: Rect,
    transparent_indices: tuple[int, ...] | None = None,
    *,
    progress: Progress = NULL_PROGRESS,
    progress_offset: int = 0,
    progress_total: int | None = None,
) -> np.ndarray:
    """RotSprite for a whole image: the image's own edge is kept, not smoothed.

    Resize Image's RotSprite. `resample_rotsprite` smooths a piece's outline
    against "outside"; a canvas edge is not an outline, so here each Scale2x
    pass reads past the image as its own edge cell, and the corners stay
    square with no zero fill. Every destination cell the nearest test counts
    as sourced gets a value, so the footprint is the nearest one and cells
    outside it are zero, as in `resample_pixels`. Axis-aligned transforms
    only (a scale, perhaps flipped); anything else raises.

    **Keyed by value, never labelled.** `build` compacts values with
    `np.unique`, which alone costs about 1.5 seconds on a 4000x4000 truecolour
    image. Here keys come straight from the values: on indices through a
    256-entry table sending every transparent index to one key, on RGBA as
    the packed value with every alpha-0 value sent to one key. That is the
    same equality relation `build`'s keys give, and Scale2x only ever compares
    and copies, so the output is identical byte for byte. The output is
    always the value sampled, never its key. `MAX_CELLS` does not apply:
    nothing is held, and both paths below stay within `_BAND_BYTES` across
    the bands in flight.

    **Two paths, one result, banded over destination rows.** A shrink
    evaluates all three passes pointwise from the source, only where the
    centre sample reads, so its cost follows the output size. An enlargement
    runs the first two passes densely over a slab of source rows per band,
    with `_ROTSPRITE_HALO` extra rows each side so the slab's own clamped
    edge never reaches a sampled row, then the third pass pointwise. Which
    one runs is a speed choice only, by `_ROTSPRITE_SLAB_RATIO`. Reports once
    per band, in destination rows and in band order, as `resample_pixels`
    does.
    """
    indexed = pixels.ndim == 2
    if pixels.shape[:2] != (src_rect.h, src_rect.w):
        raise ValueError(
            f"pixels are {pixels.shape[:2]}, source rect is "
            f"{(src_rect.h, src_rect.w)}"
        )
    if indexed and transparent_indices is None:
        raise ValueError(
            "RotSprite on palette indices needs the palette's transparent "
            "indices: they compare as one class, and read as distinct values, "
            "two of them meeting beside an opaque pixel would erode its corner"
        )
    inverse = transform.inverse()
    if inverse.b != 0.0 or inverse.d != 0.0:
        raise ValueError(
            "RotSprite with the image edge kept runs on an axis-aligned scale "
            "only, not a rotation"
        )
    out = np.zeros((dst_rect.h, dst_rect.w) + pixels.shape[2:], dtype=pixels.dtype)
    if dst_rect.is_empty or src_rect.is_empty:
        return out

    h, w = src_rect.h, src_rect.w
    values = rotsprite.packed(pixels)
    key = rotsprite.keyer(indexed, transparent_indices or ())
    top_row = Rect(dst_rect.x, dst_rect.y, dst_rect.w, 1)
    source_x = _continuous_source(src_rect, transform, top_row)[0][0]
    columns = np.floor(source_x).astype(np.int64)
    column_inside = (columns >= 0) & (columns < w)
    root_x = np.clip(np.floor(8.0 * source_x).astype(np.int64), 0, 8 * w - 1)

    slab = dst_rect.w * dst_rect.h >= _ROTSPRITE_SLAB_RATIO * w * h
    if slab:
        row_bytes = dst_rect.w * _ROTSPRITE_SLAB_PIXEL_BYTES
        row_bytes += h / dst_rect.h * w * _ROTSPRITE_SLAB_CELL_BYTES
    else:
        row_bytes = dst_rect.w * _ROTSPRITE_POINTWISE_BYTES
    total = _total(progress_offset, progress_total, dst_rect)

    def band(top: int, bottom: int) -> None:
        rows = Rect(dst_rect.x, dst_rect.y + top, 1, bottom - top)
        source_y = _continuous_source(src_rect, transform, rows)[1][:, 0]
        source_rows = np.floor(source_y).astype(np.int64)
        row_inside = (source_rows >= 0) & (source_rows < h)
        root_y = np.clip(np.floor(8.0 * source_y).astype(np.int64), 0, 8 * h - 1)
        if slab:
            band_values = _rotsprite_slab(values, key, root_x, root_y)
        else:
            band_values = rotsprite.pointwise(values, key, 3, root_x, root_y)
        band_out = rotsprite.unpacked(band_values, not indexed)
        band_out[~(row_inside[:, None] & column_inside[None, :])] = 0
        out[top:bottom] = band_out

    _run_banded(band, dst_rect.h, row_bytes, progress, progress_offset, total)
    return out


def _rotsprite_slab(
    values: np.ndarray, key, root_x: np.ndarray, root_y: np.ndarray
) -> np.ndarray:
    """One band of the enlarge path: the source rows it reads plus the halo,
    two dense passes, then the third pass pointwise."""
    h = values.shape[0]
    first = max(0, (int(root_y.min()) >> 3) - _ROTSPRITE_HALO)
    last = min(h, (int(root_y.max()) >> 3) + _ROTSPRITE_HALO + 1)
    level4 = rotsprite.dense_passes(values[first:last], key, 2)
    return rotsprite.pointwise(level4, key, 1, root_x, root_y - 8 * first)


# ----------------------------------------------------------------------
# Interpolating resamplers
# ----------------------------------------------------------------------


def _triangle(t: np.ndarray) -> np.ndarray:
    return np.maximum(0.0, 1.0 - np.abs(t))


def _catmull_rom(t: np.ndarray) -> np.ndarray:
    """Cubic convolution at `a = -0.5`, the constant Pillow's bicubic uses."""
    at = np.abs(t)
    at2 = at * at
    at3 = at2 * at
    near = 1.5 * at3 - 2.5 * at2 + 1.0
    far = -0.5 * at3 + 2.5 * at2 - 4.0 * at + 2.0
    return np.where(at <= 1.0, near, np.where(at < 2.0, far, 0.0))


def _lanczos3(t: np.ndarray) -> np.ndarray:
    return np.where((t >= -3.0) & (t < 3.0), np.sinc(t) * np.sinc(t / 3.0), 0.0)


#: The tap offsets a rotated Lanczos sample reads on each axis.
_LANCZOS3_OFFSETS = range(-2, 4)

#: `(cos, sin)` of `k * pi / 3` for each offset `k`, exact where exact.
_THIRD_TURNS = {
    -2: (-0.5, -math.sqrt(3.0) / 2.0),
    -1: (0.5, -math.sqrt(3.0) / 2.0),
    0: (1.0, 0.0),
    1: (0.5, math.sqrt(3.0) / 2.0),
    2: (-0.5, math.sqrt(3.0) / 2.0),
    3: (-1.0, 0.0),
}


def _lanczos3_taps(frac: np.ndarray, offsets=_LANCZOS3_OFFSETS) -> list[np.ndarray]:
    """`_lanczos3(frac - k)` as float32 for each `k` in `offsets` (-2..3), for
    `frac` in 0..1, from three trig calls rather than twelve.

    All six offsets share one `frac` and `t = frac - k` with integer `k`, so
    `sin(pi t) = (-1)^k sin(pi frac)` and `sin(pi t / 3)` expands from one sine
    and cosine of `pi frac / 3`. A `frac` above one half is evaluated at
    `1 - frac`, which is exact there, with each offset `k` taking offset
    `1 - k`'s weight, since the kernel is even: that keeps every sine away
    from a multiple of pi, where it would cancel. At a pixel centre the
    weights off the centre tap are exact zeros, where `_lanczos3` returns
    about 1e-17 from rounding in `sin(k pi)`.
    """
    if offsets != _LANCZOS3_OFFSETS:
        raise ValueError(f"Lanczos taps are built for offsets -2..3, not {offsets}")
    mirrored = frac > 0.5
    near = np.where(mirrored, 1.0 - frac, frac)
    scaled_sine = np.sin(np.pi * near)
    scaled_sine *= 3.0 / (np.pi * np.pi)
    third = near * (np.pi / 3.0)
    sine, cosine = np.sin(third), np.cos(third)
    del third
    weights = {}
    for k in _LANCZOS3_OFFSETS:
        cos_k, sin_k = _THIRD_TURNS[k]
        window = sine * cos_k
        if sin_k:
            window -= cosine * sin_k
        window *= scaled_sine
        t = near - k
        t *= t
        if k == 0:
            # sinc's relative error at |t| < 1e-10 is about 1e-20; 0/0 below.
            centre = near < 1e-10
            t[centre] = 1.0
        window /= t
        if k % 2:
            np.negative(window, out=window)
        if k == 0:
            window[centre] = 1.0
        weights[k] = window.astype(np.float32)
        del window, t
    del near, scaled_sine, sine, cosine, centre
    for k in (-2, -1, 0):
        low, high = weights[k], weights[1 - k]
        held = low.copy()
        np.copyto(low, high, where=mirrored)
        np.copyto(high, held, where=mirrored)
    return [weights[k] for k in _LANCZOS3_OFFSETS]


def _kernel_taps(kernel):
    """The generic per-axis weight builder for `_gather_taps`: one kernel
    call per tap offset, each as float32."""

    def weights_for(frac: np.ndarray, offsets) -> list[np.ndarray]:
        return [kernel(frac - offset).astype(np.float32) for offset in offsets]

    return weights_for


def _box(t: np.ndarray) -> np.ndarray:
    """Point-evaluated at each tap's centre, half-open as Pillow's is, so a tap
    on a shared boundary belongs to one destination pixel, not two. The bounds
    sit a hair high so that tie resolves as exact arithmetic would: `1/sx`
    lands an ulp off `37/12`, which otherwise flips a whole tap."""
    return ((t > -0.5 + _TIE) & (t <= 0.5 + _TIE)).astype(np.float64)


#: Far above float64 error on a pixel coordinate, far below any real gap.
_TIE = 1e-9


#: `(kernel, support)` per filter. Supersampling's entry is its downscale
#: kernel; an enlarged axis, and every sub-sample of a rotation, is bilinear.
_KERNELS = {
    Resample.BILINEAR: (_triangle, 1.0),
    Resample.BICUBIC: (_catmull_rom, 2.0),
    Resample.LANCZOS3: (_lanczos3, 3.0),
    Resample.SUPERSAMPLE: (_box, 0.5),
}

#: Below this share of a pixel's full kernel weight surviving the edge and
#: mask rule, the pixel takes its nearest sample instead of dividing by it.
_MIN_WEIGHT = 0.01

#: Rough transient working set of a banded resample, so a 4000x4000 resize
#: never holds several float copies of the whole image at once. The resize
#: loops, the nearest gather and the rotated interpolating path split it
#: between the bands they run at once (`band_rows`), and the rotated gather
#: caps its bands lower still (`_GATHER_BAND_PIXELS`); `resample_rotsprite`,
#: the one Move-only loop left, runs one band at a time and gives it all to
#: that band.
_BAND_BYTES = 64 * 1024 * 1024

#: Transient bytes per destination pixel of one nearest-gather band. The
#: rotated gather measured 30, and 35 counting a capped band's per-band
#: vectors, the same with a mask and the sourced cells gathered alongside;
#: the axis-aligned one holds a fraction of that. Kept at the 64 the old
#: coordinate grids needed, so a resize's bands, which use it too, stay put.
_GATHER_PIXEL_BYTES = 64

#: The most destination pixels in one band of the rotated nearest gather, so
#: a band's coordinates stay in cache. Swept from 32 to 256 rows on pieces
#: 986 to 1668 pixels wide, four workers: about 128 rows was best on all
#: three, and 150,000 pixels (89 to 152 rows on those) was best as one count.
_GATHER_BAND_PIXELS = 150_000

#: The most sub-samples per axis Supersampling takes on a rotation.
_MAX_SUBSAMPLES = 8

#: Transient bytes per destination pixel of one rotated interpolating band:
#: measured 189 Bilinear and Supersampling, 298 Lanczos, on RGBA, rounded up.
#: Its bands take the byte rule's height uncapped: capping them at 16, 32 or
#: 64 rows was never faster on four workers, and 32 cost a 512-pixel piece
#: and a 0.25 Supersampling shrink 30 to 35%.
_ROTATED_PIXEL_BYTES = 320


def _premultiplied(pixels: np.ndarray, mask: np.ndarray | None) -> np.ndarray:
    """Straight RGBA uint8 as float32 premultiplied `(r, g, b, a)`, with a
    fifth channel holding `mask` (as 0/1) when there is one, every channel
    already multiplied by it, so a masked-out tap contributes nothing."""
    channels = 4 if mask is None else 5
    out = np.empty(pixels.shape[:2] + (channels,), dtype=np.float32)
    alpha = pixels[..., 3].astype(np.float32)
    out[..., :3] = pixels[..., :3] * (alpha / 255.0)[..., None]
    out[..., 3] = alpha
    if mask is not None:
        out[..., 4] = mask
        out[..., :4] *= out[..., 4:5]
    return out


def _clamp_premultiplied(acc: np.ndarray) -> None:
    """In place, on normalised premultiplied RGBA: alpha into 0..255 and each
    colour into 0..alpha, so no overshoot survives into a valid pixel."""
    np.clip(acc[..., 3], 0.0, 255.0, out=acc[..., 3])
    np.clip(acc[..., :3], 0.0, acc[..., 3:4], out=acc[..., :3])


def _clamp_between_passes(acc: np.ndarray) -> None:
    """In place: each channel into what an 8-bit intermediate could hold,
    independently, as Pillow's two-pass resize does.

    Deliberately looser than `_clamp_premultiplied`: pinning colour to the
    intermediate alpha throws away ringing the second pass would have
    cancelled. Measured against Pillow on random RGBA upscaled under Lanczos,
    this clamp agrees within 3 at alpha 128 and up, the alpha one differs by
    21, and no clamp at all differs by 20 even on opaque input.
    """
    if acc.shape[-1] == 5:
        np.clip(acc[..., 4], 0.0, None, out=acc[..., 4])
        np.clip(acc[..., :4], 0.0, 255.0 * acc[..., 4:5], out=acc[..., :4])
    else:
        np.clip(acc, 0.0, 255.0, out=acc)


def _unpremultiplied(
    acc: np.ndarray, starved: np.ndarray, nearest
) -> np.ndarray:
    """Premultiplied sums back to straight RGBA uint8. `acc` is already
    normalised; `starved` pixels take `nearest()`'s straight uint8 instead."""
    _clamp_premultiplied(acc[..., :4])
    alpha = acc[..., 3]
    out = np.empty(acc.shape[:-1] + (4,), dtype=np.uint8)
    out[..., 3] = np.rint(alpha)
    visible = out[..., 3] > 0
    scale = np.divide(
        255.0, alpha, out=np.zeros_like(alpha), where=visible
    )[..., None]
    out[..., :3] = np.rint(np.minimum(acc[..., :3] * scale, 255.0))
    out[~visible, :3] = 0
    if starved.any():
        out[starved] = nearest()[starved]
    return out


def _normalised(acc: np.ndarray, weight: np.ndarray) -> np.ndarray:
    """Divide a sum's four colour channels by the weight that survived the
    edge and mask rule. Returns where that weight was too small to divide by,
    for the caller's nearest fallback."""
    starved = weight < _MIN_WEIGHT
    np.divide(acc[..., :4], weight[..., None], out=acc[..., :4], where=~starved[..., None])
    return starved


def _axis_taps(
    centres: np.ndarray, size: int, kernel, support: float, filterscale: float
) -> tuple[np.ndarray, np.ndarray]:
    """Per destination position, the source taps and their weights on one axis.

    Pillow's coefficient layout: the kernel is stretched by `filterscale`
    (above 1 on a downscaled axis, which is the prefilter), taps start at
    `floor(centre - support + 0.5)`, and taps outside `0..size` get no weight
    before the rest are renormalised. Returns `(taps, weights)`, each
    `(len(centres), width)`, taps clipped in range so they index safely.
    """
    reach = support * filterscale
    width = 2 * int(math.ceil(reach)) + 1
    start = np.floor(centres - reach + 0.5).astype(np.int64)
    taps = start[:, None] + np.arange(width, dtype=np.int64)[None, :]
    weights = kernel((taps + 0.5 - centres[:, None]) / filterscale)
    weights[(taps < 0) | (taps >= size)] = 0.0
    total = weights.sum(axis=1, keepdims=True)
    np.divide(weights, total, out=weights, where=total != 0.0)
    return np.clip(taps, 0, size - 1), weights.astype(np.float32)


def _axis_kernel(filter: Resample, scale: float):
    """`(kernel, support, filterscale)` for one axis at `scale` source pixels
    per destination pixel."""
    if filter is Resample.SUPERSAMPLE and scale <= 1.0:
        filter = Resample.BILINEAR
    kernel, support = _KERNELS[filter]
    return kernel, support, max(1.0, scale)


def _resample_separable(
    pixels: np.ndarray,
    src_rect: Rect,
    inverse: Matrix2x3,
    dst_rect: Rect,
    filter: Resample,
    weights_mask: np.ndarray | None,
    *,
    progress: Progress = NULL_PROGRESS,
    progress_offset: int = 0,
    progress_total: int | None = None,
) -> np.ndarray:
    """The axis-aligned path: two one-dimensional passes, horizontal first.

    Per-axis coordinates come from `_axis_aligned_source`, the same
    arithmetic as `_continuous_source`, whose cross terms are exact zeros
    here, so the footprint test agrees bit for bit with the nearest one.
    Works in bands of destination rows, horizontally filtering only the
    source rows each band reads, and clamps between the passes as an 8-bit
    intermediate would.
    Reports once per band, in band order, a band with no sourced row
    included.
    """
    source_x, source_y = _axis_aligned_source(src_rect, inverse, dst_rect)
    column = np.floor(source_x).astype(np.int64)
    row = np.floor(source_y).astype(np.int64)
    inside_x = (column >= 0) & (column < src_rect.w)
    inside_y = (row >= 0) & (row < src_rect.h)

    x_taps, x_weights = _axis_taps(
        source_x, src_rect.w, *_axis_kernel(filter, abs(inverse.a))
    )
    y_taps, y_weights = _axis_taps(
        source_y, src_rect.h, *_axis_kernel(filter, abs(inverse.e))
    )
    near_column = np.clip(column, 0, src_rect.w - 1)
    near_row = np.clip(row, 0, src_rect.h - 1)

    channels = 4 if weights_mask is None else 5
    out = np.zeros((dst_rect.h, dst_rect.w, 4), dtype=np.uint8)
    # float32 bytes per destination row: the source rows it reads, then the
    # horizontal result and its gather temporary, then the vertical sum.
    reads = max(1.0, abs(inverse.e))
    source_row_bytes = (src_rect.w + 2 * dst_rect.w) * channels * 4
    row_bytes = reads * source_row_bytes + 2 * dst_rect.w * channels * 4
    # A band's first row reads the kernel's whole reach, the rest `reads` each.
    reach_bytes = max(0.0, y_taps.shape[1] - reads) * source_row_bytes
    total = _total(progress_offset, progress_total, dst_rect)

    def band(top: int, bottom: int) -> None:
        live = inside_y[top:bottom]
        if not live.any():
            return
        band_taps = y_taps[top:bottom]
        first, last = int(band_taps.min()), int(band_taps.max()) + 1
        source = _premultiplied(
            pixels[first:last],
            None if weights_mask is None else weights_mask[first:last],
        )
        across = np.zeros((last - first, dst_rect.w, channels), dtype=np.float32)
        for k in range(x_taps.shape[1]):
            taps = np.take(source, x_taps[:, k], axis=1)
            taps *= x_weights[None, :, k, None]
            across += taps
        del source, taps
        _clamp_between_passes(across)
        down = np.zeros((bottom - top, dst_rect.w, channels), dtype=np.float32)
        for k in range(band_taps.shape[1]):
            taps = np.take(across, band_taps[:, k] - first, axis=0)
            taps *= y_weights[top:bottom, k, None, None]
            down += taps
        del across, taps
        if weights_mask is None:
            starved = np.zeros(down.shape[:2], dtype=bool)
        else:
            starved = _normalised(down, down[..., 4])
        # `top` and `bottom` are this call's own arguments, so the fallback
        # reads this band's rows whichever band a worker runs next.
        result = _unpremultiplied(
            down,
            starved,
            lambda: pixels[near_row[top:bottom, None], near_column[None, :]],
        )
        result[~(live[:, None] & inside_x[None, :])] = 0
        out[top:bottom] = result

    _run_banded(
        band, dst_rect.h, row_bytes, progress, progress_offset, total, reach_bytes
    )
    return out


def _resample_rotated(
    pixels: np.ndarray,
    src_rect: Rect,
    transform: AffineTransform,
    dst_rect: Rect,
    filter: Resample,
    weights_mask: np.ndarray | None,
    *,
    progress: Progress = NULL_PROGRESS,
    progress_offset: int = 0,
    progress_total: int | None = None,
) -> np.ndarray:
    """The rotated path: a 2D gather at unit support around each sample.

    Supersampling instead averages a `kx x ky` grid of bilinear sub-samples
    per destination pixel, each count twice the ceiling of how many source
    pixels one destination step spans on that axis (the inverse matrix's
    column norms), capped at `_MAX_SUBSAMPLES`. Twice, because one sub-sample
    per source pixel still leaves a 1-pixel checkerboard rotated 30 degrees
    at quarter scale 10 levels off flat grey; two per pixel leave 3. An axis
    that is not shrunk takes one, so an enlarging rotation stays Bilinear, as
    Supersampling is everywhere else. Every tap of every sub-sample goes into
    one weighted sum, so the edge and mask rule apply to all of them.

    Works in bands of destination rows on `core/bands.py`'s pool, each
    trimmed to the columns the turned source can reach (`_columns_reached`):
    a cell outside them is unsourced, so it keeps the zero fill whether or
    not it is computed. The source is premultiplied once, before the run,
    and only read. Reports once per band, in band order, a band that misses
    the source included.
    """
    inverse = transform.inverse()
    if filter is Resample.SUPERSAMPLE:
        kernel, support = _triangle, 1.0
        across = math.hypot(inverse.a, inverse.d)
        down = math.hypot(inverse.b, inverse.e)
        counts = [
            1 if span <= 1.0 + 1e-9 else min(_MAX_SUBSAMPLES, 2 * math.ceil(span - 1e-9))
            for span in (across, down)
        ]
    else:
        kernel, support = _KERNELS[filter]
        counts = [1, 1]
    weights_for = _lanczos3_taps if filter is Resample.LANCZOS3 else _kernel_taps(kernel)
    offsets_x = (np.arange(counts[0]) + 0.5) / counts[0] - 0.5
    offsets_y = (np.arange(counts[1]) + 0.5) / counts[1] - 0.5
    reach = int(support)

    quad = transform.applied_to_rect(src_rect)
    source = _premultiplied(pixels, weights_mask)
    subsamples = counts[0] * counts[1]
    out = np.zeros((dst_rect.h, dst_rect.w, 4), dtype=np.uint8)
    xs = np.arange(dst_rect.w, dtype=np.float64) + dst_rect.x + 0.5

    def band(top: int, bottom: int) -> None:
        start, stop = _columns_reached(quad, dst_rect, top, bottom)
        if start >= stop:
            return
        ys = np.arange(top, bottom, dtype=np.float64) + dst_rect.y + 0.5
        grid_x, grid_y = np.meshgrid(xs[start:stop], ys)
        centre_x, centre_y = inverse.applied_to_arrays(grid_x, grid_y)
        del grid_x, grid_y
        centre_x -= src_rect.x
        centre_y -= src_rect.y
        inside = _interpolation_inside(src_rect, centre_x, centre_y)
        acc = np.zeros(centre_x.shape + (source.shape[-1],), dtype=np.float32)
        # A masked source carries its surviving weight as its fifth channel.
        surviving = None if weights_mask is not None else np.zeros(acc.shape[:2], np.float32)
        for oy in offsets_y:
            for ox in offsets_x:
                sample_x = centre_x + (inverse.a * ox + inverse.b * oy)
                sample_y = centre_y + (inverse.d * ox + inverse.e * oy)
                _gather_taps(
                    acc, surviving, source, sample_x, sample_y, weights_for, reach, src_rect
                )
        if subsamples > 1:
            acc /= subsamples
            if surviving is not None:
                surviving /= subsamples
        starved = _normalised(acc, acc[..., 4] if surviving is None else surviving)
        near_column = np.clip(np.floor(centre_x).astype(np.int64), 0, src_rect.w - 1)
        near_row = np.clip(np.floor(centre_y).astype(np.int64), 0, src_rect.h - 1)
        result = _unpremultiplied(
            acc, starved, lambda: pixels[near_row, near_column]
        )
        result[~inside] = 0
        out[top:bottom, start:stop] = result

    _run_banded(
        band,
        dst_rect.h,
        dst_rect.w * _ROTATED_PIXEL_BYTES,
        progress,
        progress_offset,
        _total(progress_offset, progress_total, dst_rect),
    )
    return out


def _gather_taps(
    acc: np.ndarray,
    surviving: np.ndarray | None,
    source: np.ndarray,
    sample_x: np.ndarray,
    sample_y: np.ndarray,
    weights_for,
    reach: int,
    src_rect: Rect,
) -> None:
    """Add one sample's weighted taps into `acc`, which has the source's
    channels, and the weight that survived the edge rule into `surviving`.

    `weights_for(frac, offsets)` gives one axis's float32 weights, one array
    per offset (`_kernel_taps`, or `_lanczos3_taps`). The source-edge part of
    the rule is separable, so it zeroes per-axis weights once. A masked
    source carries its surviving weight as its fifth channel instead, so
    `surviving` is None there.
    """
    fx, fy = sample_x - 0.5, sample_y - 0.5
    x0 = np.floor(fx).astype(np.int64)
    y0 = np.floor(fy).astype(np.int64)
    frac_x, frac_y = fx - x0, fy - y0
    offsets = range(1 - reach, reach + 1)

    def axis(start, frac, size, stride):
        weights, indices = [], []
        for offset, weight in zip(offsets, weights_for(frac, offsets), strict=True):
            tap = start + offset
            weight[(tap < 0) | (tap >= size)] = 0.0
            weights.append(weight)
            indices.append(np.clip(tap, 0, size - 1) * stride)
        return weights, indices

    x_weights, x_indices = axis(x0, frac_x, src_rect.w, 1)
    y_weights, y_indices = axis(y0, frac_y, src_rect.h, src_rect.w)
    flat = source.reshape(-1, source.shape[-1])
    for weight_y, index_y in zip(y_weights, y_indices, strict=True):
        for weight_x, index_x in zip(x_weights, x_indices, strict=True):
            taps = np.take(flat, index_y + index_x, axis=0)
            taps *= (weight_y * weight_x)[..., None]
            acc += taps
    if surviving is not None:
        surviving += sum(y_weights) * sum(x_weights)


def transformed_selection(
    selection: Selection,
    transform: AffineTransform,
    filter: Resample = Resample.NEAREST,
    *,
    progress: Progress = NULL_PROGRESS,
    progress_offset: int = 0,
    progress_total: int | None = None,
) -> Selection:
    """`selection` moved, scaled and rotated by `transform`.

    **A free function rather than a method**, matching `combined()`'s precedent:
    it keeps `selection.py`, which the whole program imports, from importing
    this module at all.

    **The whole-pixel move is exact and allocates nothing.** A translation by
    integers renames the bounds and hands the same mask on, so dragging the
    frame around, which is most of what this tool does, cannot degrade a lasso
    shape and cannot turn a free rectangle into a raster. Everything else
    rasterises, and goes through `Selection.from_mask` so the result is trimmed
    and an all-True mask normalises back to a bare rectangle.

    Not clipped to any document here: a region dragged off the canvas and back
    within one gesture must lose nothing, so clipping belongs at the commit.

    A feathered selection resamples its coverage instead of its 50% mask, so a
    turned or scaled feather keeps its soft edge.

    The resample reports in rows of the destination's bounding box, as
    `resample_mask` does; the empty and whole-pixel cases do not report.
    """
    if selection.bounds.is_empty:
        return Selection(bounds=Rect(0, 0, 0, 0))

    if transform.is_integral_translation:
        return selection.translated(int(transform.dx), int(transform.dy))

    destination = transform.bbox_of(selection.bounds)
    if destination.is_empty:
        return Selection(bounds=Rect(0, 0, 0, 0))
    reporting = {
        "progress": progress,
        "progress_offset": progress_offset,
        "progress_total": progress_total,
    }
    if selection.coverage is not None:
        coverage = selection.filled_coverage_window(selection.bounds)
        return Selection.from_coverage(
            destination,
            resample_coverage(
                coverage, selection.bounds, transform, destination, filter, **reporting
            ),
        )
    source = selection.filled_window(selection.bounds)
    return Selection.from_mask(
        destination,
        resample_mask(
            source, selection.bounds, transform, destination, filter, **reporting
        ),
    )


def transformed_block(
    block: PixelBlock,
    transform: AffineTransform,
    filter: Resample = Resample.NEAREST,
    *,
    prepared: RotSpritePrep | None = None,
    progress: Progress = NULL_PROGRESS,
) -> PixelBlock:
    """`transformed_selection` for pixels: a floating piece moved, scaled, turned.

    **The whole-pixel move hands the same arrays on**, exactly as the selection
    version hands the same mask on, so dragging a piece around cannot degrade it
    and the canvas's identity-keyed ARGB cache keeps hitting for the whole drag.

    Everything else resamples, and the mask comes back with it: a rotated
    rectangle is not a rectangle, so the piece stops being a bare rect and the
    mask is what says which of the destination cells were actually sourced. An
    all-True result normalises back to `None`, so a pure scale of a rectangle
    stays free the same way `_tighten` keeps a scaled `Selection` free.

    **That mask is the only thing keeping `resample_pixels`'s zero fill out of a
    layer, so the chain is worth stating.** `clipboard.stamp` writes every pixel
    when a block's mask is `None` and only the masked ones otherwise; a resampled
    block always carries a mask *except* where every cell was sourced, and there
    is no fill to leak. What guarantees a non-sourced cell forces a `False` is
    `Quad.bounding_rect` rounding outward. If that ever breaks, the symptom is
    index 0 painted into an indexed layer, silently, with nothing on screen
    saying so.

    The fill is deliberately **not** `clipboard.empty_value(document)`: that
    raises for a palette with no transparent index, which would newly refuse
    rotating a *pasted* block in a document that has nothing to do with cutting.

    A block with coverage resamples it with `resample_coverage`'s gather, and
    its mask is then `coverage > 0` by construction, unsourced cells being 0.

    **Nearest is one gather**: the pixels and the block's coverage or mask
    share one lookup per band, and an unmasked block's mask is the cells that
    lookup sourced, so no all-True mask is built and gathered beside it.

    **An interpolating `filter` reaches the pixels only.** The mask and
    coverage resample nearest, so an interpolated piece has exactly the
    nearest piece's footprint and a hard edge. The block's own mask is passed
    as the pixels' `weights_mask`, so an interpolating filter never reads a
    cell outside the lifted shape.

    **RotSprite's mask is its own footprint**, from `resample_rotsprite`, not
    the nearest one: reshaping the silhouette is half of what it is for. The
    zero fill still cannot reach a layer, because every footprint cell holds
    a value RotSprite copied from inside the lifted mask, and the unselected
    cells are never read. On a lasso the footprint can gain cells at concave
    notches, each filled from an inside neighbour. A feathered piece resamples
    its coverage nearest as usual, then zeroes it wherever the footprint is
    False, so RotSprite can only remove cells from it; the mask is then
    `coverage > 0` as for every coverage block.

    `prepared` is `prepare_rotsprite(block)`, read by RotSprite only, so a
    caller rendering one block under many transforms builds it once. It
    **must** have been prepared from this very block, and is refused
    otherwise, whatever the filter: a build from another block would stamp
    another block's pixels.

    `progress` hears from the pixel pass alone, in destination rows, out of
    the destination's row count: Nearest's one gather, or an interpolating
    filter's `resample_pixels`, never the mask or coverage gather beside it,
    so the rows done never go backwards. RotSprite and the whole-pixel move
    do not report.
    """
    if prepared is not None and prepared.block is not block:
        raise ValueError(
            "the prepared RotSprite build is for a different block: it must be "
            "rebuilt whenever the block it was made from is replaced"
        )
    if block.is_empty or transform.is_identity:
        return block

    if transform.is_integral_translation:
        return block.translated(int(transform.dx), int(transform.dy))

    source = block.rect
    destination = transform.bbox_of(source)
    if filter is Resample.ROTSPRITE:
        return _rotsprite_block(block, transform, source, destination, prepared)
    if filter is Resample.NEAREST:
        pixels, mask, coverage = _nearest_arrays(
            block, transform, source, destination, with_pixels=True, progress=progress
        )
    else:
        pixels = resample_pixels(
            block.pixels, source, transform, destination, filter, block.mask, progress=progress
        )
        _none, mask, coverage = _nearest_arrays(
            block, transform, source, destination, with_pixels=False
        )
    if coverage is not None:
        reached = coverage > 0
        return PixelBlock(
            pixels=pixels,
            kind=block.kind,
            origin=destination.top_left,
            palette=block.palette,
            mask=None if reached.all() else reached,
            coverage=coverage,
        )
    return PixelBlock(
        pixels=pixels,
        kind=block.kind,
        origin=destination.top_left,
        palette=block.palette,
        mask=None if mask.all() else mask,
    )


def _nearest_arrays(
    block: PixelBlock,
    transform: AffineTransform,
    source: Rect,
    destination: Rect,
    *,
    with_pixels: bool,
    progress: Progress = NULL_PROGRESS,
) -> tuple[np.ndarray | None, np.ndarray | None, np.ndarray | None]:
    """`(pixels, mask, coverage)` over `destination`, nearest, from one lookup
    per band: the block's coverage when it has one (`mask` is then None),
    else its mask, else the cells the transform sources, which come from the
    lookup itself rather than from gathering an all-True mask. `pixels` is
    gathered beside them when `with_pixels`, and is None otherwise. Reports
    to `progress` once per band."""
    shape = (destination.h, destination.w)
    pairs = []
    pixels = mask = coverage = inside = None
    if with_pixels:
        pixels = np.zeros(shape + block.pixels.shape[2:], dtype=block.pixels.dtype)
        pairs.append((block.pixels, pixels))
    if block.coverage is not None:
        coverage = np.zeros(shape, dtype=np.uint8)
        pairs.append((block.coverage, coverage))
    else:
        mask = np.zeros(shape, dtype=bool)
        if block.mask is not None:
            pairs.append((block.mask, mask))
        else:
            inside = mask
    if not destination.is_empty and not source.is_empty:
        _banded_gather(
            pairs,
            source,
            transform,
            destination,
            progress,
            0,
            destination.h,
            inside_out=inside,
        )
    return pixels, mask, coverage


def _rotsprite_block(
    block: PixelBlock,
    transform: AffineTransform,
    source: Rect,
    destination: Rect,
    prepared: RotSpritePrep | None,
) -> PixelBlock:
    """`transformed_block`'s RotSprite branch; its docstring has the mask rule."""
    pixels, footprint = resample_rotsprite(
        block.pixels,
        source,
        transform,
        destination,
        block.mask,
        _transparent_indices_of(block),
        None if prepared is None else prepared.intermediate,
    )
    coverage = None
    mask = footprint
    if block.coverage is not None:
        coverage = resample_coverage(block.coverage, source, transform, destination)
        coverage[~footprint] = 0
        mask = coverage > 0
    return PixelBlock(
        pixels=pixels,
        kind=block.kind,
        origin=destination.top_left,
        palette=block.palette,
        mask=None if mask.all() else mask,
        coverage=coverage,
    )


__all__ = [
    "HANDLE_SHARE_OF_FRAME",
    "IDENTITY_MATRIX",
    "ROTATION_GRIP_PX",
    "ROTATION_STALK_PX",
    "handle_extent",
    "stalk_length",
    "AffineTransform",
    "Matrix2x3",
    "PointF",
    "Quad",
    "RESAMPLE_CHOICES",
    "RESAMPLE_TIPS",
    "Resample",
    "RotSpritePrep",
    "prepare_rotsprite",
    "resample_coverage",
    "resample_mask",
    "resample_pixels",
    "resample_rotsprite",
    "resample_rotsprite_edges_kept",
    "resamples_by_axis",
    "rotation_handle",
    "transformed_block",
    "transformed_selection",
]
