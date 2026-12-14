"""Liquify's displacement field: an inverse map on a node grid, edited by dabs.

Output pixel `p` shows the source at `p + d(p)`. Applying the field is a
gather, so it can leave no hole, and a zero field is the untouched image.
Node `(i, j)` sits at pixel centre `(i * cell + 0.5, j * cell + 0.5)` and
holds `d` there; between nodes `d` is read bilinearly. `cell` is 1 until the
node count would pass `MAX_NODES`, then the next power of two that fits.

A dab composes a small map `M` under the brush onto the field. The new output
at `p` comes from the current output at `q = M(p)`, which itself shows the
source at `q + d(q)`, so `d'(p) = q + d(q) - p`. Every `d(q)` is read from the
field as it was before the dab: a dab that read its own writes would smear
along the direction it wrote in. Restore is the exception to the composition:
it scales `d` toward zero in place and snaps what is left to exactly zero, so
a restored area reads the original bytes and not merely something close.

The brush's weight always reaches zero at the rim with zero slope, whatever
the hardness. A weight that stopped short of zero would tear the image along
every dab's circle.

Mirrored dabs go in together (`dabs`). Where copies overlap, their shifts
`q - p` are summed into one map and the field is read once through it, so a
field that is its own mirror image stays one, where the last writer winning
would not. Summing the copies' finished results instead (`d + sum(d_i - d)`)
is not a map at all: it adds one read of the field per copy and takes the
unmoved value away as often, which amplifies the field's fine detail on every
dab until it overflows. Restore's copies multiply the fraction each leaves:
summed, two full-strength copies would flip `d` to `-d` and never settle.

`FieldSteps` keeps what stepping back one stroke needs: the field's values
before the stroke, per tile copied on first touch. Swapping a step's tiles
with the field's current values turns an undo record into a redo record, so
one record serves both.
"""

from __future__ import annotations

from collections.abc import Callable
from math import ceil, floor, isfinite

import numpy as np

from daubed.core.geometry import (
    SUBPIXEL,
    Rect,
    Size,
    Symmetry,
    mirror_flips,
    mirror_lines,
)
from daubed.core.warp import InverseMap

PUSH = "push"
TWIRL_RIGHT = "twirl_right"
TWIRL_LEFT = "twirl_left"
PUCKER = "pucker"
BLOAT = "bloat"
RESTORE = "restore"
MODES = (PUSH, TWIRL_RIGHT, TWIRL_LEFT, PUCKER, BLOAT, RESTORE)

_TWIRL_TWIN = {TWIRL_RIGHT: TWIRL_LEFT, TWIRL_LEFT: TWIRL_RIGHT}

#: Inclusive node box `(i0, j0, i1, j1)`.
NodeBox = tuple[int, int, int, int]

#: One dab as `dabs` takes it: `(centre, mode, delta)`.
Copy = tuple[tuple[float, float], str, tuple[float, float]]

#: 2048x2048 keeps one node per pixel; anything larger shares nodes.
MAX_NODES = 4_200_000

#: The interval a held mode's default `rate` is sized for, in seconds.
NOMINAL_TICK = 0.033

#: Full-strength change per second at the brush centre: radians for a twirl,
#: a scale fraction for Pucker and Bloat, the fraction removed for Restore.
RATE_PER_SECOND = {
    TWIRL_RIGHT: 3.0,
    TWIRL_LEFT: 3.0,
    PUCKER: 1.5,
    BLOAT: 1.5,
    RESTORE: 6.0,
}

#: A restored node this close to zero, in pixels, becomes exactly zero.
RESTORE_SNAP = 0.01

#: One dab scales by at most this, so a Bloat can never fold through its centre.
_MAX_SCALE_STEP = 0.9

STEP_TILE = 64
STEP_BUDGET_BYTES = 64 * 1024 * 1024


def _node_count(extent: int, cell: int) -> int:
    """Nodes along an axis so every pixel centre lies between two of them."""
    return (extent + cell - 2) // cell + 1


def cell_for(size: Size) -> int:
    """The smallest power-of-two cell whose grid stays within `MAX_NODES`."""
    cell = 1
    while _node_count(size.w, cell) * _node_count(size.h, cell) > MAX_NODES:
        cell *= 2
    return cell


def falloff(t2, hardness: float):
    """Brush weight at squared normalised distance `t2`, zero at and past the rim.

    Hardness 0 is `(1 - t2)^3`, hardness 1 the flatter-topped `(1 - t2^2)^2`.
    Both arrive at the rim with zero slope.
    """
    t2 = np.minimum(np.asarray(t2, dtype=np.float64), 1.0)
    soft = (1.0 - t2) ** 3
    hard = (1.0 - t2 * t2) ** 2
    return soft + (hard - soft) * hardness


def _snap(c: float) -> float:
    """A centre coordinate on the 1/`SUBPIXEL` grid, where `x2 - c` is exact:
    a dab and its mirror image then see node offsets that differ in sign alone."""
    return round(c * SUBPIXEL) / SUBPIXEL


def mirror_copies(centre, mode: str, delta, size: Size, symmetry: Symmetry) -> list[Copy]:
    """A dab and its mirror images under `symmetry`, the dab itself first.

    Centres are pixel-edge coordinates, so the pixel mirror `x2 - 1 - x` is
    `x2 - c` here. A flipped axis negates that axis of a Push's motion, and
    one flip alone reverses a twirl. Tiling adds nothing: only the mirror
    flags and lines are read. The centre is first held to 1/`SUBPIXEL` px
    (`_snap`), which moves a dab by at most 1/512 px.

    **Never deduplicated.** A dab centred on a mirror line and its twin share
    a position and differ in motion, and the pair is what cancels the motion
    across the line.
    """
    x2, y2 = mirror_lines(size, symmetry)
    cx, cy = _snap(centre[0]), _snap(centre[1])
    dx, dy = delta
    copies = []
    for flip_h, flip_v in mirror_flips(symmetry):
        copies.append((
            (x2 - cx if flip_h else cx, y2 - cy if flip_v else cy),
            _TWIRL_TWIN.get(mode, mode) if flip_h != flip_v else mode,
            (-dx if flip_h else dx, -dy if flip_v else dy),
        ))
    return copies


def _overlap(a: NodeBox, b: NodeBox) -> NodeBox | None:
    i0, j0 = max(a[0], b[0]), max(a[1], b[1])
    i1, j1 = min(a[2], b[2]), min(a[3], b[3])
    return None if i0 > i1 or j0 > j1 else (i0, j0, i1, j1)


def _within(part: NodeBox, box: NodeBox) -> tuple[slice, slice]:
    """`part`'s rows and columns as slices of an array laid over `box`."""
    return (
        slice(part[1] - box[1], part[3] - box[1] + 1),
        slice(part[0] - box[0], part[2] - box[0] + 1),
    )


def _paired(parts: list, combine):
    """Fold `parts` by neighbouring pairs: `(a . b) . (c . d)`.

    Mirroring swaps the copies within each pair, or one pair with the other,
    and a commutative `combine` gives the same bits either way. A running
    fold would round differently on the two sides of a mirror line.
    """
    while len(parts) > 1:
        parts = [
            combine(parts[n], parts[n + 1]) if n + 1 < len(parts) else parts[n]
            for n in range(0, len(parts), 2)
        ]
    return parts[0]


def merge_boxes(boxes) -> list[NodeBox]:
    """`boxes` with every overlapping group replaced by its bounding box, so
    far-apart mirror copies stay apart and none is covered twice."""
    merged: list[NodeBox] = []
    for box in boxes:
        grew = True
        while grew:
            grew = False
            for other in merged:
                if _overlap(box, other) is not None:
                    merged.remove(other)
                    box = (
                        min(box[0], other[0]),
                        min(box[1], other[1]),
                        max(box[2], other[2]),
                        max(box[3], other[3]),
                    )
                    grew = True
                    break
        merged.append(box)
    return merged


def _read(d: np.ndarray, gx, gy) -> np.ndarray:
    """Bilinear read of a `(2, h, w)` block at node coordinates, edge-clamped."""
    h, w = d.shape[1:]
    gx = np.clip(gx, 0, w - 1)
    gy = np.clip(gy, 0, h - 1)
    i = np.floor(gx).astype(np.intp)
    j = np.floor(gy).astype(np.intp)
    i1 = np.minimum(i + 1, w - 1)
    j1 = np.minimum(j + 1, h - 1)
    fx, fy = gx - i, gy - j
    top = d[:, j, i] * (1 - fx) + d[:, j, i1] * fx
    bottom = d[:, j1, i] * (1 - fx) + d[:, j1, i1] * fx
    return top * (1 - fy) + bottom * fy


def _read_offset(d: np.ndarray, i, j, ox, oy) -> np.ndarray:
    """`_read` at node `(i + ox, j + oy)`, each offset taken as sign and size.

    A mirrored dab reads at the negated offset from the mirrored node. Split
    this way it steps the other way by the same whole nodes and blends with
    the same fraction, so the two reads agree to the bit. From an absolute
    coordinate the fractions would round differently on the two sides.
    """
    h, w = d.shape[1:]
    ax, ay = np.abs(ox), np.abs(oy)
    nx, ny = np.floor(ax), np.floor(ay)
    fx, fy = ax - nx, ay - ny
    way_x = np.where(ox < 0, -1, 1)
    way_y = np.where(oy < 0, -1, 1)
    i0 = np.clip(i + way_x * nx, 0, w - 1).astype(np.intp)
    i1 = np.clip(i + way_x * (nx + 1), 0, w - 1).astype(np.intp)
    j0 = np.clip(j + way_y * ny, 0, h - 1).astype(np.intp)
    j1 = np.clip(j + way_y * (ny + 1), 0, h - 1).astype(np.intp)
    near = d[:, j0, i0] * (1 - fx) + d[:, j0, i1] * fx
    far = d[:, j1, i0] * (1 - fx) + d[:, j1, i1] * fx
    return near * (1 - fy) + far * fy


class LiquifyField:
    """Two float32 planes of inverse displacement over a layer of `size`."""

    def __init__(self, size: Size, cell: int | None = None) -> None:
        if size.w < 1 or size.h < 1:
            raise ValueError("a liquify field needs a non-empty layer")
        self.size = size
        self.cell = cell_for(size) if cell is None else int(cell)
        if self.cell < 1:
            raise ValueError("liquify cell must be positive")
        self.w = _node_count(size.w, self.cell)
        self.h = _node_count(size.h, self.cell)
        self.d = np.zeros((2, self.h, self.w), dtype=np.float32)
        #: Called with the node box a dab is about to write, when set.
        self.before_write: Callable[[NodeBox], None] | None = None

    def node_box(self, centre, radius: float) -> NodeBox | None:
        """The nodes within `radius` of `centre`, clipped; None when off the grid."""
        cx, cy = centre
        if not (isfinite(cx) and isfinite(cy)):
            raise ValueError("liquify dab centre must be finite")
        if not (isfinite(radius) and radius > 0):
            raise ValueError("liquify dab radius must be positive and finite")
        cell = self.cell
        i0 = max(floor((cx - radius - 0.5) / cell) + 1, 0)
        j0 = max(floor((cy - radius - 0.5) / cell) + 1, 0)
        i1 = min(ceil((cx + radius - 0.5) / cell) - 1, self.w - 1)
        j1 = min(ceil((cy + radius - 0.5) / cell) - 1, self.h - 1)
        if i0 > i1 or j0 > j1:
            return None
        return i0, j0, i1, j1

    def dab(
        self,
        centre,
        radius: float,
        mode: str,
        strength: float,
        *,
        delta=(0.0, 0.0),
        hardness: float = 0.5,
        weight: Callable[[NodeBox], np.ndarray | None] | None = None,
        rate: float | None = None,
    ) -> NodeBox | None:
        """Apply one dab and return the node box it wrote, or None.

        `delta` is the brush motion a Push carries. `rate` is the amount one
        dab of a held mode applies at full strength (see `RATE_PER_SECOND`),
        defaulting to one nominal tick's worth. `weight` answers a node box
        with a per-node multiplier in 0..1, or None for 1 everywhere.
        """
        boxes = self.dabs(
            [(centre, mode, delta)], radius, strength,
            hardness=hardness, weight=weight, rate=rate,
        )
        return boxes[0] if boxes else None

    def dabs(
        self,
        copies,
        radius: float,
        strength: float,
        *,
        hardness: float = 0.5,
        weight: Callable[[NodeBox], np.ndarray | None] | None = None,
        rate: float | None = None,
    ) -> list[NodeBox]:
        """Apply several dabs as one and return the node boxes written.

        `copies` are `(centre, mode, delta)`, as `mirror_copies` builds them.
        Every copy reads the field as it was before any of them. Where they
        overlap, the four map modes' shifts are summed into one map and
        Restore's remaining fractions multiplied; a node one copy alone
        reaches gets exactly what `dab` would write there.
        """
        copies = list(copies)
        restoring = {mode == RESTORE for _centre, mode, _delta in copies}
        if len(restoring) > 1:
            raise ValueError("Restore cannot share a dab with another mode")
        # Summed shifts stack on a mirror line, so a copy shares the cap with
        # the ones it overlaps. Alone, it keeps the whole of it.
        boxes = [self.node_box(centre, radius) for centre, _mode, _delta in copies]
        plans = []
        for (centre, mode, delta), box in zip(copies, boxes):
            crowd = sum(
                1 for other in boxes
                if box is not None and other is not None and _overlap(box, other) is not None
            )
            limit = _MAX_SCALE_STEP / max(crowd, 1)
            plans.append(
                self._plan(centre, radius, mode, strength, delta, hardness, weight, rate, limit)
            )
        restore = restoring == {True}
        writes = [
            (plan[0], plan[1], self._combined(index, plans, restore))
            for index, plan in enumerate(plans)
            if plan is not None
        ]
        # Every value above was read before anything below is written.
        for box, _inside, _new in writes:
            if self.before_write is not None:
                self.before_write(box)
        for (i0, j0, i1, j1), inside, new in writes:
            block = self.d[:, j0 : j1 + 1, i0 : i1 + 1]
            np.copyto(block, new, where=inside, casting="same_kind")
        return [box for box, _inside, _new in writes]

    def _plan(self, centre, radius, mode, strength, delta, hardness, weight, rate, limit):
        """One dab against the field as it stands, writing nothing.

        `(box, inside, value)`, or None when it reaches no node. `value` is
        each node's shift `q - p`, or for Restore the fraction it keeps, and
        is the identity (zero, or one) wherever the dab does not reach.
        """
        if mode not in MODES:
            raise ValueError(f"unknown liquify mode: {mode!r}")
        if not all(isfinite(v) for v in (strength, hardness, *delta)):
            raise ValueError("liquify dab values must be finite")
        box = self.node_box(centre, radius)
        if box is None:
            return None
        i0, j0, i1, j1 = box
        cx, cy = centre
        cell = self.cell
        px = (np.arange(i0, i1 + 1) * cell + 0.5)[None, :]
        py = (np.arange(j0, j1 + 1) * cell + 0.5)[:, None]
        dx, dy = px - cx, py - cy
        k = strength * falloff((dx * dx + dy * dy) / (radius * radius), hardness)
        if weight is not None and (scale := weight(box)) is not None:
            k = k * scale
        inside = k > 0
        if not inside.any():
            return None
        if rate is None and mode != PUSH:
            rate = RATE_PER_SECOND[mode] * NOMINAL_TICK

        if mode == RESTORE:
            return box, inside, 1.0 - np.minimum(k * rate, 1.0)
        if mode == PUSH:
            sx, sy = -k * delta[0], -k * delta[1]
        elif mode in (TWIRL_RIGHT, TWIRL_LEFT):
            angle = k * rate * (-1.0 if mode == TWIRL_RIGHT else 1.0)
            sn, cs = np.sin(angle), np.cos(angle)
            sx = dx * (cs - 1.0) - dy * sn
            sy = dx * sn + dy * (cs - 1.0)
        else:
            amount = np.minimum(k * rate, limit)
            if mode == BLOAT:
                amount = -amount
            sx, sy = dx * amount, dy * amount
        return box, inside, np.stack(np.broadcast_arrays(sx, sy))

    def _combined(self, index: int, plans: list, restore: bool) -> np.ndarray:
        """The values copy `index` writes over its box, with every copy that
        overlaps the box folded in."""
        box, _inside, value = plans[index]
        i0, j0, i1, j1 = box
        parts = []
        for n, plan in enumerate(plans):
            shared = None if n == index or plan is None else _overlap(box, plan[0])
            if n == index:
                parts.append(value)
            elif shared is not None:
                part = np.full(value.shape, 1.0 if restore else 0.0)
                rows, cols = _within(shared, box)
                other_rows, other_cols = _within(shared, plan[0])
                part[..., rows, cols] = plan[2][..., other_rows, other_cols]
                parts.append(part)
            else:
                # Kept as a place in the pairing; combining it changes nothing.
                parts.append(1.0 if restore else 0.0)
        block = self.d[:, j0 : j1 + 1, i0 : i1 + 1]
        if restore:
            new = block * _paired(parts, np.multiply)
            near_zero = new[0] * new[0] + new[1] * new[1] < RESTORE_SNAP * RESTORE_SNAP
            new[:, near_zero] = 0.0
            return new
        # The shift is kept apart from p, so a zero shift reads the node itself.
        shift = _paired(parts, np.add)
        # Fancy indexing copies, and nothing is written until after it.
        old = _read_offset(
            self.d,
            np.arange(i0, i1 + 1)[None, :],
            np.arange(j0, j1 + 1)[:, None],
            shift[0] / self.cell,
            shift[1] / self.cell,
        )
        return shift + old

    def pixel_rect(self, box: NodeBox) -> Rect:
        """The layer rect whose output the nodes of `box` can change.

        A node reaches the pixels strictly between its two neighbours, which
        at cell 1 is its own pixel alone.
        """
        i0, j0, i1, j1 = box
        cell = self.cell
        return Rect.from_bounds(
            max((i0 - 1) * cell + 1, 0),
            max((j0 - 1) * cell + 1, 0),
            min((i1 + 1) * cell, self.size.w),
            min((j1 + 1) * cell, self.size.h),
        )

    def mapper(self, origin=(0, 0)) -> InverseMap:
        """An inverse map for `sample_warp`, local to a source crop at `origin`."""
        d, cell = self.d, self.cell
        ox, oy = origin
        if cell == 1:

            def direct(x, y):
                xi = np.floor(x).astype(np.intp)
                yi = np.floor(y).astype(np.intp)
                return x + d[0][yi, xi] - ox, y + d[1][yi, xi] - oy

            return direct

        def between_nodes(x, y):
            shift = _read(d, (x - 0.5) / cell, (y - 0.5) / cell)
            return x + shift[0] - ox, y + shift[1] - oy

        return between_nodes


class FieldStep:
    """One stroke's before-values: the tiles it touched, keyed `(row, col)`."""

    __slots__ = ("tiles",)

    def __init__(self) -> None:
        self.tiles: dict[tuple[int, int], np.ndarray] = {}

    @property
    def nbytes(self) -> int:
        return sum(tile.nbytes for tile in self.tiles.values())


class FieldSteps:
    """Per-stroke undo and redo records for one field, under a byte budget.

    `begin()` opens a step and has the field report each box before a dab
    writes it; `close()` files the step when it touched anything. Past the
    budget the oldest steps are dropped, never the newest, and `dropped`
    says that some stroke can no longer be stepped back.
    """

    def __init__(
        self,
        field: LiquifyField,
        *,
        budget: int = STEP_BUDGET_BYTES,
        tile: int = STEP_TILE,
    ) -> None:
        self._field = field
        self._budget = budget
        self._tile = tile
        self._undo: list[FieldStep] = []
        self._redo: list[FieldStep] = []
        self._open: FieldStep | None = None
        self.dropped = False

    @property
    def can_undo(self) -> bool:
        return bool(self._undo)

    @property
    def can_redo(self) -> bool:
        return bool(self._redo)

    @property
    def is_open(self) -> bool:
        return self._open is not None

    @property
    def nbytes(self) -> int:
        open_bytes = self._open.nbytes if self._open is not None else 0
        return open_bytes + sum(step.nbytes for step in self._undo + self._redo)

    def _tile_slices(self, key: tuple[int, int]) -> tuple[slice, slice]:
        row, col = key
        t = self._tile
        return slice(row * t, (row + 1) * t), slice(col * t, (col + 1) * t)

    def begin(self) -> None:
        self.close()
        self._open = FieldStep()
        self._field.before_write = self.touch

    def touch(self, box: NodeBox) -> None:
        """Copy every tile under `box` that the open step does not hold yet."""
        step = self._open
        if step is None:
            raise RuntimeError("no liquify step is open")
        i0, j0, i1, j1 = box
        t = self._tile
        for row in range(j0 // t, j1 // t + 1):
            for col in range(i0 // t, i1 // t + 1):
                if (row, col) not in step.tiles:
                    rows, cols = self._tile_slices((row, col))
                    step.tiles[row, col] = self._field.d[:, rows, cols].copy()

    def close(self) -> FieldStep | None:
        """End the open step. A step that touched nothing is not filed, and
        leaves any redo records standing."""
        step, self._open = self._open, None
        self._field.before_write = None
        if step is None or not step.tiles:
            return None
        self._redo.clear()
        self._undo.append(step)
        while len(self._undo) > 1 and self.nbytes > self._budget:
            del self._undo[0]
            self.dropped = True
        return step

    def swap(self, step: FieldStep) -> None:
        """Exchange a step's tiles with the field's current values."""
        for key, saved in step.tiles.items():
            rows, cols = self._tile_slices(key)
            live = self._field.d[:, rows, cols]
            step.tiles[key] = live.copy()
            live[:] = saved

    def rects(self, step: FieldStep) -> list[Rect]:
        """The layer rects a swap of `step` can change, one per tile."""
        t = self._tile
        field = self._field
        return [
            field.pixel_rect((
                col * t,
                row * t,
                min((col + 1) * t, field.w) - 1,
                min((row + 1) * t, field.h) - 1,
            ))
            for row, col in step.tiles
        ]

    def undo(self) -> list[Rect] | None:
        """Step back one stroke; the rects to render again, or None."""
        return self._move(self._undo, self._redo)

    def redo(self) -> list[Rect] | None:
        return self._move(self._redo, self._undo)

    def _move(self, source: list[FieldStep], target: list[FieldStep]) -> list[Rect] | None:
        if self._open is not None:
            raise RuntimeError("close the open liquify step before stepping")
        if not source:
            return None
        step = source.pop()
        self.swap(step)
        target.append(step)
        return self.rects(step)
