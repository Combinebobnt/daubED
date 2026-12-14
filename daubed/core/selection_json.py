"""A selection's shape as Paint.NET-style polygon-list JSON.

`{"polygonList": ["3,4,9,4,9,10,3,10", ...]}`: one string per closed loop, a
flat list of `x,y` grid-corner integers with the last point implicitly
joined back to the first. This is what Copy Selection puts on the system
clipboard and Paste Selection reads back, so a selection shape can be copied
between documents as plain text.

**Grid-corner coordinates, not pixel centres.** A vertex like `3,4` names the
corner where pixel columns 2 and 3 meet, not the middle of either pixel. That
is what lets an axis-aligned pixel selection produce axis-aligned integer
vertices with no fractional coordinate anywhere: pixel `(2, 4)` selected alone
is the four corners `(2, 4), (3, 4), (3, 5), (2, 5)`.

**Even-odd across every loop combined, not one fill per loop.** A single fill
rule applied to the union of every loop's edges is what expresses both a hole
(an inner loop within an outer one) and two disjoint regions (two outer loops
with no relationship to each other) without the reader needing to know which
case it is looking at: a point is inside the selection iff a ray from it
crosses an odd number of edges, counting every loop's edges together. Nonzero
winding would need each loop tagged as "outer" or "hole", and this format
carries no such tag.

**No polygon/geometry library.** This project's dependencies are numpy,
Pillow and PyQt5 only, and `core/` cannot import PyQt5 regardless. Both
directions below are plain numpy: a boundary trace for the mask-to-polygon
direction, a scanline fill for the reverse, the same shape as
`core/rasterise.py`'s single-polygon fill but generalised to several loops at
once.

**Qt-free, like the rest of `core/`**: nothing here reads or writes the
system clipboard. `main_window.py`'s Copy Selection and Paste Selection own
that side, in JSON built and read through this module.
"""

from __future__ import annotations

import numpy as np

from daubed.core.geometry import Rect, Size

Point = tuple[int, int]
Loop = list[Point]


class SelectionJsonError(Exception):
    """A clipboard payload could not be read as selection polygon JSON."""


# ----------------------------------------------------------------------
# Mask -> polygon JSON (Copy Selection)
# ----------------------------------------------------------------------


def mask_to_polygon_json(mask: np.ndarray, bounds: Rect) -> dict:
    """`mask` (a `(bounds.h, bounds.w)` bool array) as `{"polygonList": [...]}`.

    One loop string per closed boundary this mask has, in absolute
    grid-corner coordinates (`bounds.x`/`bounds.y` added on): possibly several
    for disjoint regions, and an inner loop for every hole. An empty mask
    gives an empty list rather than raising, the read side's signal for "no
    selection" (`polygon_json_to_mask` returns `None` for it).
    """
    if mask.dtype != np.bool_:
        raise TypeError(f"selection mask must be boolean, got {mask.dtype}")
    if mask.shape != (bounds.h, bounds.w):
        raise ValueError(
            f"mask shape {mask.shape} does not match bounds {(bounds.h, bounds.w)}"
        )
    strings = []
    for loop in _trace_loops(mask):
        simplified = _simplify_loop(loop)
        absolute = [(x + bounds.x, y + bounds.y) for x, y in simplified]
        strings.append(",".join(str(value) for point in absolute for value in point))
    return {"polygonList": strings}


def _trace_loops(mask: np.ndarray) -> list[Loop]:
    """Every closed boundary loop of `mask`, in mask-local grid-corner
    coordinates. Order and winding direction are both unspecified: the reader
    combines every loop with even-odd, which does not care about either.

    **One directed edge per boundary side of every filled pixel**, oriented so
    that following edges tip-to-tail always closes back on itself (a
    consequence of every edge being shared by exactly one filled and one empty
    cell: the classic "boundary of a boundary is empty" fact, applied one
    pixel at a time). A pixel touching the selection only at a diagonal corner
    leaves that corner with more than one way to continue, and the walk below
    resolves it by taking whichever unused edge is next: **the resulting loop
    split does not matter**, because rasterising is a per-edge parity test
    with no notion of which loop an edge came from, so any valid split of the
    same edge set rasterises back to the same mask.
    """
    h, w = mask.shape
    if not mask.any():
        return []

    above = np.zeros_like(mask)
    above[1:, :] = mask[:-1, :]
    below = np.zeros_like(mask)
    below[:-1, :] = mask[1:, :]
    left = np.zeros_like(mask)
    left[:, 1:] = mask[:, :-1]
    right = np.zeros_like(mask)
    right[:, :-1] = mask[:, 1:]

    edges: list[tuple[Point, Point]] = []
    rows, cols = np.nonzero(mask & ~above)
    edges.extend(
        ((int(c) + 1, int(r)), (int(c), int(r))) for r, c in zip(rows, cols)
    )
    rows, cols = np.nonzero(mask & ~below)
    edges.extend(
        ((int(c), int(r) + 1), (int(c) + 1, int(r) + 1)) for r, c in zip(rows, cols)
    )
    rows, cols = np.nonzero(mask & ~left)
    edges.extend(
        ((int(c), int(r)), (int(c), int(r) + 1)) for r, c in zip(rows, cols)
    )
    rows, cols = np.nonzero(mask & ~right)
    edges.extend(
        ((int(c) + 1, int(r) + 1), (int(c) + 1, int(r))) for r, c in zip(rows, cols)
    )

    outgoing: dict[Point, list[int]] = {}
    for index, (start, _end) in enumerate(edges):
        outgoing.setdefault(start, []).append(index)

    used = [False] * len(edges)
    loops: list[Loop] = []
    for index in range(len(edges)):
        if used[index]:
            continue
        loop_start = edges[index][0]
        loop: Loop = []
        current = index
        while True:
            start, end = edges[current]
            used[current] = True
            loop.append(start)
            if end == loop_start:
                break
            current = next(i for i in outgoing[end] if not used[i])
        loops.append(loop)
    return loops


def _simplify_loop(loop: Loop) -> Loop:
    """`loop` with every vertex removed where the boundary does not turn.

    A run of same-direction unit steps describes one straight edge; keeping
    only the corners is what turns a one-vertex-per-pixel-edge trace into the
    compact vertex list a real polygon list holds, with no change to the
    shape it rasterises to.
    """
    count = len(loop)
    if count < 3:
        return loop
    kept = []
    for i in range(count):
        prev_point = loop[i - 1]
        point = loop[i]
        next_point = loop[(i + 1) % count]
        into = (point[0] - prev_point[0], point[1] - prev_point[1])
        out_of = (next_point[0] - point[0], next_point[1] - point[1])
        if into != out_of:
            kept.append(point)
    return kept if kept else loop[:1]


# ----------------------------------------------------------------------
# Polygon JSON -> mask (Paste Selection)
# ----------------------------------------------------------------------


def polygon_json_to_mask(data, size: Size) -> tuple[Rect, np.ndarray] | None:
    """`data` (parsed `{"polygonList": [...]}`) rasterised to a mask, clipped
    to a `size`-sized document.

    Returns the tight `(bounds, mask)` pair `Selection.from_mask` wants, or
    `None` for a well-formed payload that selects nothing here: an empty
    `polygonList`, or every loop landing entirely outside `size`. Raises
    `SelectionJsonError` for anything that is not validly-shaped polygon JSON
    at all, matching `io/palette_io.py`'s `PaletteReadError` convention of
    raising on malformed input rather than returning `None` for it too, which
    would make "nothing here" and "not this format" indistinguishable to the
    caller.
    """
    loops = _parse_polygon_list(data)
    if not loops:
        return None
    xs = [x for loop in loops for x, _ in loop]
    ys = [y for loop in loops for _, y in loop]
    # Grid-corner coordinates are already the rect's own convention: the
    # rightmost/bottommost vertex a loop reaches *is* the exclusive
    # right/bottom edge `Rect.from_bounds` wants, with no pixel-to-corner
    # conversion needed either way.
    bbox = Rect.from_bounds(min(xs), min(ys), max(xs), max(ys))
    clipped = bbox.intersect(Rect.from_size(size))
    if clipped.is_empty:
        return None
    mask = _rasterize_loops(loops, clipped)
    if not mask.any():
        return None
    return clipped, mask


def looks_like_polygon_json(data) -> bool:
    """Whether `data` is well-formed, non-empty selection polygon JSON.

    A cheap structural check, not a rasterisation: `_parse_polygon_list` does
    the same validation `polygon_json_to_mask` needs anyway, so the enabled
    -state gate that calls this on every clipboard change is not paying for a
    full scanline fill just to decide whether Paste Selection should be
    clickable.
    """
    try:
        return bool(_parse_polygon_list(data))
    except SelectionJsonError:
        return False


def _parse_polygon_list(data) -> list[Loop]:
    """`data["polygonList"]` as loops of `(x, y)` int points.

    A loop with fewer than three points is dropped rather than rejected: it
    encloses no area, the same leniency `core/rasterise.py`'s `polygon_mask`
    extends a lasso click with no drag. Anything that cannot be read as a
    coordinate list at all, rather than one that is merely empty, raises.
    """
    if not isinstance(data, dict):
        raise SelectionJsonError("selection JSON must be an object")
    polygons = data.get("polygonList")
    if not isinstance(polygons, list):
        raise SelectionJsonError('selection JSON must have a "polygonList" array')

    loops: list[Loop] = []
    for entry in polygons:
        if not isinstance(entry, str):
            raise SelectionJsonError("each polygon must be a comma-separated string")
        parts = entry.split(",") if entry else []
        if len(parts) % 2 != 0:
            raise SelectionJsonError(
                f"polygon {entry!r} has an odd number of coordinates"
            )
        try:
            numbers = [int(part) for part in parts]
        except ValueError as error:
            raise SelectionJsonError(
                f"polygon {entry!r} has a non-integer coordinate"
            ) from error
        points = list(zip(numbers[0::2], numbers[1::2]))
        if len(points) >= 3:
            loops.append(points)
    return loops


def _rasterize_loops(loops: list[Loop], rect: Rect) -> np.ndarray:
    """Even-odd fill of every loop in `loops` combined, as a `(rect.h,
    rect.w)` bool array.

    The same crossing test `core/rasterise.py`'s `polygon_mask` uses for one
    polygon at pixel-centre sample points, generalised to take its edges from
    several loops at once rather than one. Combining before counting, not
    filling each loop separately and OR-ing or XOR-ing the results, is what
    makes this even-odd across the whole set: a point inside two overlapping
    loops from two different regions is not a special case here, it is simply
    a point whose ray crosses an even number of edges.
    """
    mask = np.zeros((rect.h, rect.w), dtype=bool)
    if rect.is_empty or not loops:
        return mask

    all_x1, all_y1, all_x2, all_y2 = [], [], [], []
    for loop in loops:
        points = np.asarray(loop, dtype=np.float64)
        starts = points
        ends = np.roll(points, -1, axis=0)
        x1, y1 = starts[:, 0], starts[:, 1]
        x2, y2 = ends[:, 0], ends[:, 1]
        # A horizontal edge crosses no sample row; the two edges either side
        # of it carry the crossings it would have contributed, matching
        # `polygon_mask`'s own reasoning for dropping one.
        sloped = y1 != y2
        if not sloped.any():
            continue
        all_x1.append(x1[sloped])
        all_y1.append(y1[sloped])
        all_x2.append(x2[sloped])
        all_y2.append(y2[sloped])

    if not all_x1:
        return mask
    x1 = np.concatenate(all_x1)
    y1 = np.concatenate(all_y1)
    x2 = np.concatenate(all_x2)
    y2 = np.concatenate(all_y2)

    centres = np.arange(rect.w, dtype=np.float64) + rect.x + 0.5
    for row in range(rect.h):
        sample_y = rect.y + row + 0.5
        crossing = (y1 > sample_y) != (y2 > sample_y)
        if not crossing.any():
            continue
        cx1, cy1 = x1[crossing], y1[crossing]
        hits = cx1 + (sample_y - cy1) * (x2[crossing] - cx1) / (y2[crossing] - cy1)
        hits.sort()
        ahead = hits.size - np.searchsorted(hits, centres, side="right")
        mask[row] = ahead % 2 == 1
    return mask


__all__ = [
    "SelectionJsonError",
    "looks_like_polygon_json",
    "mask_to_polygon_json",
    "polygon_json_to_mask",
]
