"""Shape to boolean mask: the polygons and ellipses a selection can be.

**Its own module rather than more of `geometry.py`.** That file is rects,
points and the `grAb` offset transforms: what happens to a sprite's origin
when the image around it changes. Turning a shape into pixels is a different
subject, and the selection tools are simply its first caller.

**Qt-free, like the rest of `core/`.** `QPainterPath` would answer both
questions here and is not available: a test enforces that `core/` and `tools/`
never import PyQt5, which is what keeps the fidelity suite runnable headless
and stops Qt types leaking into the document model.

**Sampling is at pixel centres**, `(x + 0.5, y + 0.5)`. A pixel is in the shape
when its middle is, which is the only convention that makes a one-pixel-wide
sliver behave: sampling at the corner would include a pixel the shape merely
touches, and would make the same shape rasterise differently depending on which
corner was picked. Lasso vertices are integer pixel coordinates; Shapes uses
fractional ones and counts centres on its outline as inside.
"""

from __future__ import annotations

import numpy as np

from daubed.core.geometry import Rect

# Pixel-space slack for closed edge tests, enough to absorb floating-point rounding.
EDGE_SLACK = 1e-9


def polygon_mask(points, rect: Rect) -> np.ndarray:
    """Even-odd fill of the polygon through `points`, as a `(h, w)` bool.

    `points` is a sequence of `(x, y)` in image coordinates, implicitly closed:
    the last point joins the first. Fewer than three points enclose no area
    and give an all-False mask rather than an error: that is a lasso the user
    clicked rather than dragged, which is a gesture and not a mistake.

    **Even-odd rather than nonzero winding**, matching the classic crossing
    test: a lasso that crosses itself leaves a hole where it overlaps, which is
    what every editor that offers a freehand selection does.
    """
    mask = np.zeros((rect.h, rect.w), dtype=bool)
    if rect.is_empty or len(points) < 3:
        return mask

    polygon = np.asarray(points, dtype=np.float64)
    starts = polygon
    ends = np.roll(polygon, -1, axis=0)
    x1, y1 = starts[:, 0], starts[:, 1]
    x2, y2 = ends[:, 0], ends[:, 1]
    # A horizontal edge crosses no sample row, and dividing by its zero height
    # would warn. Dropping it is also correct rather than merely safe: the two
    # edges either side of it carry the crossings it would have contributed.
    sloped = y1 != y2
    x1, y1, x2, y2 = x1[sloped], y1[sloped], x2[sloped], y2[sloped]
    if x1.size == 0:
        return mask

    centres = np.arange(rect.w, dtype=np.float64) + rect.x + 0.5
    for row in range(rect.h):
        sample_y = rect.y + row + 0.5
        # Half-open in y, so a shared vertex is counted by exactly one of the
        # two edges meeting at it.
        crossing = (y1 > sample_y) != (y2 > sample_y)
        if not crossing.any():
            continue
        cx1, cy1 = x1[crossing], y1[crossing]
        hits = cx1 + (sample_y - cy1) * (x2[crossing] - cx1) / (y2[crossing] - cy1)
        hits.sort()
        # Cast the ray rightward and count what it meets: odd is inside. The
        # count is taken with `side="right"`, so a crossing exactly on a sample
        # point counts as behind the ray rather than ahead of it: reachable,
        # since integer vertices can put a crossing on a half-integer centre.
        ahead = hits.size - np.searchsorted(hits, centres, side="right")
        mask[row] = ahead % 2 == 1
    return mask


def closed_polygon_mask(points, window: Rect) -> np.ndarray:
    """Even-odd centre sampling with the boundary included, unlike the lasso.

    Pair half-open scanline crossings into closed horizontal runs. Test the
    vertices and horizontal edges separately: a scanline can touch the outline
    without crossing it. The test oracle nudges the polygon four ways, which
    agrees except at a vertex too acute to contain any of those nudged centres.
    """
    mask = np.zeros((window.h, window.w), dtype=bool)
    if window.is_empty or len(points) < 3:
        return mask

    x1, y1 = (np.asarray(points, dtype=np.float64) - (window.x, window.y) - 0.5).T
    x2, y2 = np.roll(x1, -1), np.roll(y1, -1)
    lo = np.minimum(y1, y2)
    hi = np.maximum(y1, y2)
    first = max(0, int(np.ceil(lo.min() - EDGE_SLACK)))
    last = min(window.h - 1, int(np.floor(hi.max() + EDGE_SLACK)))

    horizontal = hi - lo <= EDGE_SLACK
    for x, end_x, y in zip(x1[horizontal], x2[horizontal], y1[horizontal]):
        row = round(y)
        if first <= row <= last and abs(row - y) <= EDGE_SLACK:
            left = max(0, int(np.ceil(min(x, end_x) - EDGE_SLACK)))
            right = min(window.w, int(np.floor(max(x, end_x) + EDGE_SLACK)) + 1)
            if left < right:
                mask[row, left:right] = True

    # A local maximum contributes no half-open crossing, but can cover a centre.
    cols, rows = np.rint(x1).astype(np.intp), np.rint(y1).astype(np.intp)
    on_centre = (np.abs(x1 - cols) <= EDGE_SLACK) & (np.abs(y1 - rows) <= EDGE_SLACK)
    on_centre &= (cols >= 0) & (cols < window.w) & (rows >= 0) & (rows < window.h)
    mask[rows[on_centre], cols[on_centre]] = True

    # Snap near-integer vertex heights before pairing. Two ends of a shared
    # vertex must enter/leave on the same row, including flat star shoulders.
    y1 = np.where(np.abs(y1 - rows) <= EDGE_SLACK, rows, y1)
    y2 = np.roll(y1, -1)
    sloped = y1 != y2
    x1, x2, y1, y2 = x1[sloped], x2[sloped], y1[sloped], y2[sloped]
    lo, hi = np.minimum(y1, y2), np.maximum(y1, y2)
    slope = (x2 - x1) / (y2 - y1)
    for row in range(first, last + 1):
        crosses = (lo <= row) & (row < hi)
        hits = x1[crosses] + (row - y1[crosses]) * slope[crosses]
        hits.sort()
        starts = np.maximum(0, np.ceil(hits[::2] - EDGE_SLACK)).astype(np.intp)
        ends = np.minimum(window.w, np.floor(hits[1::2] + EDGE_SLACK) + 1).astype(np.intp)
        for left, right in zip(starts, ends):
            if left < right:
                mask[row, left:right] = True
    return mask


def ellipse_mask(rect: Rect, *, window: Rect | None = None) -> np.ndarray:
    """The ellipse inscribed in `rect`, sampled over `window`, as a bool array.

    Inscribed rather than centred-with-radii: the gesture that makes one is a
    dragged bounding box, so the rect is the input the tool actually has.

    `window` is the sub-rect actually sampled and defaults to `rect`, making
    the result `(window.h, window.w)`. Separating the two is what lets a shape
    dragged off the canvas be *cropped* rather than squashed: inscribing in
    the clipped rect gives a narrower whole ellipse, where sampling the
    clipped window of the full rect gives the part of the real one that shows.
    Same arrangement `polygon_mask` already has, image-space geometry read
    through a rect-local sample window.
    """
    if window is None:
        window = rect
    if rect.is_empty or window.is_empty:
        return np.zeros((window.h, window.w), dtype=bool)
    radius_x = rect.w / 2.0
    radius_y = rect.h / 2.0
    # Sampled at the window's offset into the shape's own rect, never
    # window-local: the ellipse stays put as the window moves across it.
    offset_x, offset_y = window.x - rect.x, window.y - rect.y
    dx = (np.arange(window.w, dtype=np.float64) + offset_x + 0.5 - radius_x) / radius_x
    dy = (np.arange(window.h, dtype=np.float64) + offset_y + 0.5 - radius_y) / radius_y
    return (dx**2)[None, :] + (dy**2)[:, None] <= 1.0


def _shifted(mask: np.ndarray, offset: int, axis: int) -> np.ndarray:
    """`mask` read `offset` cells along `axis`, False where that reads past
    the end. The pad polarity is deliberate: see `erode_mask_square`."""
    if offset == 0:
        return mask
    shifted = np.zeros_like(mask)
    source = [slice(None)] * mask.ndim
    target = [slice(None)] * mask.ndim
    if offset > 0:
        source[axis], target[axis] = slice(offset, None), slice(None, -offset)
    else:
        source[axis], target[axis] = slice(None, offset), slice(-offset, None)
    shifted[tuple(target)] = mask[tuple(source)]
    return shifted


def erode_mask_square(mask: np.ndarray, width: int) -> np.ndarray:
    """Erode a boolean `(h, w)` mask with a `(2 * width + 1)` square: a cell
    survives only where every cell within `width` of it in max-norm is set.

    **Padded with False**, so the mask's own extreme cells never survive: an
    ellipse's topmost pixel genuinely is on its outline. A caller whose mask
    is a window onto something larger (a shape continuing past the canvas
    edge) samples a window expanded by `width` and crops afterwards, or that
    same pad draws a false straight edge along the window's border.

    Not `ops/morphology.py`'s `erode_mask`, which is this same primitive with
    a clamped pad instead: `core/` imports nothing from `ops/`, and inverting
    that for one call invites a cycle. A test pins the two against each other
    so they cannot drift.

    Two separable passes, a rectangular structuring element reducing the way a
    separable blur convolves: AND along one axis, then the other.
    """
    if mask.dtype != np.bool_:
        raise TypeError(f"erode_mask_square requires a boolean mask, got {mask.dtype}")
    if width < 0:
        raise ValueError(f"width must not be negative, got {width}")
    if width == 0:
        return mask.copy()
    eroded = mask
    for axis in (1, 0):
        reduced = eroded
        for offset in range(-width, width + 1):
            if offset:
                reduced = reduced & _shifted(eroded, offset, axis)
        eroded = reduced
    return eroded


def dilate_mask_square(mask: np.ndarray, width: int) -> np.ndarray:
    """`erode_mask_square`'s dual: a cell is set where any cell within `width`
    of it in max-norm is set.

    **Padded with False**, so nothing grows in from past the array's edge. An
    inpainting fill front relies on that polarity: a canvas edge is not a hole,
    so a known pixel on it must not read as bordering one.

    Not `ops/morphology.py`'s `dilate_mask` for the same reason as the erosion:
    `core/` imports nothing from `ops/`. A test pins the two against each other.
    """
    if mask.dtype != np.bool_:
        raise TypeError(f"dilate_mask_square requires a boolean mask, got {mask.dtype}")
    if width < 0:
        raise ValueError(f"width must not be negative, got {width}")
    if width == 0:
        return mask.copy()
    dilated = mask
    for axis in (1, 0):
        grown = dilated
        for offset in range(-width, width + 1):
            if offset:
                grown = grown | _shifted(dilated, offset, axis)
        dilated = grown
    return dilated


def outline_of(mask: np.ndarray, width: int) -> np.ndarray:
    """The `width`-thick band just inside a mask's own edge.

    `mask & ~erode`, rather than the difference of two inscribed shapes. That
    difference is exact for a rectangle and comes apart on an ellipse: it is a
    closed annulus in the continuous domain, but wherever the band falls
    thinner than a pixel nothing samples it, measured at width 1 as eight
    disconnected pieces on a 40x9 ellipse. A wide thin ellipse is ordinary
    sprite work rather than a corner case. Every cell here is instead a set
    cell with an unset one within `width`, so the band is a constant width in
    max-norm and the ring stays closed.
    """
    return mask & ~erode_mask_square(mask, width)


def _no_empty_runs(left: np.ndarray, right: np.ndarray):
    """Every empty row as `(0, 0)`: the one convention `erode_spans` needs,
    since a `right` of 0 anywhere in a row's reach empties it."""
    empty = left >= right
    return np.where(empty, 0, left), np.where(empty, 0, right)


def shape_spans(rect: Rect, window: Rect, *, ellipse: bool):
    """The solid rectangle or ellipse inscribed in `rect`, sampled over
    `window` as one run per row: `(left, right)`, window-local and half-open.

    Exactly `ellipse_mask(rect, window=window)` (or the covered part of the
    rect) as a mask, for the cost of one row's worth of arithmetic rather than
    a full `(h, w)` float array. One run per row is exact rather than an
    approximation: `dx` rises monotonically along a row, so the pixels whose
    `dx² + dy² <= 1` are one contiguous stretch of it. Empty rows are
    `(0, 0)`.
    """
    left = np.zeros(window.h, dtype=np.intp)
    right = np.zeros(window.h, dtype=np.intp)
    if rect.is_empty or window.is_empty:
        return left, right
    if not ellipse:
        covered = rect.intersect(window)
        if not covered.is_empty:
            rows = slice(covered.y - window.y, covered.bottom - window.y)
            left[rows] = covered.x - window.x
            right[rows] = covered.right - window.x
        return left, right
    # The same samples `ellipse_mask` takes, computed the same way.
    radius_x = rect.w / 2.0
    radius_y = rect.h / 2.0
    offset_x, offset_y = window.x - rect.x, window.y - rect.y
    dx = (np.arange(window.w, dtype=np.float64) + offset_x + 0.5 - radius_x) / radius_x
    dy = (np.arange(window.h, dtype=np.float64) + offset_y + 0.5 - radius_y) / radius_y
    dx2, dy2 = dx**2, dy**2
    reach = np.sqrt(np.maximum(1.0 - dy2, 0.0))
    left = np.searchsorted(dx, -reach, side="left")
    right = np.searchsorted(dx, reach, side="right")

    def inside(columns):
        valid = (columns >= 0) & (columns < window.w)
        clamped = np.clip(columns, 0, window.w - 1)
        return valid & (dx2[clamped] + dy2 <= 1.0)

    # Re-test the mask's own predicate at each end until it holds: a row past the
    # rect clamps `reach` to 0 and would keep a `dx == 0` column, and sqrt rounds.
    while (moved := (left < right) & ~inside(left)).any():
        left = left + moved
    while (moved := (left < right) & ~inside(right - 1)).any():
        right = right - moved
    while (moved := inside(left - 1)).any():
        left = left - moved
    while (moved := inside(right)).any():
        right = right + moved
    return _no_empty_runs(left, right)


def erode_spans(left: np.ndarray, right: np.ndarray, width: int):
    """`erode_mask_square` for a mask held as one run per row, in span space.

    A cell survives where every row within `width` covers it with `width` to
    spare either side, so each row becomes the tightest of its `2 * width + 1`
    neighbours' runs, shrunk by `width` at both ends. The same False pad: rows
    past either end count as empty, so an extreme row never survives. Empty
    rows come back as `(0, 0)`.
    """
    if width < 0:
        raise ValueError(f"width must not be negative, got {width}")
    left, right = _no_empty_runs(np.asarray(left), np.asarray(right))
    if width == 0:
        return left, right
    pad = np.zeros(width, dtype=left.dtype)
    reach = 2 * width + 1
    windows = np.lib.stride_tricks.sliding_window_view
    eroded_left = windows(np.concatenate([pad, left, pad]), reach).max(axis=1) + width
    eroded_right = windows(np.concatenate([pad, right, pad]), reach).min(axis=1) - width
    return _no_empty_runs(eroded_left, eroded_right)


def spans_to_mask(left, right, width: int, *, out: np.ndarray | None = None):
    """Materialise one run per row as a `(len(left), width)` bool mask.

    A plain row-slice loop: measured at about 2ms for a 5000x5000 ellipse, a
    quarter of a broadcast compare against a column ramp. `out`, when given,
    has the runs set in it rather than a fresh mask, so a row with two runs
    (an outline's two sides) costs two calls and no full-size OR.
    """
    mask = np.zeros((len(left), width), dtype=bool) if out is None else out
    starts, stops = np.asarray(left).tolist(), np.asarray(right).tolist()
    for row, (start, stop) in enumerate(zip(starts, stops)):
        if start < stop:
            mask[row, start:stop] = True
    return mask


#: Sub-rows per pixel row in `ellipse_coverage` and `polygon_coverage`: the
#: vertical error is at most
#: half a sub-row, 1/32 of a pixel at 16.
ELLIPSE_SUBROWS = 16


def _ellipse_runs(rect: Rect, heights: np.ndarray):
    """The float run `[left, right]` of the ellipse inscribed in `rect` at
    each of `heights`, both rect-local. A height outside the ellipse gives
    `(inf, -inf)`, a run every overlap test reads as empty."""
    radius_x, radius_y = rect.w / 2.0, rect.h / 2.0
    t = (heights - radius_y) / radius_y
    inside = np.abs(t) <= 1.0
    half = radius_x * np.sqrt(np.maximum(1.0 - t * t, 0.0))
    left = np.where(inside, radius_x - half, np.inf)
    right = np.where(inside, radius_x + half, -np.inf)
    return left, right


def _run_zones(left: np.ndarray, right: np.ndarray):
    """Per pixel row, from its sub-rows' runs: the columns every sub-row
    covers whole (`full_lo`, `full_hi`) and the columns any of them touches
    (`touch_lo`, `touch_hi`), half-open integer rect-local columns."""
    with np.errstate(invalid="ignore"):
        touch_lo = np.floor(left.min(axis=1))
        touch_hi = np.ceil(right.max(axis=1))
        full_lo = np.ceil(left.max(axis=1))
        full_hi = np.floor(right.min(axis=1))
    touched = touch_lo < touch_hi
    full = touched & (full_lo < full_hi)
    big = np.iinfo(np.int64).max // 4

    def ints(values, keep):
        return np.where(keep, np.clip(np.nan_to_num(values), -big, big), 0).astype(np.int64)

    return (
        ints(full_lo, full),
        ints(full_hi, full),
        ints(touch_lo, touched),
        ints(touch_hi, touched),
    )


def _run_indices(runs, width: int) -> np.ndarray:
    """The flat indices of every column in `runs`, a list of per-row
    `(start, stop)` arrays over an array `width` wide."""
    pieces = []
    for lo, hi in runs:
        counts = np.maximum(hi - lo, 0)
        total = int(counts.sum())
        if not total:
            continue
        rows = np.repeat(np.arange(len(lo)) * width + lo, counts)
        offsets = np.arange(total) - np.repeat(np.cumsum(counts) - counts, counts)
        pieces.append(rows + offsets)
    return np.concatenate(pieces) if pieces else np.zeros(0, dtype=np.intp)


def _scatter_runs(array: np.ndarray, runs, value) -> None:
    array.reshape(-1)[_run_indices(runs, array.shape[1])] = value


def ellipse_coverage(rect: Rect, window: Rect, width: int = 0, *, subrows=ELLIPSE_SUBROWS):
    """The ellipse inscribed in `rect` as area coverage over `window`: its
    `width`-thick ring and the interior inside it, each `(window.h,
    window.w)` uint8 in 0..255, plus the flat window indices of every pixel
    strictly between 0 and 255 in either array. `width` 0 is the solid
    shape: the ring is all zero and the interior is the whole ellipse.

    **The same set as the hard ring, area-sampled.** `erode_spans` keeps a
    pixel centre `p` when every pixel centre within `width` of it is inside;
    for a convex shape that is exactly "the four corners `p +- (width,
    width)` are inside", since a convex set holding a square's corners holds
    the square. So the hard ring is the continuous set `E` minus `E` eroded
    by that square, sampled at pixel centres, and this is the same set with
    each pixel taking its covered fraction instead. The ring keeps the hard
    ring's weight around the whole curve, where the difference of two
    inscribed ellipses thins to half weight at an eccentric ellipse's
    shoulders, and its 50% threshold is the hard ring or within a few
    pixels of it.

    **Exact in x, `subrows` samples in y.** At a height `y` the eroded set's
    run is `[max(L(y-w), L(y+w)) + w, min(R(y-w), R(y+w)) - w]`, `L` and `R`
    being the ellipse's own float run ends: the four-corner test along a
    row. Each sub-row's two runs (solid and eroded, the second inside the
    first) overlap each column by an exact length, and a pixel is the mean
    over its sub-rows. Only the columns at each row's ends, where some
    sub-row's run starts or stops, take float arithmetic; the runs between
    them are written as spans, so the cost follows the perimeter rather
    than the area. Everything is computed in `rect`'s own coordinates and
    moved to `window` by whole pixels, so a sub-window is exactly the full
    window cropped.
    """
    ring = np.zeros((window.h, window.w), dtype=np.uint8)
    inner = np.zeros((window.h, window.w), dtype=np.uint8)
    empty = np.zeros(0, dtype=np.intp)
    if rect.is_empty or window.is_empty:
        return ring, inner, empty
    width = max(0, int(width))
    # Window rows and columns in rect-local terms.
    oy, ox = window.y - rect.y, window.x - rect.x
    # Rows `width` either side too: the runs at `y - width` and `y + width`
    # are the same sub-rows' runs, whole rows away.
    rows = np.arange(-width, window.h + width, dtype=np.int64) + oy
    fractions = (np.arange(subrows, dtype=np.float64) + 0.5) / subrows
    left, right = _ellipse_runs(rect, rows[:, None] + fractions[None, :])
    middle = slice(width, width + window.h)
    outer = left[middle], right[middle]
    if width:
        above = left[: window.h], right[: window.h]
        below = left[2 * width :], right[2 * width :]
        eroded_left = np.maximum(above[0], below[0]) + width
        eroded_right = np.minimum(above[1], below[1]) - width
        hollow = eroded_left < eroded_right
        eroded = np.where(hollow, eroded_left, np.inf), np.where(hollow, eroded_right, -np.inf)
    else:
        eroded = outer

    outer_zones = _run_zones(*outer)
    eroded_zones = _run_zones(*eroded)

    def local(columns):
        return np.clip(columns - ox, 0, window.w)

    o_full_lo, o_full_hi, o_lo, o_hi = (local(c) for c in outer_zones)
    e_full_lo, e_full_hi, e_lo, e_hi = (local(c) for c in eroded_zones)

    # The whole-pixel runs: the interior's full run, then (for a ring) the
    # outer full run less every column the interior touches at all.
    if width:
        hollow_row = e_lo < e_hi
        first_stop = np.where(hollow_row, np.minimum(o_full_hi, e_lo), o_full_hi)
        second_start = np.where(hollow_row, np.maximum(o_full_lo, e_hi), o_full_hi)
    else:
        first_stop, second_start = o_full_lo, o_full_hi
    for row, (i, j) in enumerate(zip(e_full_lo.tolist(), e_full_hi.tolist())):
        if i < j:
            inner[row, i:j] = 255
    # A ring's full runs total about its perimeter times its width, so one
    # scatter beats a slice per row.
    _scatter_runs(ring, [(o_full_lo, first_stop), (second_start, o_full_hi)], 255)

    # Every column some sub-row's run starts or stops in, as flat indices,
    # disjoint by construction: the interior's lie inside the solid's touched
    # columns, so only the part of them within the solid's full run is new.
    o_full = o_full_lo < o_full_hi
    o_left_stop = np.where(o_full, o_full_lo, o_hi)
    o_right_start = np.where(o_full, o_full_hi, o_hi)
    rim = _run_indices([(o_lo, o_left_stop), (o_right_start, o_hi)], window.w)
    if width:
        e_full = e_full_lo < e_full_hi
        e_left_stop = np.where(e_full, e_full_lo, e_hi)
        e_right_start = np.where(e_full, e_full_hi, e_hi)
        span_lo = np.where(o_full, o_full_lo, 0)
        span_hi = np.where(o_full, o_full_hi, 0)
        seam = _run_indices(
            [
                (np.maximum(e_lo, span_lo), np.minimum(e_left_stop, span_hi)),
                (np.maximum(e_right_start, span_lo), np.minimum(e_hi, span_hi)),
            ],
            window.w,
        )
    else:
        seam = empty
    if not rim.size and not seam.size:
        return ring, inner, empty
    # float32 from here: a run end is within 1/2000 of a pixel at 5000 wide,
    # and this pass is most of the cost.
    scale = np.float32(255.0 / subrows)

    def covered(runs, pixels):
        which, column = np.divmod(pixels, window.w)
        edge = (column + ox).astype(np.float32)[:, None]
        left = runs[0][which].astype(np.float32)
        right = runs[1][which].astype(np.float32)
        span = np.minimum(right, edge + np.float32(1.0), out=right)
        span -= np.maximum(left, edge, out=left)
        np.clip(span, 0.0, 1.0, out=span)
        return np.rint(span.sum(axis=1) * scale).astype(np.int16)

    # A rim pixel is partly solid and may meet the interior too; a seam pixel
    # lies inside the solid's full run, so only the interior needs sampling.
    solid = covered(outer, rim)
    inside = solid
    if width:
        inside = np.zeros_like(solid)
        rim_rows, rim_columns = np.divmod(rim, window.w)
        meets = (rim_columns >= e_lo[rim_rows]) & (rim_columns < e_hi[rim_rows])
        inside[meets] = covered(eroded, rim[meets])
        solid = np.concatenate([solid, np.full(seam.size, 255, dtype=np.int16)])
        inside = np.concatenate([inside, covered(eroded, seam)])
    candidates = np.concatenate([rim, seam])
    # The ring is the solid's quantised coverage less the interior's, so the
    # two never sum past it.
    inside = np.minimum(inside, solid)
    ring_values = (solid - inside).astype(np.uint8)
    inner_values = inside.astype(np.uint8)
    if width:
        ring.reshape(-1)[candidates] = ring_values
    inner.reshape(-1)[candidates] = inner_values
    partial = ((ring_values > 0) & (ring_values < 255)) | (
        (inner_values > 0) & (inner_values < 255)
    )
    return ring, inner, candidates[partial].astype(np.intp)


#: Fixed-point steps per pixel for a run end's fractional column.
_COVERAGE_FIX = 1 << 16
#: Pixel rows accumulated per pass, which bounds the scratch buffer.
_COVERAGE_BAND = 256


def _per_subrow(first, stop, lo_g, hi_g):
    """Every `(item, sub-row)` pair with the sub-row in `[lo_g, hi_g)`, both
    clipped to `[first, stop)`: the item indices and the sub-row indices."""
    lo_g = np.clip(lo_g, first, stop)
    hi_g = np.clip(hi_g, first, stop)
    counts = np.maximum(hi_g - lo_g, 0)
    item = np.repeat(np.arange(len(counts)), counts)
    starts = np.cumsum(counts) - counts
    sub = np.arange(int(counts.sum()), dtype=np.int64) - np.repeat(starts, counts) + lo_g[item]
    return item, sub


def _ranked_cummax(group, values):
    """The running maximum of `values` restarting at each new `group`, both
    sorted by group. Exact: works on ranks, never on a float offset."""
    order = np.sort(values)
    rank = np.searchsorted(order, values).astype(np.int64)
    key = group * (len(values) + 1) + rank
    return order[np.maximum.accumulate(key) - group * (len(values) + 1)]


def _accumulate_runs(sub, left, right, window: Rect, subrows: int) -> np.ndarray:
    """The runs `[left, right)` on absolute sub-rows `sub` (sorted) as uint8
    coverage over `window`, each pixel the mean over its sub-rows.

    Each run end adds its fixed-point split to a per-row difference buffer
    and a prefix sum along the row gives coverage. The split comes from the
    end's absolute x, and an end left of the window folds into column 0, so
    the result never depends on where the window sits.
    """
    out = np.zeros((window.h, window.w), dtype=np.uint8)
    if not sub.size:
        return out
    fix, stride = _COVERAGE_FIX, window.w + 1
    rows = sub // subrows - window.y
    ends = np.concatenate([left, right])
    signs = np.concatenate([np.ones(len(left), np.int64), -np.ones(len(right), np.int64)])
    rows = np.concatenate([rows, rows])
    whole = np.floor(ends)
    split = np.rint((ends - whole) * fix).astype(np.int64)
    column = whole.astype(np.int64) - window.x
    index = np.concatenate([
        rows * stride + np.clip(column, 0, window.w),
        rows * stride + np.clip(column + 1, 0, window.w),
    ])
    weight = np.concatenate([signs * (fix - split), signs * split]).astype(np.float64)
    order = np.argsort(index, kind="stable")
    index, weight = index[order], weight[order]
    total = subrows * fix
    for top in range(0, window.h, _COVERAGE_BAND):
        bottom = min(window.h, top + _COVERAGE_BAND)
        lo, hi = np.searchsorted(index, [top * stride, bottom * stride])
        if lo == hi:
            continue
        buffer = np.bincount(
            index[lo:hi] - top * stride, weight[lo:hi], minlength=(bottom - top) * stride
        )
        # Integer-valued float64 well under 2**53, so the prefix sum is exact.
        sums = np.cumsum(buffer.reshape(bottom - top, stride), axis=1)[:, : window.w]
        sums = sums.astype(np.int64)
        out[top:bottom] = (sums * 255 + total // 2) // total
    return out


def polygon_coverage(points, window: Rect, width: int = 0, *, subrows=ELLIPSE_SUBROWS):
    """The closed polygon through `points` as area coverage over `window`:
    `ellipse_coverage`'s contract (ring, interior, flat indices of every pixel
    strictly between 0 and 255) for any simple polygon, even-odd filled.

    **Solid coverage is exact in x, `subrows` samples in y**, the ellipse's
    sub-rows so the two quantise alike. Each sub-row takes the polygon's
    crossings (half-open in y, so a vertex counts once), pairs them into runs
    and accumulates each run's exact overlap with every column, in fixed point
    so the sum is order-independent and a sub-window is byte-exactly the full
    window's crop.

    **The interior is the shape eroded by the max-norm square of half-width
    `width`.** A point survives when its square lies inside the shape, which,
    the square being connected, is: the point is inside and no boundary point
    falls in its square. So at height `y` the eroded runs are the solid's less,
    for every edge, that edge's x-extent clipped to the band `[y - w, y + w]`
    and grown by `w` both ways. The blocked intervals merge per sub-row; each
    gap between them holds no crossing, so it is wholly in or out, decided by
    the crossings to its left. For a convex shape this is `ellipse_coverage`'s
    four-corner test, which is its special case; the four-corner test is wrong
    for a star or a heart, whose reflex vertices poke into a square whose
    corners are all inside.

    **Against the hard ring** (`closed_polygon_mask` then `outline_of`), this
    is the same set area-sampled for a convex shape or one whose straight
    sides sit on whole pixels. At a reflex vertex the lattice erosion keeps a
    centre whose square the vertex enters between lattice points, so this
    ring can run up to a pixel thicker there than the hard one.
    """
    ring = np.zeros((window.h, window.w), dtype=np.uint8)
    empty = np.zeros(0, dtype=np.intp)
    if window.is_empty or len(points) < 3:
        return ring, ring.copy(), empty
    width = max(0, int(width))
    x0, y0 = np.asarray(points, dtype=np.float64).T
    x1, y1 = np.roll(x0, -1), np.roll(y0, -1)
    first, stop = window.y * subrows, window.bottom * subrows

    # Sub-row g samples y = (g + 0.5) / subrows; an edge crosses [lo, hi).
    sloped = y0 != y1
    sx0, sy0, sx1, sy1 = x0[sloped], y0[sloped], x1[sloped], y1[sloped]
    lo, hi = np.minimum(sy0, sy1), np.maximum(sy0, sy1)
    edge, sub = _per_subrow(
        first,
        stop,
        np.ceil(lo * subrows - 0.5).astype(np.int64),
        np.ceil(hi * subrows - 0.5).astype(np.int64),
    )
    y = (sub + 0.5) / subrows
    xs = sx0[edge] + (y - sy0[edge]) * (sx1[edge] - sx0[edge]) / (sy1[edge] - sy0[edge])
    order = np.lexsort((xs, sub))
    sub, xs = sub[order], xs[order]
    solid = _accumulate_runs(sub[0::2], xs[0::2], xs[1::2], window, subrows)
    if not width:
        inner = solid
    else:
        inner = np.minimum(_eroded(x0, y0, x1, y1, sub, xs, window, width, subrows), solid)
        ring = solid - inner
    partial = ((ring > 0) & (ring < 255)) | ((inner > 0) & (inner < 255))
    return ring, inner, np.flatnonzero(partial).astype(np.intp)


def _eroded(x0, y0, x1, y1, crossing_sub, crossing_x, window, width, subrows):
    """`polygon_coverage`'s eroded set as coverage, from every edge's blocked
    interval per sub-row and the crossings that decide each gap."""
    lo, hi = np.minimum(y0, y1), np.maximum(y0, y1)
    edge, sub = _per_subrow(
        window.y * subrows,
        window.bottom * subrows,
        np.ceil((lo - width) * subrows - 0.5).astype(np.int64),
        np.floor((hi + width) * subrows - 0.5).astype(np.int64) + 1,
    )
    y = (sub + 0.5) / subrows
    top = np.maximum(lo[edge], y - width)
    bottom = np.minimum(hi[edge], y + width)
    ex0, ey0, ex1, ey1 = x0[edge], y0[edge], x1[edge], y1[edge]
    flat = ey0 == ey1
    rise = np.where(flat, 1.0, ey1 - ey0)
    at_top = np.where(flat, ex0, ex0 + (top - ey0) * (ex1 - ex0) / rise)
    at_bottom = np.where(flat, ex1, ex0 + (bottom - ey0) * (ex1 - ex0) / rise)
    start = np.minimum(at_top, at_bottom) - width
    end = np.maximum(at_top, at_bottom) + width
    order = np.lexsort((start, sub))
    sub, start, end = sub[order], start[order], end[order]
    if not sub.size:
        return np.zeros((window.h, window.w), dtype=np.uint8)

    reach = _ranked_cummax(sub, end)
    fresh = np.ones(len(sub), dtype=bool)
    fresh[1:] = (sub[1:] != sub[:-1]) | (start[1:] > reach[:-1])
    heads = np.flatnonzero(fresh)
    merged_sub, merged_start = sub[heads], start[heads]
    merged_end = reach[np.append(heads[1:] - 1, len(sub) - 1)]
    same = merged_sub[1:] == merged_sub[:-1]
    gap_sub = merged_sub[1:][same]
    gap_start, gap_end = merged_end[:-1][same], merged_start[1:][same]

    # A gap is inside when an odd number of its sub-row's crossings lie left of it.
    scale = np.sort(np.concatenate([crossing_x, gap_start]))
    span = len(scale) + 1
    crossing_key = crossing_sub * span + np.searchsorted(scale, crossing_x)
    gap_key = gap_sub * span + np.searchsorted(scale, gap_start)
    left_of = np.searchsorted(crossing_key, gap_key, side="right")
    left_of -= np.searchsorted(crossing_key, gap_sub * span)
    inside = left_of % 2 == 1
    return _accumulate_runs(
        gap_sub[inside], gap_start[inside], gap_end[inside], window, subrows
    )


__all__ = [
    "EDGE_SLACK",
    "closed_polygon_mask",
    "ELLIPSE_SUBROWS",
    "dilate_mask_square",
    "ellipse_coverage",
    "ellipse_mask",
    "erode_mask_square",
    "erode_spans",
    "outline_of",
    "polygon_coverage",
    "polygon_mask",
    "shape_spans",
    "spans_to_mask",
]
