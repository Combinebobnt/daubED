"""RotSprite: pixel-art rotation and scaling that only ever copies source pixels.

**The algorithm.** The source is enlarged 8x by running Scale2x three times,
and each destination pixel then takes the 8x cell under its inverse-mapped
centre. Scale2x decides each of a cell's four sub-cells by comparing the
cell's four edge neighbours for equality and copying one of them, so
staircases come out smoothed and 1-pixel lines stay joined, yet every output
value is a copy of one input value. That is why it is safe on palette
indices: equality on indices is exact, and no colour is ever looked up and
matched back to the palette.

**Labels and keys.** Every source cell carries a label (its original value,
compacted by `np.unique`) and Scale2x compares cells by key. On indices every
index in `transparent_indices` shares one key; on RGBA every alpha-0 value
shares one key, whatever its RGB. Without that, two transparent values meeting
beside an opaque pixel read as unequal and a corner of the pixel erodes into
the background. Output is always the sampled label, never a key, so a
transparent pixel comes out as the value actually there.

**The outside label.** A one-cell border round the block, and every cell
outside the block's mask, take a label of their own whose key matches nothing
else. The silhouette therefore smooths against "outside", and an unselected
cell's real value is never read. Every other cell of the result is a copy of
a value from inside the mask; a sample that lands on the outside label is
reported as False in the footprint and holds zero.

**What is held: the 4x level, not the 8x image.** `build` runs the first two
Scale2x passes and keeps the padded 4x label image; `sample` applies the third
pass pointwise at each position it reads, from the parent 4x cell and that
cell's four edge neighbours. The result is identical to sampling the full 8x
image, at a quarter of the held memory and a fraction of the build time. The
intermediate depends only on the block, never on the transform, so a caller
can build once and sample many transforms. `sample` is pointwise, so it can be
called on any subset of destination positions (a band of rows) and give the
same values there.

**Coordinate convention.** `sample` takes continuous source coordinates in the
source block's own pixel-index space, exactly as `transform._continuous_source`
returns them (destination centres inverse-mapped, less the source rect's
origin): cell `k` spans `[k, k + 1)` with its centre at `k + 0.5`. They go in
unchanged. The one-cell outside border enters only as the `+ 1` in the 8x
index `floor(8 * (s + 1))`, so `level4` has shape `(4 * (h + 2), 4 * (w + 2))`
and 8x index `b` has parent 4x cell `b // 2` and quadrant `b & 1`. An 8x index
outside `[0, 8 * (w + 2))` (or the height equivalent) samples the outside
label. Neighbour reads clamp to `level4`'s bounds, which is the same as edge
replication because its outermost ring is always the outside label.

**A size ceiling, checked before anything is allocated.** The build's peak
allocation grows with the source cell count, so `build` refuses a block of
more than `MAX_CELLS` cells with a `ValueError` before labelling it. The
constant is the largest cell count whose measured build peak stays within 64
MiB with 16-bit labels: about 76 bytes per source cell, so roughly a 935-pixel
square. A truecolour piece with more than 65,535 distinct colours needs 32-bit
labels and measured just under twice that. Read at call time, so a caller
checks the same attribute before choosing this filter.

**A whole image keeps its edge, and is keyed by value.** Resizing an image is
not lifting a piece: its edge is not an outline to smooth. `packed`, `keyer`,
`dense_passes` and `pointwise` serve that case. Each pass reads past the image
as its own edge cell, which is the same as edge-padding once before the first
pass, since a clamped outward neighbour equals the cell itself and no rule can
then write an outward sub-cell with anything but the centre. They compare keys
computed straight from the values (the relation `build`'s keys give), so no
labelling pass runs: on a 4000x4000 truecolour image `np.unique` alone takes
about 1.5 seconds. Nothing is held, so `MAX_CELLS` does not apply; the caller
bands the work.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

#: Largest source cell count `build` accepts; see the module docstring.
MAX_CELLS = 875_000


@dataclass(frozen=True, eq=False)
class Intermediate:
    """A block prepared for sampling: the padded 4x label image and its tables.

    `level4` is `(4 * (h + 2), 4 * (w + 2))` in the smallest unsigned dtype
    holding every label plus `outside`. `keys` maps a label to its key id
    (int32, `outside + 1` entries). `values` maps a label to its original
    value: `(n,)` uint8 indices or `(n, 4)` uint8 RGBA, with `n == outside`.
    `shape` is the source block's `(h, w)`.
    """

    level4: np.ndarray
    keys: np.ndarray
    values: np.ndarray
    outside: int
    shape: tuple[int, int]


def _label_dtype(largest: int) -> np.dtype:
    for dtype in (np.uint8, np.uint16):
        if largest <= np.iinfo(dtype).max:
            return np.dtype(dtype)
    return np.dtype(np.int32)


def _scale2x(labels: np.ndarray, keys: np.ndarray) -> np.ndarray:
    """One Scale2x pass over a label image whose key image is `keys`, edges replicated."""
    keys = np.pad(keys, 1, mode="edge")
    padded = np.pad(labels, 1, mode="edge")
    b, h = keys[:-2, 1:-1], keys[2:, 1:-1]
    d, f = keys[1:-1, :-2], keys[1:-1, 2:]
    left, right = padded[1:-1, :-2], padded[1:-1, 2:]
    db, bf, dh, hf = d == b, b == f, d == h, h == f
    del keys, b, h, d, f
    rows, cols = labels.shape
    out = np.empty((2 * rows, 2 * cols), labels.dtype)
    out[0::2, 0::2] = np.where(db & ~bf & ~dh, left, labels)
    out[0::2, 1::2] = np.where(bf & ~db & ~hf, right, labels)
    out[1::2, 0::2] = np.where(dh & ~db & ~hf, left, labels)
    out[1::2, 1::2] = np.where(hf & ~dh & ~bf, right, labels)
    return out


def build(
    pixels: np.ndarray,
    mask: np.ndarray | None = None,
    transparent_indices: tuple[int, ...] = (),
) -> Intermediate:
    """Label, key and enlarge `pixels` to the held 4x level.

    `pixels` is `(h, w)` uint8 palette indices or `(h, w, 4)` uint8 straight
    RGBA. `mask` (`(h, w)` bool, None for all True) says which cells belong to
    the block; the rest take the outside label and are never read.
    `transparent_indices` is read on indices only. Raises `ValueError` above
    `MAX_CELLS` cells, before any labelling or allocation.
    """
    indexed = pixels.ndim == 2
    if pixels.dtype != np.uint8 or not (
        indexed or (pixels.ndim == 3 and pixels.shape[2] == 4)
    ):
        raise ValueError(
            f"RotSprite needs (h, w) uint8 indices or (h, w, 4) uint8 RGBA, "
            f"got {pixels.shape} {pixels.dtype}"
        )
    h, w = pixels.shape[:2]
    if mask is not None and mask.shape != (h, w):
        raise ValueError(f"mask is {mask.shape}, pixels are {(h, w)}")
    limit = MAX_CELLS
    if h * w > limit:
        raise ValueError(
            f"A {w}x{h} piece is too large for RotSprite: its limit is "
            f"{limit} pixels, and the enlarged copy it works on grows with the piece"
        )

    if indexed:
        flat = pixels
    else:
        flat = np.ascontiguousarray(pixels).view(np.dtype("<u4"))[..., 0]
    selected = flat if mask is None else flat[mask]
    uniques, inverse = np.unique(selected, return_inverse=True)
    outside = len(uniques)
    dtype = _label_dtype(outside)
    labels = np.full((h + 2, w + 2), outside, dtype)
    if mask is None:
        labels[1:-1, 1:-1] = inverse.reshape(h, w)
    else:
        labels[1:-1, 1:-1][mask] = inverse
    del inverse, selected

    if indexed:
        values = uniques.astype(np.uint8)
        transparent = np.isin(values, np.asarray(transparent_indices, np.int64))
    else:
        values = uniques.astype(np.dtype("<u4")).view(np.uint8).reshape(-1, 4)
        transparent = values[:, 3] == 0
    keys = np.arange(outside + 1, dtype=np.int32)
    if transparent.any():
        # One key for the whole class: its smallest label, so ids stay unique.
        keys[:outside][transparent] = np.flatnonzero(transparent)[0]

    key_of = keys.astype(dtype)
    for _ in range(2):
        labels = _scale2x(labels, key_of[labels])
    return Intermediate(labels, keys, values, outside, (h, w))


def sample(
    intermediate: Intermediate, source_x: np.ndarray, source_y: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """The RotSprite value at each continuous source position, and a footprint.

    `source_x`/`source_y` are same-shaped float arrays in the convention the
    module docstring states. Returns `(values, footprint)`: `values` has that
    shape (plus a trailing 4 on RGBA) and holds zero wherever `footprint`,
    `label != outside`, is False.
    """
    level4 = intermediate.level4
    rows4, cols4 = level4.shape
    bx = np.floor(8.0 * (source_x + 1.0)).astype(np.int64)
    by = np.floor(8.0 * (source_y + 1.0)).astype(np.int64)
    inside = (bx >= 0) & (bx < 2 * cols4) & (by >= 0) & (by < 2 * rows4)
    bx, by = bx[inside], by[inside]
    px, py = bx >> 1, by >> 1
    right_half = (bx & 1).astype(bool)
    lower_half = (by & 1).astype(bool)
    del bx, by

    centre = level4[py, px]
    up = level4[np.maximum(py - 1, 0), px]
    down = level4[np.minimum(py + 1, rows4 - 1), px]
    left = level4[py, np.maximum(px - 1, 0)]
    right = level4[py, np.minimum(px + 1, cols4 - 1)]
    key_of = intermediate.keys
    b, h, d, f = key_of[up], key_of[down], key_of[left], key_of[right]
    db, bf, dh, hf = d == b, b == f, d == h, h == f
    top_left = db & ~bf & ~dh
    top_right = bf & ~db & ~hf
    bottom_left = dh & ~db & ~hf
    bottom_right = hf & ~dh & ~bf
    fires = np.where(
        lower_half,
        np.where(right_half, bottom_right, bottom_left),
        np.where(right_half, top_right, top_left),
    )
    chosen = np.where(fires, np.where(right_half, right, left), centre)

    labels = np.full(source_x.shape, intermediate.outside, level4.dtype)
    labels[inside] = chosen
    footprint = labels != intermediate.outside
    out = np.zeros(source_x.shape + intermediate.values.shape[1:], np.uint8)
    out[footprint] = intermediate.values[labels[footprint]]
    return out, footprint


# ----------------------------------------------------------------------
# Value-keyed passes, for a whole image with its edges kept
# ----------------------------------------------------------------------

#: The smallest packed RGBA value with a nonzero alpha (alpha is the top byte).
_ALPHA_ONE = 1 << 24


def packed(pixels: np.ndarray) -> np.ndarray:
    """`(h, w)` values: indices unchanged, RGBA as one little-endian uint32 each."""
    if pixels.ndim == 2:
        return pixels
    return np.ascontiguousarray(pixels).view(np.dtype("<u4"))[..., 0]


def unpacked(values: np.ndarray, rgba: bool) -> np.ndarray:
    """`packed`'s inverse."""
    if not rgba:
        return values
    values = np.ascontiguousarray(values, dtype=np.dtype("<u4"))
    return values.view(np.uint8).reshape(values.shape + (4,))


def keyer(indexed: bool, transparent_indices: tuple[int, ...] = ()):
    """The key of each packed value, as a function over arrays.

    The same equality relation `build`'s labels and keys give: two values
    share a key when they are equal, or both transparent (on indices, both in
    `transparent_indices`; on RGBA, both alpha 0).
    """
    if indexed:
        lut = np.arange(256, dtype=np.uint8)
        transparent = sorted({int(i) for i in transparent_indices})
        if transparent:
            lut[transparent] = transparent[0]
        return lut.take
    zero = np.uint32(0)
    return lambda values: np.where(values < _ALPHA_ONE, zero, values)


def dense_passes(values: np.ndarray, key, passes: int) -> np.ndarray:
    """`passes` whole Scale2x passes over packed values, each replicating its edges."""
    for _ in range(passes):
        values = _scale2x(values, key(values))
    return values


def _intern(found: list[np.ndarray], candidate: np.ndarray) -> int:
    for number, array in enumerate(found):
        if np.array_equal(array, candidate):
            return number
    found.append(candidate)
    return len(found) - 1


def _axis_tree(root: np.ndarray, levels: int):
    """Per level below `root`, the distinct coordinate arrays one axis reads,
    and for each array one level up the ids of its parent, near and far
    neighbour (near is the side its sub-cell faces)."""
    arrays, links = [[root]], []
    for _ in range(levels):
        below, link = [], []
        for coords in arrays[-1]:
            parent = coords >> 1
            step = (coords & 1) * 2 - 1
            link.append(
                tuple(_intern(below, c) for c in (parent, parent + step, parent - step))
            )
        arrays.append(below)
        links.append(link)
    return arrays, links


def pointwise(
    base: np.ndarray, key, levels: int, root_x: np.ndarray, root_y: np.ndarray
) -> np.ndarray:
    """`levels` Scale2x passes over `base`, evaluated only where they are read.

    Returns `(len(root_y), len(root_x))` values: the cell at column `root_x[j]`
    and row `root_y[i]` of the image `levels` passes above `base`. Reads
    outside `base` clamp to its edge. Over one level that is the pass's own
    edge replication. Over three from 1x, no read above the base leaves its
    level (the passes need two source cells of margin), and edge-padding once
    at 1x equals clamping every pass, so the result is the per-pass clamp.

    Each cell is its parent's value, or the neighbour its sub-cell faces when
    that neighbour matches the facing vertical one and neither matches its own
    opposite: Scale2x's four corner rules, turned to face the sub-cell. The
    axes are separable, and columns (and rows) sharing a sub-cell position
    below the base share one fixed set of offsets, so each such group reads a
    handful of distinct arrays per level and the work follows the output size.
    """
    root_x = np.asarray(root_x, np.int64)
    root_y = np.asarray(root_y, np.int64)
    within = (1 << levels) - 1
    x_groups = [np.flatnonzero(root_x & within == s) for s in np.unique(root_x & within)]
    y_groups = [np.flatnonzero(root_y & within == s) for s in np.unique(root_y & within)]
    if len(x_groups) == 1 and len(y_groups) == 1:
        return _pointwise_group(base, key, levels, root_x, root_y)
    out = None
    for rows in y_groups:
        for cols in x_groups:
            values = _pointwise_group(base, key, levels, root_x[cols], root_y[rows])
            if out is None:
                out = np.empty((len(root_y), len(root_x)), values.dtype)
            out[np.ix_(rows, cols)] = values
    return out


def _pointwise_group(
    base: np.ndarray, key, levels: int, root_x: np.ndarray, root_y: np.ndarray
) -> np.ndarray:
    """`pointwise` for one group of columns and rows."""
    xs, x_links = _axis_tree(root_x, levels)
    ys, y_links = _axis_tree(root_y, levels)
    needed = [{(0, 0)}]
    for level in range(levels):
        below = set()
        for xi, yi in needed[level]:
            cx, nx, fx = x_links[level][xi]
            cy, ny, fy = y_links[level][yi]
            below |= {(cx, cy), (nx, cy), (fx, cy), (cx, ny), (cx, fy)}
        needed.append(below)

    rows, cols = base.shape
    have = {}
    for xi, yi in needed[levels]:
        taken = base.take(np.clip(ys[levels][yi], 0, rows - 1), axis=0)
        values = taken.take(np.clip(xs[levels][xi], 0, cols - 1), axis=1)
        have[xi, yi] = (values, key(values))
    for level in range(levels - 1, -1, -1):
        done = {}
        for xi, yi in needed[level]:
            cx, nx, fx = x_links[level][xi]
            cy, ny, fy = y_links[level][yi]
            centre, centre_key = have[cx, cy]
            near, near_key = have[nx, cy]
            fires = (near_key == have[cx, ny][1]) & (have[cx, ny][1] != have[fx, cy][1])
            fires &= near_key != have[cx, fy][1]
            value = np.where(fires, near, centre)
            done[xi, yi] = (value, np.where(fires, near_key, centre_key) if level else None)
        have = done
    return have[0, 0][0]
