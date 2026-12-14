"""Connected regions of equal keys, and merging the small ones into neighbours.

Simplify Regions' core, in three parts: label the regions, measure the
border every two of them share, then merge every region smaller than a
minimum area into the neighbour it shares the most border with.

**Labelling** is `ops/despeckle.py`'s run union over a whole layer: equal
keys along a row form runs, runs touching across rows (straight down, or also
diagonally) are joined by vectorised union passes with pointer jumping, and
each component is then numbered in raster order of its first pixel. A pixel
outside (`valid` False) gets -1 and joins nothing.

**Borders are counted in cracks**, the unit edges between two 4-neighbours,
whatever connectivity labelled the regions. Two regions meeting only at a
corner share no border and are never each other's merge target.

**The merge order is sequential smallest-first.** Pop the region with the
smallest `(area, rank, id)`; merge it into the neighbour with the most shared
border, ties to the lowest id; the merged region keeps the target's id and
rank, and goes back in the queue while it is still small. `rank` is a fixed
32-bit hash of the id, not the id itself: with raw ids, equal areas form a
chain in raster order, and a 1 px checkerboard (a dither, common in the
target art) needs a round per diagonal and collapses into a single region.
`merge_sequential` is that order written plainly with a heap, and is the
reference.

**`merge_small` reaches the same result in vectorised rounds.** Each round,
every small region whose `(area, rank, id)` is lower than that of each of its
small neighbours (a local minimum) merges at once into its best neighbour.
Why that equals the sequential order:

- Local minima of one round are pairwise non-adjacent, and none is another's
  target: a small target has a lower-keyed small neighbour, so it is not a
  local minimum itself.
- A local minimum R is popped before any region adjacent to it could grow
  into it or merge into another neighbour of R, since either needs a small
  neighbour of R with a lower key, which R does not have. Its neighbours may
  absorb regions not adjacent to R in the meantime, but R's choice reads only
  its own border lengths and its neighbours' ids, which those merges leave
  alone.
- The sequential pops that are not local minima commute with the round's
  merges. That step is the one `tests/test_region_merge.py` checks against
  the reference rather than argues.

Two guards bound the rounds: once at most `tail` small regions are left, or
after `max_rounds` rounds, the rest goes to `merge_sequential` as a compacted
subgraph (the remaining small regions and their current neighbours,
renumbered in id order with area and rank carried over, so every tie breaks
as before). Never the whole region list: the reference's Python lists over
ten million regions would cost seconds and gigabytes on their own.

**The edge list is never re-aggregated.** After a round every edge is
renamed through the merges, so two regions can end up joined by several
parallel edges; their lengths are summed only where a choice reads them,
for the regions merging that round, and the local-minimum test reads each
neighbour once however many edges lead to it. Re-sorting the whole list every
round instead cost a 1 px checkerboard of 25 million regions over 6 GB and
most of its time. An edge between two regions at or above the minimum is
dropped for good, since areas only grow and no step reads such an edge again.
"""

from __future__ import annotations

import heapq

import numpy as np

from daubed.core.noise import hash32_grid
from daubed.core.progress import check_cancelled
from daubed.core.rounding import round_half_even

#: Hash stream for `region_rank`, fixed so a run is repeatable.
_RANK_STREAM = 0x52474E4B


def label_components(keys, valid, *, diagonals: bool = False):
    """Label the connected regions of equal `keys` among `valid` pixels.

    Returns `(labels, count)`: int32 `(h, w)` labels numbered in raster order
    of each region's first pixel, -1 where `valid` is False. 4-connected, or
    8-connected with `diagonals`.
    """
    keys = np.asarray(keys)
    valid = np.asarray(valid, dtype=bool)
    if keys.shape != valid.shape or keys.ndim != 2:
        raise ValueError("keys and valid must be 2-D arrays of one shape")
    if keys.size >= 2**31:
        raise ValueError("an image of 2**31 pixels or more cannot be labelled with int32 ids")
    h, w = keys.shape
    horizontal = valid[:, :-1] & valid[:, 1:] & (keys[:, :-1] == keys[:, 1:])
    heads = valid.copy()
    heads[:, 1:] &= ~horizontal
    tails = valid.copy()
    tails[:, :-1] &= ~horizontal
    lengths = np.flatnonzero(tails) - np.flatnonzero(heads) + 1
    count = lengths.size
    ids = (np.cumsum(heads, axis=None, dtype=np.int32) - 1).reshape(h, w)
    ids[~valid] = -1
    del heads, tails, horizontal

    upper_ids, lower_ids = [], []
    for dx in (-1, 0, 1) if diagonals else (0,):
        upper = slice(max(-dx, 0), w - max(dx, 0))
        lower = slice(max(dx, 0), w - max(-dx, 0))
        above, below = ids[:-1, upper], ids[1:, lower]
        same = (above >= 0) & (below >= 0) & (keys[:-1, upper] == keys[1:, lower])
        # Consecutive columns joining the same two runs are one union edge.
        same[:, 1:] &= (above[:, 1:] != above[:, :-1]) | (below[:, 1:] != below[:, :-1])
        upper_ids.append(above[same])
        lower_ids.append(below[same])
        check_cancelled()
    upper_ids = np.concatenate(upper_ids)
    lower_ids = np.concatenate(lower_ids)

    roots = np.arange(count, dtype=np.int32)
    while upper_ids.size:
        check_cancelled()
        above, below = roots[upper_ids], roots[lower_ids]
        open_edges = above != below
        if not open_edges.any():
            break
        above, below = above[open_edges], below[open_edges]
        np.minimum.at(roots, np.maximum(above, below), np.minimum(above, below))
        # Roots only decrease. Pointer jumping restores direct root lookup before the next pass.
        while not np.array_equal(jump := roots[roots], roots):
            roots = jump
        upper_ids, lower_ids = upper_ids[open_edges], lower_ids[open_edges]

    # A root is its component's lowest run, whose head is the first pixel in raster order.
    is_root = roots == np.arange(count, dtype=np.int32)
    number = np.cumsum(is_root, dtype=np.int32) - 1
    if not count:
        return ids, 0
    run_label = number[roots]
    labels = np.where(ids >= 0, run_label[np.maximum(ids, 0)], -1).astype(np.int32)
    return labels, int(is_root.sum())


def crack_borders(labels):
    """Each pair of regions sharing a border, and its length in 4-neighbour cracks.

    Returns `(lo, hi, length)`, all int32 (a layer has fewer than 2**31
    cracks), one row per pair in ascending `(lo, hi)`. Pixels labelled -1
    border nothing.
    """
    labels = np.asarray(labels)
    sides = ((labels[:, :-1], labels[:, 1:]), (labels[:-1], labels[1:]))
    cracks = [(a != b) & (a >= 0) & (b >= 0) for a, b in sides]
    # One packed array, filled and sorted in place: the cracks of a noisy layer run to tens of
    # millions.
    packed = np.empty(sum(int(c.sum()) for c in cracks), dtype=np.int64)
    start = 0
    for (a, b), crack in zip(sides, cracks):
        x, y = a[crack], b[crack]
        part = packed[start : start + x.size]
        part[:] = np.minimum(x, y)
        part <<= 32
        part |= np.maximum(x, y)
        start += x.size
        del x, y
        check_cancelled()
    del cracks
    packed.sort()
    check_cancelled()
    if not packed.size:
        empty = packed.astype(np.int32)
        return empty, empty.copy(), empty.copy()
    starts = np.flatnonzero(np.r_[True, packed[1:] != packed[:-1]])
    length = np.diff(np.r_[starts, packed.size]).astype(np.int32)
    packed = packed[starts]
    return (packed >> 32).astype(np.int32), (packed & 0xFFFFFFFF).astype(np.int32), length


def region_rank(count: int):
    """A fixed tie order for `count` regions: a 32-bit hash of each id, as
    int64. Equal hashes fall back to the id wherever this is compared."""
    return hash32_grid(np.arange(count), 0, 0, _RANK_STREAM).astype(np.int64)


def merge_sequential(area, rank, lo, hi, length, min_area: int):
    """The reference merge, one region at a time from a heap.

    `area` and `rank` per region, `lo`/`hi`/`length` the border pairs as from
    `crack_borders`. Returns each region's final root id as an int64 array.
    Calls `check_cancelled` every 4096 pops: it also runs `merge_small`'s
    handoff, which after `max_rounds` can be a long residue.
    """
    n = len(area)
    area = [int(a) for a in area]
    rank = [int(r) for r in rank]
    adjacent = [[] for _ in range(n)]
    for a, b, c in zip(
        np.asarray(lo).tolist(), np.asarray(hi).tolist(), np.asarray(length).tolist()
    ):
        adjacent[a].append((b, c))
        adjacent[b].append((a, c))
    parent = list(range(n))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    heap = [(area[i], rank[i], i) for i in range(n) if area[i] < min_area]
    heapq.heapify(heap)
    pops = 0
    while heap:
        a, _, i = heapq.heappop(heap)
        pops += 1
        if not pops % 4096:
            check_cancelled()
        if find(i) != i or area[i] != a:
            continue
        border: dict[int, int] = {}
        for k, c in adjacent[i]:
            k = find(k)
            if k != i:
                border[k] = border.get(k, 0) + c
        adjacent[i] = []
        if not border:
            continue
        target = min(border.items(), key=lambda kc: (-kc[1], kc[0]))[0]
        parent[i] = target
        area[target] += area[i]
        adjacent[target].extend((k, c) for k, c in border.items() if k != target)
        if area[target] < min_area:
            heapq.heappush(heap, (area[target], rank[target], target))
    return np.array([find(i) for i in range(n)], dtype=np.int64)


def _distinct(values, stamp):
    """How many distinct values `values` holds, using `stamp` (len > max) as scratch."""
    if not values.size:
        return 0
    order = np.arange(values.size)
    stamp[values] = order
    return int(np.count_nonzero(stamp[values] == order))


_LOW = 0xFFFFFFFF


def _group_starts(sorted_values):
    """Where each run of equal values starts in a sorted array."""
    return np.flatnonzero(np.r_[True, sorted_values[1:] != sorted_values[:-1]])


def _best_targets(src, dst, border):
    """Each source's neighbour with the most summed border, ties to the lowest id.

    `src`/`dst`/`border` may repeat a pair; parallel edges are summed first."""
    pair = (src.astype(np.int64) << 32) | dst
    del src, dst
    order = np.argsort(pair)
    pair = pair[order]
    border = border[order]
    del order
    starts = _group_starts(pair)
    summed = np.add.reduceat(border, starts, dtype=np.int64)
    del border
    pair = pair[starts]
    owner, target = pair >> 32, pair & _LOW
    # Most border first, then the lowest id: one packed maximum per source.
    score = (summed << 32) | (_LOW - target)
    first = _group_starts(owner)
    best = np.maximum.reduceat(score, first)
    return owner[first].astype(np.int32), (_LOW - (best & _LOW)).astype(np.int32)


def merge_small(
    area, rank, borders, min_area: int, *, tail: int = 4096, max_rounds: int = 256,
    report=None,
):
    """`merge_sequential`'s result in vectorised local-minimum rounds.

    `borders` is `(lo, hi, length)` as from `crack_borders`. A list is
    emptied once read, which hands the arrays over: a caller holding them
    for the whole merge pins 0.6 GB at 50M border pairs. `area` and `rank`
    are read once, so a temporary passed straight in is freed early too.

    Returns `(root, stats)`: each region's final root id (int32) and a dict
    holding `rounds` run, `handoff` (None, "tail" or "max_rounds") and
    `handoff_regions`, the small regions handed to the reference. `report`,
    if given, is called as `report(merged, initial)` with the small regions
    merged so far and the count there were to begin with. Calls
    `check_cancelled` every round.
    """
    n = len(area)
    if n >= 2**31:
        raise ValueError("2**31 regions or more cannot be merged with int32 ids")
    area = np.asarray(area, dtype=np.int64).copy()
    # (area, rank) packed; rank is below 2**32 and area below 2**31, so it fits.
    # The rank is read back as `key & _LOW` from here on.
    rank = np.asarray(rank, dtype=np.int64)
    if rank.size and (rank.min() < 0 or rank.max() > _LOW):
        raise ValueError("rank must lie in [0, 2**32): it is packed below the area")
    key = (area << 32) | rank
    del rank
    small = area < min_area
    parent = np.arange(n, dtype=np.int32)
    lo, hi, length = (np.asarray(b, dtype=np.int32) for b in borders)
    if isinstance(borders, list):
        borders.clear()
    keep = small[lo] | small[hi]
    # Filter only when something drops: a copy of every edge is 0.6 GB at 50M pairs.
    if not keep.all():
        lo, hi, length = lo[keep], hi[keep], length[keep]
    del keep

    stamp = np.zeros(n, dtype=np.int32 if 2 * lo.size < 2**31 else np.int64)
    flag = np.zeros(n, dtype=bool)
    stats = {"rounds": 0, "handoff": None, "handoff_regions": 0}
    initial = None
    while lo.size:
        sl, sh = small[lo], small[hi]
        remaining = _distinct(np.concatenate([lo[sl], hi[sh]]), stamp)
        if initial is None:
            initial = remaining
        if report is not None:
            report(initial - remaining, initial)
        check_cancelled()
        reason = (
            "tail" if remaining <= tail else "max_rounds" if stats["rounds"] >= max_rounds else None
        )
        if reason is not None:
            stats["handoff"], stats["handoff_regions"] = reason, remaining
            nodes = np.unique(np.concatenate([lo, hi]))
            sub_root = merge_sequential(
                area[nodes],
                key[nodes] & _LOW,
                np.searchsorted(nodes, lo),
                np.searchsorted(nodes, hi),
                length,
                min_area,
            )
            moved = sub_root != np.arange(nodes.size)
            parent[nodes[moved]] = nodes[sub_root[moved]]
            break

        # A small region with a lower-keyed small neighbour waits for a later round.
        both = sl & sh
        a, b = lo[both], hi[both]
        ka, kb = key[a], key[b]
        flag[np.where((ka < kb) | ((ka == kb) & (a < b)), b, a)] = True
        del a, b, ka, kb, both
        from_lo = sl & ~flag[lo]
        from_hi = sh & ~flag[hi]
        flag[:] = False
        s, t = _best_targets(
            np.concatenate([lo[from_lo], hi[from_hi]]),
            np.concatenate([hi[from_lo], lo[from_hi]]),
            np.concatenate([length[from_lo], length[from_hi]]),
        )
        del from_lo, from_hi, sl, sh

        parent[s] = t
        np.add.at(area, t, area[s])
        area[s] = 0
        small[s] = False
        small[t] = area[t] < min_area
        key[t] = (area[t] << 32) | (key[t] & _LOW)

        # Rename every edge through this round's merges; parallel edges stay until read.
        lo = parent[lo]
        hi = parent[hi]
        keep = (lo != hi) & (small[lo] | small[hi])
        lo, hi, length = lo[keep], hi[keep], length[keep]
        stats["rounds"] += 1

    if report is not None and initial is not None:
        report(initial, initial)
    while not np.array_equal(jump := parent[parent], parent):
        parent = jump
    return parent, stats


def final_labels(labels, root):
    """Relabel `labels` by `root`, numbering the surviving regions densely in
    order of their ids. Returns `(regions, count)`; -1 stays -1."""
    root = np.asarray(root)
    survivor = root == np.arange(root.size)
    number = np.cumsum(survivor, dtype=np.int32) - 1
    dense = number[root]
    regions = np.where(labels >= 0, dense[np.maximum(labels, 0)], -1).astype(np.int32)
    return regions, int(survivor.sum())


def fill_mean(rgba, regions, count: int):
    """Each region's RGB averaged over its pixels weighted by alpha, rounded
    half to even, as `(count, 3)` uint8. `rgba` is `(k, 4)` uint8 and
    `regions` its `k` region numbers; a region with no alpha at all gets 0."""
    alpha = rgba[:, 3].astype(np.int64)
    # Each weighted bincount sums at most 2**31 * 255**2, exactly in float64.
    weight = np.bincount(regions, weights=alpha, minlength=count).astype(np.int64)
    sums = [
        np.bincount(regions, weights=rgba[:, c] * alpha, minlength=count).astype(np.int64)
        for c in range(3)
    ]
    return np.stack([round_half_even(s, np.maximum(weight, 1)) for s in sums], axis=1).astype(
        np.uint8
    )


def fill_common(values, regions, count: int, bits: int):
    """Each region's most common value, ties to the lowest, as int64 `(count,)`.

    `values` are non-negative ints below `2**bits`, `regions` their region
    numbers. A region with no pixels gets 0."""
    pairs = (regions.astype(np.int64) << bits) | values.astype(np.int64)
    unique, counts = np.unique(pairs, return_counts=True)
    owner = unique >> bits
    mask = (1 << bits) - 1
    score = (counts.astype(np.int64) << bits) | (mask - (unique & mask))
    best = np.zeros(count, dtype=np.int64)
    np.maximum.at(best, owner, score)
    winner = mask - (best & mask)
    winner[best == 0] = 0
    return winner


__all__ = [
    "crack_borders",
    "fill_common",
    "fill_mean",
    "final_labels",
    "label_components",
    "merge_sequential",
    "merge_small",
    "region_rank",
]
