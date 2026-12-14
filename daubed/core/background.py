"""Find a layer's background: the colours on its edge, and every region of
those colours the edge reaches.

**The model is the set of colours sampled on the region's edge, widened by
a tolerance**, with no cluster count to tune. A pixel is background-coloured
(a *candidate*) when every RGB channel is within `limit` steps of some
sampled colour: Chebyshev, the metric and the steps of
`core/colour_match.tolerance_to_limit`, so a percentage means what it means
for Colour to Transparency and the Wand. Contiguity then keeps a generous
tolerance from reaching inside the subject: `background_mask` labels the
candidates and keeps only the components that hold a ring pixel, plus, when
asked, any enclosed component of at least a given area.

**Invisible pixels** (alpha 0, or an index the palette's `opaque_lut` calls
transparent) are always candidates and never sampled. They extend the outside
the way the user sees it, without teaching the model whatever colour hides
under alpha 0. A ring with no visible pixel gives no samples, and with no
samples nothing is a candidate, invisible pixels included, so the whole run
is a no-op rather than a selection of the already transparent area.

**Truecolour has two exact paths with one answer.** For few samples over few
pixels, a direct compare per unique sample. Otherwise a 256^3 bool table
marked at the samples and dilated by `limit` one axis at a time with a
windowed cumulative sum, then gathered in row bands. The table is 16 MB and
is dilated in slabs of 32 planes, each holding two 4 MB int16 temporaries.
Measured on 5000x5000: 0.15 s at limit 0 and 0.46 s at limit 10, of which
the dilation is about a quarter second at any image size, which a 128x128
sprite (14 ms by the direct compare at limit 20) should not pay.

**Indexed follows the Wand**: limit 0 matches the sampled indices exactly, so
a palette entry duplicating a sampled colour under another index is not
background; above 0 it compares palette colours. Either way it is a 256-entry
table and one gather.

**Cancelling.** `check_cancelled` sees only a token a `cancel_scope`
installed (a preview worker), and during Apply the one cancel point is
`progress.report`. So every function here that can take long reports as it
goes and calls `check_cancelled` in each loop: per axis of the dilation, per
row band of a gather, per sample of the direct compare, and through
`core/components.label_runs` per band and per union pass. Each function
reports its own `done` of `total`, starting at 0.
"""

from __future__ import annotations

import numpy as np

from daubed.core.components import label_runs, row_bands
from daubed.core.progress import NULL_PROGRESS, Progress, check_cancelled

#: The sides `edge_samples` can sample.
SIDES = ("top", "bottom", "left", "right")

#: Above this many `unique samples x pixels` the table path is taken: near
#: where 1 ns per sample-pixel meets the dilation's quarter second.
DIRECT_MAX_WORK = 1 << 28

#: Slabs per axis of the table dilation, each one progress report.
TABLE_SLABS = 8

#: The note `background_mask` reports while marking, after `label_runs`'
#: own sequence, so a caller can show the two as separate phases.
MARKING_NOTE = "Marking background"


def _limit(limit) -> int:
    return max(0, min(255, int(limit)))


def _pack(rgb: np.ndarray) -> np.ndarray:
    """RGB rows as one int32 key each, `r << 16 | g << 8 | b`."""
    rgb = rgb.astype(np.int32)
    return (rgb[..., 0] << 16) | (rgb[..., 1] << 8) | rgb[..., 2]


def _unique_rows(samples) -> np.ndarray:
    samples = np.asarray(samples, dtype=np.uint8)
    if not samples.size:
        return np.zeros((0, 3), dtype=np.uint8)
    samples = samples.reshape(-1, samples.shape[-1])
    keys = np.unique(_pack(samples[:, :3]))
    return np.stack([(keys >> 16) & 255, (keys >> 8) & 255, keys & 255], axis=1).astype(np.uint8)


def uses_table(samples: int, pixels: int) -> bool:
    """Whether `candidates_rgb` takes the table path for this much work."""
    return samples * pixels > DIRECT_MAX_WORK


def _allowed_box(allowed: np.ndarray) -> tuple[int, int, int, int] | None:
    """`(top, bottom, left, right)` of the allowed pixels, or None with none."""
    rows = np.flatnonzero(allowed.any(axis=1))
    if not rows.size:
        return None
    cols = np.flatnonzero(allowed.any(axis=0))
    return int(rows[0]), int(rows[-1]) + 1, int(cols[0]), int(cols[-1]) + 1


def is_shaped(allowed) -> bool:
    """Whether `allowed` is anything but a filled rectangle (or empty, or
    None): the case `edge_samples` samples along its whole outline, where
    `sides` is not consulted."""
    if allowed is None:
        return False
    allowed = np.asarray(allowed, dtype=bool)
    box = _allowed_box(allowed)
    if box is None:
        return False
    top, bottom, left, right = box
    return not bool(allowed[top:bottom, left:right].all())


def edge_samples(shape, allowed=None, sides=SIDES) -> np.ndarray:
    """The sampled ring, as a bool mask of `shape` `(h, w)`.

    With `allowed` None it is the image's one-pixel border on `sides`; with
    `allowed` a filled rectangle, that rectangle's border on `sides`.
    Otherwise `sides` is not consulted: the ring is every allowed pixel with a
    4-neighbour that is not allowed or is off the image.
    """
    h, w = (int(n) for n in shape)
    sides = frozenset(sides)
    if not sides <= frozenset(SIDES):
        raise ValueError(f"unknown sides {sorted(sides - frozenset(SIDES))}")
    ring = np.zeros((h, w), dtype=bool)
    top, bottom, left, right = 0, h, 0, w
    if allowed is not None:
        allowed = np.asarray(allowed, dtype=bool)
        if allowed.shape != (h, w):
            raise ValueError(f"allowed is {allowed.shape}, the image is {(h, w)}")
        box = _allowed_box(allowed)
        if box is None:
            return ring
        top, bottom, left, right = box
        if is_shaped(allowed):
            inner = allowed.copy()
            inner[1:] &= allowed[:-1]
            inner[:-1] &= allowed[1:]
            inner[:, 1:] &= allowed[:, :-1]
            inner[:, :-1] &= allowed[:, 1:]
            inner[[0, -1], :] = False
            inner[:, [0, -1]] = False
            return allowed & ~inner
    if h == 0 or w == 0:
        return ring
    if "top" in sides:
        ring[top, left:right] = True
    if "bottom" in sides:
        ring[bottom - 1, left:right] = True
    if "left" in sides:
        ring[top:bottom, left] = True
    if "right" in sides:
        ring[top:bottom, right - 1] = True
    return ring


def ring_samples(pixels, ring, visible=None) -> np.ndarray:
    """The distinct values of the visible ring pixels: `(k, 3)` uint8 RGB
    rows for an `(h, w, 3 or 4)` image, sorted indices for an `(h, w)` one.

    Invisible pixels are never sampled, so a ring with no visible pixel
    gives an empty array.
    """
    picked = ring if visible is None else ring & visible
    if pixels.ndim == 2:
        return np.unique(pixels[picked])
    return _unique_rows(pixels[..., :3][picked])


def candidates_rgb(
    rgb, samples, limit, *, visible=None, progress: Progress = NULL_PROGRESS
) -> np.ndarray:
    """Which pixels of `rgb` (`(h, w, 3 or 4)` uint8; channels past three are
    ignored) are within `limit` steps on every channel of some row of
    `samples`, as an `(h, w)` bool array.

    `visible` (an `(h, w)` bool mask, or None for all visible) makes every
    invisible pixel a candidate. With no samples, nothing is a candidate.
    """
    h, w = rgb.shape[:2]
    samples = _unique_rows(samples)
    if not len(samples):
        return np.zeros((h, w), dtype=bool)
    limit = _limit(limit)
    if uses_table(len(samples), h * w):
        out = _candidates_table(rgb, samples, limit, progress)
    else:
        out = _candidates_direct(rgb, samples, limit, progress)
    if visible is not None:
        out |= ~np.asarray(visible, dtype=bool)
    return out


def _candidates_direct(rgb, samples, limit, progress: Progress) -> np.ndarray:
    h, w = rgb.shape[:2]
    out = np.zeros((h, w), dtype=bool)
    planes = [rgb[..., c] for c in range(3)]
    total = len(samples)
    for done, sample in enumerate(samples):
        progress.report(done, total, "Matching colours")
        check_cancelled()
        match = np.ones((h, w), dtype=bool)
        for plane, value in zip(planes, sample.tolist()):
            if value - limit > 0:
                match &= plane >= value - limit
            if value + limit < 255:
                match &= plane <= value + limit
        out |= match
    progress.report(total, total, "Matching colours")
    return out


def _dilate_slab(slab: np.ndarray, limit: int) -> None:
    """Dilate `slab` in place by `limit` along its first axis, by a windowed
    cumulative sum. int16 holds every count, since an axis is 256 long."""
    counts = np.cumsum(slab, axis=0, dtype=np.int16)
    sums = np.empty_like(counts)
    sums[:256 - limit] = counts[limit:]
    sums[256 - limit:] = counts[255]
    sums[limit + 1:] -= counts[:255 - limit]
    np.greater(sums, 0, out=slab)


def _candidates_table(rgb, samples, limit, progress: Progress) -> np.ndarray:
    h, w = rgb.shape[:2]
    bands = row_bands(h, w)
    slabs = 3 * TABLE_SLABS if limit else 0
    total = slabs + len(bands)
    progress.report(0, total, "Building colour table")
    table = np.zeros((256, 256, 256), dtype=bool)
    table[samples[:, 0], samples[:, 1], samples[:, 2]] = True
    step = 256 // TABLE_SLABS
    done = 0
    for axis in range(3 if limit else 0):
        # Slabs split along another axis are independent, so each dilates in place.
        along = np.moveaxis(table, (axis, (axis + 1) % 3), (0, 1))
        for start in range(0, 256, step):
            check_cancelled()
            _dilate_slab(along[:, start:start + step], limit)
            done += 1
            progress.report(done, total, "Building colour table")
    flat = table.reshape(-1)
    out = np.empty((h, w), dtype=bool)
    for done, (top, bottom) in enumerate(bands, start=slabs):
        progress.report(done, total, "Matching colours")
        check_cancelled()
        out[top:bottom] = flat[_pack(rgb[top:bottom, :, :3])]
    progress.report(total, total, "Matching colours")
    return out


def candidates_indexed(
    indices, sampled_indices, palette, limit, *, progress: Progress = NULL_PROGRESS
) -> np.ndarray:
    """Which pixels of `indices` (`(h, w)` uint8) are background-coloured.

    Limit 0: exactly the sampled indices. Above 0: every entry whose RGB is
    within `limit` steps on every channel of a sampled entry's RGB. Indices
    `palette.opaque_lut` calls transparent are always candidates and are
    dropped from `sampled_indices`; with no visible sample left, nothing is.
    """
    opaque = palette.opaque_lut
    sampled = np.unique(np.asarray(sampled_indices, dtype=np.intp).reshape(-1))
    if sampled.size and (sampled[0] < 0 or sampled[-1] > 255):
        raise ValueError("a sampled index lies outside 0..255")
    sampled = sampled[opaque[sampled]]
    if not sampled.size:
        return np.zeros(np.shape(indices), dtype=bool)
    limit = _limit(limit)
    table = np.zeros(opaque.size, dtype=bool)
    if limit == 0:
        table[sampled] = True
    else:
        colours = palette.lut_straight[:, :3].astype(np.int16)
        apart = np.abs(colours[:, None, :] - colours[None, sampled, :]).max(axis=2)
        table |= (apart <= limit).any(axis=1)
    table |= ~opaque
    progress.report(0, 1, "Matching colours")
    check_cancelled()
    out = table[indices]
    progress.report(1, 1, "Matching colours")
    return out


def background_mask(
    candidate, ring, allowed=None, enclosed_min=None, *, progress: Progress = NULL_PROGRESS
) -> np.ndarray:
    """The background: components of `candidate & allowed` (4-connected)
    that hold a `ring` pixel and, when `enclosed_min` is not None, also those
    of at least `enclosed_min` pixels wherever they lie.

    `allowed` None allows every pixel. Returns an `(h, w)` bool array that is
    False outside `allowed`.
    """
    work = np.asarray(candidate, dtype=bool)
    if allowed is not None:
        work = work & allowed
    ids, roots, areas = label_runs(work, progress)
    keep = np.zeros(roots.size, dtype=bool)
    keep[roots[ids[ring & work]]] = True
    if enclosed_min is not None:
        keep |= areas >= max(1, int(enclosed_min))
    # Per run now, plus a last entry, always False, that the -1 for "no run" reads.
    keep = np.append(keep[roots], False)
    h, w = work.shape
    bands = row_bands(h, w)
    out = np.empty((h, w), dtype=bool)
    for done, (top, bottom) in enumerate(bands):
        progress.report(done, len(bands), MARKING_NOTE)
        check_cancelled()
        out[top:bottom] = keep[ids[top:bottom]]
    progress.report(len(bands), len(bands), MARKING_NOTE)
    return out


__all__ = [
    "DIRECT_MAX_WORK",
    "MARKING_NOTE",
    "SIDES",
    "background_mask",
    "candidates_indexed",
    "candidates_rgb",
    "edge_samples",
    "is_shaped",
    "ring_samples",
    "uses_table",
]
