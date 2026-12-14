"""Texture transfer by image quilting: rebuild a target out of style patches.

Efros and Freeman's quilting (SIGGRAPH 2001). The target is covered by a grid
of overlapping square blocks in raster order. Each block takes the style patch
that best agrees with the target's brightness under it and with what its
neighbours already placed, and joins those neighbours along the cheapest seam
through the overlap, so the join follows a line where the two already agree.

**Copying, never averaging, is the point.** Every value written is a style
pixel, so the result holds no colour the style lacks, and an indexed caller
copies indices (`style_pixels` one plane, scored on `style_scoring`'s RGB)
with the palette untouched.

**Plain arrays in, no `Document`.** `target_scoring` is only ever scored on;
`writable` marks the pixels the caller will accept, and `out` is meaningful
exactly there.

**Exact and reproducible.** Scores are integer sums and the pick is the first
lowest in list order, so scoring in chunks picks what one unchunked `argmin`
would, and one seed gives one result. The seed matters only when a pass has
more candidate patches than `candidates`: then each block scores a seeded
draw of them, with replacement (a draw without costs the style's area per
block).

**Brightness is matched through a remap of the style, not blurred.** The
style's luma is moved onto the target's mean and spread before scoring, so a
dark target still finds candidates in a bright style, and a flat target (no
spread) gives no guidance at all. Blurring the target's map, as the paper
does, erased everything but its silhouette at sprite sizes.

**Passes shrink the patch and lean on the pass before.** Pass `i` uses a
patch two thirds the size of the last, and scores each candidate against the
previous pass's result as well, so later passes refine rather than restart.
`structure` sets how far agreement with the target outweighs agreement with
neighbours and with the previous pass.

**Memory.** The working planes are uint8 and box-sized (a quilt copies
bytes). A block's candidates are scored a chunk at a time: the widest gather
is `CHUNK_ELEMENTS` int32 values, 256 KB, beside the int64 offsets that
index it, so a chunk works in under 1 MB. The candidate list of a pass is one
int32 per valid patch position, and nothing at all when every position is
valid, so a fully visible style of any size costs no list. Luma is taken a
band of rows at a time, since its float copy is 24 bytes a pixel. Measured on
a 5000 square layer: a peak of about 350 MB above the document.

**Cancellation is the caller's to catch.** `progress.report` and
`check_cancelled` run once per block, and the arrays being built are this
function's own, so a `Cancelled` unwinds with nothing written anywhere.
"""

from __future__ import annotations

import math

import numpy as np

from daubed.core.geometry import Rect
from daubed.core.histogram import luma_levels
from daubed.core.inpaint import box_sum
from daubed.core.progress import NULL_PROGRESS, Progress, check_cancelled
from daubed.core.quilting import Candidates as _Candidates
from daubed.core.quilting import NoStylePatch, placed_ssd
from daubed.core.quilting import seam as _seam

PATCH_SIZE_RANGE = (4, 24)
DEFAULT_PATCH_SIZE = 8

#: Percent. 100 would leave neighbours no say at all, so the range stops short.
STRUCTURE_RANGE = (0, 95)
DEFAULT_STRUCTURE = 60

PASSES_RANGE = (1, 3)
DEFAULT_PASSES = 2

SEED_RANGE = (0, 99999)
DEFAULT_SEED = 1

#: Candidate patches scored per block when a pass has more than this many.
#: Time is linear in it. Measured on five texture and sprite pairs, 4096 keeps
#: slightly more of the target's light and dark (correlation 0.66 against
#: 0.64) at twice the time, and 1024 drops to 0.62.
CANDIDATES = 2048

#: int32 values in a scoring chunk's widest gather: 256 KB, and under 1 MB
#: with its int64 offsets, so a chunk stays in cache at any patch size. At
#: 4 MB a gather, scoring ran at half the speed. Same bytes at any chunk size.
CHUNK_ELEMENTS = 1 << 16

#: Pixels converted to luma at a time, so the float copy stays near 6 MB.
_LUMA_BAND_PIXELS = 1 << 18

#: The smallest patch a pass uses, and the narrowest overlap between blocks.
_MIN_PATCH = 4
_MIN_OVERLAP = 2

#: The coherence weight a multi-pass run starts from, in percent.
_FIRST_PASS_COHERENCE = 5


def pass_geometry(patch_size: int, index: int) -> tuple[int, int, int]:
    """`(patch, overlap, step)` of pass `index` (0-based)."""
    patch = max(_MIN_PATCH, math.floor(patch_size * (2 / 3) ** index + 0.5))
    overlap = max(_MIN_OVERLAP, patch // 3)
    return patch, overlap, patch - overlap


def coherence_weight(structure: int, index: int, passes: int) -> int:
    """Percent of a candidate's score given to agreeing with neighbours and
    the previous pass, in pass `index` of `passes`; the rest goes to the target."""
    ceiling = 100 - structure
    if passes == 1:
        return ceiling
    low = _FIRST_PASS_COHERENCE
    return low + (ceiling - low) * index // (passes - 1)


def _origins(extent: int, overlap: int, step: int) -> range:
    return range(0, max(extent - overlap, 1), step)


def estimate_blocks(rect: Rect, patch_size: int, passes: int) -> int:
    """How many blocks a run over `rect` scores at most: no block skipped."""
    total = 0
    for index in range(passes):
        _patch, overlap, step = pass_geometry(patch_size, index)
        total += len(_origins(rect.h, overlap, step)) * len(_origins(rect.w, overlap, step))
    return total


def has_style_patch(style_valid: np.ndarray, patch_size: int) -> bool:
    """Whether `style_valid` holds one fully valid `patch_size` square, the
    question `transfer` answers with `NoStylePatch`."""
    height, width = style_valid.shape
    if height < patch_size or width < patch_size:
        return False
    return bool((box_sum(style_valid, patch_size) == patch_size * patch_size).any())


def _moments(levels: np.ndarray) -> tuple[float, float]:
    """Mean and population deviation of integer `levels`, from exact integer
    sums, so neither depends on the order the pixels are added in."""
    histogram = np.bincount(levels.reshape(-1), minlength=256)
    values = np.arange(histogram.size, dtype=np.int64)
    count = int(histogram.sum())
    first = int((histogram * values).sum())
    second = int((histogram * values * values).sum())
    return first / count, math.sqrt((count * second - first * first) / (count * count))


def _luma_plane(rgb: np.ndarray) -> np.ndarray:
    """`luma_levels` of an `(h, w, 3)` plane as uint8, a band of rows at a
    time: its float working copy is 24 bytes a pixel."""
    out = np.empty(rgb.shape[:2], dtype=np.uint8)
    rows = max(1, _LUMA_BAND_PIXELS // max(rgb.shape[1], 1))
    for y in range(0, rgb.shape[0], rows):
        out[y : y + rows] = luma_levels(rgb[y : y + rows])
    return out


def _remap_lut(target_levels: np.ndarray, style_levels: np.ndarray) -> np.ndarray:
    """The 256-entry table moving the style's luma onto the target's mean and spread."""
    mean_t, dev_t = _moments(target_levels)
    mean_s, dev_s = _moments(style_levels)
    gain = dev_t / dev_s if dev_s else 0.0
    values = np.arange(256, dtype=np.float64)
    return np.clip(np.floor((values - mean_s) * gain + mean_t + 0.5), 0, 255).astype(np.uint8)


def _block_counts(mask: np.ndarray, patch: int, overlap: int, step: int) -> np.ndarray:
    """Set cells of `mask` in each block of a pass, blocks clipped to `mask`."""
    height, width = mask.shape
    integral = np.zeros((height + 1, width + 1), dtype=np.int64)
    np.cumsum(np.cumsum(mask, axis=0, dtype=np.int64), axis=1, out=integral[1:, 1:])
    y0 = np.arange(0, max(height - overlap, 1), step)
    x0 = np.arange(0, max(width - overlap, 1), step)
    y1 = np.minimum(y0 + patch, height)
    x1 = np.minimum(x0 + patch, width)
    return (
        integral[np.ix_(y1, x1)] - integral[np.ix_(y0, x1)]
        - integral[np.ix_(y1, x0)] + integral[np.ix_(y0, x0)]
    )


def _validate(target_scoring, writable, style_pixels, style_scoring, style_valid,
              patch_size, structure, passes, candidates) -> None:
    if target_scoring.ndim != 3 or target_scoring.shape[2] != 3 or target_scoring.dtype != np.uint8:
        raise ValueError(
            f"target_scoring must be (h, w, 3) uint8, got {target_scoring.shape} "
            f"{target_scoring.dtype}"
        )
    if writable.dtype != np.bool_ or writable.shape != target_scoring.shape[:2]:
        raise ValueError(f"writable must be a {target_scoring.shape[:2]} bool mask")
    if style_pixels.ndim != 3 or style_pixels.dtype != np.uint8:
        raise ValueError(
            f"style_pixels must be (hs, ws, C) uint8, got {style_pixels.shape} {style_pixels.dtype}"
        )
    shape = style_pixels.shape[:2]
    if style_scoring.shape != (*shape, 3) or style_scoring.dtype != np.uint8:
        raise ValueError(f"style_scoring must be {shape} x 3 uint8, got {style_scoring.shape}")
    if style_valid.dtype != np.bool_ or style_valid.shape != shape:
        raise ValueError(f"style_valid must be a {shape} bool mask")
    for name, value, (low, high) in (
        ("patch_size", patch_size, PATCH_SIZE_RANGE),
        ("structure", structure, STRUCTURE_RANGE),
        ("passes", passes, PASSES_RANGE),
    ):
        if not low <= value <= high:
            raise ValueError(f"{name} must be within {low}..{high}, got {value}")
    if candidates < 1:
        raise ValueError(f"candidates must be at least 1, got {candidates}")


def transfer(
    target_scoring: np.ndarray,
    writable: np.ndarray,
    style_pixels: np.ndarray,
    style_scoring: np.ndarray,
    style_valid: np.ndarray,
    *,
    patch_size: int = DEFAULT_PATCH_SIZE,
    structure: int = DEFAULT_STRUCTURE,
    passes: int = DEFAULT_PASSES,
    seed: int = DEFAULT_SEED,
    progress: Progress = NULL_PROGRESS,
    candidates: int = CANDIDATES,
) -> np.ndarray:
    """The quilt: `(h, w, C)` uint8, each `writable` pixel a copy of some
    valid `style_pixels` pixel and every other pixel 0.

    `target_scoring` is `(h, w, 3)` RGB. `style_pixels` `(hs, ws, C)` is what
    gets copied, `style_scoring` its `(hs, ws, 3)` RGB and `style_valid` the
    pixels a patch may contain. With nothing writable the result is all 0 and
    the style is not examined.

    Raises `NoStylePatch` when the style holds no fully valid patch of
    `patch_size`, or is smaller than one.
    """
    _validate(target_scoring, writable, style_pixels, style_scoring, style_valid,
              patch_size, structure, passes, candidates)
    height, width = writable.shape
    channels = style_pixels.shape[2]
    result = np.zeros((height, width, channels), dtype=np.uint8)
    rows = np.flatnonzero(writable.any(axis=1))
    if rows.size == 0:
        return result
    cols = np.flatnonzero(writable.any(axis=0))
    box = (slice(int(rows[0]), int(rows[-1]) + 1), slice(int(cols[0]), int(cols[-1]) + 1))
    writable = writable[box]
    bh, bw = writable.shape

    first = _Candidates(style_valid, patch_size)
    if first.count == 0:
        raise NoStylePatch("the style holds no fully visible patch of this size")

    t_luma = _luma_plane(target_scoring[box])
    s_raw = _luma_plane(style_scoring)
    # Flat, so a block's gather is one `take` per plane over shared offsets.
    s_luma = _remap_lut(t_luma[writable], s_raw[style_valid])[s_raw].ravel()
    s_rgb = np.ascontiguousarray(style_scoring).reshape(-1, 3)
    style_w = style_valid.shape[1]

    geometry = [pass_geometry(patch_size, index) for index in range(passes)]
    counts = [_block_counts(writable, *shape) for shape in geometry]
    total_blocks = sum(int(np.count_nonzero(count)) for count in counts)
    done_blocks = 0

    out = np.zeros((bh, bw, channels), dtype=np.uint8)
    out_rgb = np.zeros((bh, bw, 3), dtype=np.uint8)
    prev_rgb = None
    rng = np.random.default_rng(seed)

    for index, (patch, overlap, step) in enumerate(geometry):
        weight = coherence_weight(structure, index, passes)
        pool = first if index == 0 else _Candidates(style_valid, patch)
        placed = np.zeros((bh, bw), dtype=bool)
        chunk = max(1, CHUNK_ELEMENTS // (3 * patch * patch))
        for row, by in enumerate(_origins(bh, overlap, step)):
            for col, bx in enumerate(_origins(bw, overlap, step)):
                if not counts[index][row, col]:
                    continue
                check_cancelled()
                block = (slice(by, min(by + patch, bh)), slice(bx, min(bx + patch, bw)))
                wr = writable[block]
                was_placed = placed[block]
                picks = None
                if pool.count > candidates:
                    picks = rng.integers(0, pool.count, size=candidates)
                sy, sx = pool.positions(picks)
                best = _best(
                    sy * style_w + sx, style_w, chunk, weight, wr, was_placed,
                    t_luma[block], s_luma, s_rgb, out_rgb[block],
                    None if prev_rgb is None else prev_rgb[block],
                )
                top, left = int(sy[best]), int(sx[best])
                source = (slice(top, top + wr.shape[0]), slice(left, left + wr.shape[1]))
                cand_rgb = style_scoring[source]
                takes = wr & (
                    ~was_placed
                    | _seam_mask(
                        cand_rgb,
                        out_rgb[block],
                        was_placed,
                        overlap,
                        left_seam=bx > 0,
                        top_seam=by > 0,
                    )
                )
                out[block][takes] = style_pixels[source][takes]
                out_rgb[block][takes] = cand_rgb[takes]
                was_placed |= takes
                done_blocks += 1
                progress.report(done_blocks, total_blocks)
        prev_rgb = out_rgb.copy()

    result[box] = out
    return result


def _best(
    base, style_w, chunk, weight, wr, was_placed, t_luma, s_luma, s_rgb, out_rgb, prev_rgb
) -> int:
    """Index into `base` of the first lowest-scoring candidate for one block.

    `base` is each candidate's top-left as a flat style index, and `s_luma`
    and `s_rgb` the flattened style planes. They stay uint8; only each chunk's
    gather is widened."""
    wy, wx = np.nonzero(wr)
    py, px = np.nonzero(was_placed)
    cells = wy * style_w + wx
    placed_cells = py * style_w + px
    target = t_luma[wy, wx]
    placed_rgb = out_rgb[py, px].astype(np.int32)
    previous_rgb = None if prev_rgb is None else prev_rgb[wy, wx].astype(np.int32)
    best_score = None
    best = 0
    for start in range(0, base.size, chunk):
        at_cells = base[start : start + chunk, None] + cells
        diff = s_luma.take(at_cells).astype(np.int32) - target
        np.multiply(diff, diff, out=diff)
        corr = diff.sum(axis=1, dtype=np.int64)
        coherence = np.zeros(corr.shape, dtype=np.int64)
        if py.size:
            coherence += placed_ssd(base[start : start + chunk], placed_cells, placed_rgb, s_rgb)
        if previous_rgb is not None:
            diff = s_rgb.take(at_cells, axis=0).astype(np.int32) - previous_rgb
            np.multiply(diff, diff, out=diff)
            coherence += diff.sum(axis=(1, 2), dtype=np.int64) // 3
        scores = (100 - weight) * corr + weight * coherence
        at = int(np.argmin(scores))
        # Strict: an equal score in a later chunk is later in the list.
        if best_score is None or scores[at] < best_score:
            best_score = scores[at]
            best = start + at
    return best


def _seam_mask(
    cand_rgb, out_rgb, was_placed, overlap, *, left_seam: bool, top_seam: bool
) -> np.ndarray:
    """Which cells of a block lie on the candidate's side of its seams."""
    mask = np.ones(was_placed.shape, dtype=bool)
    if not (left_seam or top_seam):
        return mask
    diff = cand_rgb.astype(np.int64) - out_rgb
    cost = np.where(was_placed, (diff * diff).sum(axis=2), 0)
    if left_seam:
        path = _seam(cost[:, :overlap])
        mask[:, :overlap] &= np.arange(overlap)[None, :] >= path[:, None]
    if top_seam:
        path = _seam(cost[:overlap].T)
        mask[:overlap] &= np.arange(overlap)[:, None] >= path[None, :]
    return mask


__all__ = [
    "CANDIDATES",
    "CHUNK_ELEMENTS",
    "DEFAULT_PATCH_SIZE",
    "DEFAULT_PASSES",
    "DEFAULT_SEED",
    "DEFAULT_STRUCTURE",
    "PASSES_RANGE",
    "PATCH_SIZE_RANGE",
    "SEED_RANGE",
    "STRUCTURE_RANGE",
    "NoStylePatch",
    "coherence_weight",
    "estimate_blocks",
    "has_style_patch",
    "pass_geometry",
    "transfer",
]
