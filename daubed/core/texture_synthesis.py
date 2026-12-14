"""Texture synthesis by image quilting: grow a new texture from a sample.

Efros and Freeman's quilting (SIGGRAPH 2001) with no target. The output is
covered by a grid of overlapping square blocks in raster order; each block
takes the sample patch that best agrees with what its neighbours already
placed, and joins them along the cheapest seam through the overlap.

**Copying, never averaging.** Every value written is a sample pixel, so an
indexed caller copies indices (`style_pixels` one plane, scored on
`style_scoring`'s RGB) and the palette is untouched.

**Tileable per axis.** A wrapped axis spaces its blocks evenly round a ring,
so the last block of a row overlaps the first as well as the one before it
and is cut against both: the right edge then continues into the left. An
axis whose blocks would leave the last one nothing new to place is refused
(`layout_refused`), since that block would only overwrite placed cells.

**Every candidate is scored, in raster order.** The scan is exhaustive and
deterministic, with no randomised search; the seed only chooses among the
near-best when `variation` is above 0 (Smart Fill's rule: within that
percentage of the best score). At 0 the first lowest wins and the seed does
nothing. Scores are integer sums, so scoring in chunks changes nothing.

**Memory.** At the 256 square sample cap a patch size of 8 has 62,001
candidates: their positions are three int64 arrays (about 1.5 MB) built once,
and a block's kept scores one more int64 array. A chunk's gather is at most
`CHUNK_ELEMENTS` int32 values (256 KB) beside the int64 offsets that index
it, so scoring works in under 1 MB above those. The output planes are the
output's size in uint8.

**Cancellation is the caller's to catch.** `check_cancelled` runs once per
scoring chunk and `progress.report` once per block; nothing outside this
function's own arrays is written, so a `Cancelled` leaves nothing behind.
"""

from __future__ import annotations

import numpy as np

from daubed.core.progress import NULL_PROGRESS, Progress, check_cancelled
from daubed.core.quilting import Candidates, NoStylePatch, placed_ssd, seam_mask
from daubed.core.texture_transfer import SEED_RANGE, pass_geometry

SIZE_RANGE = (8, 1024)
DEFAULT_SIZE = 128

PATCH_SIZE_RANGE = (8, 64)
DEFAULT_PATCH_SIZE = 16

VARIATION_RANGE = (0, 100)
DEFAULT_VARIATION = 10

DEFAULT_SEED = 1

#: The largest sample side: 62,001 candidates at the smallest patch.
SAMPLE_MAX = 256

#: int32 values in a scoring chunk's widest gather, as `texture_transfer`'s.
CHUNK_ELEMENTS = 1 << 16

#: Seconds per block, per candidate, per patch cell. Measured at 2.6 to 3.9 ns
#: from 48 to 128 px samples at patch 8 to 32, with outliers of 5.5 (128 px,
#: patch 32) and 7 (32 px, a 0.3 s run). Erring high only leaves Preview off.
_SECONDS_PER_CELL = 3.5e-9


class LayoutRefused(ValueError):
    """A wrapped axis too short for its patch: some block would land wholly on
    cells already placed."""


def axis_origins(extent: int, patch: int, wrap: bool) -> list[int]:
    """Block origins along one axis. Unwrapped, every `step` from 0 with the
    last block clipped; wrapped, `ceil(extent / step)` origins spread evenly
    round the ring, so no overlap is narrower than the derived one."""
    _patch, overlap, step = pass_geometry(patch, 0)
    if not wrap:
        return list(range(0, max(extent - overlap, 1), step))
    count = -(-extent // step)
    return [i * extent // count for i in range(count)]


def layout_refused(extent: int, patch: int) -> bool:
    """Whether a wrapped axis of `extent` leaves some block with nothing to
    place: fewer than two blocks, or the second-last already reaching the end."""
    origins = axis_origins(extent, patch, True)
    return len(origins) < 2 or origins[-2] + patch >= extent


def estimate_blocks(height: int, width: int, patch: int, wrap_x: bool, wrap_y: bool) -> int:
    """How many blocks a run places."""
    return len(axis_origins(height, patch, wrap_y)) * len(axis_origins(width, patch, wrap_x))


def estimate_seconds(blocks: int, candidates: int, patch: int) -> float:
    """Roughly how long a run of `blocks` scoring `candidates` each takes."""
    return blocks * candidates * patch * patch * _SECONDS_PER_CELL


def _validate(
    style_pixels, style_scoring, style_valid, height, width, patch_size, variation, seed
) -> None:
    if style_pixels.ndim != 3 or style_pixels.dtype != np.uint8:
        raise ValueError(
            f"style_pixels must be (hs, ws, C) uint8, got {style_pixels.shape} {style_pixels.dtype}"
        )
    shape = style_pixels.shape[:2]
    if style_scoring.shape != (*shape, 3) or style_scoring.dtype != np.uint8:
        raise ValueError(f"style_scoring must be {shape} x 3 uint8, got {style_scoring.shape}")
    if style_valid.dtype != np.bool_ or style_valid.shape != shape:
        raise ValueError(f"style_valid must be a {shape} bool mask")
    if max(shape) > SAMPLE_MAX:
        raise ValueError(f"the sample must be at most {SAMPLE_MAX} square, got {shape}")
    for name, value, (low, high) in (
        ("height", height, SIZE_RANGE),
        ("width", width, SIZE_RANGE),
        ("patch_size", patch_size, PATCH_SIZE_RANGE),
        ("variation", variation, VARIATION_RANGE),
        ("seed", seed, SEED_RANGE),
    ):
        if not low <= value <= high:
            raise ValueError(f"{name} must be within {low}..{high}, got {value}")


def synthesise(
    style_pixels: np.ndarray,
    style_scoring: np.ndarray,
    style_valid: np.ndarray,
    height: int,
    width: int,
    *,
    patch_size: int = DEFAULT_PATCH_SIZE,
    variation: int = DEFAULT_VARIATION,
    seed: int = DEFAULT_SEED,
    wrap_x: bool = True,
    wrap_y: bool = True,
    progress: Progress = NULL_PROGRESS,
) -> np.ndarray:
    """A new `(height, width, C)` uint8 texture, each pixel a copy of some
    valid `style_pixels` pixel.

    `style_pixels` `(hs, ws, C)` is what gets copied, `style_scoring` its
    `(hs, ws, 3)` RGB and `style_valid` the pixels a patch may contain.

    Raises `NoStylePatch` when the sample holds no fully valid patch of
    `patch_size`, and `LayoutRefused` when a wrapped axis is too short for it.
    """
    _validate(style_pixels, style_scoring, style_valid, height, width, patch_size, variation, seed)
    for wrap, extent in ((wrap_y, height), (wrap_x, width)):
        if wrap and layout_refused(extent, patch_size):
            raise LayoutRefused(f"a wrapped extent of {extent} is too short for patch {patch_size}")
    pool = Candidates(style_valid, patch_size)
    if pool.count == 0:
        raise NoStylePatch("the sample holds no fully visible patch of this size")

    patch = patch_size
    style_w = style_valid.shape[1]
    sy, sx = pool.positions(None)
    base = sy * style_w + sx
    s_rgb = np.ascontiguousarray(style_scoring).reshape(-1, 3)
    chunk = max(1, CHUNK_ELEMENTS // (3 * patch * patch))
    rng = np.random.default_rng(seed) if variation else None

    rows_of = axis_origins(height, patch, wrap_y)
    cols_of = axis_origins(width, patch, wrap_x)
    total = len(rows_of) * len(cols_of)
    out = np.zeros((height, width, style_pixels.shape[2]), dtype=np.uint8)
    out_rgb = np.zeros((height, width, 3), dtype=np.uint8)
    placed = np.zeros((height, width), dtype=bool)
    done = 0
    for by in rows_of:
        ys = _cells(by, patch, height, wrap_y)
        for bx in cols_of:
            xs = _cells(bx, patch, width, wrap_x)
            at = np.ix_(ys, xs)
            was = placed[at]
            block_rgb = out_rgb[at]
            pick = _pick(base, style_w, chunk, was, block_rgb, s_rgb, variation, rng)
            top, left = int(sy[pick]), int(sx[pick])
            source = (slice(top, top + ys.size), slice(left, left + xs.size))
            cand_rgb = style_scoring[source]
            takes = ~was
            if was.any():
                takes |= seam_mask(cand_rgb, block_rgb, was)[0]
            block = out[at]
            block[takes] = style_pixels[source][takes]
            out[at] = block
            block_rgb[takes] = cand_rgb[takes]
            out_rgb[at] = block_rgb
            placed[at] = True
            done += 1
            progress.report(done, total)
    return out


def _cells(origin: int, patch: int, extent: int, wrap: bool) -> np.ndarray:
    """A block's output rows (or columns): modulo the extent when wrapped,
    clipped to it when not."""
    cells = np.arange(origin, origin + patch)
    return cells % extent if wrap else cells[cells < extent]


def _pick(base, style_w, chunk, was, block_rgb, s_rgb, variation, rng) -> int:
    """Index into `base` of the candidate a block takes: the first lowest
    score, or with `rng` a seeded one of those within `variation` percent."""
    py, px = np.nonzero(was)
    if py.size == 0:
        check_cancelled()
        # Nothing to agree with: every candidate ties at 0.
        return int(rng.integers(base.size)) if rng is not None else 0
    placed_cells = py * style_w + px
    placed_rgb = block_rgb[py, px].astype(np.int32)
    scores = np.empty(base.size, dtype=np.int64)
    for start in range(0, base.size, chunk):
        check_cancelled()
        scores[start : start + chunk] = placed_ssd(
            base[start : start + chunk], placed_cells, placed_rgb, s_rgb
        )
    if rng is None:
        return int(np.argmin(scores))
    best = int(scores.min())
    near = np.flatnonzero(scores <= best + best * variation // 100)
    return int(near[rng.integers(near.size)])


__all__ = [
    "CHUNK_ELEMENTS",
    "DEFAULT_PATCH_SIZE",
    "DEFAULT_SEED",
    "DEFAULT_SIZE",
    "DEFAULT_VARIATION",
    "PATCH_SIZE_RANGE",
    "SAMPLE_MAX",
    "SEED_RANGE",
    "SIZE_RANGE",
    "VARIATION_RANGE",
    "LayoutRefused",
    "NoStylePatch",
    "axis_origins",
    "estimate_blocks",
    "estimate_seconds",
    "layout_refused",
    "synthesise",
]
