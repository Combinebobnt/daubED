"""The windowed-kernel seam: neighbourhood pixel operations over `(h, w, C)`.

`ops/palette_space.py`'s `RgbTransform` is a per-pixel colour function with no
neighbourhood access: `(N, 3)` in, `(N, 3)` out, and a selection narrows it by
handing the transform only the selected pixels. A spatial effect (a blur, a
dilate) needs the opposite: it must read pixels *outside* a selection to
produce a correct edge, while writing only *inside* it. Slicing down to the
selected pixels before the kernel runs cannot express that, so this module is
a second, separate seam rather than an extension of the first one.

There are two kernel contracts here, and one argument separates them. A
`Kernel` is a pure function of one array to another of the *same* shape and
dtype. A `PlacedKernel` is handed that window plus its absolute rect in
document coordinates, which is the only way a kernel can answer a question
about *where* a pixel is (is this cell inside the canvas, what is this pixel's
dither phase) rather than only about what surrounds it. `apply_kernel` and
`tiled` both speak the placed contract; `unplaced` adapts a position-blind
`Kernel` to it, so a kernel that genuinely has no use for the rect stays
written as the simpler thing. A `SteppedKernel` is a placed kernel that can
also take `(window, rect, step)`, for a preview below 1:1: `window` is `rect`
sampled every `step`, and `rect` stays the unstepped document rect. Only a
radius-0 kernel can do that, since a halo in document pixels has no meaning on
a sampled window, and the seam passes `step` only above 1, so a kernel that
never promised it raises rather than ignoring it.

Either form is handed a window that already carries real neighbour data out to
`radius` pixels past whatever region is actually being written, so the kernel
itself never needs to special-case a true canvas edge. Where a kernel's own
neighbourhood access runs past the edge of the array it was actually given (as
it must for at least the outermost `radius` band `kernel_window` crops away, and
does for the whole array when a kernel is called directly with no seam at all),
it reads through `read_window` with its own chosen `EdgeBehaviour`, so that a
call to `tiled(unplaced(kernel), radius=..., edge=e)` stays bit-identical to
calling `kernel` directly only when `e` matches whatever the kernel already
uses internally. `separable` documents the edge behaviour it commits to for
exactly this reason.

Edge handling is computed from absolute array coordinates via index
remapping (clamp, modulo, reflect), never by padding whatever sub-array
happens to be in hand: padding a window that does not already span the whole
array would wrap or reflect against that window's own accidental boundary
instead of the array's real one, which is a different, wrong answer that
happens to look identical on a window drawn from the array's centre. Index
remapping gives the same answer for any window covering the same
coordinates, which is exactly what makes a tiled read reproduce an untiled
one.

Tiles run on a `ThreadPoolExecutor` by default. numpy releases the GIL for the
array work a tile does, so the wall clock win is real rather than notional: a
radius-8 Gaussian blur measured 3.44x at 5000x5000 and 3.27x at 2048x2048,
bit-identical to the serial output at every worker count. That depends on
each worker's working set fitting in cache: a four-plane `separable` kernel
(Sharpen, premultiplied Blur) walking whole tiles ran no faster at 8 workers
than at 1 on a CPU with 32 MB of L3, and scaled again once `separable` walked
each tile in row strips (Sharpen, 2048 square at radius 24: 1288 ms at 8
workers before, 332 ms after, against 1190 ms serial). The win is a
large-truecolour-canvas one only, and at 128x128 there is none to have (5 ms
either way), which is why a single tile skips the pool and runs inline instead
of paying about 0.1 ms to construct one.
"""

from __future__ import annotations

import os
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from typing import Callable, Sequence

import numpy as np

from daubed import perf_trace
from daubed.core.edges import EdgeBehaviour, remap_axis
from daubed.core.geometry import Rect, align_to_grid, stride
from daubed.core.history import commands
from daubed.core.progress import (
    NULL_PROGRESS,
    CancelToken,
    Progress,
    check_cancelled,
    current_cancel_token,
)
from daubed.core.stamp import blend_through

#: `(h, w, C)` in, `(h, w, C)` out, same dtype. Neither dimension nor the
#: dtype may change: whichever contract a kernel is written against, both
#: seams treat a mismatch as a kernel bug and raise rather than silently
#: reshaping or casting.
Kernel = Callable[[np.ndarray], np.ndarray]

#: `(window, rect)` in, same-shape same-dtype array out. `rect` is the
#: window's absolute position in document coordinates, which is what a kernel
#: needs to answer "is this cell inside the canvas" or "what is this pixel's
#: dither phase": neither is derivable from the array alone, and both are
#: wrong in a way that looks like a rendering defect when a tile guesses.
PlacedKernel = Callable[[np.ndarray, Rect], np.ndarray]

#: A `PlacedKernel` that also takes `(window, rect, step)`, for a preview below
#: 1:1: `window` is `rect` sampled every `step` and `rect` stays unstepped.
SteppedKernel = Callable[[np.ndarray, Rect, int], np.ndarray]


def unplaced(kernel: Kernel) -> PlacedKernel:
    """Adapt a position-blind `Kernel` to the placed contract.

    The rect is discarded, which is the whole point: a kernel whose output
    depends only on its window keeps saying so in its own signature instead of
    accepting a coordinate it would then have to be trusted to ignore.
    """

    def _placed(array: np.ndarray, rect: Rect) -> np.ndarray:
        return kernel(array)

    return _placed


# Scaling here is bandwidth-bound rather than core-bound: the float64
# intermediate is about 2.4 MB per 256x256 tile, so measured speedup peaks
# somewhere between 4 and 8 workers and then falls away again. On a 32-core
# machine one worker per core was the *slowest* setting tried, at a little
# over 1x, where 8 is worth 3.4x. Pinned to one 32 MB-L3 core cluster, 8 workers
# lost to 1 on four-plane kernels until `separable` moved to row strips.
_MAX_WORKERS = 8


# Bytes per float64 strip in `separable`, read at call time. 128 rows of a radius-24
# RGBA tile: the fastest budget at 8 workers on a 32 MB L3, and no slower serially.
_STRIP_BYTES = 128 * 304 * 4 * 8


def _strips(rows: int, row_bytes: int) -> list[tuple[int, int]]:
    """`[start, stop)` row ranges of about `_STRIP_BYTES` each, for `separable`."""
    step = max(1, _STRIP_BYTES // row_bytes)
    return [(start, min(start + step, rows)) for start in range(0, rows, step)]


def _default_workers() -> int:
    """The worker count `tiled` uses when its caller names none.

    A cap rather than a literal: every figure behind `_MAX_WORKERS` comes from
    one 32-core machine, and a bare 8 would oversubscribe a two-core laptop for
    no gain.
    """
    # Same affinity read as render/band_pool.py's `workers`, against its own cap.
    try:
        available = len(os.sched_getaffinity(0))  # respects cgroup / taskset
    except AttributeError:  # not Linux
        available = os.cpu_count() or 1
    return max(1, min(_MAX_WORKERS, available))


def read_window(array: np.ndarray, rect: Rect, edge: EdgeBehaviour) -> np.ndarray:
    """The `(rect.h, rect.w, C)` window of `array` at `rect`, in `array`'s own
    coordinates, extending past `array`'s bounds per `edge`.

    `rect` may lie partly or wholly outside `array`; every in-bounds cell is a
    real read, never a copy of a padded sub-array. The sanctioned way for a
    `Kernel` to read its own neighbourhood past whatever array it was handed,
    so that `apply_kernel`, `tiled` and a kernel's own internal edge handling
    all answer the same question the same way.
    """
    height, width = array.shape[0], array.shape[1]
    rows = np.arange(rect.y, rect.y + rect.h)
    cols = np.arange(rect.x, rect.x + rect.w)

    row_idx, valid_rows = remap_axis(rows, height, edge)
    col_idx, valid_cols = remap_axis(cols, width, edge)
    window = array[np.ix_(row_idx, col_idx)]
    if valid_rows is not None:
        if not valid_rows.all():
            window[~valid_rows, :, ...] = 0
        if not valid_cols.all():
            window[:, ~valid_cols, ...] = 0
    return window


def _check_kernel_output(window: np.ndarray, result: np.ndarray) -> None:
    if result.shape != window.shape:
        raise ValueError(
            f"a Kernel must return the same shape it was given: got "
            f"{window.shape} in, {result.shape} out"
        )
    if result.dtype != window.dtype:
        raise ValueError(
            f"a Kernel must return the same dtype it was given: got "
            f"{window.dtype} in, {result.dtype} out"
        )


def write_rect_for(doc_rect: Rect, selection) -> Rect:
    """Where a kernel may write: the document, or the selection's bounds on it."""
    return doc_rect if selection is None else selection.bounds.intersect(doc_rect)


def kernel_window(
    channels: np.ndarray,
    kernel: PlacedKernel,
    *,
    radius: int,
    edge: EdgeBehaviour,
    doc_rect: Rect,
    selection,
    rect: Rect,
    step: int = 1,
) -> np.ndarray:
    """The final `(rect.h, rect.w, C)` values of `channels` over `rect` with
    `kernel` applied, after selection masking, without writing anything.

    `rect` is in document coordinates and lies within `doc_rect`. Only its
    overlap with the write region (the document, or the selection's bounds on
    it) runs the kernel: that overlap is read grown by `radius` through
    `read_window`, handed to `kernel` with its absolute rect, cropped back and
    masked down to the selection by `masked_candidate`, which blends through a
    feathered selection's coverage. Everywhere else in `rect` answers with the
    original pixels. The result is always a fresh array, never a view into
    `channels`.

    This is the one computation both `apply_kernel` and `kernel_preview`
    make, so a commit and a preview of it cannot disagree about geometry or
    masking. Any `rect` gives the same pixels as the matching crop of a call
    over the whole write region, for the reason `read_window` gives: edges are
    answered from absolute coordinates, so the window's own boundary never
    leaks into the result. That holds for a kernel whose reach is at most
    `radius` and whose output depends on position only through its placed
    rect, which is the contract `tiled` already asks for.

    Above `step` 1, `kernel` is a `SteppedKernel` and the result is the same
    bytes as the call at step 1 sampled `[::step, ::step]`, so a `(ceil(rect.h
    / step), ceil(rect.w / step), C)` array, without rendering the pixels in
    between. `rect` is sampled from its own corner, so a write region starting
    off that grid starts at its next sample, and one lying wholly between
    samples gives the sampled original. A `radius` raises `ValueError`.
    """
    if step > 1 and radius:
        raise ValueError("a stepped kernel reads no neighbours, so its radius must be 0")
    final = np.array(channels[rect.y : rect.bottom : step, rect.x : rect.right : step])
    region = align_to_grid(rect.intersect(write_rect_for(doc_rect, selection)), rect, step)
    if region.is_empty:
        return final

    halo = radius
    read_rect = region.expanded(halo)
    if step == 1:
        window = read_window(channels, read_rect, edge)
        result = kernel(window, read_rect)
    else:
        window = stride(channels[region.slices()], step)
        result = kernel(window, region, step)
    _check_kernel_output(window, result)

    high, wide = window.shape[0] - 2 * halo, window.shape[1] - 2 * halo
    candidate = result[Rect(halo, halo, wide, high).slices()]
    original = stride(channels[region.slices()], step)
    candidate = masked_candidate(original, candidate, selection, region, step)
    offset = Rect((region.x - rect.x) // step, (region.y - rect.y) // step, wide, high)
    final[offset.slices()] = candidate
    return final


def masked_candidate(
    original: np.ndarray, candidate: np.ndarray, selection, region: Rect, step: int = 1
):
    """`candidate` narrowed to `selection` over `region`, against `original`.

    A feathered selection blends through its coverage (`core/stamp.py`'s
    `blend_through`). A hard one keeps the boolean `np.where`, so its result
    stays bit-exact and an indexed `(h, w)` or `(h, w, 1)` array never reaches
    the RGBA-only blend: a palette document cannot carry coverage at all.

    Above `step` 1, `original` and `candidate` are `region` sampled every
    `step`, and `region` itself stays unstepped.
    """
    if selection is None:
        return candidate
    if selection.coverage is not None:
        return blend_through(original, candidate, selection.coverage_window(region, step=step))
    # None from `window` means the region lies wholly inside a rectangle.
    mask = selection.window(region, step=step)
    if mask is None:
        return candidate
    keep = mask if original.ndim == 2 else mask[:, :, None]
    return np.where(keep, candidate, original)


def kernel_preview(
    document,
    kernel: PlacedKernel,
    *,
    radius: int,
    edge: EdgeBehaviour,
):
    """A `render(rect)` for a `WindowPreview` of `apply_kernel` with the same
    arguments: the active layer's final pixels over `rect`, `(h, w, 4)` on
    truecolour or `(h, w)` indices on indexed.

    The layer, document rect and selection are captured here, once. A preview
    lives only while a modal dialog is open, when none of them can change.

    `render` also takes `step=`, for `kernel_window`, but only an operation
    setting `pointwise_window` is ever handed one above 1.
    """
    pixels = document.layers[document.active_index].pixels
    channels = pixels if pixels.ndim == 3 else pixels[:, :, None]
    doc_rect = document.rect
    selection = document.selection

    def render(rect: Rect, step: int = 1) -> np.ndarray:
        final = kernel_window(
            channels,
            kernel,
            radius=radius,
            edge=edge,
            doc_rect=doc_rect,
            selection=selection,
            rect=rect,
            step=step,
        )
        return final if pixels.ndim == 3 else final[:, :, 0]

    return render


class CommitProgress:
    """Reserve a final step so the post-mask checkpoint reaches a new percentage."""

    def __init__(self, progress: Progress) -> None:
        self._progress = progress
        self._total = 1

    def report(self, done: int, total: int, note: str = "") -> None:
        self._total = total + 1
        self._progress.report(done, self._total, note)

    def before_write(self) -> None:
        self._progress.report(self._total, self._total, "Preparing edit")


def apply_kernel(
    document,
    kernel: PlacedKernel,
    *,
    radius: int,
    edge: EdgeBehaviour,
    description: str,
    before_write: Callable[[], None] | None = None,
) -> bool:
    """Run `kernel` over the active layer and record the edit. Returns
    whether anything changed, mirroring `apply_rgb_transform`'s contract.

    With no selection, the whole document is both the read window and the
    write region. With a selection, the read window is the selection's
    bounds grown by `radius` on every side, so the kernel sees real
    neighbour pixels outside the selection, while the write is masked down
    to the selection itself: a blur just inside a selection edge reads the
    same neighbours an unselected blur of that region would, and only the
    selected pixels actually change.

    The kernel is handed that read window's own rect, in document coordinates,
    so a placed kernel can tell where on the canvas the window sits. Wrap a
    position-blind kernel in `unplaced` to call this with one.

    The values come from `kernel_window` over the whole write region, the
    same function `kernel_preview` answers from; this adds only the no-op
    check and the recorded write. An optional `before_write` checkpoint
    runs on the caller after selection masking but before snapshot or write.
    """
    index = document.active_index
    layer = document.layers[index]
    pixels = layer.pixels
    channels = pixels if pixels.ndim == 3 else pixels[:, :, None]

    doc_rect = document.rect
    selection = document.selection
    write_rect = write_rect_for(doc_rect, selection)
    if write_rect.is_empty:
        return False

    new_values = kernel_window(
        channels,
        kernel,
        radius=radius,
        edge=edge,
        doc_rect=doc_rect,
        selection=selection,
        rect=write_rect,
    )
    if before_write is not None:
        before_write()
    original = channels[write_rect.slices()]
    if np.array_equal(new_values, original):
        return False

    before = layer.clone_content()
    check_cancelled()
    channels[write_rect.slices()] = new_values
    # touch() before record_snapshot, which itself does not touch: the
    # compositor's ordering rule (touch, then let the caller invalidate).
    layer.touch()
    commands.record_snapshot(document, before, index, description=description)
    return True


def tiled(
    kernel: PlacedKernel,
    *,
    radius: int,
    edge: EdgeBehaviour,
    tile: int = 256,
    workers: int | None = None,
    progress: Progress | None = None,
) -> PlacedKernel:
    """Wrap `kernel` to run tile-by-tile, each tile padded with a `radius`
    halo read through `read_window` at `edge`, across a pool of `workers`.

    Returns a `PlacedKernel` with the same `(h, w, C)` in, `(h, w, C)` out
    contract, so it can replace `kernel` at any call site, including inside
    `apply_kernel`. Bit-identical to calling `kernel` directly on the same
    array, provided `kernel`'s own neighbourhood reach does not exceed
    `radius` and its own internal edge handling (if its reach runs past the
    array it was given at all, which happens for at least the outermost tile)
    agrees with `edge`.

    The `rect` the wrapped kernel is called with is required rather than
    defaulted to the array's own origin, and each tile is handed its own
    absolute rect derived from it. A default would read as "this array starts
    at the document's origin", which is true of a test calling the wrapped
    kernel on a standalone array and false of every tile inside a real
    document, where guessing shows up only once it renders as a seam.

    `workers` of `None` means `_default_workers()`, resolved when the wrapped
    kernel is *called* rather than when `tiled` builds it, so a caller that
    never names a count can still be compared against itself at another one.
    A single tile, or a single worker, runs inline: the pool costs about
    0.1 ms and buys nothing there.

    **Each tile checks the caller's cancel token before it starts**
    (`core/progress.py`'s `cancel_scope`), so a stale preview stops between
    tiles and raises `Cancelled`. On the pool the tiles already running
    finish first, so the latency is up to one tile per worker.

    With `progress`, report 0 before work and then once per completed tile,
    on the calling thread. Keep at most one outstanding job per worker and
    stop and join the workers before propagating cancellation or an error.
    A final report can still cancel: the caller has not written any pixels.

    **A `step` above 1 needs a `kernel` taking `(window, rect, step)`**, and
    tiles are then counted in samples: each one's rect covers `tile * step`
    document pixels, so the last can run up to `step - 1` past `rect`, which a
    sampled read never reaches. The stepped path still comes through here for
    that cancel check, since a step-2 render of a large image is millions of
    pixels with no other point to stop at. Only radius 0 gets here with a step,
    because `kernel_window` refuses the rest.
    """

    def _tiled_kernel(array: np.ndarray, rect: Rect, step: int = 1) -> np.ndarray:
        height, width = array.shape[0], array.shape[1]
        result = np.empty_like(array)
        # Read here, on the caller's thread: a pool worker would see no token.
        token = current_cancel_token()
        stop = CancelToken() if progress is not None else None

        def _run_tile(tile_rect: Rect) -> None:
            if token is not None:
                token.check()
            if stop is not None:
                stop.check()
            read_rect = tile_rect.expanded(radius)
            window = read_window(array, read_rect, edge)
            # The window's absolute rect, which composes both halos: the tile's
            # offset within `rect`'s own already-expanded window, then this
            # tile's own halo, so it describes the window actually handed over
            # (at a step, the document pixels that window samples).
            placed_rect = Rect(
                rect.x + tile_rect.x * step,
                rect.y + tile_rect.y * step,
                tile_rect.w * step,
                tile_rect.h * step,
            ).expanded(radius)
            out = kernel(window, placed_rect) if step == 1 else kernel(window, placed_rect, step)
            _check_kernel_output(window, out)
            inset = Rect(radius, radius, tile_rect.w, tile_rect.h)
            result[tile_rect.slices()] = out[inset.slices()]

        rects = [
            Rect(x0, y0, min(tile, width - x0), min(tile, height - y0))
            for y0 in range(0, height, tile)
            for x0 in range(0, width, tile)
        ]
        resolved = _default_workers() if workers is None else workers
        total = len(rects)

        def report(done: int) -> None:
            progress.report(done, total)
            if token is not None:
                token.check()

        if progress is not None:
            report(0)
        inline = len(rects) <= 1 or resolved == 1
        # `timer` is None unless recording: the timed path is chosen here, once per run.
        with perf_trace.pool_timer("kernel", 1 if inline else resolved) as timer:
            if timer is not None and progress is not None:
                report = timer.on_done(report)
            if inline:
                run_tile = _run_tile if timer is None else timer.wrap(_run_tile)
                for done, tile_rect in enumerate(rects, 1):
                    run_tile(tile_rect)
                    if progress is not None:
                        report(done)
                return result

            # No locking needed: `result` is one pre-allocated array and every tile
            # writes a disjoint slice of it, while `read_window` always hands back a
            # copy (`np.ix_` fancy indexing copies), so no tile aliases the source.
            with ThreadPoolExecutor(max_workers=resolved) as pool:
                if progress is None:
                    run_tile = _run_tile if timer is None else timer.wrap(_run_tile)
                    for _ in pool.map(run_tile, rects):
                        pass
                else:
                    # One tile per worker is submitted at a time, so each one's wait
                    # is counted from its own submit.
                    submit = pool.submit if timer is None else timer.submitter(pool)
                    remaining = iter(rects)
                    pending = set()
                    done = 0
                    try:
                        for tile_rect in rects[:resolved]:
                            pending.add(submit(_run_tile, next(remaining)))
                        while pending:
                            finished, pending = wait(pending, return_when=FIRST_COMPLETED)
                            for future in finished:
                                future.result()
                                done += 1
                                report(done)
                            for _ in finished:
                                tile_rect = next(remaining, None)
                                if tile_rect is not None:
                                    pending.add(submit(_run_tile, tile_rect))
                    except BaseException:
                        stop.cancel()
                        for future in pending:
                            future.cancel()
                        raise
        return result

    return _tiled_kernel


def separable(
    weights_1d: Sequence[float],
    *,
    round_output: bool = True,
    progress: Progress = NULL_PROGRESS,
) -> Kernel:
    """A two-pass horizontal-then-vertical convolution from one 1-D kernel.

    `weights_1d` must have odd length, centred on offset zero. Reads past an
    array's own edge clamp to the nearest edge pixel:
    `tiled(unplaced(separable(w)), radius=len(w) // 2,
    edge=EdgeBehaviour.CLAMP)` is what stays bit-identical to calling this
    directly, since that is the edge behaviour built in here.

    Accumulates in float64 and, by default, rounds half away from zero and
    clips back into the input dtype's range, matching the half-up rounding
    the rest of this program already pins for pixel maths
    (`ops/brightness_contrast.py`'s `adjust`).

    **Each pass runs in row strips**: it pads its input once along the axis
    (edge padding, the same values a clamped read gives) and walks the output
    in strips of about `_STRIP_BYTES`, adding the taps as slices of the padded
    array, first tap into the output and the rest through one reused scratch
    strip. Per element that is the same multiplies and adds in the same order
    as a whole-array tap loop, so the output is byte-identical; only the
    working set shrinks. Whole-array taps keep a four-plane tile's source,
    accumulator and scratch hot together, about 9 MB per worker at radius 24;
    pinned to a core cluster with 32 MB of L3, 8 such workers ran no faster
    than one thread, and strips restored the scaling (consistent with, not
    proof of, cache overflow). They are also 3-4x faster on one thread over a
    large untiled window. Pass 1's result is released once padded, so the peak
    is the padded array, the output and one strip.

    **`round_output=False` hands the float64 accumulator back intact, and is
    for a caller that has more arithmetic to do before it has a pixel.** The
    rounding above is right for a convolution whose result *is* the output
    byte and wrong for one feeding a divide: an alpha-weighted blur finishes
    with `255 * conv_premultiplied / conv_alpha`, and where a neighbourhood
    is mostly transparent that denominator is tiny, so at `conv_alpha == 3` a
    half-unit rounding error in the numerator becomes a 42-level error in the
    blurred colour, which an amount factor then multiplies again. Defaulting
    to `True` keeps every existing caller bit-for-bit unchanged; all of them
    pass uint8 and want exactly the old behaviour.

    **`progress` hears one report per tap per strip**, `done` running
    `1..total` with `total = len(weights_1d) * (strips in pass 1 + strips in
    pass 2)` fixed before the first, so a window of one strip a pass hears
    `2 * len(weights_1d)`. A `Cancelled` it raises unwinds out of the call.
    The arithmetic is the same with or without anyone listening. It is for an
    untiled caller over a large window, as Feather Selection's is; a tiled
    caller already checks for a cancel between tiles. An empty input returns
    before any report.
    """
    weights = np.asarray(weights_1d, dtype=np.float64)
    if weights.ndim != 1 or weights.size == 0:
        raise ValueError("weights_1d must be a non-empty 1-D sequence")
    if weights.size % 2 == 0:
        raise ValueError("weights_1d must have odd length, centred on offset zero")
    half = weights.size // 2

    def _pad(array: np.ndarray, axis: int) -> np.ndarray:
        # Edge padding gives the same values a clamped read past the edge would.
        widths = [(0, 0)] * array.ndim
        widths[axis] = (half, half)
        return np.pad(array, widths, mode="edge")

    def _accumulate(
        padded: np.ndarray, axis: int, shape: tuple, strips: list, done: int, total: int
    ) -> np.ndarray:
        size = shape[axis]
        out = np.empty(shape, dtype=np.float64)
        scratch = np.empty((strips[0][1] - strips[0][0],) + shape[1:], dtype=np.float64)
        for start, stop in strips:
            acc = out[start:stop]
            part = scratch[: stop - start]
            for k, weight in enumerate(weights):
                if axis == 1:
                    source = padded[start:stop, k : k + size]
                else:
                    source = padded[start + k : stop + k]
                # The explicit dtype keeps a float32 input on a float64 loop under NumPy 1.x.
                if k == 0:
                    np.multiply(source, weight, out=acc, dtype=np.float64)
                else:
                    np.multiply(source, weight, out=part, dtype=np.float64)
                    acc += part
                done += 1
                progress.report(done, total)
        return out

    def _strip_convolve(array: np.ndarray) -> np.ndarray:
        rows, width = array.shape[0], array.shape[1]
        trailing = int(np.prod(array.shape[2:], dtype=np.int64))
        # Both strip lists come first so `total` is known before the first report.
        strips1 = _strips(rows, (width + 2 * half) * trailing * 8)
        strips2 = _strips(rows, width * trailing * 8)
        taps = weights.size
        total = taps * (len(strips1) + len(strips2))
        padded = _pad(array, 1)
        pass1 = _accumulate(padded, 1, array.shape, strips1, 0, total)
        del padded
        padded = _pad(pass1, 0)
        del pass1  # pass 2 reads only the padded copy, so free this before its output allocates
        return _accumulate(padded, 0, array.shape, strips2, taps * len(strips1), total)

    def _kernel(array: np.ndarray) -> np.ndarray:
        dtype = array.dtype
        if array.size == 0:
            return array.copy()
        pass2 = _strip_convolve(array)
        if not round_output:
            return pass2.astype(dtype, copy=False)
        rounded = np.floor(pass2 + 0.5)
        if np.issubdtype(dtype, np.integer):
            info = np.iinfo(dtype)
            rounded = np.clip(rounded, info.min, info.max)
        return rounded.astype(dtype)

    return _kernel


__all__ = [
    "CommitProgress",
    "EdgeBehaviour",
    "Kernel",
    "PlacedKernel",
    "SteppedKernel",
    "apply_kernel",
    "kernel_preview",
    "kernel_window",
    "masked_candidate",
    "read_window",
    "separable",
    "tiled",
    "unplaced",
]
