"""Error-diffusion dithering (Floyd-Steinberg, Atkinson) onto a set of colours.

A pure scan with no palette-remap knowledge: it takes the codes each pixel
wants, which pixels are barriers, and a quantizer. Indexed remapping returns
the position in its candidate colours. RGBA dithering instead accepts the
quantized codes directly, including independent one-channel passes for luma
and alpha. Nothing here knows what a carrier or a stable index is.

**Barriers neither receive nor send error.** A barrier pixel keeps whatever
the caller gives it, error aimed at it is dropped, and it passes none on.
Diffusing error into a transparent hole, or off a colour that did not change,
would bleed colour across a sprite's edge in an order that depends on the
scan.

**Integer fixed-point accumulation, so the order contributions arrive in
cannot change the answer.** Error is held in units of `1 / (denominator *
100)`: each contribution is `error * numerator * amount`, which is exact, and
integer addition does not depend on order. With floats, two contributions
summed in the other order can land a rounding on the other side of .5. The
wanted colour rounds half up, `(acc + scale // 2) // scale`, and is clamped to
0..255 *before* the error is taken, so error cannot run away along a
saturated edge. Error stays within 255 per channel, and at most six
contributions of `255 * 7 * 100` stay far inside int32.

**A wavefront, not a raster scan, and exact against one.** Every tap of both
kernels lands on a pixel further along the line `t = x + skew * y`, so all the
pixels on one such line are independent and one numpy step handles them
together: `width + skew * (height - 1)` steps rather than one per pixel. A
serial left-to-right, top-to-bottom scan gives byte-identical output, which
the tests hold it to. `skew` is derived from the kernel and checked, so a
kernel reaching further left on a lower row fails loudly instead of silently
reading error that has not arrived yet. Serpentine scanning would break that
ordering, so the scan is plain left to right.

**The nearest colour is exact and takes the first minimum.** Distance is
`|P|^2 - 2 c.P`, which differs from the squared Euclidean distance by `|c|^2`
per pixel and so has the same minimum; every product and partial sum is an
integer below 2**24, so float32 holds it exactly, and `argmin` takes the first
of any tie, the same tie-break `Palette.nearest_indices` gives.

**Cost, measured on a 256-colour palette** (direction only, on a development
machine): about 0.01 s at 128x128, 0.25 s at 1024x1024 and 3.4 s at
4096x4096 for Floyd-Steinberg, Atkinson about a fifth slower. Peak working
memory at 4096x4096 is dominated by the int32 error buffer (200 MB); the int16
position array adds 34 MB.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from daubed.core.progress import NULL_PROGRESS, Progress, check_cancelled


@dataclass(frozen=True)
class Kernel:
    """An error-diffusion kernel: taps as `(dy, dx, numerator)` over one
    `denominator`, all pointing right or down from the pixel that sends."""

    name: str
    denominator: int
    taps: tuple[tuple[int, int, int], ...]


FLOYD_STEINBERG = Kernel(
    "floyd-steinberg", 16, ((0, 1, 7), (1, -1, 3), (1, 0, 5), (1, 1, 1))
)
#: By design Atkinson passes on only 6/8 of the error, which is what keeps its
#: contrast up on a small palette.
ATKINSON = Kernel(
    "atkinson",
    8,
    ((0, 1, 1), (0, 2, 1), (1, -1, 1), (1, 0, 1), (1, 1, 1), (2, 0, 1)),
)
KERNELS = {kernel.name: kernel for kernel in (FLOYD_STEINBERG, ATKINSON)}


def skew_for(kernel: Kernel) -> int:
    """The smallest `skew` for which every tap lands on a later wavefront line.

    A tap `(dy, dx)` moves `t = x + skew * y` on by `dx + skew * dy`, which has
    to be positive for the receiver to be processed after its sender. On a
    lower row that is bounded by the tap reaching furthest left, so the answer
    comes from there; a same-row tap must point right.
    """
    skew = 1
    for dy, dx, _numerator in kernel.taps:
        if dy < 0 or (dy == 0 and dx <= 0):
            raise ValueError(f"{kernel.name}: tap ({dy}, {dx}) points backwards")
        if dy > 0:
            skew = max(skew, -dx // dy + 1)
    for dy, dx, _numerator in kernel.taps:
        assert dx + skew * dy > 0, (kernel.name, dy, dx, skew)
    return skew


def step_count(height: int, width: int, kernel: Kernel) -> int:
    """How many wavefront steps `diffuse` takes, and so reports, for an image
    of this size."""
    if height <= 0 or width <= 0:
        return 0
    return width + skew_for(kernel) * (height - 1)


def diffuse(
    rgb: np.ndarray,
    fixed: np.ndarray,
    candidates_rgb: np.ndarray,
    kernel: Kernel,
    amount: int,
    *,
    progress: Progress = NULL_PROGRESS,
    progress_offset: int = 0,
    progress_total: int | None = None,
) -> np.ndarray:
    """Dither `rgb` onto `candidates_rgb` by `kernel`, `amount` percent of the
    error passed on.

    `rgb` is `(H, W, 3)` uint8, the colour each pixel wants. `fixed` is
    `(H, W)` bool, the barriers. `candidates_rgb` is `(C, 3)`, the colours a
    pixel may land on, in the order ties resolve. Returns `(H, W)` int16: the
    position in `candidates_rgb` each pixel lands on, and -1 on every barrier.
    int16 rather than intp because a palette has at most 256 entries, and the
    position array is a quarter of the size at int16.

    Reports `progress_offset + step` of `progress_total` after every step, so
    a caller diffusing several layers can report them as one run. Raises
    `Cancelled` from the reporter untouched.
    """
    height, width = rgb.shape[:2]
    if fixed.shape != (height, width):
        raise ValueError(f"fixed is {fixed.shape}, the image is {(height, width)}")
    palette_rgb = np.asarray(candidates_rgb, dtype=np.int32).reshape(-1, 3)
    if not len(palette_rgb):
        raise ValueError("no colour to diffuse onto")
    if len(palette_rgb) > np.iinfo(np.int16).max + 1:
        raise ValueError(f"{len(palette_rgb)} colours cannot be numbered in int16")
    if not 0 <= amount <= 100:
        raise ValueError(f"amount must be 0..100, got {amount}")
    out = np.full((height, width), -1, dtype=np.int16)
    steps = step_count(height, width, kernel)
    if not steps:
        return out
    weighted = _palette_weights(palette_rgb)

    def quantize(rows: np.ndarray, cols: np.ndarray, wanted: np.ndarray) -> np.ndarray:
        chosen = _palette_distances(wanted, weighted).argmin(axis=1)
        out[rows, cols] = chosen
        return palette_rgb[chosen]

    _scan(
        np.asarray(rgb).reshape(height, width, 3), np.asarray(fixed, dtype=bool),
        kernel, amount, quantize, progress=progress, progress_offset=progress_offset,
        progress_total=progress_total,
    )
    return out


def _palette_weights(palette_rgb: np.ndarray) -> np.ndarray:
    weighted = np.empty((4, len(palette_rgb)), dtype=np.float32)
    weighted[:3] = -2 * palette_rgb.T
    weighted[3] = (palette_rgb.astype(np.int64) ** 2).sum(axis=1)
    return weighted


def _palette_distances(wanted: np.ndarray, weighted: np.ndarray) -> np.ndarray:
    """Squared distance less the (per-pixel constant) wanted squared norm."""
    # `|P|^2 - 2 c.P` as one product `[c, 1] @ [-2P, |P|^2]`. A broadcast
    # subtraction measured ten times slower. Float32 holds the integers exactly.
    lifted = np.ones((len(wanted), 4), dtype=np.float32)
    lifted[:, :3] = wanted
    return lifted @ weighted


def _scan(
    source: np.ndarray,
    barrier: np.ndarray,
    kernel: Kernel,
    amount: int,
    quantize: Callable[[np.ndarray, np.ndarray, np.ndarray], np.ndarray],
    *,
    progress: Progress,
    progress_offset: int = 0,
    progress_total: int | None = None,
    poll_preview: bool = False,
) -> None:
    """Pass a wavefront's active coordinates and clamped codes to its quantizer.

    The adapter stores its output and returns the landed codes, which are the
    only thing the scan needs from it to propagate error.
    """
    height, width, channels = source.shape
    steps = step_count(height, width, kernel)
    if not steps:
        return
    total = progress_total if progress_total is not None else progress_offset + steps
    skew = skew_for(kernel)
    scale = kernel.denominator * 100
    half = scale // 2
    reach = max(abs(dx) for _dy, dx, _n in kernel.taps)
    below = max(dy for dy, _dx, _n in kernel.taps)
    # Padded so no tap needs a bounds check. Error landing in the padding or on
    # a barrier is never read, since a barrier is skipped: that is the drop.
    stride = width + 2 * reach
    acc = np.zeros(((height + below) * stride, channels), dtype=np.int32)
    taps = [(dy * stride + dx, numerator * amount) for dy, dx, numerator in kernel.taps]

    for t in range(steps):
        lo = max(0, -(-(t - (width - 1)) // skew))
        hi = min(height - 1, t // skew)
        ys = np.arange(lo, hi + 1)
        xs = t - skew * ys
        live = ~barrier[ys, xs]
        ys, xs = ys[live], xs[live]
        if ys.size:
            cell = ys * stride + xs + reach
            incoming = acc[cell]
            wanted = np.clip(source[ys, xs] + (incoming + half) // scale, 0, 255)
            error = wanted - quantize(ys, xs, wanted)
            for offset, weight in taps:
                # Unique receivers within one tap, so a plain fancy add is exact.
                acc[cell + offset] += error * weight
        if poll_preview:
            check_cancelled()
        progress.report(progress_offset + t + 1, total)


__all__ = [
    "ATKINSON",
    "FLOYD_STEINBERG",
    "KERNELS",
    "Kernel",
    "diffuse",
    "skew_for",
    "step_count",
]
