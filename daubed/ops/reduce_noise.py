"""Reduce Noise: non-local means over JFIF YCbCr, with optional JPEG deblocking.

Non-local means averages pixels whose 3x3 surroundings match, so grain, which
is uncorrelated, averages out while edges and texture, which repeat, survive.
Luma and chroma get separate filtering strengths from one patch-distance pass:
camera and JPEG colour noise sits mostly in Cb and Cr, which tolerate much
heavier smoothing than brightness does.

Patch distances compare alpha-premultiplied planes, so RGB hidden under zero
alpha never moves a weight and an alpha difference counts as a patch
difference. Samples are then weighted by their own alpha, the normalized
premultiplied form Surface Blur uses, and the alpha plane is never written.
The centre pixel takes the largest weight any other offset earned rather than
weight 1, which would let a noisy centre vote for itself at full strength.

The filtering strength is absolute, not scaled by an estimated noise level:
an estimate would read the whole layer, making a preview window depend on
pixels outside it. The one whole-layer statistic is the JPEG grid's phase, a
discrete choice of where the 8x8 block boundaries fall, computed once per
layer by the operation so that preview and Apply agree.

Deblocking replaces the four pixels straddling a grid boundary with a linear
ramp when the step across it is small and both sides are smooth; a larger step
is a real edge and stays. Every pixel a boundary reads must be fully opaque
and on the canvas, never clamp padding, so the kernel is placed. Its reach is
4 per axis, and non-local means then reads `radius + 1` from that result.
"""

from __future__ import annotations

from collections import OrderedDict

import numpy as np

from daubed.core.geometry import Rect
from daubed.core.options import BoolOption, IntOption
from daubed.core.progress import Progress, check_cancelled
from daubed.ops.base import CATEGORY_NOISE, MENU_EFFECTS, Availability, Operation
from daubed.ops.kernel import (
    EdgeBehaviour,
    PlacedKernel,
    apply_kernel,
    kernel_preview,
    tiled,
    unplaced,
)

_EDGE = EdgeBehaviour.CLAMP
_TILE = 128
# Filtering strengths per slider step, in 0..255 luma and chroma steps.
LUMA_SCALE = 0.3
CHROMA_SCALE = 0.2
# Deblocking: largest step across a boundary, largest step beside it.
DEBLOCK_EDGE = 20
DEBLOCK_FLAT = 4
DEBLOCK_REACH = 4
# A grid column's mean step must beat the median of the other seven by this,
# and at least this share of its smooth steps must be nonzero: 0.4 to 0.7 on
# JPEGs at quality 30 and 60, 0.12 for one soft edge in a flat image.
GRID_RATIO = 1.25
GRID_MIN_SHARE = 0.25
GRID = 8
_PHASE_ROWS = 256
# Phase by layer (uid, revision), which a content clone keeps (the Effect Brush's
# frozen copy). Detection reads the whole layer, measured 0.7 s at 5000x5000,
# and the dialog rebuilds the kernel on every slider change.
_PHASE_MEMO: OrderedDict = OrderedDict()
_PHASE_MEMO_SIZE = 4

_STRENGTH = IntOption(
    name="strength",
    label="Strength",
    minimum=0,
    maximum=100,
    default=40,
    tip="How strongly brightness grain is smoothed. Zero leaves brightness untouched.",
    slider=True,
)
_COLOUR = IntOption(
    name="colour_noise",
    label="Colour Noise",
    minimum=0,
    maximum=100,
    default=50,
    tip="How strongly colour speckle is smoothed, independently of Strength.",
    slider=True,
)
_RADIUS = IntOption(
    name="radius",
    label="Search Radius",
    minimum=1,
    maximum=5,
    default=3,
    suffix=" px",
    tip="How far to look for similar patches. Larger is smoother and slower.",
    slider=True,
)
_JPEG = BoolOption(
    name="jpeg",
    label="Remove JPEG Artifacts",
    default=False,
    tip=(
        "Smooth the faint steps at the edges of JPEG's 8x8 blocks before reducing "
        "noise. Does nothing when the image shows no block grid."
    ),
)


def to_ycc(rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """JFIF (BT.601 full range) Y, Cb, Cr as float64 planes of `(..., 3)` RGB."""
    r, g, b = (rgb[..., c].astype(np.float64) for c in range(3))
    y = 0.299 * r + 0.587 * g + 0.114 * b
    cb = 128 - 0.168736 * r - 0.331264 * g + 0.5 * b
    cr = 128 + 0.5 * r - 0.418688 * g - 0.081312 * b
    return y, cb, cr


def to_rgb(y: np.ndarray, cb: np.ndarray, cr: np.ndarray) -> tuple[np.ndarray, ...]:
    cb = cb - 128
    cr = cr - 128
    return y + 1.402 * cr, y - 0.344136 * cb - 0.714136 * cr, y + 1.772 * cb


def round_half_up(values: np.ndarray) -> np.ndarray:
    """Round a float64 array half up and clamp to 0..255, as uint8."""
    fraction, whole = np.modf(values)
    # Adding 0.5 before floor can round an adjacent float below a half up too.
    whole += fraction >= 0.5
    whole -= fraction < -0.5
    return np.clip(whole, 0, 255).astype(np.uint8)


def _box_mean(plane: np.ndarray) -> np.ndarray:
    """3x3 mean of an `(h + 2, w + 2)` plane, `(h, w)`, rows summed first."""
    rows = plane[:, :-2] + plane[:, 1:-1] + plane[:, 2:]
    return (rows[:-2] + rows[1:-1] + rows[2:]) / 9


def _deblock_columns(planes, real: np.ndarray, phase: int, origin: int) -> None:
    """Ramp small steps across vertical grid boundaries, in place.

    A boundary at document column `b` (`b % 8 == phase`) has `p2 p1 p0`
    before it and `q0 q1 q2` from it on. Boundaries are 8 apart and each
    rewrites only `p1..q1` while reading `p2..q2`, so all of them can be done
    at once.
    """
    width = real.shape[1]
    starts = np.arange((phase - origin) % GRID, width, GRID)
    starts = starts[(starts >= 3) & (starts + 2 < width)]
    if not starts.size:
        return
    columns = starts[:, None] + np.arange(-3, 3)  # (n, 6): p2 p1 p0 q0 q1 q2
    usable = real[:, columns].all(axis=-1)
    for plane in planes:
        p2, p1, p0, q0, q1, q2 = np.moveaxis(plane[:, columns], -1, 0)
        ok = usable & (np.abs(p0 - q0) <= DEBLOCK_EDGE)
        for a, b in ((p2, p1), (p1, p0), (q0, q1), (q1, q2)):
            ok &= np.abs(a - b) <= DEBLOCK_FLAT
        if not ok.any():
            continue
        span = q2 - p2
        for k in range(1, 5):
            target = plane[:, columns[:, k]]
            np.copyto(target, p2 + span * (k / 5), where=ok)
            plane[:, columns[:, k]] = target


def deblock(planes, alpha: np.ndarray, rect: Rect, canvas: Rect, phase) -> None:
    """Deblock float planes in place: vertical boundaries, then horizontal ones.

    `rect` is the planes' absolute rect; only pixels inside `canvas` and fully
    opaque count as real. `phase` is `(x, y)`, either part None for no grid.
    """
    height, width = alpha.shape
    rows = np.arange(rect.y, rect.y + height)
    cols = np.arange(rect.x, rect.x + width)
    inside = ((rows >= canvas.y) & (rows < canvas.bottom))[:, None] & (
        (cols >= canvas.x) & (cols < canvas.right)
    )[None, :]
    real = inside & (alpha == 255)
    phase_x, phase_y = phase
    if phase_x is not None:
        _deblock_columns(planes, real, phase_x, rect.x)
    if phase_y is not None:
        # Transposed views write through to the planes.
        _deblock_columns([plane.T for plane in planes], real.T, phase_y, rect.y)


def _axis_phase(sums: np.ndarray, counts: np.ndarray, moved: np.ndarray):
    if (counts == 0).any():
        return None
    means = sums / counts
    best = int(np.argmax(means))
    others = np.delete(means, best)
    # Against a zero median the ratio alone would let one soft edge win.
    if moved[best] < GRID_MIN_SHARE * counts[best]:
        return None
    if means[best] > 0 and means[best] >= GRID_RATIO * float(np.median(others)):
        return best
    return None


def _column_steps(
    rgba: np.ndarray, sums: np.ndarray, counts: np.ndarray, moved: np.ndarray
) -> None:
    """Add one band's luma steps between columns to per-boundary-group totals.

    Only a step a deblock could ramp counts: at most `DEBLOCK_EDGE`, with flat
    steps on both sides and all four pixels opaque. Texture with a period
    dividing 8 (two-pixel stripes) otherwise outvotes the real grid.
    """
    luma = to_ycc(rgba)[0]
    opaque = rgba[:, :, 3] == 255
    diff = np.diff(luma, axis=1)
    step = np.abs(diff[:, 1:-1])
    ok = (
        (step <= DEBLOCK_EDGE)
        & (np.abs(diff[:, :-2]) <= DEBLOCK_FLAT)
        & (np.abs(diff[:, 2:]) <= DEBLOCK_FLAT)
        & opaque[:, :-3] & opaque[:, 1:-2] & opaque[:, 2:-1] & opaque[:, 3:]
    )
    # The step between columns x and x + 1 is a boundary at x + 1; x starts at 1.
    groups = np.arange(2, rgba.shape[1] - 1) % GRID
    sums += np.bincount(groups, weights=np.where(ok, step, 0).sum(axis=0), minlength=GRID)
    counts += np.bincount(groups, weights=ok.sum(axis=0), minlength=GRID)
    moved += np.bincount(groups, weights=(ok & (step > 0.5)).sum(axis=0), minlength=GRID)


def grid_phase(pixels: np.ndarray) -> tuple[int | None, int | None]:
    """The JPEG block grid's `(x, y)` boundary phase over a whole RGBA layer.

    Each axis's phase is the boundary position modulo 8 whose mean luma step,
    over steps a deblock could ramp, is at least 1.25x the median of the other
    seven, with at least a quarter of those steps nonzero; None where no
    position stands out or the axis is under 16 px.
    """
    height, width = pixels.shape[:2]
    phases = []
    for along, across, band_of in (
        (width, height, lambda i: pixels[i : i + _PHASE_ROWS]),
        (height, width, lambda i: pixels[:, i : i + _PHASE_ROWS].transpose(1, 0, 2)),
    ):
        if along < 2 * GRID:
            phases.append(None)
            continue
        sums, counts, moved = np.zeros(GRID), np.zeros(GRID), np.zeros(GRID)
        for start in range(0, across, _PHASE_ROWS):
            check_cancelled()
            _column_steps(band_of(start), sums, counts, moved)
        phases.append(_axis_phase(sums, counts, moved))
    return phases[0], phases[1]


def _half_offsets(radius: int):
    """One offset of each `(o, -o)` pair, row-major; each is followed by its negation."""
    return [
        (dy, dx)
        for dy in range(0, radius + 1)
        for dx in range(-radius, radius + 1)
        if dy > 0 or dx > 0
    ]


def _reduce(window, radius, h_luma, h_chroma, deblocking=None):
    """The whole contract over one RGBA window, clamping at the window's edge."""
    result = window.copy()
    if not window.size:
        return result
    visible = window[:, :, 3] != 0
    if not visible.any() or (not h_luma and not h_chroma and deblocking is None):
        return result
    height, width = visible.shape
    y, cb, cr = to_ycc(window)
    alpha = window[:, :, 3].astype(np.float64) / 255
    if deblocking is not None:
        rect, canvas, phase = deblocking
        deblock((y, cb, cr), window[:, :, 3], rect, canvas, phase)
        # Clamp padding past the canvas repeats the deblocked edge, as an untiled run would.
        rows = np.clip(np.arange(rect.y, rect.bottom), canvas.y, canvas.bottom - 1) - rect.y
        cols = np.clip(np.arange(rect.x, rect.right), canvas.x, canvas.right - 1) - rect.x
        grid = np.ix_(np.clip(rows, 0, height - 1), np.clip(cols, 0, width - 1))
        y, cb, cr = y[grid], cb[grid], cr[grid]
    out_y, out_cb, out_cr = y, cb, cr

    if h_luma or h_chroma:
        # Distances for offset o are computed `radius` past the output, so the
        # pair's -o reads them shifted: D(-o) at p is D(o) at p - o, bit for bit.
        pad = 2 * radius + 1

        def padded(plane):
            return np.pad(plane, pad, mode="edge")

        a = padded(alpha)
        py, pcb, pcr = padded(y), padded(cb), padded(cr)
        yp, cbp, crp = a * py, a * (pcb - 128), a * (pcr - 128)
        span_h, span_w = height + 2 * radius + 2, width + 2 * radius + 2
        patch = np.s_[radius : radius + span_h, radius : radius + span_w]
        centre = np.s_[pad : pad + height, pad : pad + width]
        yp_c, cbp_c, crp_c = yp[patch], cbp[patch], crp[patch]
        hy2, hc2 = h_luma * h_luma, h_chroma * h_chroma
        zeros = np.zeros((height, width))
        num_y, den_y, max_y = zeros.copy(), zeros.copy(), zeros.copy()
        num_cb, num_cr, den_c, max_c = zeros.copy(), zeros.copy(), zeros.copy(), zeros.copy()
        for dy, dx in _half_offsets(radius):
            shifted = np.s_[radius + dy : radius + dy + span_h, radius + dx : radius + dx + span_w]
            if h_luma:
                diff = yp_c - yp[shifted]
                weights_y = np.exp(-(_box_mean(diff * diff) / hy2))
            if h_chroma:
                d_cb = cbp_c - cbp[shifted]
                d_cr = crp_c - crp[shifted]
                weights_c = np.exp(-(_box_mean((d_cb * d_cb + d_cr * d_cr) * 0.5) / hc2))
            for sy, sx in ((dy, dx), (-dy, -dx)):
                # +o reads its own distances at p, -o reads o's at p - o.
                top, left = (radius, radius) if (sy, sx) == (dy, dx) else (radius + sy, radius + sx)
                view = np.s_[top : top + height, left : left + width]
                sample = np.s_[pad + sy : pad + sy + height, pad + sx : pad + sx + width]
                a_s = a[sample]
                if h_luma:
                    w = weights_y[view].copy()
                    np.maximum(max_y, w, out=max_y)
                    w *= a_s
                    den_y += w
                    num_y += w * py[sample]
                if h_chroma:
                    w = weights_c[view].copy()
                    np.maximum(max_c, w, out=max_c)
                    w *= a_s
                    den_c += w
                    num_cb += w * pcb[sample]
                    num_cr += w * pcr[sample]
        a_c = a[centre]
        if h_luma:
            w = max_y * a_c
            den_y += w
            num_y += w * y
            out_y = np.divide(num_y, den_y, out=y.copy(), where=den_y > 0)
        if h_chroma:
            w = max_c * a_c
            den_c += w
            num_cb += w * cb
            num_cr += w * cr
            has = den_c > 0
            out_cb = np.divide(num_cb, den_c, out=cb.copy(), where=has)
            out_cr = np.divide(num_cr, den_c, out=cr.copy(), where=has)

    for c, plane in enumerate(to_rgb(out_y, out_cb, out_cr)):
        np.copyto(result[:, :, c], round_half_up(plane), where=visible)
    return result


def _strengths(strength: int, colour_noise: int) -> tuple[float, float]:
    return LUMA_SCALE * strength, CHROMA_SCALE * colour_noise


def reduce_noise_kernel(radius: int, strength: int, colour_noise: int):
    """A pure kernel for straight uint8 RGBA, no deblocking.

    Tile it with `unplaced` and a clamp halo of `radius + 1`.
    """
    if radius < 1:
        raise ValueError("Reduce Noise requires a positive search radius")
    h_luma, h_chroma = _strengths(strength, colour_noise)

    def _kernel(window: np.ndarray) -> np.ndarray:
        _check(window)
        return _reduce(window, radius, h_luma, h_chroma)

    return _kernel


def reduce_noise_placed_kernel(
    radius: int, strength: int, colour_noise: int, *, canvas: Rect, phase
) -> PlacedKernel:
    """The deblocking kernel: tile it directly with a clamp halo of `radius + 5`."""
    if radius < 1:
        raise ValueError("Reduce Noise requires a positive search radius")
    h_luma, h_chroma = _strengths(strength, colour_noise)

    def _kernel(window: np.ndarray, rect: Rect) -> np.ndarray:
        _check(window)
        return _reduce(window, radius, h_luma, h_chroma, (rect, canvas, phase))

    return _kernel


def _check(window: np.ndarray) -> None:
    if window.ndim != 3 or window.shape[2] != 4 or window.dtype != np.uint8:
        raise ValueError("Reduce Noise requires an (h, w, 4) uint8 RGBA array")


def _layer_phase(layer):
    key = (layer.uid, layer.revision)
    if key in _PHASE_MEMO:
        _PHASE_MEMO.move_to_end(key)
        return _PHASE_MEMO[key]
    phase = grid_phase(layer.pixels)
    _PHASE_MEMO[key] = phase
    while len(_PHASE_MEMO) > _PHASE_MEMO_SIZE:
        _PHASE_MEMO.popitem(last=False)
    return phase


class ReduceNoiseOperation(Operation):
    name = "reduce_noise"
    icon = "effect-reduce-noise"
    title = "Reduce Noise..."
    help_page = "09-changing-the-whole-image"
    menu = MENU_EFFECTS
    category = CATEGORY_NOISE
    presets = True
    long_running = True
    # About 1.5 s for a 2048x2048 preview at the defaults.
    preview_default = False
    status_tip = (
        "Smooth photo grain and colour speckle while keeping edges and detail, "
        "optionally removing JPEG block edges. Truecolour only."
    )

    def options_schema(self):
        return _STRENGTH, _COLOUR, _RADIUS, _JPEG

    def availability(self, document) -> Availability:
        if document.palette is not None:
            return Availability(
                False,
                "Reduce Noise averages colours. Use Image > Convert to Truecolour first, "
                "or Despeckle or Median, which keep the palette.",
            )
        return Availability(True)

    def _kernel(self, values, document, *, progress: Progress | None = None):
        if not self.availability(document).enabled:
            return None
        strength, colour, radius, jpeg = (
            option.clamp(values.get(option.name, option.default))
            for option in self.options_schema()
        )
        if not strength and not colour and not jpeg:
            return "noop"
        phase = (None, None)
        if jpeg:
            phase = _layer_phase(document.layers[document.active_index])
        if phase == (None, None):
            if not strength and not colour:
                return "noop"
            kernel = unplaced(reduce_noise_kernel(radius, strength, colour))
            halo = radius + 1
        else:
            kernel = reduce_noise_placed_kernel(
                radius, strength, colour, canvas=document.rect, phase=phase
            )
            halo = radius + 1 + DEBLOCK_REACH
        reporting = {} if progress is None else {"progress": progress}
        return tiled(kernel, radius=halo, edge=_EDGE, tile=_TILE, **reporting), halo

    def preview_window(self, values, document):
        built = self._kernel(values, document)
        if built is None:
            return None
        if built == "noop":
            return kernel_preview(document, unplaced(np.copy), radius=0, edge=_EDGE)
        kernel, halo = built
        return kernel_preview(document, kernel, radius=halo, edge=_EDGE)

    def apply(self, document, values, progress: Progress) -> bool:
        built = self._kernel(values, document, progress=progress)
        if built is None or built == "noop":
            return False
        kernel, halo = built
        return apply_kernel(document, kernel, radius=halo, edge=_EDGE, description="Reduce Noise")


__all__ = [
    "ReduceNoiseOperation",
    "deblock",
    "grid_phase",
    "reduce_noise_kernel",
    "reduce_noise_placed_kernel",
]
