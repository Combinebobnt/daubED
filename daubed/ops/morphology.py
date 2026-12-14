"""Morphology: erode/dilate over a rectangular structuring element.

Pure index-space on an indexed document, pure alpha-space on a truecolour
one, both meaning the same thing: grow or shrink "is this pixel actually
here". Indexed reads the palette's `opaque_lut` to know which indices mean
"not there" (every alpha-0 entry, not only the lowest one); truecolour reads
the alpha channel instead. Neither path ever
invents a colour: a newly-dilated-in pixel copies the value of the nearest
already-opaque neighbour inside the structuring window rather than making one
up, and an eroded-away pixel just stops being opaque (`transparent_index` on
an indexed document, `alpha = 0` with RGB left alone on a truecolour one,
since alpha 0 already makes the RGB invisible).

**Width and Height are forced odd**, rounded up (`4` becomes `5`), so the
structuring element always has a well-defined centre pixel. `ops/kernel.py`'s
`separable` pins the same requirement on its own 1-D weights for the same
reason, and this module follows it rather than inventing a second convention
for "which side gets the extra pixel" on an even size.

**"Nearest neighbour" for the dilate fill is Chebyshev distance within the
structuring window** (the natural metric for a rectangle: every cell exactly
`width // 2` columns and `height // 2` rows away is equally "in reach"),
ties broken toward the lower distance-in-each-axis and then toward the
upper-left in scan order. Deterministic, and it never has to invent a colour
between two equally-near candidates because it always resolves to exactly
one.

**Linked is enforced when `apply` runs, not by live cross-field UI sync.**
`ui/operation_dialog.py` collects a dialog's edits into a private dict and
only calls `set_option` once, after Accept, so there is no live moment for
editing the Width spin box to reach into the Height one and this Qt-free
module has no dialog to wire even if there were. Instead, `apply` reads
Linked itself: when it is on, the effective Height is Width regardless of
whatever value is stored under "height", which produces the same end result
(the two track each other) without needing a cross-widget callback.

**Runs through `ops/kernel.py`'s seam rather than reading its own window.**
`apply_kernel` owns the write geometry, the selection mask, the no-op check
and the snapshot, and `tiled` inside it splits the work across cores. What
that costs is a kernel that cannot be position-blind: the validity mask below
answers "is this cell inside the canvas" from absolute document coordinates,
which a sub-window has no way to work out for itself, so the kernel is a
`PlacedKernel` and takes its window's rect alongside the window.

The dilate/erode boolean primitive (`dilate_mask`/`erode_mask`) is exported
standalone, because Outline is a dilate minus the original and a drop
shadow's silhouette is this same primitive offset and blurred: neither of
those needs the pixel-value fill logic below, which is unique to Morphology
actually growing real image content rather than painting with one chosen
colour, so it stays private to this module.
"""

from __future__ import annotations

from typing import Callable

import numpy as np

from daubed.core.geometry import Rect
from daubed.core.options import BoolOption, ChoiceOption, IntOption
from daubed.ops.base import CATEGORY_EDGES, MENU_EFFECTS, Availability, Operation
from daubed.ops.kernel import (
    EdgeBehaviour,
    PlacedKernel,
    apply_kernel,
    kernel_preview,
    tiled,
)

MODE_ERODE = "erode"
MODE_DILATE = "dilate"

DEFAULT_MODE = MODE_DILATE
DEFAULT_SIZE = 3
DEFAULT_LINKED = False

SIZE_RANGE = (1, 31)

#: Tile edge, per mode, measured rather than assumed. The two modes have
#: opposite profiles. Dilate's fill loop stops as soon as every cell of the
#: array it was handed is accounted for, which on a whole document almost
#: never happens and on a small tile happens constantly, so tiling is worth
#: 2.6x to 4x to dilate before a thread is involved and a small tile is what
#: buys it. Erode has no such short-circuit and pays only the halo it reads,
#: so a small tile is a straight loss there. Measured on a 32-core machine,
#: a 31x31 erode at 2048x2048 ran 0.144s at 256 against 0.076s at 1024, where
#: untiled it was 0.118s; a 3x3 dilate at 2048x2048 ran 0.088s at 256 against
#: 0.117s at 1024.
DILATE_TILE = 256
ERODE_TILE = 1024


def _force_odd(value: int) -> int:
    """Round a positive size up to the nearest odd number. See the module
    docstring for why the structuring element requires one."""
    return value if value % 2 == 1 else value + 1


def _check_odd(width: int, height: int) -> None:
    if width % 2 == 0 or height % 2 == 0:
        raise ValueError(
            f"a structuring element must have an odd width and height so it "
            f"has a centre pixel; got {width}x{height}"
        )


def _rect_reduce(
    array: np.ndarray, *, width: int, height: int, reduce: Callable
) -> np.ndarray:
    """`reduce` (`np.logical_or`, `np.logical_and` or `np.maximum`) over a `width` x
    `height` window centred on each cell, as two separable passes: a
    rectangular structuring element reduces exactly the same way a separable
    blur convolves, shift-and-combine along one axis then the other.

    Shifts clamp at the array's own edges rather than raising. That only
    matters to a caller reading the result back near those edges: `dilate_mask`
    and `erode_mask`'s own docstrings say why a caller with real edge
    semantics to honour (a document's true canvas boundary, say) pads the
    array first, exactly as `ops/kernel.py`'s `Kernel` contract already
    expects of anything built on it.
    """

    def _pass(arr: np.ndarray, axis: int, half: int) -> np.ndarray:
        size = arr.shape[axis]
        acc = None
        for offset in range(-half, half + 1):
            idx = np.clip(np.arange(size) + offset, 0, size - 1)
            shifted = np.take(arr, idx, axis=axis)
            acc = shifted if acc is None else reduce(acc, shifted)
        return acc

    return _pass(_pass(array, axis=1, half=width // 2), axis=0, half=height // 2)


def dilate_mask(mask: np.ndarray, *, width: int, height: int) -> np.ndarray:
    """Grow a boolean `(h, w)` mask: a cell is True in the output if any cell
    in its `width` x `height` window (centred, both odd) is True in `mask`.

    Exported standalone for operations built on top of this primitive to call
    directly on a bare boolean array, with none of Morphology's own document,
    selection or pixel-value machinery attached, since none of them need it:
    an outline's edge band and a drop shadow's silhouette are both a mask,
    not a pixel array.
    """
    _check_odd(width, height)
    if mask.dtype != np.bool_:
        raise TypeError(f"dilate_mask requires a boolean mask, got {mask.dtype}")
    return _rect_reduce(mask, width=width, height=height, reduce=np.logical_or)


def erode_mask(mask: np.ndarray, *, width: int, height: int) -> np.ndarray:
    """`dilate_mask`'s dual: a cell is True only if every cell in its window
    is True in `mask`, so the True region shrinks instead of growing."""
    _check_odd(width, height)
    if mask.dtype != np.bool_:
        raise TypeError(f"erode_mask requires a boolean mask, got {mask.dtype}")
    return _rect_reduce(mask, width=width, height=height, reduce=np.logical_and)


def _shifted(mask: np.ndarray, dy: int, dx: int, fill=0) -> np.ndarray:
    """`mask` moved by `(dy, dx)`, with `fill` (False for a mask) shifted in
    rather than the edge repeated: the cross masks below treat the array's
    edge as empty."""
    out = np.full_like(mask, fill)
    h, w = mask.shape
    out[max(dy, 0) : h + min(dy, 0), max(dx, 0) : w + min(dx, 0)] = mask[
        max(-dy, 0) : h + min(-dy, 0), max(-dx, 0) : w + min(-dx, 0)
    ]
    return out


_CROSS = ((-1, 0), (1, 0), (0, -1), (0, 1))


def dilate_mask_cross(mask: np.ndarray, steps: int) -> np.ndarray:
    """Grow a boolean mask `steps` times by a 3x3 cross (the four edge
    neighbours, no diagonals), so it reaches a diamond `steps` cells out in
    city-block distance. At one step a lone cell becomes a plus, with no
    corner cell: the difference between Outline's Cut and Square corners."""
    if mask.dtype != np.bool_:
        raise TypeError(f"dilate_mask_cross requires a boolean mask, got {mask.dtype}")
    out = mask.copy()
    for _ in range(int(steps)):
        grown = out.copy()
        for dy, dx in _CROSS:
            grown |= _shifted(out, dy, dx)
        out = grown
    return out


def erode_mask_cross(mask: np.ndarray, steps: int) -> np.ndarray:
    """`dilate_mask_cross`'s dual: a cell survives each step only if its four
    edge neighbours are all True too, a cell past the array's edge counting
    as False."""
    if mask.dtype != np.bool_:
        raise TypeError(f"erode_mask_cross requires a boolean mask, got {mask.dtype}")
    out = mask.copy()
    for _ in range(int(steps)):
        kept = out.copy()
        for dy, dx in _CROSS:
            kept &= _shifted(out, dy, dx)
        out = kept
    return out


def dilate_values(values: np.ndarray, *, width: int, height: int) -> np.ndarray:
    """`dilate_mask` over numbers: each cell becomes the maximum of its
    `width` x `height` window (centred, both odd). Edges clamp, as there."""
    _check_odd(width, height)
    return _rect_reduce(values, width=width, height=height, reduce=np.maximum)


def dilate_values_cross(values: np.ndarray, steps: int, *, floor) -> np.ndarray:
    """`dilate_mask_cross` over numbers: the maximum over the diamond `steps`
    cells out in city-block distance, a cell past the array's edge counting
    as `floor`."""
    out = values.copy()
    for _ in range(int(steps)):
        grown = out.copy()
        for dy, dx in _CROSS:
            np.maximum(grown, _shifted(out, dy, dx, fill=floor), out=grown)
        out = grown
    return out


def dilate_values_disc(values: np.ndarray, radius: int) -> np.ndarray:
    """The maximum over the disc `dx*dx + dy*dy <= radius*radius` around each
    cell, past the array's edge contributing nothing. Radius 1 is
    `dilate_values_cross`'s one step; wider, a round pen rather than a diamond.

    Built from row spans, not one shift per offset: the disc's row `dy` is a
    horizontal run of half-width `floor(sqrt(r*r - dy*dy))`, so the running
    horizontal maximum is grown one column at a time and each row of the disc
    folds in that run, shifted vertically, the moment it reaches that width.
    That is about `4r` whole-array maxima where the offsets number about
    `3.14 r*r` (60 against 709 at radius 15). Clamping a past-edge offset to
    the edge would give the same answer, since the clamped cell is nearer and
    so still inside the disc.
    """
    radius = int(radius)
    if radius < 0:
        raise ValueError(f"a disc radius must not be negative, got {radius}")
    result = values.copy()
    if radius == 0 or values.size == 0:
        return result
    h, w = values.shape[:2]
    # Rows sharing a half-width are folded together once that width is reached.
    rows_at: dict[int, list[int]] = {}
    for dy in range(-radius, radius + 1):
        if dy == 0:
            continue
        half = int(np.floor(np.sqrt(radius * radius - dy * dy)))
        rows_at.setdefault(half, []).append(dy)
    run = values.copy()
    for half in range(radius + 1):
        if half > 0 and half < w:
            np.maximum(run[:, half:], values[:, :-half], out=run[:, half:])
            np.maximum(run[:, :-half], values[:, half:], out=run[:, :-half])
        for dy in rows_at.get(half, ()):
            if abs(dy) >= h:
                continue
            if dy > 0:
                np.maximum(result[:-dy], run[dy:], out=result[:-dy])
            else:
                np.maximum(result[-dy:], run[:dy], out=result[-dy:])
    # The centre row is the full-width run itself.
    np.maximum(result, run, out=result)
    return result


def nearest_opaque_fill(
    values: np.ndarray, opaque: np.ndarray, *, width: int, height: int
) -> np.ndarray:
    """For every cell, the `values` entry of the nearest opaque neighbour
    within the `width` x `height` window (Chebyshev distance, ties broken
    toward the upper-left in scan order), or the cell's own entry where it is
    already opaque or nothing is reachable. `values` may carry trailing
    channels (RGBA); `opaque` stays `(h, w)`.

    Shared with Bleed Edges, which is this same fill with alpha left at 0
    instead of made opaque, so the two differ only in what they do with the
    result. Outline and a drop shadow both fill their new pixels with one
    chosen colour rather than a sampled one, so neither wants this.
    """
    half_w, half_h = width // 2, height // 2
    height_, width_ = opaque.shape
    result = values.copy()
    filled = opaque.copy()

    offsets = sorted(
        (
            (dy, dx)
            for dy in range(-half_h, half_h + 1)
            for dx in range(-half_w, half_w + 1)
        ),
        key=lambda o: (max(abs(o[0]), abs(o[1])), abs(o[0]), abs(o[1]), o[0], o[1]),
    )
    for dy, dx in offsets:
        remaining = ~filled
        if not remaining.any():
            break
        rows = np.clip(np.arange(height_) + dy, 0, height_ - 1)
        cols = np.clip(np.arange(width_) + dx, 0, width_ - 1)
        source_opaque = opaque[np.ix_(rows, cols)]
        take = remaining & source_opaque
        if not take.any():
            continue
        source_values = values[np.ix_(rows, cols)]
        result[take] = source_values[take]
        filled |= take
    return result


def _validity(read_rect: Rect, size) -> np.ndarray:
    """Which cells of a `read_rect`-shaped window actually lie inside a
    `size`-shaped canvas.

    Needed on top of `read_window`'s own edge behaviours: `CLAMP`'s repeated
    edge pixel would let an opaque edge pixel dilate outward as if its own
    clamp-repeated copy were a real neighbour, and `TRANSPARENT`'s zero fill
    is indistinguishable from a real index 0 on an indexed document (a
    Doom palette's transparent index need not be 0: it is usually 247).
    Morphology reads the window with `CLAMP` (arbitrary; the value there is
    never read) and ANDs this in separately instead.
    """
    rows = np.arange(read_rect.y, read_rect.y + read_rect.h)
    cols = np.arange(read_rect.x, read_rect.x + read_rect.w)
    row_ok = (rows >= 0) & (rows < size.h)
    col_ok = (cols >= 0) & (cols < size.w)
    return row_ok[:, None] & col_ok[None, :]


def _morphology_kernel(
    document_size,
    *,
    mode: str,
    width: int,
    height: int,
    transparent_index,
    opaque_lut,
    indexed: bool,
) -> PlacedKernel:
    """The whole of Morphology as one placed kernel, over whatever window it
    is handed.

    Placed rather than plain, because `_validity` is the one part of this that
    a sub-window cannot work out for itself: it answers "is this cell inside
    the canvas" from absolute document coordinates, and a tile that guessed
    from its own array bounds would read every tile seam as a canvas edge.
    The window's cropping is the seam's business, not this function's, so it
    computes over everything it is given and returns the same shape.
    """

    def _kernel(window: np.ndarray, rect: Rect) -> np.ndarray:
        valid = _validity(rect, document_size)
        if indexed:
            values = window[:, :, 0]
            opaque = valid & opaque_lut[values]
        else:
            values = window
            opaque = valid & (window[:, :, 3] != 0)

        if mode == MODE_DILATE:
            newly_opaque = dilate_mask(opaque, width=width, height=height) & ~opaque
            filled = nearest_opaque_fill(values, opaque, width=width, height=height)
            if indexed:
                return np.where(newly_opaque, filled, values).astype(values.dtype)[:, :, None]
            result = window.copy()
            result[newly_opaque] = filled[newly_opaque]
            return result

        newly_gone = opaque & ~erode_mask(opaque, width=width, height=height)
        if indexed:
            return np.where(newly_gone, transparent_index, values).astype(values.dtype)[
                :, :, None
            ]
        result = window.copy()
        result[newly_gone, 3] = 0
        return result

    return _kernel


def _seam(document, *, mode: str, width: int, height: int):
    """`(kernel, radius, edge)` for `apply_kernel` or `kernel_preview`, or
    None where `apply` writes nothing. The one builder both run.

    Two wraps rather than one. `apply_kernel` alone would read the whole
    document as a single window and run the kernel over it in one pass, which
    is correct but single-threaded; `tiled` inside it is what splits that
    window across cores. Blur's own builder has the same pair for the same
    reason.

    The tile edge is the mode's, not one constant: see `DILATE_TILE` and
    `ERODE_TILE` for the measurement that separates them.
    """
    indexed = document.palette is not None
    transparent_index = document.palette.transparent_index if indexed else None
    if indexed and mode == MODE_ERODE and transparent_index is None:
        # Nowhere to write "not there" without a transparent palette entry,
        # so erosion (which needs to write exactly that at a canvas edge, if
        # nowhere else) is a no-op rather than an invented index. Checked
        # here rather than inside the kernel: it decides whether the seam
        # runs at all, not what one window answers.
        return None
    radius = max(width, height) // 2
    tile = ERODE_TILE if mode == MODE_ERODE else DILATE_TILE
    kernel = _morphology_kernel(
        document.size,
        mode=mode,
        width=width,
        height=height,
        transparent_index=transparent_index,
        opaque_lut=document.palette.opaque_lut if indexed else None,
        indexed=indexed,
    )
    return (
        tiled(kernel, radius=radius, edge=EdgeBehaviour.CLAMP, tile=tile),
        radius,
        EdgeBehaviour.CLAMP,
    )


class MorphologyOperation(Operation):
    name = "morphology"
    title = "Morphology..."
    help_page = "09-changing-the-whole-image"
    menu = MENU_EFFECTS
    category = CATEGORY_EDGES
    icon = "effect-morphology"
    presets = True
    status_tip = (
        "Grow or shrink the opaque region. Indices, alpha and the palette "
        "length are untouched; no pixel value is invented."
    )

    def options_schema(self):
        minimum, maximum = SIZE_RANGE
        return (
            ChoiceOption(
                name="mode",
                label="Mode",
                choices=((MODE_DILATE, "Dilate"), (MODE_ERODE, "Erode")),
                default=DEFAULT_MODE,
                tip=(
                    "Dilate grows the opaque region, copying its nearest opaque "
                    "neighbour into each new pixel. Erode shrinks it, making the "
                    "removed pixels transparent."
                ),
            ),
            IntOption(
                name="width",
                label="Width",
                minimum=minimum,
                maximum=maximum,
                default=DEFAULT_SIZE,
                suffix=" px",
                tip="Rounded up to an odd number so the window has a centre.",
                slider=True,
            ),
            IntOption(
                name="height",
                label="Height",
                minimum=minimum,
                maximum=maximum,
                default=DEFAULT_SIZE,
                suffix=" px",
                tip="Rounded up to an odd number so the window has a centre.",
                slider=True,
            ),
            BoolOption(
                name="linked",
                label="Linked",
                default=DEFAULT_LINKED,
                tip="Use Width for Height too, ignoring Height's own value.",
            ),
        )

    def availability(self, document) -> Availability:
        # Morphology writes existing pixel values (an index already in the
        # palette, or the alpha an existing neighbour already carries), so a
        # selection genuinely narrows it exactly like a brush stroke would:
        # unlike Brightness/Contrast and Invert, this is not a whole-palette
        # edit and must not call refuse_indexed_selection.
        return Availability(True)

    def _kernel(self, values, document):
        mode = str(values.get("mode", DEFAULT_MODE))
        width = _force_odd(int(values.get("width", DEFAULT_SIZE)))
        height = _force_odd(int(values.get("height", DEFAULT_SIZE)))
        if bool(values.get("linked", DEFAULT_LINKED)):
            height = width
        return _seam(document, mode=mode, width=width, height=height)

    def preview_window(self, values, document):
        built = self._kernel(values, document)
        if built is None:
            return None
        kernel, radius, edge = built
        return kernel_preview(document, kernel, radius=radius, edge=edge)

    def apply(self, document, values) -> bool:
        built = self._kernel(values, document)
        if built is None:
            return False
        kernel, radius, edge = built
        mode = str(values.get("mode", DEFAULT_MODE))
        description = "Dilate" if mode == MODE_DILATE else "Erode"
        return apply_kernel(document, kernel, radius=radius, edge=edge, description=description)


__all__ = [
    "MODE_DILATE",
    "MODE_ERODE",
    "MorphologyOperation",
    "dilate_mask",
    "dilate_mask_cross",
    "dilate_values",
    "dilate_values_cross",
    "dilate_values_disc",
    "erode_mask",
    "erode_mask_cross",
    "nearest_opaque_fill",
]
