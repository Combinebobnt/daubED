"""Whole-image geometry: crop, canvas resize, scale, flip and rotate.

Mirrors `convert.py`'s shape: six preparers build and return a replacement
layer list and the scalars that travel with it. Nothing here mutates the
document it was given and there is no new `Document` mutator, so a document
caught half-way through a resize is *invalid* rather than merely odd. The
caller swaps everything in one step.

**The `grAb` offset is a grid point, and a flip or rotate moves it with the
image's corners.** `geometry.py`'s offset transforms carry the formula
(`width - x` rather than `width - 1 - x`, measured against the engines' GL
renderers); every preparer here that repositions pixels calls the matching one.

**One numpy primitive per operation, applied to the pixels and the selection
mask alike.** Flip and rotate put the selection's own local mask through the
same `np.flip`/`np.rot90` call used on the pixels, rather than through the
resampler, so the two cannot drift apart by a cell; `scaled` is the one
preparer that needs a resample at all, and it runs the mask through
`transform.transformed_selection` under the *same* `AffineTransform` as the
pixels for the same reason. A bare rectangle selection stays free through
this: an all-True result normalises back to `packed=None` through
`Selection.from_mask`. A feathered selection's coverage goes through the same
call its mask would, and back in through `Selection.from_coverage`, so a
flipped, turned, scaled or wrapped feather keeps its soft edge.

**Every result buffer is `np.ascontiguousarray`'d.** `np.flip`/`np.rot90`
return negative-strided views that keep the whole original array alive and
slow every composite afterward, and `Layer.__post_init__` does not check
contiguity, so a missed one would be silent.

**Canvas-size expansion is the only op that can need a fill value, so it is
the only one that can refuse.** It is asked through `clipboard.empty_value`,
which raises for an indexed palette with no transparent index. A pure shrink
or a same-size resize never calls it: every destination cell is already
sourced from the existing content.

**Nearest or RotSprite on indices.** Interpolating between palette indices is
arithmetic on labels rather than on colour; `transform.resample_pixels`
already refuses an interpolating filter on indices permanently. `scaled` is
the one preparer that takes a filter. An indexed document may pass Nearest or
RotSprite, which both only copy source values, and a truecolour one any mode.
RotSprite runs with the image edge kept square, for the reason `scaled`'s own
docstring gives.

**A shrink can clip a selection away entirely.** The result there is `None`,
not an empty `Selection`: `Document`'s own docstring keeps the two states
deliberately distinct, since Deselect's enabled state and the paint tools'
no-clipping fast path both read the difference.

**Every preparer guards its own no-op.** A resize or canvas resize to the
current size, and a crop to a rect that already covers the whole document,
return `None` and change nothing, matching `move_layer`'s recorded reasoning:
recording a no-op would put an undo step in front of the user that appears to
do nothing when they take it.

**`trimmed` is a seventh preparer only in the sense that it picks its own
rect**: it finds the content and then hands the work to `cropped`, so
everything above about offsets, selections and contiguity holds for it
unchanged.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum
from typing import Callable

import numpy as np

from daubed.core.clipboard import empty_value
from daubed.core.document import Document
from daubed.core.flatten import opaque_mask_via_lut
from daubed.core.geometry import (
    Point,
    Rect,
    Size,
    offset_after_crop,
    offset_after_flip_h,
    offset_after_flip_v,
    offset_after_resize,
    offset_after_rotate_90,
    offset_after_wrap,
)
from daubed.core.history.structural import DocumentScalars
from daubed.core.layer import Layer, PixelKind
from daubed.core.progress import NULL_PROGRESS, Progress
from daubed.core.selection import Selection
from daubed.core.transform import (
    AffineTransform,
    Resample,
    resample_pixels,
    resample_rotsprite_edges_kept,
    transformed_selection,
)


class Anchor(Enum):
    """Where existing content sits within a resized canvas.

    Horizontal and vertical placement are independent, so the nine members
    are the full product of the three positions on each axis.
    """

    TOP_LEFT = "top_left"
    TOP = "top"
    TOP_RIGHT = "top_right"
    LEFT = "left"
    CENTER = "center"
    RIGHT = "right"
    BOTTOM_LEFT = "bottom_left"
    BOTTOM = "bottom"
    BOTTOM_RIGHT = "bottom_right"


_ANCHOR_FRACTIONS: dict[Anchor, tuple[float, float]] = {
    Anchor.TOP_LEFT: (0.0, 0.0),
    Anchor.TOP: (0.5, 0.0),
    Anchor.TOP_RIGHT: (1.0, 0.0),
    Anchor.LEFT: (0.0, 0.5),
    Anchor.CENTER: (0.5, 0.5),
    Anchor.RIGHT: (1.0, 0.5),
    Anchor.BOTTOM_LEFT: (0.0, 1.0),
    Anchor.BOTTOM: (0.5, 1.0),
    Anchor.BOTTOM_RIGHT: (1.0, 1.0),
}


@dataclass(frozen=True)
class Geometry:
    """A prepared geometry edit: the replacement layers and everything else
    that changed with them.

    Returned rather than applied, the same reason `convert.Conversion` is:
    the document being edited has to survive, since its undo stack and every
    history item resolving a layer by uid live on the object the user is
    editing. `size`, `offsets` and `selection` travel alongside `layers`
    rather than inside `scalars` (which stays the plain kind/palette/depth
    bundle `convert.py` already uses, unchanged by any op here): a document
    caught between its old selection and its new size is invalid, so the
    three move together as one unit the caller applies in one step.
    """

    layers: list[Layer]
    scalars: DocumentScalars
    size: Size
    offsets: Point | None
    selection: Selection | None
    warnings: tuple[str, ...] = ()


def _anchor_delta(anchor: Anchor, old_size: Size, new_size: Size) -> tuple[int, int]:
    """Where the old canvas's own top-left lands inside the new one.

    Floored rather than rounded, so an odd size difference under `CENTER`
    always puts the extra pixel on the same side (bottom, right) rather than
    depending on which way the size changed.
    """
    fx, fy = _ANCHOR_FRACTIONS[anchor]
    dx = math.floor((new_size.w - old_size.w) * fx)
    dy = math.floor((new_size.h - old_size.h) * fy)
    return int(dx), int(dy)


def _replacement_layer(source: Layer, pixels: np.ndarray) -> Layer:
    """Give every geometry result a contiguous buffer and a new identity."""
    return source.replacement(np.ascontiguousarray(pixels), keep_uid=False)


def _translated_and_clipped(
    selection: Selection | None, dx: int, dy: int, new_size: Size
) -> Selection | None:
    """A selection moved by `(dx, dy)` and clipped to the new document.

    Shared by `cropped` and `canvas_resized`: both are "the same content at a
    different offset, some of it possibly falling outside the new bounds."
    """
    if selection is None:
        return None
    moved = selection.translated(dx, dy).clipped_to(Rect.from_size(new_size))
    return None if moved.is_empty else moved


class _Chunk:
    """A `Progress` that maps a step's own `(done, total)` onto `size` steps
    of an outer run starting at `offset`. A scaled selection reports in rows
    of its own bounding box, which is not the image's height."""

    def __init__(self, outer: Progress, offset: int, size: int, total: int) -> None:
        self._outer, self._offset, self._size, self._total = outer, offset, size, total

    def report(self, done: int, total: int, note: str = "") -> None:
        share = done * self._size // max(total, 1)
        self._outer.report(self._offset + share, self._total, note)


def _scaled_selection(
    selection: Selection | None,
    transform: AffineTransform,
    new_size: Size,
    progress: Progress = NULL_PROGRESS,
) -> Selection | None:
    if selection is None:
        return None
    moved = transformed_selection(selection, transform, progress=progress).clipped_to(
        Rect.from_size(new_size)
    )
    return None if moved.is_empty else moved


def _reshaped_selection(
    selection: Selection | None,
    bounds_fn: Callable[[Rect], Rect],
    array_fn: Callable[[np.ndarray], np.ndarray],
) -> Selection | None:
    """A selection carried through a bijective flip or rotate.

    `bounds_fn` places the selection's rect in the new document; `array_fn`
    is the exact same numpy call the caller already ran on the pixels. A bare
    rectangle (`window()` returning `None`, meaning "no clipping needed
    against its own bounds") skips the array call entirely and stays free.
    A feathered selection puts its coverage through the same call.
    """
    if selection is None:
        return None
    new_bounds = bounds_fn(selection.bounds)
    if selection.coverage is not None:
        # Before `window()`, which would answer with the 50% shape alone.
        return Selection.from_coverage(
            new_bounds, np.ascontiguousarray(array_fn(selection.coverage))
        )
    local = selection.window(selection.bounds)
    if local is None:
        return Selection(bounds=new_bounds)
    return Selection.from_mask(new_bounds, array_fn(local))


def _flip_bounds(bounds: Rect, size: Size, horizontal: bool) -> Rect:
    if horizontal:
        return Rect(size.w - bounds.right, bounds.y, bounds.w, bounds.h)
    return Rect(bounds.x, size.h - bounds.bottom, bounds.w, bounds.h)


def _rotate90_bounds(bounds: Rect, old_size: Size, clockwise: bool) -> Rect:
    if clockwise:
        return Rect(old_size.h - bounds.y - bounds.h, bounds.x, bounds.h, bounds.w)
    return Rect(bounds.y, old_size.w - bounds.x - bounds.w, bounds.h, bounds.w)


def _rotate180_bounds(bounds: Rect, size: Size) -> Rect:
    return Rect(size.w - bounds.right, size.h - bounds.bottom, bounds.w, bounds.h)


def _blank_canvas(size: Size, kind: PixelKind, fill: object) -> np.ndarray:
    if kind is PixelKind.INDEX8:
        return np.full((size.h, size.w), fill, dtype=np.uint8)
    canvas = np.empty((size.h, size.w, 4), dtype=np.uint8)
    canvas[:, :, :] = fill
    return canvas


def cropped(document: Document, rect: Rect) -> Geometry | None:
    """Every layer cut down to `rect`, clipped to the document first."""
    rect = rect.intersect(document.rect)
    if rect == document.rect:
        return None

    layers = [
        _replacement_layer(layer, layer.pixels[rect.slices()])
        for layer in document.layers
    ]
    offsets = (
        offset_after_crop(document.offsets, rect)
        if document.offsets is not None
        else None
    )
    selection = _translated_and_clipped(document.selection, -rect.x, -rect.y, rect.size)
    return Geometry(
        layers=layers,
        scalars=DocumentScalars.of(document),
        size=rect.size,
        offsets=offsets,
        selection=selection,
    )


NOTHING_TO_TRIM = (
    "Nothing to trim to: every pixel in this image is transparent."
)


def content_bounds(document: Document) -> Rect | None:
    """The tightest rect holding every pixel that is not fully transparent,
    or `None` when no pixel qualifies.

    **Every layer counts, hidden and locked ones included.** Visibility is a
    view state the user flips while working, so trimming to the visible
    layers alone would silently discard pixels on a layer they turned off a
    minute ago, with no way to see what went.

    **Opacity is asked of the palette, never of the transparent index.** A
    palette can carry several indices with alpha 0 (real sprite sets hold
    such files), so an `!= transparent_index` comparison reports the
    others as content and trims to a box larger than the artwork.
    `flatten.opaque_mask_via_lut` is the same lookup compositing itself uses.

    Truecolour counts any `alpha > 0` cell, partial alpha included: a soft
    edge is artwork, and trimming it away would change the pixels rather than
    only the extent.
    """
    covered = np.zeros((document.size.h, document.size.w), dtype=bool)
    for layer in document.layers:
        if document.kind is PixelKind.INDEX8:
            covered |= opaque_mask_via_lut(layer.pixels, document.palette)
        else:
            covered |= layer.pixels[:, :, 3] > 0

    rows = np.flatnonzero(covered.any(axis=1))
    if rows.size == 0:
        return None
    cols = np.flatnonzero(covered.any(axis=0))
    return Rect.from_bounds(
        int(cols[0]), int(rows[0]), int(cols[-1]) + 1, int(rows[-1]) + 1
    )


def trimmed(document: Document) -> Geometry | None:
    """Every layer cut down to the document's own content bounds.

    `None` when the content already fills the canvas, `cropped`'s own no-op
    guard answering through unchanged. An all-transparent document raises
    instead: "there is no content to trim to" is a different answer from
    "the content is already tight", and the alternative to refusing is a 0x0
    document no invariant here allows.
    """
    bounds = content_bounds(document)
    if bounds is None:
        raise ValueError(NOTHING_TO_TRIM)
    return cropped(document, bounds)


def canvas_resized(
    document: Document,
    size: Size,
    anchor: Anchor = Anchor.CENTER,
    *,
    fill: tuple[int, int, int, int] | None = None,
) -> Geometry | None:
    """Every layer placed onto a `size`-shaped canvas at `anchor`.

    Content that no longer fits is dropped; content that the new canvas
    exposes beyond the old one is filled. The fill is asked for only when
    some region actually needs it, so shrinking (or resizing to the same
    footprint) never has to answer "what goes in the empty part" when there
    is none.

    **`fill`, given, overrides the transparent default outright** - no
    `empty_value` lookup, no refusal. The caller resolves a Fill dropdown
    choice (Primary/Secondary/White/Black) into a real RGBA tuple before
    calling this; passing one here is only ever done for a truecolour
    document, since an indexed one has no built path from an arbitrary
    colour to a palette index. This function does not itself enforce that
    split - it trusts the caller, the same way `_blank_canvas` already
    trusts a fill's shape to match `document.kind`.
    """
    if size == document.size:
        return None

    dx, dy = _anchor_delta(anchor, document.size, size)
    needs_fill = size.w > document.size.w or size.h > document.size.h
    if fill is not None:
        resolved_fill = fill
    elif needs_fill:
        resolved_fill = empty_value(document)
    else:
        resolved_fill = 0 if document.kind is PixelKind.INDEX8 else (0, 0, 0, 0)
    placement = (
        Rect.from_size(document.size).translated(dx, dy).intersect(Rect.from_size(size))
    )
    source = placement.translated(-dx, -dy)

    layers = []
    for layer in document.layers:
        canvas = _blank_canvas(size, document.kind, resolved_fill)
        if not placement.is_empty:
            canvas[placement.slices()] = layer.pixels[source.slices()]
        layers.append(_replacement_layer(layer, canvas))

    # The placement expressed as a crop rect in the *old* image's coordinate
    # space, so the existing offset_after_crop formula covers this case too:
    # a canvas resize is a crop whose rect can extend past the old bounds.
    synthetic_crop = Rect(-dx, -dy, size.w, size.h)
    offsets = (
        offset_after_crop(document.offsets, synthetic_crop)
        if document.offsets is not None
        else None
    )
    selection = _translated_and_clipped(document.selection, dx, dy, size)
    return Geometry(
        layers=layers,
        scalars=DocumentScalars.of(document),
        size=size,
        offsets=offsets,
        selection=selection,
    )


def scaled(
    document: Document,
    size: Size,
    filter: Resample = Resample.NEAREST,
    *,
    progress: Progress = NULL_PROGRESS,
) -> Geometry | None:
    """Every layer resampled from `document.size` to `size`.

    `filter` is any `Resample` mode and defaults to nearest-neighbour. An
    indexed document can use Nearest or RotSprite, the two modes that only
    ever copy a source value: `resample_pixels` itself refuses every
    interpolating mode on indices permanently, so passing one for an indexed
    document raises there rather than here. On truecolour, `resample_pixels`
    owns what each interpolating mode means (premultiplied, prefiltered when
    shrinking).

    **RotSprite goes through `resample_rotsprite_edges_kept`, not the Move
    tool's resampler.** That one smooths a piece's outline against what lies
    outside it, and on a whole image the outline is the canvas edge: the
    corners would round off into zero-filled cells (index 0 on an indexed
    image). This one keeps the image edge square and fills every cell. On an
    indexed document it is passed the palette's transparent indices, which
    compare as one class.

    **Reports to `progress` in destination rows**: `size.h` per layer, in
    layer order, then `size.h` more for the selection if there is one, so the
    bar never sits full while the selection is still being resampled.
    `Cancelled` raised by it propagates, and nothing has changed, since
    nothing here touches `document`.
    """
    if size == document.size:
        return None

    transform = AffineTransform(
        sx=size.w / document.size.w, sy=size.h / document.size.h
    )
    dst_rect = Rect.from_size(size)
    # `transformed_selection` resamples, and so reports, any selection with
    # an area: a scale never takes its whole-pixel or empty-result shortcut.
    resamples = document.selection is not None and not document.selection.bounds.is_empty
    total = size.h * (len(document.layers) + (1 if resamples else 0))
    if filter is Resample.ROTSPRITE:
        transparent = (
            document.palette.transparent_indices
            if document.kind is PixelKind.INDEX8
            else None
        )
        layers = [
            _replacement_layer(
                layer,
                resample_rotsprite_edges_kept(
                    layer.pixels,
                    document.rect,
                    transform,
                    dst_rect,
                    transparent,
                    progress=progress,
                    progress_offset=i * size.h,
                    progress_total=total,
                ),
            )
            for i, layer in enumerate(document.layers)
        ]
    else:
        layers = [
            _replacement_layer(
                layer,
                resample_pixels(
                    layer.pixels,
                    document.rect,
                    transform,
                    dst_rect,
                    filter,
                    progress=progress,
                    progress_offset=i * size.h,
                    progress_total=total,
                ),
            )
            for i, layer in enumerate(document.layers)
        ]
    offsets = (
        offset_after_resize(document.offsets, document.size, size)
        if document.offsets is not None
        else None
    )
    offset = len(document.layers) * size.h
    selection = _scaled_selection(
        document.selection,
        transform,
        size,
        _Chunk(progress, offset, total - offset, total),
    )
    return Geometry(
        layers=layers,
        scalars=DocumentScalars.of(document),
        size=size,
        offsets=offsets,
        selection=selection,
    )


def flipped(document: Document, horizontal: bool) -> Geometry:
    """Every layer mirrored on one axis. Always meaningful, so unlike the
    other five preparers this one has no no-op guard: the offset and any
    selection still move even where the pixels happen to look unchanged."""
    axis = 1 if horizontal else 0
    layers = [
        _replacement_layer(layer, np.flip(layer.pixels, axis=axis))
        for layer in document.layers
    ]
    offset_fn = offset_after_flip_h if horizontal else offset_after_flip_v
    offsets = (
        offset_fn(document.offsets, document.size)
        if document.offsets is not None
        else None
    )
    selection = _reshaped_selection(
        document.selection,
        lambda bounds: _flip_bounds(bounds, document.size, horizontal),
        lambda local: np.flip(local, axis=axis),
    )
    return Geometry(
        layers=layers,
        scalars=DocumentScalars.of(document),
        size=document.size,
        offsets=offsets,
        selection=selection,
    )


def rotated_quarter(document: Document, clockwise: bool) -> Geometry:
    """Every layer turned a quarter turn. `size` swaps width and height."""
    k = -1 if clockwise else 1
    new_size = Size(document.size.h, document.size.w)
    layers = [
        _replacement_layer(layer, np.rot90(layer.pixels, k=k))
        for layer in document.layers
    ]
    offsets = (
        offset_after_rotate_90(document.offsets, document.size, clockwise=clockwise)
        if document.offsets is not None
        else None
    )
    selection = _reshaped_selection(
        document.selection,
        lambda bounds: _rotate90_bounds(bounds, document.size, clockwise),
        lambda local: np.rot90(local, k=k),
    )
    return Geometry(
        layers=layers,
        scalars=DocumentScalars.of(document),
        size=new_size,
        offsets=offsets,
        selection=selection,
    )


def rotated_half(document: Document) -> Geometry:
    """Every layer turned upside down. Composes the two flips for the
    offset, since a straight 180-degree formula would just be that
    composition spelled out again; the pixels and the mask each go through
    one `np.rot90(k=2)` call rather than two flips, which is the independent
    second route that makes `rotate_180 == flip_h then flip_v` a real check
    rather than one half of the same code path compared to itself."""
    layers = [
        _replacement_layer(layer, np.rot90(layer.pixels, k=2))
        for layer in document.layers
    ]
    offsets = None
    if document.offsets is not None:
        offsets = offset_after_flip_v(
            offset_after_flip_h(document.offsets, document.size), document.size
        )
    selection = _reshaped_selection(
        document.selection,
        lambda bounds: _rotate180_bounds(bounds, document.size),
        lambda local: np.rot90(local, k=2),
    )
    return Geometry(
        layers=layers,
        scalars=DocumentScalars.of(document),
        size=document.size,
        offsets=offsets,
        selection=selection,
    )


def _rolled_selection(
    selection: Selection | None, size: Size, dx: int, dy: int
) -> Selection | None:
    """A selection carried through a wrapped roll.

    `_translated_and_clipped` cannot express this and `_reshaped_selection`
    cannot either: a rect that crosses the wrap comes back as two disjoint
    pieces, which is neither a moved rect nor a reshaped one. So the mask is
    materialised, rolled with the identical numpy call the pixels took, and
    rebuilt. `from_mask` routes through `_tighten`, so a selection that did
    not actually cross the wrap normalises back to a free rectangle and costs
    the undo stack nothing. A feathered selection rolls its coverage instead.
    """
    if selection is None:
        return None
    whole = Rect.from_size(size)
    if selection.coverage is not None:
        coverage = selection.filled_coverage_window(whole)
        rolled = np.roll(coverage, (dy, dx), axis=(0, 1))
        moved = Selection.from_coverage(whole, rolled)
        return None if moved.is_empty else moved
    rolled = np.roll(selection.to_mask(size), (dy, dx), axis=(0, 1))
    moved = Selection.from_mask(whole, rolled)
    return None if moved.is_empty else moved


def offset_wrapped(document: Document, dx: int, dy: int) -> Geometry | None:
    """Every layer slid by `(dx, dy)`, with whatever falls off one edge
    arriving at the opposite one. Size-preserving.

    The primitive a seam fix is defined in terms of: it is how anyone works a
    tiling texture's seam by hand, since it brings the four corners together
    into the middle of the canvas where a brush can reach them.
    """
    size = document.size
    if dx % size.w == 0 and dy % size.h == 0:
        return None
    layers = [
        _replacement_layer(layer, np.roll(layer.pixels, (dy, dx), axis=(0, 1)))
        for layer in document.layers
    ]
    offsets = (
        offset_after_wrap(document.offsets, size, dx, dy)
        if document.offsets is not None
        else None
    )
    return Geometry(
        layers=layers,
        scalars=DocumentScalars.of(document),
        size=size,
        offsets=offsets,
        selection=_rolled_selection(document.selection, size, dx, dy),
    )


__all__ = [
    "NOTHING_TO_TRIM",
    "Anchor",
    "Geometry",
    "canvas_resized",
    "content_bounds",
    "cropped",
    "flipped",
    "offset_wrapped",
    "rotated_half",
    "rotated_quarter",
    "scaled",
    "trimmed",
]
