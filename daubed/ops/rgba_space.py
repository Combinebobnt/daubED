"""Pixel transforms that read and write RGB and alpha together.

**A third contract, beside the two that keep them apart.** `palette_space`
promises its transforms never see alpha, and `alpha_space` that its
transforms never see RGB. A function that reads one to write the other (a
colour lookup that also sets alpha, or one keyed on alpha) fits neither
promise, and widening either into "sometimes both" would make every existing
caller's guarantee conditional. So it gets its own module and its own name.

**Truecolour only.** On an indexed document transparency is the transparent
index, and writing palette alpha from a colour function would make entries
transparent by brightness. A caller refuses that case before it gets here;
`apply_rgba_transform` raises if one does not.

**Previewed through `preview_window`**, as `ops/base.py` asks of anything
that reads colour to decide alpha: `rgba_region` is the one function both
`apply_rgba_transform` and an operation's preview run, so the two cannot
drift. A hard selection transforms only its selected pixels; a feathered one
runs over its bounds and blends back through its coverage, as
`palette_space` does.

**A placed transform** (`placed=True`) is also told where its pixels are:
it is called as `transform(pixels, rect, step)` on an `(h, w, 4)` window and
the window's rect in document coordinates, `ops/kernel.py`'s `PlacedKernel`
contract plus the stride below, so a result can depend on position (an
ordered dither's phase). It always runs over the whole rect, since a hard
selection's flat `(N, 4)` of selected pixels no longer knows where any of
them were; the selection then keeps only its own pixels of that result, at
the cost of transforming the bounds' unselected pixels too, which the
feathered branch pays anyway.

**A region takes `step`**, for a preview below 1:1: the rect, the selection
and a placed transform's positions are sampled every `step` before anything
runs. Every transform here is pointwise, so that is the same bytes as
transforming everything and sampling after, and `rect` stays the unstepped
document rect, so a placed pixel's document column is `rect.x + column * step`.

**Several layers, one undo step:** `apply_rgba_layers` runs its own transform
over each layer it is given, through the same `rgba_region`, for an operation
across animation frames. Every result is built before any layer is written,
so a layer a transform leaves as it was never reaches the undo step.
"""

from __future__ import annotations

from typing import Callable

import numpy as np

from daubed.core.geometry import Rect, stride
from daubed.core.history import commands
from daubed.core.stamp import blend_through

#: `(N, 4)` uint8 in, `(N, 4)` uint8 out (any leading shape).
RgbaTransform = Callable[[np.ndarray], np.ndarray]

#: `((h, w, 4) window, rect, step)` in, `(h, w, 4)` uint8 out. `window` is
#: `rect` sampled every `step`, and `rect` stays the unstepped document rect.
PlacedRgbaTransform = Callable[[np.ndarray, Rect, int], np.ndarray]


def rgba_region(transform, selection, *, placed: bool = False):
    """`region(pixels, rect, step=1)`: the active layer's pixels over `rect`
    after `transform`, with the original pixels wherever `selection` excludes,
    sampled every `step`. `placed` says `transform` is a
    `PlacedRgbaTransform`."""

    def region(pixels: np.ndarray, rect, step: int = 1) -> np.ndarray:
        original = stride(pixels[rect.slices()], step)

        def blended(candidate: np.ndarray) -> np.ndarray:
            return blend_through(
                original, candidate, stride(selection.coverage_window(rect), step)
            )

        if placed:
            candidate = transform(original, rect, step)
            if selection is None:
                return candidate
            if selection.coverage is not None:
                return blended(candidate)
            window = selection.window(rect)
            if window is None:
                return candidate
            window = stride(window, step)
            out = original.copy()
            out[window] = candidate[window]
            return out
        if selection is None:
            return transform(original)
        if selection.coverage is not None:
            return blended(transform(original))
        window = selection.window(rect)
        if window is None:
            return transform(original)
        window = stride(window, step)
        out = original.copy()
        out[window] = transform(original[window])
        return out

    return region


def apply_rgba_transform(document, transform, *, description: str, placed: bool = False) -> bool:
    """Run `transform` over the active layer, narrowed to the selection, and
    record the edit. Returns whether anything changed. `placed` is
    `rgba_region`'s."""
    if document.palette is not None:
        raise ValueError("an RGBA transform runs on truecolour documents only")
    selection = document.selection
    rect = document.rect if selection is None else selection.bounds.intersect(document.rect)
    if rect.is_empty:
        return False
    index = document.active_index
    layer = document.layers[index]
    result = rgba_region(transform, selection, placed=placed)(layer.pixels, rect)
    if np.array_equal(result, layer.pixels[rect.slices()]):
        return False
    before = layer.clone_content()
    layer.pixels[rect.slices()] = result
    # touch() before record_snapshot, which itself does not touch: the
    # compositor's ordering rule (touch, then let the caller invalidate).
    layer.touch()
    commands.record_snapshot(document, before, index, description=description)
    return True


def apply_rgba_layers(document, runs, *, description: str) -> bool:
    """`apply_rgba_transform` over several layers as one undo step. `runs`
    yields `(layer index, transform, placed)`, every one narrowed to the same
    selection. Returns whether anything changed."""
    if document.palette is not None:
        raise ValueError("an RGBA transform runs on truecolour documents only")
    selection = document.selection
    rect = document.rect if selection is None else selection.bounds.intersect(document.rect)
    if rect.is_empty:
        return False
    changed = []
    for index, transform, placed in runs:
        pixels = document.layers[index].pixels
        result = rgba_region(transform, selection, placed=placed)(pixels, rect)
        if not np.array_equal(result, pixels[rect.slices()]):
            changed.append((index, result))
    if not changed:
        return False
    befores = []
    for index, result in changed:
        layer = document.layers[index]
        befores.append((index, layer.clone_content()))
        layer.pixels[rect.slices()] = result
        # touch() before record_snapshots, as in `apply_rgba_transform`.
        layer.touch()
    commands.record_snapshots(document, befores, description=description)
    return True


__all__ = [
    "PlacedRgbaTransform",
    "RgbaTransform",
    "apply_rgba_layers",
    "apply_rgba_transform",
    "rgba_region",
]
