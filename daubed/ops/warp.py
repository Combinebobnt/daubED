"""Run the same full-source inverse gather for a preview and an undoable edit.

The selection restricts destinations only. A warp has no finite read halo, so
unlike a placed kernel each tile gathers from the whole original layer. Tile
size counts output samples, with an optional document-pixel cap, bounding
sampler and selection scratch even when the requested window is minified.
Apply stages bytes until the last cancel point, then publishes once.
"""

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from daubed.core.edges import EdgeBehaviour
from daubed.core.geometry import Rect, align_to_grid
from daubed.core.history import commands
from daubed.core.progress import Progress, check_cancelled
from daubed.core.warp import BILINEAR, InverseMap, sample_warp
from daubed.ops.kernel import masked_candidate, write_rect_for

_TILE_SAMPLES = 128


@dataclass(frozen=True)
class Warp:
    """An immutable sampling request. A missing mapper means global identity."""

    mapper: InverseMap | None
    edge: EdgeBehaviour = EdgeBehaviour.CLAMP
    sampling: str = BILINEAR
    clear_index: int | None = None
    box_mix: int = 0
    edge_x: EdgeBehaviour | None = None


@dataclass(frozen=True)
class Gather:
    """A tile renderer with a full-source read and a bounded output footprint."""

    render: Callable[[np.ndarray, Rect, int], np.ndarray] | None
    tile_samples: int = _TILE_SAMPLES
    tile_pixels: int | None = None


def _as_gather(warp: Warp | Gather) -> Gather:
    if isinstance(warp, Gather):
        return warp
    if warp.mapper is None:
        return Gather(None)

    def render(source, tile, step):
        return sample_warp(source, tile, warp.mapper, step=step, edge=warp.edge,
                           sampling=warp.sampling, clear_index=warp.clear_index,
                           box_mix=warp.box_mix, edge_x=warp.edge_x)

    return Gather(render, _TILE_SAMPLES)


def warp_window(source, selection, warp: Warp | Gather, rect: Rect, step: int = 1, *,
                progress: Progress | None = None) -> np.ndarray:
    """Return final layer bytes on `rect`'s grid, including selection masking."""
    if step < 1:
        raise ValueError("warp step must be positive")
    check_cancelled()
    final = source[rect.y:rect.bottom:step, rect.x:rect.right:step].copy()
    gather = _as_gather(warp)
    if gather.render is None:
        return final
    height, width = source.shape[:2]
    bounds = write_rect_for(Rect(0, 0, width, height), selection)
    region = align_to_grid(rect.intersect(bounds), rect, step)
    if region.is_empty:
        return final
    samples = gather.tile_samples
    if gather.tile_pixels is not None:
        samples = min(samples, max(1, gather.tile_pixels // step))
    span = samples * step
    total = ((region.h + span - 1) // span) * ((region.w + span - 1) // span)
    done = 0
    if progress is not None:
        progress.report(0, total)
    for y in range(region.y, region.bottom, span):
        for x in range(region.x, region.right, span):
            check_cancelled()
            w, h = min(span, region.right - x), min(span, region.bottom - y)
            if gather.tile_pixels is not None:
                # End on the last sampled pixel, even when step exceeds the bound.
                w, h = w - (w - 1) % step, h - (h - 1) % step
            tile = Rect(x, y, w, h)
            candidate = gather.render(source, tile, step)
            left, top = (x - rect.x) // step, (y - rect.y) // step
            h, w = candidate.shape[:2]
            slot = final[top:top+h, left:left+w]
            slot[...] = masked_candidate(slot, candidate, selection, tile, step)
            if progress is not None:
                done += 1
                progress.report(done, total)
    check_cancelled()
    return final


def warp_preview(document, warp: Warp | Gather):
    source = document.layers[document.active_index].pixels
    selection = document.selection

    def render(rect: Rect, step: int = 1) -> np.ndarray:
        return warp_window(source, selection, warp, rect, step)

    return render


def apply_warp(document, warp: Warp | Gather, *, description: str, progress: Progress,
               before_write: Callable[[], None] | None = None) -> bool:
    """`before_write` runs once the gather is done and before anything is
    written, so a cancel or a refusal raised there leaves the layer alone."""
    rect = write_rect_for(document.rect, document.selection)
    gather = _as_gather(warp)
    if gather.render is None or rect.is_empty:
        return False
    index = document.active_index
    layer = document.layers[index]
    pixels = layer.pixels
    final = warp_window(pixels, document.selection, gather, rect, progress=progress)
    if before_write is not None:
        before_write()
    original = pixels[rect.slices()]
    if np.array_equal(original, final):
        return False
    check_cancelled()
    before = layer.clone_content()
    check_cancelled()
    original[...] = final
    layer.touch()
    commands.record_snapshot(document, before, index, description=description)
    return True
