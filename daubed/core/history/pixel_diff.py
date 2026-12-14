"""Bounding-box + packed-mask pixel diff undo item, with apply-and-swap serving both
undo and redo."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np

from daubed.core.geometry import Rect
from daubed.core.history.item import HistoryError, HistoryItem
from daubed.core.layer import PixelKind

if TYPE_CHECKING:  # pragma: no cover - import cycle, typing only
    from daubed.core.document import Document


@dataclass(eq=False)
class PixelDiffItem(HistoryItem):
    """A region of one layer's pixels, held as a single buffer that swaps
    places with what is currently in the layer.

    **One buffer, not a before/after pair.** `stored` always holds the pixels
    that are *not* currently in the layer. Undoing reads what is there now,
    writes `stored` in, and keeps the just-read values as the new `stored`, so
    the following redo has exactly what it needs without a second buffer. This
    is what "apply-and-swap" names: `forward` selects nothing about *which*
    pixels get written, since the swap is the same operation read backwards.

    **No `scalars` field, on purpose.** `SnapshotItem` carries one so a moved
    selection and its pixels land in a single undo press; this tier's only
    caller with that combined need still records a whole-layer snapshot
    instead, so an unused `scalars` field here would just be a way for a
    future edit to desync `nbytes` from what actually gets evicted.

    `packed` is a row-packed bit mask over `bounds`, built and read with
    `pack_mask`/`unpack_mask` from `daubed.core.selection`, with `None`
    meaning every pixel in `bounds` is covered. `stored`'s shape is `(n,)` for
    an index8 layer or `(n, 4)` for rgba8, where `n` is the number of covered
    pixels, in the same row-major order `pack_mask` and boolean indexing both
    use, so the two never need reconciling.

    **An rgba8 pixel moves as one `uint32` word**, through a view, rather than
    as four bytes under a 3-D boolean index: on a 1.6 Mpx brush-stroke undo
    that took an apply from 8 ms to 0.5 ms. A fragmented mask moves through
    flat offsets instead of a boolean index (`_fragmented` decides), since
    boolean indexing branches per pixel: on a random 50% mask that is 10 ms
    against 2 ms. A layer whose memory layout cannot take either shortcut falls back to
    boolean indexing on its bytes, which writes through any view.
    """

    layer_uid: int
    bounds: Rect
    packed: np.ndarray | None
    stored: np.ndarray
    description: str = "Edit"

    # Which direction this item was last applied in, so a second call in the
    # same direction raises instead of silently corrupting `stored`. None
    # means it has never been applied, and either direction is legal.
    _last_forward: bool | None = field(default=None, init=False, repr=False)

    def apply(self, document: Document, *, forward: bool) -> None:
        if self._last_forward is not None and forward == self._last_forward:
            raise HistoryError(
                "cannot replay a pixel diff: it was already applied "
                f"{'forward' if forward else 'backward'}, and apply() must "
                "alternate directions"
            )

        index = document.layer_index_by_uid(self.layer_uid)
        if index is None:
            raise HistoryError(
                f"cannot replay a pixel diff: no layer with uid {self.layer_uid} "
                "is in this document"
            )
        target = document.layers[index]

        bounds = self.bounds
        if (
            bounds.x < 0
            or bounds.y < 0
            or bounds.right > target.size.w
            or bounds.bottom > target.size.h
        ):
            raise HistoryError(
                f"cannot replay a pixel diff: bounds {bounds} do not fit inside "
                f"the layer's {target.size.w}x{target.size.h} pixels"
            )

        # unpackbits yields only 0 and 1, so a bool view is exact; count= drops row padding.
        mask = (
            None
            if self.packed is None
            else np.unpackbits(self.packed, axis=1, count=bounds.w).view(np.bool_)
        )
        count = bounds.area if mask is None else int(np.count_nonzero(mask))
        expected = (count,) if target.kind is PixelKind.INDEX8 else (count, 4)
        if self.stored.shape != expected:
            raise HistoryError(
                f"cannot replay a pixel diff: stored is {self.stored.shape}, the "
                f"layer's {target.kind.value} pixels at this mask need {expected}"
            )

        pixels = target.pixels
        stored = np.ascontiguousarray(self.stored)
        # A uint32 view needs only a contiguous channel axis; scratch.build relies on the same.
        words = target.kind is PixelKind.RGBA8 and pixels.strides[-1] == 1
        if words:
            live = pixels.view(np.uint32)[..., 0]
            stored = stored.view(np.uint32)[:, 0]
        else:
            live = pixels

        if mask is not None and live.flags.c_contiguous and _fragmented(self.packed):
            current = _swap_index(live, bounds, mask, stored)
        else:
            current = _swap_bool(live[bounds.slices()], mask, stored)
        self.stored = (
            current.view(np.uint8).reshape(expected) if words else current.reshape(expected)
        )
        self._last_forward = forward

        # The layer's touch() is the whole of the fingerprint's change, and it
        # comes before the caller's invalidate, which records this revision.
        # No document.touch(): a diff changes one layer's pixels, the forward
        # edit it reverses never bumped Document.revision either, and a bump
        # here would defeat the narrow invalidate `damage` exists for.
        target.touch()

    @property
    def damage(self) -> tuple[int, Rect]:
        """The layer and the bounds this diff writes, in both directions."""
        return (self.layer_uid, self.bounds)

    @property
    def nbytes(self) -> int:
        """What this item costs the stack's budget.

        The swap never changes any array's size, so an item's cost is fixed
        at construction.
        """
        return self.stored.nbytes + (0 if self.packed is None else self.packed.nbytes)


#: Above this share of partial packed bytes, a mask counts as fragmented. Untuned:
#: both swaps give identical results, so it decides only which one is faster.
_FRAGMENTED = 0.5


def _fragmented(packed: np.ndarray) -> bool:
    """Whether most of the mask's nonzero packed bytes are partial (not 0xFF).

    Boolean indexing branches per cell, so a scattered mask (random, spray)
    mispredicts and runs about 5x slower than on a brush stroke's long runs.
    """
    nonzero = np.count_nonzero(packed)
    return bool(nonzero - np.count_nonzero(packed == 0xFF) > _FRAGMENTED * nonzero)


def _swap_bool(window: np.ndarray, mask: np.ndarray | None, stored: np.ndarray) -> np.ndarray:
    """Gather `window`'s pixels under `mask` (all of it if None), then write
    `stored` there. Fastest on run-shaped masks; works on any memory layout."""
    if mask is None:
        current = window.copy()
        window[...] = stored.reshape(window.shape)
        return current
    current = window[mask]  # boolean indexing already copies
    window[mask] = stored
    return current


def _swap_index(live: np.ndarray, bounds: Rect, mask: np.ndarray, stored: np.ndarray) -> np.ndarray:
    """`_swap_bool` through flat offsets into the row band, with no per-pixel
    branch. `live` must be C-contiguous, or the reshape below is a copy and the
    write never reaches the layer."""
    wide = np.zeros((bounds.h, live.shape[1]), dtype=np.bool_)
    wide[:, bounds.x : bounds.right] = mask
    flat = live[bounds.y : bounds.bottom].reshape(-1)
    at = np.flatnonzero(wide)
    current = flat.take(at)
    flat[at] = stored
    return current
