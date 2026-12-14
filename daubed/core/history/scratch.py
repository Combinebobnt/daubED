"""Copy-on-first-touch pixel scratch storage for an in-progress stroke.

A paint tool opens one of these on mouse-press, calls `note()` for the region
about to be dirtied before each dab lands, and on mouse-release either reads
`window()` for the original pixels or calls `restore()` to put them back
wholesale (a stroke cancel). The point of the module is to avoid cloning an
entire layer for a three-pixel dab: `open_scratch()` picks between a
whole-layer clone and a per-tile scratch by size, so a huge canvas only pays
for the tiles a stroke actually touches.

Two implementations, same contract. `CloneScratch` captures the whole layer
up front (cheap enough below the size gate, and it is what a stroke cancel on
a small layer already did before this module existed). `TileScratch` copies
only the fixed-size tiles a stroke's `note()` calls actually cover, so its
`restore()` and `build()` costs scale with the edited region, not the canvas.
"""

from __future__ import annotations

from collections.abc import Iterator

import numpy as np

from daubed.core.geometry import Rect, bounding_rect_of_mask
from daubed.core.layer import Layer, PixelKind
from daubed.core.selection import pack_mask

#: layer.pixels.nbytes at or above this opens a TileScratch instead of
#: cloning the whole layer: past this size a full clone for a small stroke
#: is wasted work the tile scratch avoids.
CLONE_THRESHOLD_BYTES = 4 * 1024 * 1024

#: Tile edge length in pixels for TileScratch. A measured knob picked so a
#: max-size dab spans only a few tiles, not a constant with reasoning of
#: its own beyond that.
TILE_SIZE = 128


def open_scratch(layer: Layer) -> CloneScratch | TileScratch:
    """Pick a scratch implementation by the live layer's size in bytes."""
    if layer.pixels.nbytes >= CLONE_THRESHOLD_BYTES:
        return TileScratch(layer, tile_size=TILE_SIZE)
    return CloneScratch(before=layer.clone_content())


class CloneScratch:
    """Whole-layer clone taken at construction, for layers small enough that
    cloning costs nothing worth optimizing around.
    """

    def __init__(self, before: Layer) -> None:
        self._before = before

    @property
    def before(self) -> Layer:
        """The whole-layer clone taken at construction, for the tier chooser
        that falls back to a `SnapshotItem` below the size gate."""
        return self._before

    def note(self, rect: Rect) -> None:
        """No-op: the whole layer is already captured."""

    def window(self, rect: Rect) -> np.ndarray:
        """A read-only view into the clone. Frozen so a caller cannot mutate
        it and silently desync it from `TileScratch.window()`'s copy."""
        view = self._before.pixels[rect.slices()]
        view.flags.writeable = False
        return view

    def restore(self, layer: Layer) -> Rect | None:
        """Copy the whole clone back, matching the pre-existing whole-canvas
        stroke-cancel behavior this class replaces."""
        layer.pixels[:] = self._before.pixels
        return Rect.from_size(self._before.size)

    @property
    def touched_bounds(self) -> Rect | None:
        """Always the whole layer rect. The whole layer is captured at
        construction, so every pixel in it counts as already noted."""
        return Rect.from_size(self._before.size)

    @property
    def nbytes(self) -> int:
        return self._before.pixels.nbytes


class TileScratch:
    """Per-tile copy-on-first-touch scratch, for layers large enough that a
    whole-layer clone would be wasteful for a small stroke.
    """

    def __init__(self, layer: Layer, tile_size: int = TILE_SIZE) -> None:
        self._layer = layer
        self._tile_size = tile_size
        self._tiles: dict[tuple[int, int], np.ndarray] = {}

    # ------------------------------------------------------------------
    # Tile geometry
    # ------------------------------------------------------------------

    def _tile_rect(self, row: int, col: int) -> Rect:
        ts = self._tile_size
        size = self._layer.size
        x0 = col * ts
        y0 = row * ts
        w = max(0, min(ts, size.w - x0))
        h = max(0, min(ts, size.h - y0))
        return Rect(x0, y0, w, h)

    def _tiles_overlapping(self, rect: Rect) -> Iterator[tuple[int, int]]:
        if rect.is_empty:
            return
        ts = self._tile_size
        for row in range(rect.y // ts, (rect.bottom - 1) // ts + 1):
            for col in range(rect.x // ts, (rect.right - 1) // ts + 1):
                yield row, col

    # ------------------------------------------------------------------
    # Contract
    # ------------------------------------------------------------------

    def note(self, rect: Rect) -> None:
        """Capture every tile overlapping `rect` not already held, from the
        layer's current (still pre-edit, for a first touch) pixels."""
        for key in self._tiles_overlapping(rect):
            if key in self._tiles:
                continue
            row, col = key
            trect = self._tile_rect(row, col)
            captured = self._layer.pixels[trect.slices()].copy()
            captured.flags.writeable = False
            self._tiles[key] = captured

    def window(self, rect: Rect) -> np.ndarray:
        """Assemble `rect` from whichever noted tiles cover it, into a fresh,
        frozen array. Frozen so a caller cannot mutate it and silently desync
        it from `CloneScratch.window()`'s view."""
        shape = (rect.h, rect.w) if self._layer.kind is PixelKind.INDEX8 else (rect.h, rect.w, 4)
        out = np.empty(shape, dtype=np.uint8)
        for row, col in self._tiles_overlapping(rect):
            key = (row, col)
            assert key in self._tiles, (
                f"window({rect}) reaches tile {key}, which note() has never "
                "captured; callers must note() a rect before reading it"
            )
            trect = self._tile_rect(row, col)
            overlap = trect.intersect(rect)
            src = self._tiles[key]
            sy, sx = overlap.y - trect.y, overlap.x - trect.x
            dy, dx = overlap.y - rect.y, overlap.x - rect.x
            out[dy : dy + overlap.h, dx : dx + overlap.w] = src[
                sy : sy + overlap.h, sx : sx + overlap.w
            ]
        out.flags.writeable = False
        return out

    def restore(self, layer: Layer) -> Rect | None:
        """Write every noted tile's original content back. Touches only the
        noted tiles, never the whole layer: that narrowness is this class's
        entire reason to exist."""
        bounds = None
        for (row, col), pixels in self._tiles.items():
            trect = self._tile_rect(row, col)
            layer.pixels[trect.slices()] = pixels
            bounds = trect if bounds is None else bounds.union(trect)
        return bounds

    @property
    def touched_bounds(self) -> Rect | None:
        bounds = None
        for row, col in self._tiles:
            trect = self._tile_rect(row, col)
            bounds = trect if bounds is None else bounds.union(trect)
        return bounds

    @property
    def nbytes(self) -> int:
        return sum(pixels.nbytes for pixels in self._tiles.values())

    def build(self, layer: Layer) -> tuple[Rect, np.ndarray | None, np.ndarray] | None:
        """The release-time diff: original vs current pixels, compared one
        noted tile at a time so the cost follows the ink, not the bounding box.

        Returns `(bounds, packed, stored)` in `PixelDiffItem.stored`'s exact
        shape convention, tightened to the pixels that actually differ, or
        `None` if nothing noted ever actually changed.

        Unnoted tiles are skipped outright: an unnoted tile was never
        written, so it cannot differ. The one thing spanning the whole tightened bounds
        is the boolean change mask `PixelDiffItem` stores anyway. No RGBA copy
        of the bounds is ever made, because on a canvas-spanning diagonal
        stroke that copy (and the compare over it) was nearly all of release's
        cost while holding almost nothing but unnoted pixels.

        On rgba8 each pixel is compared and gathered as one `uint32` word
        through a view, which avoids a per-channel compare and the
        `any(axis=-1)` reduction after it. `stored` is filled one tile row at
        a time, from a band assembled out of the changed tiles' captured
        pixels, so its scratch memory is one band rather than anything the
        size of the bounds. Boolean indexing a band with its slice of the
        mask keeps `pack_mask`'s row-major order across the whole bounds.
        """
        ts = self._tile_size
        words = layer.kind is not PixelKind.INDEX8
        live = layer.pixels.view(np.uint32)[..., 0] if words else layer.pixels

        # Per tile row: (sub-rect in tile coordinates, the same in document
        # coordinates, the tile's change mask, its original pixels).
        changed: dict[int, list[tuple[Rect, Rect, np.ndarray, np.ndarray]]] = {}
        tight: Rect | None = None
        for (row, col), captured in self._tiles.items():
            trect = self._tile_rect(row, col)
            original = captured.view(np.uint32)[..., 0] if words else captured
            tile_mask = original != live[trect.slices()]
            sub = bounding_rect_of_mask(tile_mask)
            if sub.is_empty:
                continue
            sub_doc = sub.translated(trect.x, trect.y)
            tight = sub_doc if tight is None else tight.union(sub_doc)
            changed.setdefault(row, []).append((sub, sub_doc, tile_mask, original))
        if tight is None:
            return None

        mask = np.zeros((tight.h, tight.w), dtype=bool)
        for tiles in changed.values():
            for sub, sub_doc, tile_mask, _original in tiles:
                mask[sub_doc.translated(-tight.x, -tight.y).slices()] = tile_mask[sub.slices()]

        count = int(np.count_nonzero(mask))
        packed = None if count == tight.area else pack_mask(mask)

        out = np.empty(count, dtype=np.uint32 if words else np.uint8)
        filled = 0
        for row in sorted(changed):
            band_rect = Rect(tight.x, row * ts, tight.w, ts).intersect(tight)
            band_mask = mask[band_rect.translated(-tight.x, -tight.y).slices()]
            # Uninitialized on purpose: every True cell of band_mask lies in
            # some changed tile's sub-rect, and exactly those get filled below.
            band = np.empty(band_mask.shape, dtype=out.dtype)
            for sub, sub_doc, _tile_mask, original in changed[row]:
                band[sub_doc.translated(-band_rect.x, -band_rect.y).slices()] = original[
                    sub.slices()
                ]
            picked = band[band_mask]
            out[filled : filled + picked.size] = picked
            filled += picked.size

        stored = out.view(np.uint8).reshape(count, 4) if words else out
        return tight, packed, stored
