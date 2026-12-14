"""Another image or layer as the input to an operation: an owned snapshot.

A command that reads a second image (Match Colours measures one, Style
Transfer copies from one) takes a `SourceSnapshot`, never the live document.
Snapshots are copies, so nothing a later edit does can reach a run in flight.

`SourceChoice` is one row a source picker offers: a label and a lazy `load`,
so listing every open image costs nothing until one is chosen.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np

from daubed.core.document import Document, PixelKind, save_flatten


@dataclass(frozen=True, eq=False)
class SourceSnapshot:
    """`rgba` is an owned straight `(h, w, 4)` uint8 copy. `indices` (`(h, w)`
    uint8) and `palette_entries` (`(n, 4)` uint8) are set only when the
    source is indexed, for a consumer that can work in indices."""

    rgba: np.ndarray
    indices: np.ndarray | None = None
    palette_entries: np.ndarray | None = None

    @property
    def is_indexed(self) -> bool:
        return self.indices is not None


@dataclass(frozen=True, eq=False)
class SourceChoice:
    """One row of a source picker: what it shows, and how to take the snapshot.
    `key` is the object the row reads (an image or a layer), for a command
    that offers the same source again: a label carries a layer's position,
    so it names a different layer once the stack changes."""

    label: str
    load: Callable[[], SourceSnapshot]
    key: object = None


def _expand(indices: np.ndarray, palette) -> np.ndarray:
    """Indices as RGBA through `palette`, alpha 255 or 0 from `opaque_lut`
    (whether an index is drawn at all), so a duplicate of the transparent
    colour stays opaque where its index is. A partial tRNS alpha counts as
    opaque here: the snapshot answers which pixels a source shows, not how
    strongly they blend."""
    entries = np.zeros((256, 4), dtype=np.uint8)
    count = min(len(palette.entries), 256)
    entries[:count, :3] = np.asarray(palette.entries)[:count, :3]
    entries[:, 3] = np.where(palette.opaque_lut[:256], 255, 0)
    return entries[indices]


def _indexed_snapshot(indices: np.ndarray, palette) -> SourceSnapshot:
    owned = np.array(indices, dtype=np.uint8, copy=True)
    return SourceSnapshot(
        rgba=_expand(owned, palette),
        indices=owned,
        palette_entries=np.array(palette.entries, dtype=np.uint8, copy=True),
    )


def snapshot_document(document: Document) -> SourceSnapshot:
    """The visible composite of `document`, as `save_flatten` writes it."""
    flat = save_flatten(document)
    if document.kind is PixelKind.INDEX8:
        return _indexed_snapshot(flat.reshape(flat.shape[:2]), document.palette)
    return SourceSnapshot(rgba=np.array(flat, dtype=np.uint8, copy=True))


def snapshot_layer(document: Document, layer) -> SourceSnapshot:
    """`layer`'s stored pixels, ignoring its opacity slider and visibility,
    as Alpha from Layer does."""
    if document.kind is PixelKind.INDEX8:
        return _indexed_snapshot(layer.pixels.reshape(layer.pixels.shape[:2]), document.palette)
    return SourceSnapshot(rgba=np.array(layer.pixels, dtype=np.uint8, copy=True))


__all__ = ["SourceChoice", "SourceSnapshot", "snapshot_document", "snapshot_layer"]
