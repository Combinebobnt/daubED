"""Frame View: one layer shown on its own, with optional onion-skin ghosts.

**View state only.** A document's layers are its animation frames (see
`core/frames.py`), and `visible` decides what an animated save writes, so
showing one frame must never be done by hiding the others. Frame View is a
different picture of the same document: the active layer at full strength,
drawn even when it is hidden so a skipped frame stays inspectable, and
optionally its neighbours in the frame sequence faded underneath it.

**A layer's content, not a composite**, for the thumbnail's reason: a
frame's own opacity, blend mode and visibility say how it joins the stack,
and Frame View is looking at the frame rather than the stack. The expansion
is `render/layer_thumbnail.py`'s gather without the subsampling:
`palette.lut_premul[pixels]` for an indexed layer, `pack_premultiplied` for a
truecolour one. The transparent index renders transparent through its own
palette entry, so it need not be 0.

**Not routed through `DocumentCompositor`.** Its staleness fingerprint has no
term for which layer is active or which neighbours are ghosted, so it would
serve a stale buffer on a row change, and its indexed flatten ignores opacity
in any case.

**The cache key is `(revision, palette hash, kind)` per uid.** `revision`
moves on every pixel write, so an edited frame re-expands. The palette hash
is the part that is easy to leave out: a palette edit bumps no layer's
revision, so without it an indexed frame would keep its old colours.

**A stroke updates its own rect, not the whole frame.** Every stroke segment
touches the layer, and a full re-expansion of a 5000x5000 frame per mouse
move is far over a frame's budget. So `acknowledge` takes the same promise
`DocumentCompositor.invalidate(accounts_for=)` does, and the next fetch
re-expands only that rect. It is honoured only when the cached entry is
exactly one revision behind the first acknowledged touch, which is what
"nothing else changed" means for a cache that, unlike the compositor, is not
refreshed on every paint; anything else re-expands the whole layer.

**The cache holds at most `FRAME_CACHE_BUDGET` bytes**, one budget across
the shown frame, its onion ghosts and playback's frames, since all three are
the same entries. A 5000x5000 frame expands to 100 MB, and playback kept
every frame uncapped. Each paint ranks the frames by distance from the shown
one (`focus`), and an insert that does not fit evicts the farthest first.
The shown frame is always kept, even alone over the budget.

**A ghost that does not fit is not drawn**, and is found not to fit before
anything is expanded. Re-expanding it on every paint instead cost about 5.5 s
per repaint at onion 5+5 on 5000x5000, strokes included, and saved little
memory, since each one was still expanded during the paint.

**A tinted ghost keeps only its tinted copy**, so it costs one frame, not
two. The plain frame it came from is dropped once tinted, so a ghost that
becomes the shown frame is expanded again: slower stepping, never wrong.

**Nothing handed out in the current paint is ever freed during it.** An
image here views a numpy buffer, so evicting it between the fetch and the
`drawImage` would draw freed memory. What did not fit is held in a
transient list until `release()`, which the paint calls after drawing.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
from PyQt5.QtGui import QColor, QImage, QPainter

from daubed.core.document import Document
from daubed.core.frames import frame_position, frame_sequence
from daubed.core.geometry import Rect, Size
from daubed.core.layer import Layer, PixelKind
from daubed.core.palette import Palette
from daubed.render.buffers import BYTES_PER_PIXEL, ArgbBuffer, pack_premultiplied

#: Painted over a copy of a past frame with `SourceAtop`, so only its
#: colour moves and its alpha is left exactly as it was.
PAST_TINT = QColor(255, 96, 0, 128)
#: The future frames' counterpart: cool where the past is warm.
FUTURE_TINT = QColor(0, 128, 255, 128)

#: The most `FrameViewCache` keeps, in bytes: ten 5000x5000 frames.
FRAME_CACHE_BUDGET = 1 << 30

#: The rank of a uid `focus` did not name: evicted before any ranked one.
_UNRANKED = math.inf


@dataclass(frozen=True)
class OnionSkin:
    """How many neighbours to ghost, and how. Off by default."""

    enabled: bool = False
    before: int = 1
    after: int = 1
    opacity: float = 0.35
    tint: bool = True
    wrap: bool = False


def falloff(opacity: float, k: int, n: int) -> float:
    """The k-th (1-based) of `n` neighbours' opacity: nearer is stronger."""
    return opacity * (1.0 - k / (n + 1))


def onion_neighbours(
    doc: Document, active: int, before: int, after: int, wrap: bool = False
) -> tuple[list[int], list[int]]:
    """`(past, future)` layer indices around layer `active`, nearest first.

    Taken from `frame_sequence`, so a hidden layer is never a ghost. A
    hidden active layer sits between the nearest visible layers below and
    above it. With `wrap` the sequence is a loop; a layer is ghosted once,
    at its nearer distance (the past side on a tie), and never the active one.
    """
    sequence = frame_sequence(doc)
    count = len(sequence)
    position = frame_position(doc, active)
    if position is None:
        below = sum(1 for index in sequence if index < active)
        past_start, future_start = below - 1, below
    else:
        past_start, future_start = position - 1, position + 1

    def at(slot: int) -> int | None:
        if 0 <= slot < count:
            return sequence[slot]
        if wrap and count:
            return sequence[slot % count]
        return None

    past: list[int] = []
    future: list[int] = []
    seen = {active}
    for k in range(max(before, after)):
        for side, limit, slot in (
            (past, before, past_start - k),
            (future, after, future_start + k),
        ):
            if k >= limit or len(side) < k:
                # This side already stopped short: nothing farther joins it.
                continue
            index = at(slot)
            if index is not None and index not in seen:
                seen.add(index)
                side.append(index)
    return past, future


def playback_distances(doc: Document, shown: int) -> dict[int, int]:
    """Layer index -> ticks until playback reaches it from layer `shown` (0).

    Forward around the loop, as `frame_step` walks it, so the frame just
    shown is the farthest: under a byte cap that is the one to evict, since
    it is needed again only a whole loop later. A symmetric distance would
    evict the frame about to be shown instead, and miss on every tick.
    """
    sequence = frame_sequence(doc)
    count = len(sequence)
    position = frame_position(doc, shown)
    if position is None:
        # Hidden: the first frame above it is one tick away.
        below = sum(1 for index in sequence if index < shown)
        distances = {index: (slot - below) % count + 1 for slot, index in enumerate(sequence)}
    else:
        distances = {index: (slot - position) % count for slot, index in enumerate(sequence)}
    distances[shown] = 0
    return distances


def expand_layer(layer: Layer, palette: Palette | None) -> np.ndarray:
    """`layer`'s pixels as (h, w) uint32 ARGB32 premultiplied, full size."""
    if layer.kind is PixelKind.INDEX8:
        if palette is None:
            raise ValueError("an indexed layer needs its document's palette")
        return palette.lut_premul[layer.pixels]
    return pack_premultiplied(layer.pixels)


def _expand_into(buffer: ArgbBuffer, layer: Layer, palette, rect: Rect) -> None:
    window = rect.slices()
    if layer.kind is PixelKind.INDEX8:
        buffer.array[window] = palette.lut_premul[layer.pixels[window]]
    else:
        buffer.array[window] = pack_premultiplied(layer.pixels[window])


def tinted(image: QImage, colour: QColor) -> QImage:
    """A Qt-owned copy of `image` with `colour` laid over its own alpha."""
    copy = image.copy()
    painter = QPainter(copy)
    painter.setCompositionMode(QPainter.CompositionMode_SourceAtop)
    painter.fillRect(copy.rect(), colour)
    painter.end()
    return copy


class _Entry:
    """One frame, held either plain or as one tinted copy, never both."""

    __slots__ = ("key", "buffer", "tint", "tinted")

    def __init__(self, key: tuple, buffer: ArgbBuffer) -> None:
        self.key = key
        #: The plain expansion, or None once only the tinted copy is kept.
        self.buffer: ArgbBuffer | None = buffer
        #: `QColor.rgba()` of `tinted`, None while plain.
        self.tint: int | None = None
        self.tinted: QImage | None = None

    @property
    def image(self) -> QImage:
        return self.buffer.image if self.tinted is None else self.tinted

    def nbytes(self) -> int:
        if self.tinted is None:
            return self.buffer.array.nbytes
        return self.tinted.sizeInBytes()


class FrameViewCache:
    """`layer.uid -> expanded frame`, rebuilt only on a key miss, holding at
    most `budget` bytes (the shown frame excepted, see the module docstring).

    The images it hands out view buffers this cache owns, so they are valid
    until the next `focus()`, `release()` or `clear()`: use them within the
    paint that asked, as with `DocumentCompositor.composite()`.
    """

    def __init__(self, budget: int | None = None) -> None:
        self._entries: dict[int, _Entry] = {}
        #: uid -> (rect, revision before the first touch, latest revision).
        self._acknowledged: dict[int, tuple[Rect, int, int]] = {}
        #: None reads `FRAME_CACHE_BUDGET` at each use, so it can be patched.
        self._budget = budget
        self._nbytes = 0
        #: uid -> distance from the shown frame (0), set by `focus`.
        self._rank: dict[int, float] = {}
        #: uids whose images this paint has handed out: a plain one views this
        #: cache's buffer, so freeing it before the paint draws it is unsafe.
        self._handed: set[int] = set()
        #: Buffers that did not fit, kept alive until the paint has drawn them.
        self._transient: list[ArgbBuffer] = []

    def __len__(self) -> int:
        return len(self._entries)

    def __contains__(self, uid: object) -> bool:
        return uid in self._entries

    @property
    def budget(self) -> int:
        return FRAME_CACHE_BUDGET if self._budget is None else self._budget

    @property
    def nbytes(self) -> int:
        """What the kept entries hold: plain buffers or tinted copies."""
        return self._nbytes

    def focus(self, distances: Mapping[int, float]) -> None:
        """Start a paint: `distances` ranks uids by how far their frame is
        from the shown one (0). Releases the previous paint's images."""
        self.release()
        self._rank = dict(distances)

    def release(self) -> None:
        """The paint has drawn: drop what did not fit and unpin the rest."""
        self._handed.clear()
        self._transient.clear()

    @staticmethod
    def key(layer: Layer, palette_hash: int | None) -> tuple:
        # An RGBA layer never reads the palette, so its key must not move
        # when the palette does.
        kind = layer.kind
        return (
            layer.revision,
            palette_hash if kind is PixelKind.INDEX8 else None,
            kind,
        )

    def acknowledge(self, rect: Rect | None, layer: Layer) -> None:
        """`layer` was just touched, and `rect` (None: all of it) is all
        that changed. Call after the `touch()`, like the compositor's."""
        height, width = layer.pixels.shape[:2]
        whole = Rect(0, 0, width, height)
        rect = whole if rect is None else rect.intersect(whole)
        previous = self._acknowledged.get(layer.uid)
        if previous is None:
            if rect.is_empty:
                return
            self._acknowledged[layer.uid] = (rect, layer.revision - 1, layer.revision)
            return
        known, base, _ = previous
        union = known if rect.is_empty else known.union(rect)
        self._acknowledged[layer.uid] = (union, base, layer.revision)

    def forget_acknowledgements(self) -> None:
        """Something changed that no acknowledgement covers: the safe
        reading is a full re-expansion of anything that moved."""
        self._acknowledged.clear()

    def image(
        self, layer: Layer, palette: Palette | None, palette_hash: int | None = None
    ) -> QImage:
        """The expanded frame for `layer`, rebuilding it on a miss."""
        entry, key = self._lookup(layer, palette, palette_hash)
        if entry is not None and entry.tinted is not None:
            # Only the tinted copy was kept: the plain frame is rebuilt.
            self._evict(layer.uid)
            entry = None
        if entry is None:
            keep = self._make_room(self._frame_nbytes(layer), layer.uid)
            entry = self._build(layer, palette, key, keep)
        self._handed.add(layer.uid)
        return entry.image

    def ghost(
        self,
        layer: Layer,
        palette: Palette | None,
        colour: QColor | None,
        palette_hash: int | None = None,
    ) -> QImage | None:
        """`layer`'s frame with `colour` laid over it (None: plain), or None
        when it does not fit the budget and should not be drawn."""
        entry, key = self._lookup(layer, palette, palette_hash)
        rgba = None if colour is None else colour.rgba()
        if entry is not None and entry.tint != rgba and entry.tinted is not None:
            self._evict(layer.uid)
            entry = None
        if entry is None:
            if not self._make_room(self._frame_nbytes(layer), layer.uid):
                return None
            entry = self._build(layer, palette, key, keep=True)
        if entry.tint != rgba:
            self._tint(layer.uid, entry, colour)
        self._handed.add(layer.uid)
        return entry.image

    @staticmethod
    def _frame_nbytes(layer: Layer) -> int:
        height, width = layer.pixels.shape[:2]
        return width * height * BYTES_PER_PIXEL

    def _tint(self, uid: int, entry: _Entry, colour: QColor) -> None:
        """Replace `entry`'s plain buffer with its tinted copy, in place:
        the two are the same size, so nothing else need move."""
        image = tinted(entry.buffer.image, colour)
        self._nbytes += image.sizeInBytes() - entry.buffer.array.nbytes
        if uid in self._handed:
            self._transient.append(entry.buffer)
        entry.buffer = None
        entry.tint = colour.rgba()
        entry.tinted = image

    def _make_room(self, nbytes: int, uid: int) -> bool:
        """Evict until `nbytes` more fits, and say whether it does.

        Only frames farther than `uid`'s from the shown frame go, farthest
        first, and nothing this paint has handed out. Nothing is evicted
        when that is not enough, except for the shown frame itself, which
        always fits.
        """
        budget = self.budget
        if self._nbytes + nbytes <= budget:
            return True
        rank = self._rank.get(uid, _UNRANKED)
        victims = []
        for other, entry in self._entries.items():
            other_rank = self._rank.get(other, _UNRANKED)
            farther = other != uid and (other_rank > rank or other_rank == _UNRANKED)
            if farther and other not in self._handed:
                victims.append((-other_rank, other, entry.nbytes()))
        victims.sort(key=lambda victim: victim[0])
        shown = rank == 0
        freeable = sum(victim[2] for victim in victims)
        if not shown and self._nbytes + nbytes - freeable > budget:
            return False
        for _, other, _ in victims:
            if self._nbytes + nbytes <= budget:
                break
            self._evict(other)
        return shown or self._nbytes + nbytes <= budget

    def _evict(self, uid: int) -> None:
        entry = self._entries.pop(uid, None)
        if entry is None:
            return
        self._nbytes -= entry.nbytes()
        self._acknowledged.pop(uid, None)
        if uid in self._handed and entry.buffer is not None:
            # Its image may still be drawn by this paint: keep it alive.
            self._transient.append(entry.buffer)

    def _lookup(
        self, layer: Layer, palette: Palette | None, palette_hash: int | None
    ) -> tuple[_Entry | None, tuple]:
        """`(entry, key)`: the kept entry if still current, plain or tinted,
        else None with any stale entry evicted."""
        if palette_hash is None and palette is not None:
            palette_hash = hash(palette)
        key = self.key(layer, palette_hash)
        acknowledged = self._acknowledged.pop(layer.uid, None)
        entry = self._entries.get(layer.uid)
        if entry is None:
            return None, key
        if entry.key == key:
            return entry, key
        height, width = layer.pixels.shape[:2]
        if (
            entry.buffer is not None
            and acknowledged is not None
            and entry.key[1:] == key[1:]
            and entry.key[0] == acknowledged[1]
            and acknowledged[2] == layer.revision
            and entry.buffer.size == Size(width, height)
        ):
            _expand_into(entry.buffer, layer, palette, acknowledged[0])
            entry.key = key
            return entry, key
        self._evict(layer.uid)
        return None, key

    def _build(
        self, layer: Layer, palette: Palette | None, key: tuple, keep: bool
    ) -> _Entry:
        """Expand `layer`, kept or (`keep` false) only until `release()`.
        Room is made first, so the buffer never sits beside what it replaces."""
        height, width = layer.pixels.shape[:2]
        buffer = ArgbBuffer(Size(width, height))
        if width and height:
            buffer.array[...] = expand_layer(layer, palette)
        entry = _Entry(key, buffer)
        if keep:
            self._entries[layer.uid] = entry
            self._nbytes += buffer.array.nbytes
        else:
            self._transient.append(buffer)
        return entry

    def prune(self, keep) -> None:
        """Drop every entry whose uid is not in `keep`, bounding the cache
        by what one paint shows rather than by every frame ever shown."""
        for uid in [uid for uid in self._entries if uid not in keep]:
            self._evict(uid)

    def clear(self) -> None:
        self._entries.clear()
        self._acknowledged.clear()
        self._nbytes = 0
        self._rank = {}
        self.release()
