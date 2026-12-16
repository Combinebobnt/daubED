"""`DocumentCompositor`: the seam between a Document and something that can
draw it.

The core of the public surface is two methods, deliberately:

    invalidate(rect=None)      mark a region (or everything) as needing work
    composite() -> QImage      bring the buffer up to date and hand it over

Beside them sit three members for the split cache (below):
`split_cache_listener`, `split_cache_nbytes` and `release_split_cache()`.

Dirty-rect tracking costs almost nothing here because `core.flatten` already
takes a `rect`: it was built in specifically so this would be cheap.
The point is not speed at this size; it is that the "recomposite only
what changed" seam is real code with tests rather than an aspiration to be
retrofitted once a brush is slow.

**The staleness fingerprint.** Dirty-rect tracking is only correct if every
mutation is followed by an `invalidate()`, and nothing enforces that. So the
compositor also records `(doc.revision, [(layer.uid, layer.revision), ...])`
and forces a full recomposite whenever it does not match. A redundant flatten
costs milliseconds; a missed `invalidate()` shows the user pixels that are not
in their document, and they have no way to tell. `Layer.uid`/`revision` exist
for exactly this: they were chosen over a Qt-side display cache on these
grounds.

The fingerprint covers layer *reordering* too, since the list order is part of
it: two layers swapped have the same uids and revisions but not the same
sequence.

**Why `invalidate()` takes `accounts_for`.** That safe reading has a cost a
paint tool cannot pay. `Layer.touch()` bumps `revision`, `revision` is in the
fingerprint, so a stroke that touches its layer once per mouse-move throws away
the narrow rect it just asked for and recomposites the whole document instead.
Measured on this machine when this was written: a full recomposite of a
1024x1024 RGBA document was **146 ms** and a 5000x5000 one **4.5 s**, against
0.02-0.04 ms flat for the narrow-rect path at every size tried. Banding (below)
has since cut the full figure: re-measured
2026-09-28, a two-layer 1024x1024 RGBA document recomposites in about **20 ms**
against about 0.05 ms for a small rect, so a narrow rect still wins by several
hundred times. So a caller that knows *exactly* what it
changed can say so, and keep its rect.

**The same for a list change nobody can see.** Adding a blank layer changes
the uid sequence and the document revision, so it used to cost a full
recomposite (seconds at 5000x5000 with several layers) for a picture that
did not change. `invalidate(inserted=..., removed=...)` acknowledges one such
change, and the prediction replays it on the stored sequence. Each call is
one revision step, so acknowledging one edit twice degrades silently to the
full recomposite, the same trap as a misplaced `accounts_for`.

**And for a display field.** An opacity, blend mode or visibility change
writes no pixel, yet it bumps both the layer's and the document's revision,
so dragging the Opacity slider used to recomposite the whole canvas per tick.
`invalidate(field_change=layer)` acknowledges one such change: one document
revision step, like a list change, plus the layer's new revision. The rect is
the layer's alpha coverage bbox, since a pixel the layer does not cover
composites identically whatever its opacity, mode or visibility. The bbox is
cached per uid and carried to each new revision without a rescan, on the
same trust as `accounts_for`: every acknowledged pixel write unions its rect
into it (new coverage lies within the old plus the rect written), and any
prediction miss drops the whole cache. Because a field change bumps the
layer's revision exactly once, one that does not follow on from the last
revision known for the layer means a pixel write nobody acknowledged, and it
falls back to the full recomposite rather than trusting a stale bbox.
Indexed documents always take the full recomposite for a field change.

**The split cache: a slider drag recomposites one layer, not the stack.**
Even narrowed to its coverage, an opacity tick on a dense layer recomposites
every layer over that bbox. So the first such composite over more than
`SINGLE_CALL_BANDS` bands keeps, per band, the float planes of the layers
below the changed layer and of those above it, and each later tick loads
only the changed layer between them.

- **The prefix is always reusable.** The layers below composite in order
  from an empty backdrop, and the planes they leave are exactly the state
  the loop would reach, so compositing the changed layer over a copy of them
  continues that loop unchanged, whatever its mode.
- **The suffix only when every live layer above is Normal.** Normal "over" is
  associative, so the layers above pre-composited over nothing and laid over
  the result in one premultiplied "over" give the same picture. A blend mode
  reads its own backdrop, so one non-Normal layer above makes the suffix
  depend on the changed layer; then the layers above loop as usual.
- **Float32, never rounded to uint8.** A backdrop rounded to bytes can put
  the final alpha one step off, and with colour one off as well the
  premultiplied byte lands two off, outside the display's one-step pin.
  Ties still replay the whole stack's visible layers in float64.

The cache is keyed on the changed layer's uid, every other layer's `(uid,
revision)` in order, the size, the kind and the rect, so it is valid
whatever happens to the changed layer itself and drops itself on any other
change. It is never built past `SPLIT_CACHE_MAX_BYTES`, and an owner
releases it once it goes idle (`split_cache_listener`), since a combo or
wheel change has no end event to release it on.

The safe default is preserved rather than weakened. An acknowledgement names
one layer at one revision; a change the acknowledgements do not exactly predict
(a forgotten `invalidate()`, an acknowledgement of the wrong layer, a
reorder, a palette edit, a resize, a document-level bump) still forces the
full recomposite it always did.

**Why the dirty region is several rects.** One rect that every `invalidate()`
unions into is a bounding box, and a mirrored stroke's copies sit at opposite
edges: a dab near a corner, mirrored across both centre lines, dirtied nearly
the whole document for four small squares written. So the pending region is
a short list. A new rect merges with a pending one when their bounding box
holds at most `MERGE_SLACK_PX` pixels more than the two together, which
covers containment and overlap, and stands for the fixed cost of one more
`_composite_rect` call (about 0.05 ms, roughly 4000 pixels of three-layer
compositing). A merged rect is tried against the rest again, since it can now
sit within slack of a third, and past `MAX_DIRTY_RECTS` the pair that wastes
least merges. The rects may overlap: `_composite_rect` is idempotent over an
unchanged document, so nothing is ever split. Measured 2026-10-12 on three
dense truecolour layers, a size-17 Brush dragged 5 px per event near a
corner, per event (the invalidates plus the composite, median): mirrored
across both lines, 7.5 ms fell to 0.24 ms at 1024x1024 and 79 ms to 0.24 ms
at 4096x4096, where 15.8 million recomposited pixels became 1,596; across one
line at 4096x4096, 0.91 ms fell to 0.12 ms; unmirrored it is 0.06 ms either
way. `dirty_rect` is still the bounding box of the lot, and a wrong slack
costs time, never correctness. The split cache (above) runs only when the
region is exactly its one rect, as it always did: a pending stroke plus a
field tick was a union that missed it too.

**Why a recomposite runs in bands.** Every intermediate a backend allocates
is the size of the region it is handed; through the float64 reference a whole
5000x5000 canvas was a transient of about 0.95 GB for one layer and 4.4 GB
for eight. So `_composite_rect` splits a large rect into horizontal bands of
about `BAND_PIXELS` pixels, and the transient follows the band rather than
the dirty rect. It is faster too, because a small band's intermediates stay
in cache: with the float32 display path (`render/fast_rgba.py`), an eight
layer 5000x5000 full recomposite measured about 0.5 s banded at `1 << 16` or
`1 << 18` against 1.1 s in one call. A rect of at most `SINGLE_CALL_BANDS`
bands is one call instead, since a brush drag's rect only pays the per-call
cost more often when split. Every operation in both backends is per-pixel,
so the banded output is byte-identical to one call, which the tests check
rather than assume.

**Why truecolour bands run on a pool.** numpy releases the GIL for a band's
array work, so `render/band_pool.py` runs a banded truecolour recomposite's
bands on a shared pool of up to four threads, and the split cache's ticks
with it. On an eight-layer dense 5000x5000 stack, best of five, the 1.6 Mpx
rect an undo recomposites fell from about 52 ms to 15 ms, and the whole canvas
from about 790 ms to 210 ms. A split-cache tick gains far less (about 1.2x):
it copies cached planes for little arithmetic, so it is memory-bound. Each
band writes only its own rows and the composite waits for every band, so the
output is byte-identical to the serial loop, which the tests pin at several
worker counts. A rect of at most `SINGLE_CALL_BANDS`
bands stays one inline call, so a brush drag pays nothing for the pool, and
an indexed composite stays serial: it is exact, and an indexed image is
dominantly 128x128, where there is nothing to win.

**The index buffer: an intermediate kept, not an override.** An indexed
composite flattens to indices and then gathers them through the palette.
The indices are written into a canvas-sized `uint8` buffer, over the same
rect as the ARGB pixels and on the same path, so `indices` is exact after
every `composite()`, narrow rects included (the split cache is truecolour
only, so every indexed write goes through `_composite_rect`). A display-time
palette view (a Doom COLORMAP row, a palette cycle) regathers these indices
through its own LUT. It is never applied here: the fingerprint, the dirty
rect and `composite()`'s image stay a truthful picture of the document,
which the document strip's thumbnail cache relies on. `serial` moves on
every write to either buffer, so a consumer keyed on it cannot miss a
recomposite that left the fingerprint alone, such as a plain
`invalidate(rect)`.

**Lifetime.** `composite()`'s return value is valid only within the call that
asked for it (see `render/buffers.py`). Call it inside `paint()`; never cache
it on a widget. `indices` follows the same rule.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

import numpy as np
from PyQt5.QtGui import QImage

from daubed import perf_trace
from daubed.core.document import Document
from daubed.core.geometry import Rect, bounding_rect_of_mask
from daubed.core.layer import BlendMode, Layer, PixelKind
from daubed.core.layer_tree import compile_stack
from daubed.render.band_pool import run_bands
from daubed.render.buffers import ArgbBuffer
from daubed.render.composite_indexed import composite_indexed
from daubed.render.composite_rgba import composite_rgba
from daubed.render.fast_rgba import accumulate, finalise, tie_filter

#: Pixels per band of a recomposite. See the module docstring on why a rect
#: is split at all; the value trades a little per-call overhead for memory.
BAND_PIXELS = 1 << 16

#: A rect of at most this many bands composites in one call: a brush drag's
#: rect pays a fixed cost per call that banding would multiply.
SINGLE_CALL_BANDS = 4

#: The most the split cache may hold. A cache that would need more is not
#: built; eight dense 5000x5000 layers need about 763 MiB.
SPLIT_CACHE_MAX_BYTES = 1 << 30

#: Two pending rects merge when their bounding box holds at most this many
#: pixels more than the pair: about what one more `_composite_rect` call costs.
MERGE_SLACK_PX = 4096

#: The most rects the pending region holds. Past it the cheapest pair merges.
MAX_DIRTY_RECTS = 8

#: The `perf_owner` tag whose passes the perf trace sees classified.
PERF_OWN = "canvas"

_F32_ONE = np.float32(1.0)


@dataclass
class _SplitCache:
    """Per band of `rect`, the float planes of the layers below the split
    layer and, when every live layer above is Normal, of those above. None
    for a band nothing on that side covers."""

    uid: int
    key: tuple
    rect: Rect
    rows: int
    above_normal: bool
    below: list = field(default_factory=list)
    above: list = field(default_factory=list)

    @property
    def nbytes(self) -> int:
        return sum(p.nbytes for p in self.below + self.above if p is not None)


def document_fingerprint(document: Document) -> tuple:
    """The staleness fingerprint for `document`: revision, size, kind, palette
    hash by value, and every `(layer.uid, layer.revision)` pair in order, so a
    reorder changes the fingerprint even though no uid or revision does.

    Module-level so a caller with no compositor of its own, such as a
    thumbnail cache keyed on a document that may never have been composited,
    can fingerprint it without duplicating this tuple's shape.
    """
    return (
        document.revision,
        document.size,
        document.kind,
        # id() of the palette is not enough: Palette is frozen and
        # value-immutable, so an edit produces a *different object* with
        # different contents, and its own __hash__ covers the contents.
        None if document.palette is None else hash(document.palette),
        # (uid, revision) only: every scalar field that affects display,
        # `visible` included, goes through Layer.set_field, which bumps
        # revision. Listing fields individually here would be a second
        # place to forget one.
        tuple((layer.uid, layer.revision) for layer in document.layers),
    )


class DocumentCompositor:
    """Keeps an ArgbBuffer in step with a Document."""

    def __init__(self, document: Document) -> None:
        self._document = document
        self._buffer = ArgbBuffer(document.size)
        # The flattened indices behind the ARGB buffer, indexed documents
        # only. See the module docstring.
        self._indices: np.ndarray | None = None
        # Bumped on every write to the buffers.
        self._serial = 0
        self._fingerprint: tuple | None = None
        # uid -> revision, for the changes a caller has explicitly accounted
        # for since the last composite. Keyed by uid so a stroke's several
        # segments collapse to the latest revision rather than accumulating
        # stale pairs: a stale pair would make the prediction miss and fall
        # back to a full recomposite *silently*, which reads as "the narrow
        # rect does not work" rather than as an error.
        self._acknowledged: dict[int, int] = {}
        # Acknowledged list changes since the last composite, in order, one
        # per document revision: (uids that left, (index, uid, revision) of
        # each arrival). None in place of an index when the arrival was not in
        # the document, which makes the prediction miss.
        self._structural: list[tuple[tuple[int, ...], tuple]] = []
        # Field acknowledgements since the last composite: one document
        # revision step each, and whether any broke its layer's revision chain.
        self._field_steps = 0
        self._field_broken = False
        # uid -> (revision, rect): the layer's alpha coverage bbox, which is
        # what a field change dirties. See the module docstring.
        self._coverage: dict[int, tuple[int, Rect]] = {}
        # The layers a field change was acknowledged for since the last
        # composite, and the split cache that may be built for one of them.
        self._field_uids: set[int] = set()
        self._split: _SplitCache | None = None
        #: Called after every composite that built or used the split cache,
        #: so an owner can release it once the gesture goes idle.
        self.split_cache_listener: Callable[[], None] | None = None
        #: While recording, a tagged compositor reports each pass to the perf
        #: trace: `PERF_OWN` (the canvas's) under how much it redid, any other
        #: tag (a borrower's, set for its call) under the tag. None: nothing.
        self.perf_owner: str | None = None
        # True until the first composite after an allocation, for the trace.
        self._allocated = True
        # Start fully dirty: a freshly allocated buffer is zeroed, which is a
        # perfectly valid image (transparent) and therefore indistinguishable
        # from a correctly composited one. Nothing may assume it is up to date.
        # The pending region, empty when current. Only `_mark_dirty` adds to it.
        self._dirty: list[Rect] = [document.rect]

    # ------------------------------------------------------------------
    # Access
    # ------------------------------------------------------------------

    @property
    def document(self) -> Document:
        return self._document

    @property
    def size(self):
        return self._buffer.size

    @property
    def dirty_rect(self) -> Rect | None:
        """The bounding box of the region pending recomposite, or None if the
        buffer is current. Exposed for tests; call sites should not need it."""
        if not self._dirty:
            return None
        bounds = self._dirty[0]
        for rect in self._dirty[1:]:
            bounds = bounds.union(rect)
        return bounds

    @property
    def dirty_rects(self) -> tuple[Rect, ...]:
        """The rects pending recomposite, in the order `composite()` will
        take them, empty if the buffer is current. They may overlap."""
        return tuple(self._dirty)

    @property
    def indices(self) -> np.ndarray | None:
        """The flattened indices behind the last composite, read-only and
        canvas-sized, or None for a truecolour document (or before the first
        composite). Valid only within the call that ran `composite()`."""
        if self._indices is None:
            return None
        view = self._indices.view()
        view.flags.writeable = False
        return view

    @property
    def fingerprint(self) -> tuple | None:
        """The document fingerprint the last composite brought the buffer to,
        or None before the first one."""
        return self._fingerprint

    @property
    def serial(self) -> int:
        """A count of writes to the buffers: equal serials mean equal pixels
        and indices. See the module docstring."""
        return self._serial

    # ------------------------------------------------------------------
    # Invalidation
    # ------------------------------------------------------------------

    def invalidate(
        self,
        rect: Rect | None = None,
        *,
        accounts_for: Layer | None = None,
        inserted: Sequence[Layer] = (),
        removed: Sequence[Layer] = (),
        field_change: Layer | None = None,
    ) -> None:
        """Mark `rect` (default: the whole canvas) as needing recomposite.

        Successive calls **accumulate, never replace**. Two edits between one
        pair of paints is the normal case, not an exotic one, and replacing
        would silently drop the first, a class of bug that only shows up as
        a stale patch on screen under a specific interleaving. Rects far
        apart stay separate rather than growing into one bounding box (see
        the module docstring).

        `accounts_for` is the caller asserting "the only thing that changed
        since the last composite is this layer, now at this revision, and
        the rects of every call at this revision together cover all of it".
        Getting that wrong shows stale pixels the user has no way to detect,
        so pass it only from code that wrote the pixels itself, and call it
        **after** the `touch()`, since it records the revision it is given.

        `inserted`/`removed` acknowledge one change to the layer *list*, the
        one that advanced `document.revision` by exactly one: these layers
        arrived (at their current indices) and these left. With either given,
        `rect` defaults to nothing, since the caller is asserting the change
        shows nowhere. Pass them only for layers `Layer.is_invisible` has
        vouched for; a visible arrival acknowledged this way stays off screen
        until something else redraws it.

        `field_change` acknowledges one change to a display field (opacity,
        blend mode, visibility) of that layer, the one that advanced its
        revision and `document.revision` by exactly one each, with no pixel
        of any layer changed. The dirty rect is the layer's coverage, found
        here; any `rect` is ignored. An indexed document gets the full
        recomposite instead. See the module docstring.
        """
        if field_change is not None:
            self._acknowledge_field(field_change)
            return
        if inserted or removed:
            document = self._document
            arrivals = tuple(
                (document.layer_index_by_uid(layer.uid), layer.uid, layer.revision)
                for layer in inserted
            )
            self._structural.append((tuple(layer.uid for layer in removed), arrivals))
            if rect is None:
                return
        canvas = self._document.rect
        rect = canvas if rect is None else rect.intersect(canvas)
        if rect.is_empty:
            # No acknowledgement either: "I changed this layer" paired with
            # "there is nothing to redraw" is a contradiction, and the safe
            # reading of a contradiction is the full recomposite.
            return
        self._mark_dirty(rect)
        if accounts_for is not None:
            self._acknowledged[accounts_for.uid] = accounts_for.revision
            # New coverage lies within the old plus the rect written.
            entry = self._coverage.get(accounts_for.uid)
            if entry is not None:
                self._coverage[accounts_for.uid] = (
                    accounts_for.revision,
                    entry[1].union(rect),
                )

    def _acknowledge_field(self, layer: Layer) -> None:
        """`invalidate(field_change=layer)`: one field step, and its coverage."""
        document = self._document
        if (
            document.kind is PixelKind.INDEX8
            or document.layer_index_by_uid(layer.uid) is None
        ):
            # Indexed coverage is "not a transparent index", possibly several,
            # and both controls are disabled there anyway.
            self._dirty = [document.rect]
            return
        # A field change bumps the revision exactly once, so anything else
        # since the last known revision was a pixel edit nobody acknowledged.
        chained = self._known_revision(layer.uid) == layer.revision - 1
        if not chained:
            self._field_broken = True
        self._field_steps += 1
        self._field_uids.add(layer.uid)
        self._acknowledged[layer.uid] = layer.revision
        entry = self._coverage.get(layer.uid)
        if entry is not None and (chained or entry[0] == layer.revision):
            rect = entry[1]
        else:
            rect = bounding_rect_of_mask(layer.pixels[:, :, 3]).intersect(
                document.rect
            )
        self._coverage[layer.uid] = (layer.revision, rect)
        if not rect.is_empty:
            self._mark_dirty(rect)

    def _mark_dirty(self, rect: Rect) -> None:
        """Add a non-empty `rect` to the pending region, merging it with any
        pending rect it is cheaper to composite together with than apart.
        The one place the merge policy lives; see the module docstring."""
        pending = self._dirty
        while True:
            # Retried after every merge: the merged rect can reach a third.
            merged = True
            while merged:
                merged = False
                for index, other in enumerate(pending):
                    union = rect.union(other)
                    if union.area - rect.area - other.area <= MERGE_SLACK_PX:
                        del pending[index]
                        rect, merged = union, True
                        break
            pending.append(rect)
            if len(pending) <= MAX_DIRTY_RECTS:
                return
            # Over the cap: the pair whose union wastes least becomes one.
            _waste, first, second = min(
                (a.union(b).area - a.area - b.area, i, j)
                for i, a in enumerate(pending)
                for j, b in enumerate(pending[i + 1 :], i + 1)
            )
            rect = pending[first].union(pending.pop(second))
            del pending[first]

    def _known_revision(self, uid: int) -> int | None:
        """The latest revision of `uid` the compositor knows of: acknowledged
        since the last composite, arrived in an acknowledged list change, or
        in the last composite's fingerprint. None if it knows of none."""
        known = []
        if uid in self._acknowledged:
            known.append(self._acknowledged[uid])
        for _left, arrivals in self._structural:
            known.extend(rev for _index, arrived, rev in arrivals if arrived == uid)
        if self._fingerprint is not None:
            _revision, _size, _kind, _palette, layers = self._fingerprint
            known.extend(rev for pair_uid, rev in layers if pair_uid == uid)
        return max(known, default=None)

    # ------------------------------------------------------------------
    # Compositing
    # ------------------------------------------------------------------

    def resize_to_document(self) -> None:
        """Reallocate the buffer to the document's current size, if it moved.

        Extracted out of `composite()` so a caller can force this half eagerly,
        without paying for a full recomposite: `CanvasWidget.sync_document_size`
        needs `.size` to already agree with the document the moment a crop or
        resize lands, since that is what `CanvasItem.boundingRect()` reads, and
        `boundingRect()` must not change without a `prepareGeometryChange()`
        bracketing it. Waiting for the next `composite()` (paint-time) would
        leave Qt's own spatial index built against the stale rect until
        something else happens to trigger a repaint.
        """
        # A document can be resized under us (crop, resize, or simply a
        # different document handed to the same compositor by a caller that
        # should not have). Reallocating is the only correct response, and it
        # invalidates everything.
        if self._buffer.resize(self._document.size):
            self._indices = None
            self._serial += 1
            self._coverage.clear()
            self._split = None
            self._dirty = [self._document.rect]
            self._allocated = True

    def composite(self) -> QImage:
        """Bring the buffer up to date and return the QImage over it.

        See the module docstring on lifetime: use the result within the
        calling scope and do not store it.
        """
        self.resize_to_document()
        # What callers asked for, before the check below can widen it.
        asked = self._dirty
        widened = False

        fingerprint = self._compute_fingerprint()
        if fingerprint != self._fingerprint:
            # Either a real change that someone forgot to invalidate, or one
            # they did invalidate: we cannot tell the two apart *unless* the
            # caller accounted for it precisely, in which case the change is
            # exactly the one the acknowledgements predict. Anything else is
            # the safe reading, as it always was. See the module docstring.
            if fingerprint != self._predicted_fingerprint():
                self._dirty = [self._document.rect]
                widened = True
                # Some change went unacknowledged, so no bbox can be trusted.
                self._coverage.clear()
            self._fingerprint = fingerprint
        self._acknowledged.clear()
        self._structural.clear()
        self._field_steps = 0
        self._field_broken = False

        field_uids, self._field_uids = self._field_uids, set()
        self._drop_stale_split()
        if self._document.kind is not PixelKind.INDEX8:
            self._indices = None

        dirty = self._dirty
        split = False
        if len(dirty) == 1:
            # Only a lone rect can be the split cache's.
            if not dirty[0].is_empty:
                split = self._composite_split(dirty[0], field_uids)
                if not split:
                    self._composite_rect(dirty[0])
        else:
            for rect in dirty:
                self._composite_rect(rect)
        if self.perf_owner is not None and perf_trace.is_enabled():
            self._perf_report(asked, widened, split)
        self._allocated = False
        self._dirty = []
        return self._buffer.image

    def _perf_report(self, asked: list[Rect], widened: bool, split: bool) -> None:
        """Report this pass to the perf trace, one entry per rect composited.

        `full-unacknowledged` is the fingerprint fallback widening a narrower
        request: the touch-then-invalidate defect, which is otherwise silent.
        A request that was already the whole document is `full`, whatever the
        fallback did, so a whole-canvas invalidate is never mistaken for it.
        """
        dirty = [rect for rect in self._dirty if not rect.is_empty]
        if not dirty:
            return
        whole = self._document.rect
        if self.perf_owner != PERF_OWN:
            kind = self.perf_owner
        elif self._allocated:
            kind = "full-initial"
        elif widened and whole not in asked:
            kind = "full-unacknowledged"
        elif split:
            # Before `full`: a dense layer's coverage is the whole document.
            kind = "split"
        elif dirty[0] == whole:
            kind = "full"
        else:
            kind = "narrow"
        for rect in dirty:
            bands = -(-rect.h // self._band_rows(rect))
            perf_trace.composite_done(kind, rect.w, rect.h, bands)

    # ------------------------------------------------------------------
    # The split cache
    # ------------------------------------------------------------------

    @property
    def split_cache_nbytes(self) -> int:
        """Bytes the split cache holds now, 0 when there is none."""
        return 0 if self._split is None else self._split.nbytes

    def release_split_cache(self) -> None:
        """Free the split cache. For an idle timer: nothing else releases it
        after a combo or wheel change, which have no end event."""
        self._split = None

    def _split_key(self, index: int) -> tuple:
        document = self._document
        layers = document.layers
        return (
            layers[index].uid,
            tuple((layer.uid, layer.revision) for layer in layers[:index]),
            tuple((layer.uid, layer.revision) for layer in layers[index + 1 :]),
            document.size,
            document.kind,
            document.layer_groups,
        )

    def _drop_stale_split(self) -> None:
        """Drop the split cache unless its key still matches the document and
        its rect is still the split layer's coverage."""
        split = self._split
        if split is None:
            return
        index = self._document.layer_index_by_uid(split.uid)
        entry = self._coverage.get(split.uid)
        if (
            index is None
            or entry is None
            or entry[1] != split.rect
            or self._split_key(index) != split.key
        ):
            self._split = None

    def _composite_split(self, rect: Rect, field_uids: set[int]) -> bool:
        """Composite `rect` through the split cache, building it first when
        this composite qualifies. False: the caller composites as usual."""
        document = self._document
        if document.kind is not PixelKind.RGBA8:
            return False
        split = self._split
        if document.layer_groups and (split is not None or field_uids):
            nodes = compile_stack(document.layers, document.layer_groups)
            # The cached halves use raw layers. They cannot omit hidden groups
            # or composite non-inlined groups, even outside the edited layer.
            if len(nodes) != len(document.layers) or any(
                node is not layer for node, layer in zip(nodes, document.layers)
            ):
                return False
        if split is None or split.rect != rect:
            if len(field_uids) != 1 or rect.area <= SINGLE_CALL_BANDS * BAND_PIXELS:
                return False
            (uid,) = field_uids
            entry = self._coverage.get(uid)
            index = document.layer_index_by_uid(uid)
            if entry is None or entry[1] != rect or index is None:
                return False
            split = self._build_split(index, rect)
            if split is None:
                return False
            self._split = split
        else:
            self._run_split(split, None)
        if self.split_cache_listener is not None:
            self.split_cache_listener()
        return True

    def _build_split(self, index: int, rect: Rect) -> _SplitCache | None:
        """Build the split cache for the layer at `index` over `rect`, writing
        this composite's output in the same pass. None when it would hold
        nothing worth keeping or exceed `SPLIT_CACHE_MAX_BYTES`."""
        layers = self._document.layers
        below_live = tie_filter(layers[:index])
        above_live = tie_filter(layers[index + 1 :])
        above_normal = all(layer.blend_mode is BlendMode.NORMAL for layer in above_live)
        halves = bool(below_live) + bool(above_live and above_normal)
        planes_bytes = rect.area * 4 * np.dtype(np.float32).itemsize
        if halves == 0 or halves * planes_bytes > SPLIT_CACHE_MAX_BYTES:
            return None
        split = _SplitCache(
            uid=layers[index].uid,
            key=self._split_key(index),
            rect=rect,
            rows=max(1, BAND_PIXELS // rect.w),
            above_normal=above_normal,
        )
        self._run_split(split, (below_live, above_live))
        return split

    def _run_split(self, split: _SplitCache, build) -> None:
        """One composite of `split.rect` through the cache, band by band. With
        `build` (the live layers below and above) the planes are made first."""
        document = self._document
        layers = document.layers
        index = document.layer_index_by_uid(split.uid)
        layer, below_layers, above_layers = (
            layers[index], layers[:index], layers[index + 1 :]
        )
        ties = tie_filter(layers)
        out = self._buffer.array
        self._serial += 1
        rect = split.rect
        bands = [
            Rect(rect.x, top, rect.w, min(split.rows, rect.bottom - top))
            for top in range(rect.y, rect.bottom, split.rows)
        ]
        if build is not None:
            # Pre-sized so each band stores its planes at its own index.
            split.below = [None] * len(bands)
            split.above = [None] * len(bands)

        def one(item) -> None:
            number, band = item
            if build is not None:
                below_live, above_live = build
                if below_live:
                    split.below[number] = accumulate(below_layers, band)
                if above_live and split.above_normal:
                    split.above[number] = accumulate(above_layers, band)
            below, above = split.below[number], split.above[number]
            dst = accumulate([layer], band, None if below is None else below.copy())
            if not split.above_normal:
                # Today's loop from here on, so this path stays byte-identical.
                dst = accumulate(above_layers, band, dst)
            elif above is not None:
                if dst is None:
                    dst = above.copy()
                else:
                    # Premultiplied "over": every layer above is Normal.
                    dst *= _F32_ONE - above[3]
                    dst += above
            if dst is None:
                out[band.slices()] = 0
            else:
                out[band.slices()] = finalise(dst, ties, band)

        run_bands(one, list(enumerate(bands)))

    def _composite_rect(self, rect: Rect) -> None:
        """Composite `rect` in horizontal bands of about `BAND_PIXELS` each,
        or in one call when it is no larger than `SINGLE_CALL_BANDS` bands.

        Every operation in both backends is per-pixel, so the banded output is
        byte-identical to one call over the whole rect; the tests pin that.
        """
        document = self._document
        out = self._buffer.array
        indexed = document.kind is PixelKind.INDEX8
        if indexed and document.palette is None:
            raise ValueError("an indexed document must have a palette to composite")
        if rect.is_empty:
            return
        self._serial += 1
        indices = self._index_buffer() if indexed else None

        rows = self._band_rows(rect)
        bands = [
            Rect(rect.x, top, rect.w, min(rows, rect.bottom - top))
            for top in range(rect.y, rect.bottom, rows)
        ]
        if not indexed:
            layers, size, groups = document.layers, document.size, document.layer_groups
            run_bands(
                lambda band: composite_rgba(layers, size, out, band, None, groups=groups),
                bands,
            )
            return
        for band in bands:
            # Flatten writes the band's indices straight into the
            # canvas-sized buffer: it checks only shape and dtype, and
            # overwrites every element of the view it is handed.
            composite_indexed(
                document.layers,
                document.size,
                document.palette,
                out,
                band,
                indices[band.slices()],
                groups=document.layer_groups,
            )

    @staticmethod
    def _band_rows(rect: Rect) -> int:
        """Rows per band of `rect`: all of them when it is one call."""
        # Read at call time, not bound at import, so a test can shrink it.
        if rect.area <= SINGLE_CALL_BANDS * BAND_PIXELS:
            return rect.h
        return max(1, BAND_PIXELS // rect.w)

    def _index_buffer(self) -> np.ndarray:
        """The canvas-sized index buffer, allocated on first use. A truecolour
        document never has one; a conversion to truecolour drops it on the
        next composite, since the kind is in the fingerprint."""
        shape = (self._document.size.h, self._document.size.w)
        if self._indices is None or self._indices.shape != shape:
            self._indices = np.zeros(shape, dtype=np.uint8)
        return self._indices

    def _compute_fingerprint(self) -> tuple:
        return document_fingerprint(self._document)

    def _predicted_fingerprint(self) -> tuple | None:
        """What the fingerprint should be if the acknowledgements are the whole
        story: the stored one with each acknowledged list change applied in
        order (and the document revision advanced once per change, and once
        per field change), then each acknowledged layer's revision
        substituted in, and everything else left exactly as it was. Structure
        first, so a stroke on a layer added since the last composite predicts
        correctly.

        Returns None when there is nothing to predict from, or a field change
        broke its layer's revision chain, which never matches a computed
        fingerprint and so falls back to the full recomposite.
        """
        if self._fingerprint is None or not (self._acknowledged or self._structural):
            return None
        if self._field_broken:
            return None
        doc_revision, size, kind, palette_hash, layers = self._fingerprint
        order = list(layers)
        for left, arrivals in self._structural:
            order = [pair for pair in order if pair[0] not in left]
            for index, uid, revision in sorted(arrivals, key=lambda a: a[0] or 0):
                if index is None or index > len(order):
                    return None
                order.insert(index, (uid, revision))
        return (
            doc_revision + len(self._structural) + self._field_steps,
            size,
            kind,
            palette_hash,
            tuple(
                (uid, self._acknowledged.get(uid, revision))
                for uid, revision in order
            ),
        )
