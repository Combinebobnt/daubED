"""Detached pixels: what Cut and Copy hold, and what Move drags around.

**One type serves both, and that is the central simplification here.** A
clipboard entry and a floating selection being moved are the same thing: a
rectangle of pixels that is not in any layer, remembering where it currently
sits, so Paste is not a second concept. It puts a `PixelBlock` down and hands
it to the Move tool live, which is what makes "at what offset does a Paste
land" answerable at all.

**The pixels stay in the document's own `PixelKind`.** An indexed Copy holds
indices and the palette they mean something in, so a Copy and Paste inside one
document is an exact index copy with no conversion anywhere near it. Doing
otherwise (holding RGBA and quantising on the way back in) is this
program's founding rule in reverse: a Doom palette's transparent index (usually
247, which repeats the black at index 0) can duplicate an opaque colour, so a round trip
through colour can punch holes through a sprite.

Across a mismatch the conversion is `core/convert.py`'s, exact-match or
refuse, with the invisible-pixel exception that module's `to_indexed` also
makes. Nothing here invents a remap.

**A block carries an optional mask** for the same reason `Selection` does: the
rectangle is the whole of what this build can produce, and the field is what
lets a lasso arrive later without this module changing. `None` means the whole
rectangle, and costs nothing.

**A block lifted through a feathered selection also carries `coverage`**, the
selection's uint8 coverage over the block, and its `mask` is then
`coverage > 0`. The pixels stay unscaled. Scaling their alpha instead would
make `stamp`'s replacement write punch a semi-transparent hole through
whatever lies under a moved piece, and making `stamp` composite every block
would change how a plain soft-edged sprite lands. So a block with coverage
lands through `blend_through` and a block without it keeps the plain write,
byte for byte. Coverage is truecolour only, as it is on a document: an
indexed pixel cannot hold a fraction.

Qt-free like the rest of `core/`. The system clipboard is the UI's business,
and deliberately: it can only carry RGBA, so it is interop rather than
storage.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from daubed.core.geometry import Point, Rect, Size
from daubed.core.layer import Layer, PixelKind
from daubed.core.palette import Palette
from daubed.core.stamp import blend_through, composite_erase


class ClipboardEmpty(Exception):
    """Raised when a paste is attempted with nothing held."""


@dataclass(frozen=True)
class PixelBlock:
    """A rectangle of pixels detached from any layer, and where it sits now.

    Frozen and value-immutable, like `Selection` and `Palette`: moving one
    returns a different object, so a block sitting in an undo item or on the
    clipboard cannot be dragged out from under it.
    """

    #: (h, w) uint8 indices, or (h, w, 4) uint8 straight RGBA.
    pixels: np.ndarray
    kind: PixelKind
    #: Top-left in document coordinates. May be negative and may sit past the
    #: document's extent. Dragging content half off the canvas is ordinary.
    origin: Point
    #: The palette the indices mean something in. None for truecolour.
    palette: Palette | None = None
    #: (h, w) bool, or None meaning the whole rectangle.
    mask: np.ndarray | None = None
    #: (h, w) uint8 feathered-selection coverage, truecolour only, or None
    #: for a hard-edged block. `mask` is then exactly `coverage > 0`.
    coverage: np.ndarray | None = None

    def __post_init__(self) -> None:
        expected = 2 if self.kind is PixelKind.INDEX8 else 3
        if self.pixels.ndim != expected:
            raise ValueError(
                f"a {self.kind.value} block wants a {expected}-D array, got "
                f"{self.pixels.ndim}-D"
            )
        if self.kind is PixelKind.INDEX8 and self.palette is None:
            raise ValueError("an indexed block must carry the palette its indices mean")
        if self.mask is not None:
            if self.mask.dtype != np.bool_:
                raise TypeError(f"a block mask must be boolean, got {self.mask.dtype}")
            if self.mask.shape != self.pixels.shape[:2]:
                raise ValueError(
                    f"block mask is {self.mask.shape}, pixels are "
                    f"{self.pixels.shape[:2]}"
                )
        if self.coverage is not None:
            self._check_coverage()

    def _check_coverage(self) -> None:
        coverage = self.coverage
        assert coverage is not None
        if self.kind is not PixelKind.RGBA8:
            raise ValueError("only a truecolour block can carry coverage")
        if coverage.dtype != np.uint8:
            raise TypeError(f"block coverage must be uint8, got {coverage.dtype}")
        if coverage.shape != self.pixels.shape[:2]:
            raise ValueError(
                f"block coverage is {coverage.shape}, pixels are "
                f"{self.pixels.shape[:2]}"
            )
        # The mask is what `covers`, `selection_for` and the preview read, so
        # it must name exactly the cells the coverage reaches.
        reached = coverage > 0
        if self.mask is None:
            if not reached.all():
                raise ValueError("a block with coverage 0 somewhere needs a mask")
        elif not np.array_equal(self.mask, reached):
            raise ValueError("a block's mask must be its coverage > 0")

    @property
    def size(self) -> Size:
        height, width = self.pixels.shape[:2]
        return Size(int(width), int(height))

    @property
    def rect(self) -> Rect:
        size = self.size
        return Rect(self.origin.x, self.origin.y, size.w, size.h)

    @property
    def is_empty(self) -> bool:
        return self.size.is_empty

    @property
    def nbytes(self) -> int:
        """What this costs the history stack's budget, if one ever holds it."""
        return (
            self.pixels.nbytes
            + (0 if self.mask is None else self.mask.nbytes)
            + (0 if self.coverage is None else self.coverage.nbytes)
        )

    def moved_to(self, origin: Point) -> PixelBlock:
        """The same pixels at a different place."""
        return PixelBlock(
            pixels=self.pixels,
            kind=self.kind,
            origin=origin,
            palette=self.palette,
            mask=self.mask,
            coverage=self.coverage,
        )

    def translated(self, dx: int, dy: int) -> PixelBlock:
        return self.moved_to(self.origin.translated(dx, dy))

    def covers(self, point: Point) -> bool:
        """Whether `point` is on the block's *content*, mask included.

        Mask-aware rather than rect-only because this is what a click-outside
        commit asks, and clicking a hole in a lassoed piece is a click outside
        it as far as the user is concerned.
        """
        if not self.rect.contains(point):
            return False
        if self.mask is None:
            return True
        return bool(self.mask[point.y - self.origin.y, point.x - self.origin.x])


# ----------------------------------------------------------------------
# Lifting pixels out of a layer, and stamping them back in
# ----------------------------------------------------------------------


def empty_value(document) -> object:
    """What "nothing here" is written as in this document.

    Truecolour: transparent black. Indexed: the palette's transparent index,
    `Document.blank_layer`'s answer, asked through the same question
    (`can_add_blank_layer`) so Cut and Add Layer cannot disagree about whether
    a palette has an empty colour at all.

    Raises rather than guessing: filling with index 0 in a palette whose index
    0 is opaque paints a colour over the region, silently, since such a layer
    composites, validates and saves perfectly well and is only wrong on screen.
    """
    if document.kind is not PixelKind.INDEX8:
        return (0, 0, 0, 0)
    if not document.can_add_blank_layer():
        raise ValueError(
            "this palette has no transparent index, so cutting would have to "
            "fill the hole with an opaque colour"
        )
    return int(document.palette.transparent_index)


def lift(document, selection) -> PixelBlock:
    """Copy the selected pixels off the active layer into a block.

    Reads rather than writes, which is what Copy is. Cut is this plus `erase`, which
    is why the two are not one function with a flag: the fill has a refusal
    Copy must not inherit.

    A feathered selection's block takes the pixels unscaled out to the faint
    tail, with the coverage beside them, rather than the 50% shape `window()`
    names.
    """
    if selection is None:
        raise ValueError("nothing is selected, so there is no region to lift")
    bounds = selection.bounds.intersect(document.rect)
    if bounds.is_empty:
        raise ValueError("the selection lies outside the document")

    layer = document.active_layer
    coverage = None
    if selection.coverage is not None:
        coverage = selection.coverage_window(bounds)
        mask = coverage > 0
    else:
        mask = selection.window(bounds)
    return PixelBlock(
        pixels=layer.pixels[bounds.slices()].copy(),
        kind=document.kind,
        origin=bounds.top_left,
        palette=document.palette,
        mask=mask,
        coverage=coverage,
    )


def erase(layer: Layer, block: PixelBlock, value) -> Rect:
    """Fill the block's footprint in `layer` with `value`. Returns the rect
    written, for the caller to invalidate.

    Does **not** touch the layer or invalidate: the caller owns the
    touch-then-invalidate ordering the compositor depends on, and doing half of
    it here would leave a tool with no way to do the other half in the right
    order.

    A block with coverage takes `coverage` of each pixel's alpha away instead,
    through `composite_erase`, so a feathered Cut leaves a soft ghost behind.
    """
    rect = block.rect.intersect(Rect.from_size(layer.size))
    if rect.is_empty:
        return rect
    target = layer.pixels[rect.slices()]
    coverage = _coverage_of(block, rect)
    if coverage is not None:
        target[...] = composite_erase(
            target, coverage.astype(np.float32) / np.float32(255.0)
        )
        return rect
    window = _window_of(block, rect)
    if window is None:
        target[...] = value
    else:
        target[window] = value
    return rect


def erase_selection(document, selection) -> Rect:
    """Erase the selected pixels of the active layer. Returns the rect written.

    Not `erase` with `empty_value`: that writes transparent black, while
    erasing means what the Eraser writes, alpha 0 with RGB kept in truecolour
    (`composite_erase`), the transparent index in indexed documents. Raises on
    a palette with no transparent index, and leaves the touch and invalidate
    to the caller, as `erase` does.
    """
    if selection is None:
        raise ValueError("nothing is selected, so there is no region to erase")
    if document.kind is PixelKind.INDEX8 and not document.can_add_blank_layer():
        raise ValueError("this palette has no transparent index to erase to")
    layer = document.active_layer
    rect = selection.bounds.intersect(Rect.from_size(layer.size))
    if rect.is_empty:
        return rect
    target = layer.pixels[rect.slices()]
    if target.ndim == 2:
        window = selection.window(rect)
        value = int(document.palette.transparent_index)
        if window is None:
            target[...] = value
        else:
            target[window] = value
    else:
        # A hard selection's window is 0 or 255, so this is still exactly 0 or 1.
        allowed = selection.coverage_window(rect)
        coverage = (
            np.ones(target.shape[:2], dtype=np.float32)
            if allowed is None
            else allowed.astype(np.float32) / np.float32(255.0)
        )
        target[...] = composite_erase(target, coverage)
    return rect


def stamp(layer: Layer, block: PixelBlock) -> Rect:
    """Write a block's pixels into `layer` at its origin, clipped to the layer.

    **Clipped rather than refused or grown into.** Layers are document-sized
    and whole-document geometry is not built, so content dragged past the edge
    has to go somewhere; every editor drops it, and the alternative is
    inventing a canvas resize nobody asked for.

    **A block with coverage blends through it** (`blend_through`), so a
    feathered piece lands with its soft edge over what is underneath. A block
    without coverage is a plain replacement write, a semi-transparent pixel
    included, exactly as before feathering existed.
    """
    rect = block.rect.intersect(Rect.from_size(layer.size))
    if rect.is_empty:
        return rect
    source = Rect(
        rect.x - block.origin.x, rect.y - block.origin.y, rect.w, rect.h
    )
    incoming = block.pixels[source.slices()]
    target = layer.pixels[rect.slices()]
    coverage = _coverage_of(block, rect)
    if coverage is not None:
        target[...] = blend_through(target, incoming, coverage)
        return rect
    window = _window_of(block, rect)
    if window is None:
        target[...] = incoming
    else:
        target[window] = incoming[window]
    return rect


def _window_of(block: PixelBlock, rect: Rect) -> np.ndarray | None:
    """The block's mask over `rect`, or None when every pixel of it counts."""
    if block.mask is None:
        return None
    source = Rect(rect.x - block.origin.x, rect.y - block.origin.y, rect.w, rect.h)
    return block.mask[source.slices()]


def _coverage_of(block: PixelBlock, rect: Rect) -> np.ndarray | None:
    """`_window_of` for the block's coverage, or None for a hard-edged block."""
    if block.coverage is None:
        return None
    source = Rect(rect.x - block.origin.x, rect.y - block.origin.y, rect.w, rect.h)
    return block.coverage[source.slices()]


def faded_pixels(block: PixelBlock) -> np.ndarray:
    """A truecolour block's pixels with alpha scaled by its coverage, a new
    array: what the piece looks like once landed on transparency.

    For the displays that cannot blend (the floating preview, the system
    clipboard). A block without coverage returns its own pixels, unscaled.
    """
    if block.coverage is None:
        return block.pixels
    return fade_by_coverage(block.pixels, block.coverage)


def fade_by_coverage(rgba: np.ndarray, coverage: np.ndarray) -> np.ndarray:
    """A copy of straight `rgba` with alpha at `coverage / 255` of itself."""
    faded = rgba.copy()
    scaled = rgba[..., 3].astype(np.float32) * coverage.astype(np.float32)
    faded[..., 3] = np.rint(scaled / np.float32(255.0)).astype(np.uint8)
    return faded


def selection_for(block: PixelBlock, document) -> object:
    """The selection a block occupies once it lands, clipped to the document.

    Imported here rather than at module scope because `core.selection` is what
    a block's mask came out of, and keeping the import local documents that
    this module does not otherwise depend on selections at all.
    """
    from daubed.core.selection import Selection

    rect = block.rect.intersect(document.rect)
    if rect.is_empty:
        return None
    coverage = _coverage_of(block, rect)
    if coverage is not None:
        # A moved feathered piece stays a feathered selection where it lands.
        return Selection.from_coverage(rect, np.ascontiguousarray(coverage))
    window = _window_of(block, rect)
    if window is None:
        return Selection.from_rect(rect)
    # Through `from_mask` rather than the constructor, so a landed piece whose
    # mask fills its own bounding box normalises back to a free rectangle and
    # one that leaves empty rows does not go on carrying them.
    return Selection.from_mask(rect, window)


# ----------------------------------------------------------------------
# Converting a block for a document that holds something else
# ----------------------------------------------------------------------


def adapt(block: PixelBlock, document) -> PixelBlock:
    """The same picture, in whatever this document holds.

    Four of the five cases are free. The expensive one (truecolour pixels
    into an indexed document) goes through `convert.indices_for_rgba`, which
    refuses rather than guessing an index for a colour the palette does not
    have. That refusal is the correct answer here for the same reason it is
    the correct answer for a whole-document conversion, and so is the one
    exception the conversion makes: an alpha-0 pixel no entry matches lands
    on the transparent entry, when the palette has one.
    """
    from daubed.core import convert  # local: convert imports core.document

    if block.kind is document.kind:
        if document.kind is not PixelKind.INDEX8:
            return block
        if block.palette == document.palette:
            # The common case, and the one the whole design is for: an indexed
            # Copy and Paste inside one document never touches a colour.
            return block

    rgba = block.pixels
    if block.kind is PixelKind.INDEX8:
        assert block.palette is not None  # guaranteed by __post_init__
        rgba = block.palette.lut_straight[block.pixels]

    if document.kind is not PixelKind.INDEX8:
        return PixelBlock(
            pixels=rgba,
            kind=PixelKind.RGBA8,
            origin=block.origin,
            mask=block.mask,
            coverage=block.coverage,
        )

    # An indexed pixel cannot hold a fraction, so a feather lands as its 50%
    # shape, the one the ants traced when it was copied.
    mask = block.mask if block.coverage is None else block.coverage >= 128
    # Erased pixels keep their RGB under alpha 0; Convert to Indexed maps them
    # to the transparent entry, so a paste of the same pixels does too.
    rgba = convert.clear_invisible_to_transparent(rgba, document.palette)
    return PixelBlock(
        pixels=convert.indices_for_rgba(rgba, document.palette),
        kind=PixelKind.INDEX8,
        origin=block.origin,
        palette=document.palette,
        mask=mask,
    )


# ----------------------------------------------------------------------
# The holder
# ----------------------------------------------------------------------


#: How many entries the history keeps, newest first.
MAX_ENTRIES = 10
#: What the history may hold in total before the oldest entries go. The newest
#: entry is kept whatever its size, so a Copy never fails for being large.
MAX_BYTES = 256 * 1024 * 1024


@dataclass(frozen=True)
class ClipEntry:
    """One Cut or Copy the history holds, and what to call it in a menu."""

    #: Monotonic per holder, so a menu row can name its entry across reorders.
    serial: int
    block: PixelBlock
    #: "Cut" or "Copy".
    verb: str = "Copy"
    #: The document's display name at copy time, "" when it had none.
    source: str = ""

    @property
    def nbytes(self) -> int:
        palette = self.block.palette
        return self.block.nbytes + (0 if palette is None else palette.nbytes)


def _read_only(array: np.ndarray | None) -> np.ndarray | None:
    """A read-only view of `array`, leaving whoever else holds it unaffected."""
    if array is None:
        return None
    view = array.view()
    view.flags.writeable = False
    return view


def _frozen(block: PixelBlock) -> PixelBlock:
    """`block` over read-only views, so an in-place write fails loudly.

    Ten entries kept for a whole session make a block mutated through a
    shared array a real hazard: the next paste of it would be silently wrong.
    """
    return PixelBlock(
        pixels=_read_only(block.pixels),
        kind=block.kind,
        origin=block.origin,
        palette=block.palette,
        mask=_read_only(block.mask),
        coverage=_read_only(block.coverage),
    )


def _optional_equal(one: np.ndarray | None, other: np.ndarray | None) -> bool:
    if one is None or other is None:
        return one is None and other is None
    return one.shape == other.shape and np.array_equal(one, other)


def same_content(one: PixelBlock, other: PixelBlock) -> bool:
    """Whether two blocks hold the same picture, regardless of placement.
    Repeated copies keep one entry with the latest copy's origin."""
    if one.kind is not other.kind or one.pixels.shape != other.pixels.shape:
        return False
    if one.palette != other.palette:
        return False
    return (
        _optional_equal(one.mask, other.mask)
        and _optional_equal(one.coverage, other.coverage)
        and np.array_equal(one.pixels, other.pixels)
    )


class Clipboard:
    """The last few Cut and Copy blocks, newest first, held in process.

    A class rather than a module global so a test (and eventually a second
    window) can have its own. The window owns the instance the program uses.

    `block` is always the newest entry's, which is what plain Paste reads.
    Copying something already held moves that entry to the front rather than
    holding it twice. The oldest entries go once there are more than
    `MAX_ENTRIES` or they hold more than `MAX_BYTES`, but never the newest.
    """

    def __init__(self) -> None:
        self._entries: list[ClipEntry] = []
        self._next_serial = 1

    @property
    def is_empty(self) -> bool:
        return not self._entries

    @property
    def block(self) -> PixelBlock | None:
        return self._entries[0].block if self._entries else None

    @property
    def entries(self) -> tuple[ClipEntry, ...]:
        return tuple(self._entries)

    @property
    def nbytes(self) -> int:
        return sum(entry.nbytes for entry in self._entries)

    def put(self, block: PixelBlock, *, verb: str = "Copy", source: str = "") -> ClipEntry:
        """Hold `block` as the newest entry, and return that entry.

        **Takes ownership of the block's arrays.** The entry holds read-only
        views of them rather than copies, so the caller must not write into
        them afterwards: the held picture would change under it.

        Content already held keeps its entry and serial but takes `block`'s
        origin, so the newest entry always says where the latest Cut or Copy
        was lifted from.
        """
        for index, held in enumerate(self._entries):
            if same_content(held.block, block):
                del self._entries[index]
                entry = ClipEntry(
                    held.serial, held.block.moved_to(block.origin), verb, source
                )
                break
        else:
            entry = ClipEntry(self._next_serial, _frozen(block), verb, source)
            self._next_serial += 1
        self._entries.insert(0, entry)
        self._evict()
        return entry

    def promote(self, serial: int) -> ClipEntry:
        """Make the entry with `serial` the newest. Raises KeyError if none is."""
        for index, entry in enumerate(self._entries):
            if entry.serial == serial:
                del self._entries[index]
                self._entries.insert(0, entry)
                return entry
        raise KeyError(serial)

    def _evict(self) -> None:
        while len(self._entries) > 1 and (
            len(self._entries) > MAX_ENTRIES or self.nbytes > MAX_BYTES
        ):
            self._entries.pop()

    def clear(self) -> None:
        self._entries.clear()

    def take_for(self, document) -> PixelBlock:
        """The newest block, converted for `document`. Raises if nothing is held.

        "Take" in the sense of reading it out, not of emptying: pasting twice
        is ordinary, so the clipboard keeps what it has.
        """
        if not self._entries:
            raise ClipboardEmpty("nothing has been cut or copied")
        return adapt(self._entries[0].block, document)


__all__ = [
    "MAX_BYTES",
    "MAX_ENTRIES",
    "ClipEntry",
    "Clipboard",
    "ClipboardEmpty",
    "PixelBlock",
    "adapt",
    "empty_value",
    "erase",
    "erase_selection",
    "fade_by_coverage",
    "faded_pixels",
    "lift",
    "same_content",
    "selection_for",
    "stamp",
]
