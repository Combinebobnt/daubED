"""Pixel selection mask and selection-editing operations.

**A rectangle is stored as a rectangle, and the raster is the special case.**
`Selection` is a `bounds` rect plus an *optional* mask covering exactly that
rect; `packed=None` means "every pixel inside bounds". That is not an
optimisation bolted onto a raster model, it is the model: the whole
rectangle-select tool never allocates a mask at all, so a selection change
costs the undo stack nothing, and the lasso and wand that do need a raster fill
the field in.

**That distinction is load-bearing rather than tidy.** `HistoryStack` budgets
512 MiB of pixel bytes and evicts oldest-first, and a document-sized boolean
raster is 25 MB on a 5000x5000 image: 50 MB per undo item, since an item
holds both the old value and the new one. Storing every rectangle as a raster
would fill that budget with rectangles.

**When there is a raster, it is stored a bit per cell rather than a byte.**
The field holds `np.packbits(mask, axis=1)`, so the 5000x5000 wand mask above
costs 3.1 MB instead of 25 MB and ten of them no longer evict the whole undo
stack. The bool array is materialised on demand, by `unpack_mask` and by the
sub-window readers, and through a named function rather than a property on
purpose: an attribute access that quietly allocates 25 MB is exactly the
failure `_tighten` names below, where a selection that costs too much looks
identical to one that does not. Packing row-wise rather than flat is what
keeps a sub-window cheap, since a window then costs only the bytes its own
columns span instead of every intervening row in full.

**Frozen and value-immutable, like `Palette`.** Every operation returns a new
object, so storing the old reference is a complete record of the old selection
and the parametric undo tier needs no new machinery. `eq=False` plus an
explicit `__eq__` is mandatory for the same reason `Palette` documents: a
dataclass-generated `__eq__` over an ndarray field returns an array, and the
first comparison raises "truth value of an array is ambiguous". It is also not
cosmetic here: `Document.set_document_field` compares old against new to
decide whether anything changed, so without a real `__eq__` a redundant Select
All would push an undo step that does nothing when it is taken.

**No selection is `None`, and is not the same as selecting everything.** The
two have to stay distinguishable: Deselect's enabled state is exactly that
difference, and the paint tools' no-clipping fast path is reachable only
through the `None` branch.

**A feathered selection also carries `coverage`**, a uint8 array over `bounds`
where 255 is fully selected and the values between are the feather. `packed`
is then `coverage >= 128`, the 50% edge the marching ants trace, and every
boolean reader (`window`, `contains`, `to_mask`, `pixel_count`) answers from
it, so a consumer that has not learned about coverage gates at the edge the
user sees. `bounds` trims on `coverage > 0` instead, so it still encloses the
faint tail that a coverage-aware writer reaches through `coverage_window`.
The canonical form is kept by construction: a coverage that is all 255 is a
plain rectangle and one holding only 0 and 255 is a plain mask, so a
`coverage` field is present exactly when some pixel is partly selected.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

import numpy as np

from daubed.core.geometry import Point, Rect, Size, align_to_grid, bounding_rect_of_mask


class SelectionMode(Enum):
    """How a new selection combines with the existing one.

    `REPLACE` discards what was selected; the other three treat the new region
    as an edit to it: adding it, removing it, or keeping only the overlap.

    **The three arrived with the non-rectangular shapes, and that was one job
    rather than two.** The union of two disjoint rectangles is not a
    rectangle, so these modes are precisely what force the optional mask above
    to be populated, and a populated mask is what makes a selection cost the
    undo stack real bytes. There is no combine that stays free.
    """

    REPLACE = "replace"
    UNION = "union"
    SUBTRACT = "subtract"
    INTERSECT = "intersect"


#: The combine control's option name, for the selection tools' shared Mode
#: and the macro selection commands' own. Named once so the tools' store path
#: and a macro step's values agree about it.
COMBINE_OPTION = "combine"

#: `SelectionMode` as the choices every combine control offers, Union shown
#: as "Add".
COMBINE_CHOICES = (
    (SelectionMode.REPLACE.value, "Replace"),
    (SelectionMode.UNION.value, "Add"),
    (SelectionMode.SUBTRACT.value, "Subtract"),
    (SelectionMode.INTERSECT.value, "Intersect"),
)


def _freeze(mask: np.ndarray) -> np.ndarray:
    mask.flags.writeable = False
    return mask


def _packed_width(width: int) -> int:
    """Bytes per packed row for a mask `width` cells across."""
    return -(-width // 8)


def pack_mask(mask: np.ndarray) -> np.ndarray:
    """A boolean mask packed to a bit per cell, one row at a time.

    The seam the whole storage decision hangs on, and the place the bool-dtype
    refusal lives, so `Selection.from_mask` still rejects a non-boolean array
    before anything is allocated.
    """
    if mask.dtype != np.bool_:
        raise TypeError(f"selection mask must be boolean, got {mask.dtype}")
    return np.packbits(mask, axis=1)


def unpack_mask(packed: np.ndarray, width: int) -> np.ndarray:
    """`packed` back to a `(rows, width)` boolean array.

    A named function rather than a property, so that the eightfold allocation
    it is shows up at the call site instead of hiding behind an attribute
    access.
    """
    return np.unpackbits(packed, axis=1, count=width).astype(bool)


def _unpack_columns(packed: np.ndarray, x0: int, x1: int) -> np.ndarray:
    """Columns `[x0, x1)` of an already row-sliced packed mask.

    **Returns an owned, contiguous, writable array.** `window()`'s result is
    stored in a `PixelBlock` that outlives the call and is later fancy-indexed
    while resampling, so a strided view into a frozen array would be a silent
    corruption with no exception anywhere near it. The column trim therefore
    happens before `astype`, which is what copies.
    """
    first = x0 // 8
    bits = np.unpackbits(packed[:, first : _packed_width(x1)], axis=1)
    window = bits[:, x0 - 8 * first : x1 - 8 * first].astype(bool)
    return window if window.base is None else np.ascontiguousarray(window)


#: Popcount of every possible byte, so `pixel_count` scans the packed bytes
#: instead of unpacking to a full boolean array to count them.
_POPCOUNT = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


def _packed_is_full(packed: np.ndarray, width: int) -> bool:
    """Whether every cell of a packed mask `width` across is True.

    The tail byte of a row that does not land on a byte boundary is only
    partly meaningful, so it gets its own expected value. A width that *is* a
    multiple of eight has no tail byte at all, and must not take that branch:
    the shift producing the tail's value yields zero there, which would report
    a full mask as ragged and stop `__eq__` treating it as the rectangle it is.
    """
    tail = width % 8
    if not tail:
        return bool((packed == 0xFF).all())
    if not bool((packed[:, :-1] == 0xFF).all()):
        return False
    return bool((packed[:, -1] == ((0xFF << (8 - tail)) & 0xFF)).all())


@dataclass(frozen=True, eq=False)
class Selection:
    """A selected region: a bounding rect, and optionally a mask within it."""

    bounds: Rect
    #: (bounds.h, ceil(bounds.w / 8)) uint8, row-packed by `pack_mask`, or
    #: None meaning "the whole of bounds".
    packed: np.ndarray | None = None
    #: (bounds.h, bounds.w) uint8 feather, or None for a hard-edged selection.
    #: See the module docstring for how it relates to `packed` and `bounds`.
    coverage: np.ndarray | None = None

    def __post_init__(self) -> None:
        if self.packed is not None:
            self._check_packed()
        if self.coverage is not None:
            self._check_coverage()

    def _check_packed(self) -> None:
        packed = self.packed
        assert packed is not None
        if packed.dtype != np.uint8:
            raise TypeError(
                f"a packed selection mask must be uint8, got {packed.dtype}"
            )
        expected = (self.bounds.h, _packed_width(self.bounds.w))
        if packed.shape != expected:
            raise ValueError(
                f"packed selection mask is {packed.shape}, bounds "
                f"{(self.bounds.h, self.bounds.w)} need {expected}"
            )
        tail = self.bounds.w % 8
        if tail and (packed[:, -1] & (0xFF >> tail)).any():
            # `__eq__` compares the bytes directly, which is sound only because
            # `np.packbits` zeroes what it pads with. A hand-built array with
            # dirty padding would make two equal selections compare unequal,
            # with nothing on screen to show why.
            raise ValueError(
                "packed selection mask has non-zero padding in its tail byte"
            )
        object.__setattr__(self, "packed", _freeze(packed))

    def _check_coverage(self) -> None:
        """The canonical form `_tighten_coverage` builds, refused otherwise.

        `__eq__` compares coverage arrays directly and treats a feathered
        selection as never equal to a hard one, which is sound only while no
        coverage can describe a hard shape or carry untrimmed edges.
        """
        coverage = self.coverage
        assert coverage is not None
        if coverage.dtype != np.uint8:
            raise TypeError(
                f"selection coverage must be uint8, got {coverage.dtype}"
            )
        expected = (self.bounds.h, self.bounds.w)
        if coverage.shape != expected:
            raise ValueError(
                f"selection coverage is {coverage.shape}, bounds need {expected}"
            )
        if not coverage.any():
            raise ValueError("selection coverage is all zero, which selects nothing")
        if not ((coverage != 0) & (coverage != 255)).any():
            raise ValueError(
                "selection coverage holds only 0 and 255, which is a plain "
                "mask: build it through Selection.from_coverage"
            )
        if not (
            coverage[0].any()
            and coverage[-1].any()
            and coverage[:, 0].any()
            and coverage[:, -1].any()
        ):
            raise ValueError(
                "selection coverage has an all-zero edge row or column, so "
                "its bounds are not trimmed"
            )
        half = coverage >= 128
        if half.all():
            if self.packed is not None:
                raise ValueError(
                    "a feathered selection at least half covered everywhere "
                    "must have packed=None"
                )
        elif self.packed is None or not np.array_equal(
            self.packed, pack_mask(half)
        ):
            raise ValueError("packed must be the coverage >= 128 mask")
        object.__setattr__(self, "coverage", _freeze(coverage))

    # ------------------------------------------------------------------
    # Construction
    # ------------------------------------------------------------------

    @classmethod
    def from_rect(cls, rect: Rect) -> Selection:
        """The rectangular case, and the whole of what the rect tool makes."""
        return cls(bounds=rect)

    @classmethod
    def from_mask(cls, bounds: Rect, mask: np.ndarray) -> Selection:
        """A rasterised shape, trimmed and normalised: what the lasso, the
        ellipse and the wand each build.

        Goes through the same `_tighten` the combine modes use rather than
        constructing directly, so a shape that happens to fill its bounding box
        costs nothing and one that leaves empty rows does not carry them. A
        tool calling the constructor itself would be the one path into the
        model that skips both.
        """
        return _tighten(bounds, mask)

    @classmethod
    def from_coverage(cls, bounds: Rect, coverage: np.ndarray) -> Selection:
        """A feathered selection from a `(bounds.h, bounds.w)` uint8 coverage,
        trimmed on `coverage > 0` and normalised by `_tighten_coverage`.

        The coverage counterpart of `from_mask`, and the one way in for a
        caller holding a coverage array over a rect wider than its content.
        """
        return _tighten_coverage(bounds, coverage)

    @classmethod
    def all_of(cls, size: Size) -> Selection:
        """Everything. Still not the same as no selection: see the module
        docstring; a paint tool takes a different path for each."""
        return cls(bounds=Rect.from_size(size))

    # ------------------------------------------------------------------
    # Value semantics
    # ------------------------------------------------------------------

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Selection):
            return NotImplemented
        if self.bounds != other.bounds:
            return False
        if self.coverage is not None or other.coverage is not None:
            # The canonical form keeps a hard shape out of `coverage`, so a
            # feathered selection never equals a hard one.
            if self.coverage is None or other.coverage is None:
                return False
            return np.array_equal(self.coverage, other.coverage)
        if self.packed is None and other.packed is None:
            # Two rectangles, which is the whole of the common case. Taken
            # first so the mixed branch below has exactly one mask to look at
            # rather than a None it can never actually see.
            return True
        if self.packed is None or other.packed is None:
            # A rect and a raster describe the same region only if the raster
            # is entirely True, which is worth checking rather than declaring
            # unequal: a lasso that happens to cover its whole bounding box is
            # the same selection as the rectangle, and recording an undo step
            # between them would put a no-op in front of the user.
            present = other.packed if self.packed is None else self.packed
            return _packed_is_full(present, self.bounds.w)
        return np.array_equal(self.packed, other.packed)

    def __hash__(self) -> int:
        return hash(
            (
                self.bounds,
                None if self.packed is None else self.packed.tobytes(),
                None if self.coverage is None else self.coverage.tobytes(),
            )
        )

    def __repr__(self) -> str:
        if self.coverage is not None:
            shape = "feathered"
        else:
            shape = "rect" if self.packed is None else "mask"
        b = self.bounds
        return f"Selection({shape} {b.w}x{b.h} at {b.x},{b.y})"

    # ------------------------------------------------------------------
    # Queries
    # ------------------------------------------------------------------

    @property
    def is_empty(self) -> bool:
        if self.bounds.is_empty:
            return True
        if self.coverage is not None:
            # A feather with nothing at 50% has an all-False `packed` and is
            # still selected, faintly.
            return not self.coverage.any()
        return self.packed is not None and not self.packed.any()

    @property
    def nbytes(self) -> int:
        """What this costs the history stack's budget. Zero for a rectangle,
        which is the point of the whole arrangement. A feather is a byte a
        cell on top of the packed mask."""
        packed = 0 if self.packed is None else self.packed.nbytes
        return packed + (0 if self.coverage is None else self.coverage.nbytes)

    @property
    def pixel_count(self) -> int:
        """The number of selected pixels.

        Named for what it counts, not `area`: the two are the same number for
        a rectangle but differ for every shape this exists to serve. Exact
        without a `count=width` argument to the popcount because
        `__post_init__` already rejects a non-zero tail byte, so the padding
        bits a byte-wise popcount would otherwise miscount are guaranteed
        zero. A feathered selection counts its 50% shape, so a feather with
        nothing at or above half coverage counts zero while not `is_empty`.
        """
        if self.packed is None:
            return self.bounds.w * self.bounds.h
        return int(_POPCOUNT[self.packed].sum())

    def contains(self, point: Point) -> bool:
        """Membership, which for a feathered selection is its 50% shape."""
        if not self.bounds.contains(point):
            return False
        if self.packed is None:
            return True
        column = point.x - self.bounds.x
        byte = self.packed[point.y - self.bounds.y, column // 8]
        # `np.packbits` is most-significant-bit first, so column 0 of a row is
        # the top bit of its first byte. Tested rather than unpacked: one point
        # does not need the row it sits in.
        return bool(byte >> (7 - column % 8) & 1)

    def to_mask(self, size: Size) -> np.ndarray:
        """A document-sized boolean array, materialised on demand.

        Deliberately not cached and not stored: for a rectangle this allocates
        a whole raster that the model exists to avoid holding, so it is here
        for the callers that genuinely need one array (a flood fill's
        bounding region, a test's oracle) and not for the paint path, which
        uses `window()` instead. A feathered selection gives its 50% shape.
        """
        full = np.zeros((size.h, size.w), dtype=bool)
        clipped = self.bounds.intersect(Rect.from_size(size))
        if clipped.is_empty:
            return full
        if self.packed is None:
            full[clipped.slices()] = True
            return full
        offset = Rect(
            clipped.x - self.bounds.x,
            clipped.y - self.bounds.y,
            clipped.w,
            clipped.h,
        )
        full[clipped.slices()] = self._unpack(offset)
        return full

    def _window_grid(self, rect: Rect, step: int):
        if step < 1:
            raise ValueError("selection window requires a positive step")
        shape = ((rect.h + step - 1) // step, (rect.w + step - 1) // step)
        overlap = align_to_grid(self.bounds.intersect(rect), rect, step)
        into = (
            slice((overlap.y - rect.y) // step, (overlap.bottom - rect.y + step - 1) // step),
            slice((overlap.x - rect.x) // step, (overlap.right - rect.x + step - 1) // step),
        )
        return shape, overlap, into

    def window(self, rect: Rect, *, step: int = 1) -> np.ndarray | None:
        """The `(rect.h, rect.w)` boolean sub-window of this selection.

        Returns `None` when `rect` lies wholly inside a rectangular selection,
        meaning "no clipping needed", which is the case a paint tool hits on
        almost every dab, and answering it with a comparison instead of an
        array is why clipping the pencil costs nothing when the selection is a
        rectangle.

        An all-False window (the rect is wholly outside) is returned as an
        array rather than as None, because None already means the opposite.

        **A feathered selection answers with its 50% shape and never with
        None**, even when `packed` is None. None tells the caller to write the
        whole rect unclipped, which under a feathered rectangle would write
        its soft edge hard. `step` reads just `rect[::step, ::step]`, starting
        from the request's own origin even when the selection begins later.
        """
        if step < 1:
            raise ValueError("selection window requires a positive step")
        overlap = self.bounds.intersect(rect)
        if (
            self.packed is None
            and self.coverage is None
            and overlap == rect
        ):
            return None
        shape, overlap, into = self._window_grid(rect, step)
        window = np.zeros(shape, dtype=bool)
        if overlap.is_empty:
            return window
        if self.packed is None:
            window[into] = True
        else:
            window[into] = self._sample_packed(overlap, step)
        return window

    def _unpack(self, rect: Rect) -> np.ndarray:
        """A sub-window of the packed mask, in mask-local coordinates.

        Rows slice for free and only the bytes the columns span are unpacked,
        which is the whole reason the packing is row-wise.
        """
        assert self.packed is not None
        rows = self.packed[rect.y : rect.y + rect.h]
        return _unpack_columns(rows, rect.x, rect.x + rect.w)

    def sampled_coverage_inside(self, rect: Rect, step: int) -> np.ndarray | None:
        """Coverage over a contained rect, as uint8 (feather) or bool (hard).

        Read only the sample grid at minification, even for a packed mask.
        None means fully covered, like `window`.
        """
        if rect.intersect(self.bounds) != rect or step < 1:
            raise ValueError("coverage sampling requires a contained rect and positive step")
        local = rect.translated(-self.bounds.x, -self.bounds.y)
        rows = slice(local.y, local.bottom, step)
        if self.coverage is not None:
            return self.coverage[rows, local.x:local.right:step]
        if self.packed is None:
            return None
        return self._sample_packed(rect, step)

    def _sample_packed(self, rect: Rect, step: int) -> np.ndarray:
        if step == 1:
            return self._unpack(rect.translated(-self.bounds.x, -self.bounds.y))
        local = rect.translated(-self.bounds.x, -self.bounds.y)
        rows = slice(local.y, local.bottom, step)
        columns = np.arange(local.x, local.right, step)
        taken = self.packed[rows, columns // 8]
        bits = np.right_shift(taken, (7 - columns % 8).astype(np.uint8))
        return (bits & 1).astype(bool)

    def coverage_window(self, rect: Rect, *, step: int = 1) -> np.ndarray | None:
        """The `(rect.h, rect.w)` uint8 coverage sub-window, 0 to 255.

        `window()`'s partner for a consumer that blends through a feather. A
        hard-edged selection answers `window() * 255`, so such a consumer has
        one code path, and None means the same as `window()`'s: the rect lies
        wholly inside a rectangular selection with no feather. The array is
        owned and writable, for the reason `_unpack_columns` gives. `step`
        uses the same sample grid as `window`.
        """
        if self.coverage is None:
            window = self.window(rect, step=step)
            if window is None:
                return None
            return window.astype(np.uint8) * np.uint8(255)
        shape, overlap, into = self._window_grid(rect, step)
        out = np.zeros(shape, dtype=np.uint8)
        if overlap.is_empty:
            return out
        out[into] = self.sampled_coverage_inside(overlap, step)
        return out

    def filled_coverage_window(self, rect: Rect) -> np.ndarray:
        """`coverage_window()` with its None spelled out as all 255, the
        shape `filled_window` gives the boolean one."""
        window = self.coverage_window(rect)
        if window is None:
            return np.full((rect.h, rect.w), 255, dtype=np.uint8)
        return window

    # ------------------------------------------------------------------
    # Operations
    # ------------------------------------------------------------------

    def translated(self, dx: int, dy: int) -> Selection:
        """The same shape at a new origin, sharing the packed mask and any
        coverage.

        A whole-pixel move cannot change which cells are selected, so there is
        nothing to recompute and nothing to copy. Here rather than in the
        transform module so that building a `Selection` out of packed bytes
        stays inside this file.
        """
        return Selection(
            bounds=self.bounds.translated(dx, dy),
            packed=self.packed,
            coverage=self.coverage,
        )

    def clipped_to(self, rect: Rect) -> Selection:
        """This selection with anything outside `rect` removed.

        **The masked branch goes through `_tighten` rather than constructing
        directly.** Cutting a mask against an edge is exactly what can leave a
        raster that is now all-True, or one whose surviving cells no longer
        reach its own bounding box, and neither normalises itself. The result
        would then compare equal to the free rectangle version of itself while
        still costing the 512 MiB history budget real bytes, which is the
        failure `_tighten` documents and the one nothing on screen would show.
        Clipping only ever removes cells, so trimming and normalising cannot
        change which region this describes.
        """
        clipped = self.bounds.intersect(rect)
        if clipped.is_empty:
            return Selection(bounds=Rect(0, 0, 0, 0))
        if clipped == self.bounds:
            # Already inside, so there is nothing to cut and no reason to
            # allocate. Not merely a tidy-up: the bounds tool clips on every
            # mouse-move, and a lasso mask copied per frame is a copy of the
            # thing the whole optional-mask arrangement exists to charge for.
            return self
        offset = Rect(
            clipped.x - self.bounds.x,
            clipped.y - self.bounds.y,
            clipped.w,
            clipped.h,
        )
        if self.coverage is not None:
            # Before the `packed is None` branch: a feathered rectangle has no
            # packed mask but must keep its feather.
            return _tighten_coverage(clipped, self.coverage[offset.slices()])
        if self.packed is None:
            return Selection(bounds=clipped)
        return _tighten(clipped, self._unpack(offset))

    def combine(self, other: Selection, mode: SelectionMode) -> Selection:
        """This selection combined with `other` under `mode`.

        **Worked in the smallest rect that can hold the answer**, never at
        document size: a union spans both bounds, a subtract can only shrink
        this one, and an intersect cannot leave the overlap. Allocating a
        document-sized raster to answer a question about two small rectangles
        is exactly the cost the optional mask exists to avoid.

        An empty result takes `clipped_to`'s shape, `Rect(0, 0, 0, 0)`. Most
        callers want `combined()` below instead, which turns that into the
        `None` the rest of the program means by "nothing selected".

        **With a feather on either side the arithmetic runs on coverage**:
        union is the elementwise max, intersect the min, and subtract is
        `a * (255 - b) / 255`, rounded, so a feathered subtrahend leaves a
        soft-edged hole rather than a hard one. Two hard selections keep the
        boolean path, which is exact and allocates a bit a cell less.
        """
        if mode is SelectionMode.REPLACE:
            return other
        if mode is SelectionMode.UNION:
            rect = self.bounds.union(other.bounds)
        elif mode is SelectionMode.SUBTRACT:
            rect = self.bounds
        elif mode is SelectionMode.INTERSECT:
            rect = self.bounds.intersect(other.bounds)
        else:
            raise ValueError(f"unknown selection mode {mode!r}")

        if rect.is_empty:
            return Selection(bounds=Rect(0, 0, 0, 0))

        if self.coverage is not None or other.coverage is not None:
            return _tighten_coverage(rect, self._combine_coverage(other, mode, rect))
        mine = self.filled_window(rect)
        theirs = other.filled_window(rect)
        if mode is SelectionMode.UNION:
            result = mine | theirs
        elif mode is SelectionMode.SUBTRACT:
            result = mine & ~theirs
        else:
            result = mine & theirs
        return _tighten(rect, result)

    def _combine_coverage(
        self, other: Selection, mode: SelectionMode, rect: Rect
    ) -> np.ndarray:
        """`combine`'s arithmetic over `rect` as uint8 coverage."""
        mine = self.filled_coverage_window(rect)
        theirs = other.filled_coverage_window(rect)
        if mode is SelectionMode.UNION:
            return np.maximum(mine, theirs)
        if mode is SelectionMode.INTERSECT:
            return np.minimum(mine, theirs)
        # A product over 255 is never exactly half a unit, so adding 127
        # before the floor divide is round-to-nearest.
        product = mine.astype(np.uint16) * (255 - theirs.astype(np.uint16))
        return ((product + 127) // 255).astype(np.uint8)

    def filled_window(self, rect: Rect) -> np.ndarray:
        """`window()` with its "no clipping needed" answer spelled out.

        `window` returns None for the case the paint tools care about (this
        rect is wholly inside a rectangular selection), which is the right
        answer there and the wrong shape here, where the array is about to be
        combined with another one, or resampled.
        """
        window = self.window(rect)
        if window is None:
            return np.ones((rect.h, rect.w), dtype=bool)
        return window


def _tighten(bounds: Rect, mask: np.ndarray) -> Selection:
    """A selection from a mask over `bounds`, trimmed and normalised.

    Two invariants keep the storage decision above holding, and **neither is
    automatic**. Both would go unnoticed, because a selection that costs too
    much looks exactly like one that does not:

    - **Trim to the mask's own bounding rect.** A subtract that removes the
      left half must shrink `bounds` too, or every later operation pays for
      rows that are empty.
    - **An all-True mask normalises back to `packed=None`.** `__eq__` already
      treats a full mask and a bare rect as equal, but `nbytes` does not, so
      without this a union of two adjacent rectangles that happens to form a
      rectangle costs 3.1 MB on a 5000x5000 document while comparing equal to
      the free version of itself.

    Takes a bool mask rather than a packed one, because `bounding_rect_of_mask`
    and the all-True normalisation both want one and every caller already has
    one in hand.
    """
    trimmed = bounding_rect_of_mask(mask)
    if trimmed.is_empty:
        return Selection(bounds=Rect(0, 0, 0, 0))
    absolute = trimmed.translated(bounds.x, bounds.y)
    inner = mask[trimmed.slices()]
    if inner.all():
        return Selection(bounds=absolute)
    return Selection(bounds=absolute, packed=pack_mask(inner))


def _tighten_coverage(bounds: Rect, coverage: np.ndarray) -> Selection:
    """`_tighten` for a uint8 coverage over `bounds`: the feathered canonical
    form.

    - **Trim on `coverage > 0`**, so `bounds` encloses the faint tail too.
    - **All 255 is the plain rectangle, and only 0 and 255 is the plain
      mask**, for the reason `_tighten` normalises an all-True mask: a hard
      shape stored as coverage costs a byte a cell and compares unequal to
      itself stored the free way.
    - **An all-False `packed` beside non-zero coverage stays.** Nothing at
      50% is still a selection, faintly, and collapsing it would deselect.

    The kept coverage is copied, since freezing a view would leave it writable
    through the caller's array.
    """
    if coverage.dtype != np.uint8:
        raise TypeError(f"selection coverage must be uint8, got {coverage.dtype}")
    if coverage.shape != (bounds.h, bounds.w):
        raise ValueError(
            f"selection coverage is {coverage.shape}, bounds need "
            f"{(bounds.h, bounds.w)}"
        )
    trimmed = bounding_rect_of_mask(coverage > 0)
    if trimmed.is_empty:
        return Selection(bounds=Rect(0, 0, 0, 0))
    absolute = trimmed.translated(bounds.x, bounds.y)
    inner = coverage[trimmed.slices()]
    solid = inner == 255
    if solid.all():
        return Selection(bounds=absolute)
    if ((inner == 0) | solid).all():
        return _tighten(absolute, solid)
    half = inner >= 128
    packed = None if half.all() else pack_mask(half)
    return Selection(bounds=absolute, packed=packed, coverage=inner.copy())


def combined(
    existing: Selection | None,
    new: Selection,
    mode: SelectionMode,
) -> Selection | None:
    """`existing` edited by `new` under `mode`, or None for nothing selected.

    **A free function beside the method because the existing selection is
    routinely `None`**, and a method cannot be called on it. With nothing
    selected, REPLACE and UNION give `new`, while SUBTRACT and INTERSECT give
    nothing: removing from nothing and overlapping with nothing are both
    empty, not "everything".

    Returns None for an empty result as well, since an empty `Selection` is
    not a state the rest of the program expects: Deselect's enabled state and
    the paint tools' fast path are both the `None` branch.
    """
    if mode is SelectionMode.REPLACE:
        result = new
    elif existing is None:
        if mode is not SelectionMode.UNION:
            return None
        result = new
    else:
        result = existing.combine(new, mode)
    return None if result.is_empty else result


def clip_window(
    window: np.ndarray,
    selection: Selection | None,
    rect: Rect,
) -> np.ndarray | None:
    """Narrow a paint tool's boolean window to what the selection allows.

    One implementation rather than one per tool: "what a selection does to a
    paint operation" is the same question for the pencil and the fill, and two
    copies of the answer would disagree about the edge exactly once.

    Returns `None` when nothing is left to paint, which every caller already
    has a branch for: a dab clipped entirely away and a dab entirely off the
    image are the same outcome.
    """
    if selection is None:
        return window
    allowed = selection.window(rect)
    if allowed is None:
        return window
    narrowed = window & allowed
    return None if not narrowed.any() else narrowed


def clip_coverage(
    coverage: np.ndarray,
    selection: Selection | None,
    rect: Rect,
) -> np.ndarray | None:
    """`clip_window` for a float coverage array: multiplies rather than ANDs.

    A sibling rather than a dtype branch inside `clip_window`. That function's
    boolean `&` is what a paint tool's bit-exactness guarantee is documented as
    resting on, in its words "a property of the same instructions", and that
    stays literally true only while nothing else is threaded through it.

    Returns `None` when nothing is left to paint, the same as `clip_window`,
    because every caller already has that branch.

    **A feathered selection multiplies its coverage in as a fraction**, which
    is how Brush, Eraser, Spray and Text feather with no change of their own.
    A hard one keeps the boolean window, since its fraction is exactly 0 or 1.
    """
    if selection is None:
        return coverage
    if selection.coverage is not None:
        allowed = selection.coverage_window(rect)
        narrowed = coverage * (allowed.astype(np.float32) / np.float32(255.0))
        return None if not narrowed.any() else narrowed
    allowed = selection.window(rect)
    if allowed is None:
        return coverage
    narrowed = coverage * allowed
    return None if not narrowed.any() else narrowed
