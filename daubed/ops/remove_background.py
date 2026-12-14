"""Remove Background: find a layer's background from the colours on its edge,
then erase it, or select it or the subject instead.

The finding is `core/background.py`'s: the colours sampled on the region's
edge, widened by Tolerance, and every region of those colours the edge
reaches (plus, under Remove, any enclosed one of at least Minimum area). It
does not recognise objects. A background that shares colours with the
subject's edge is out of reach; one that differs from it in colour (a key
colour, a sky, a gradient, a checkerboard, light noise) is found whatever its
shape.

**The region.** No selection: the whole layer, sampled on the image's border
on the chosen sides. A rectangular selection: that rectangle, sampled on its
border on the chosen sides. Any other selection: inside it only, sampled on
its whole outline, which is why Edges greys under one. Pixels outside the
selection are never written, never candidates and never samples, so a loose
lasso around the subject is the way to narrow a hard case.

**One computation answers every output.** `remove_background_render` finds
the background once per set of values, the first time it is asked, and keeps
it in the render object, the Smart Fill shape: the preview asks it for pixels
rect by rect, `apply` asks it for the whole region or for a selection. The
preview always shows the erase, whichever Output is chosen: what it erases is
the background selection, and what remains is the subject. Preview starts
on: the first preview of a 5000x5000 layer measured 0.2 s on a flat
background and 0.7 s on a noisy one.

**Erase on truecolour writes alpha only.** A background pixel's alpha goes to
0 and its RGB is kept, as Colour to Transparency keeps it, so Set All Alpha to
Max still reveals it. Under a feathered selection the erase is blended by
coverage through `stamp.blend_through`, so it fades where the selection does;
the region is then every pixel with any coverage, Smart Fill's rule.

**Erase on indexed writes the transparent index, never the palette.** The
lowest fully transparent entry, so no second transparent index is minted.
With none, `(0, 0, 0, 0)` is appended and written, and the palette edit and
the pixels are one undo step: `commands.set_palette` (which also records a
raised save depth, 16 entries on a 4-bit file becoming 17) then the pixel
diff, folded by `history.group_since`. A full 256-entry palette with no
transparent entry has nowhere to put one, so Erase refuses and names Colour to
Transparency, which can make an entry transparent; the Select outputs need no
entry and run. Already transparent pixels are left as they are, so a second
transparent entry's pixels keep their index. Tolerance 0 matches the sampled
indices exactly, as the Wand does: a duplicate colour under another index is
not background.

**The Select outputs set the selection and write nothing.** Background is the
found set; Subject is the region less it, so both stay inside an existing
selection, and under a feather each keeps its coverage. `written_layers` is
then empty, so a locked or hidden layer can be read and a run over several
selected layers runs once. A result that selects nothing raises
`RegionEmpty`, never returns False: a macro replay counts False as a no-op and
would let the steps after it reach the whole layer. With no visible pixel on
the sampled edge nothing is found, so both outputs raise.

**Progress is one bar over five phases**: sampling the edge, matching
colours, joining regions and marking the background, each reported by the
core in its own `done` of `total`, then for an erase the erase itself. Its
last report comes before the first write, so a cancel at any report leaves
the document untouched. The erase works from the found mask, not from a
rendered copy of the layer compared back against it: at 5000x5000 the copy
and compare alone held one gap between reports to 0.84 s, against 0.23 s now.

**The edge is hard: each pixel is kept or erased whole.** A soft edge that
unmixed the background out of an antialiased fringe was built as a
measurement and not shipped. Its gain followed subject/backdrop contrast:
large on a high-contrast antialiased subject, short of halving the edge error
(which it had to do) on defocused, photo-like edges, and slightly worse than
the hard edge on low-contrast soft edges. And on grey-shaded pixel art in
front of a grey backdrop a fill pixel reads exactly as a mixture, so no
colour rule keeps the art exact.
Macro steps recorded while the two options were declared still carry
`soft_edge` and `clean_colours`; replay drops unknown keys, so they run as
they did.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from daubed.core.background import (
    MARKING_NOTE,
    SIDES,
    background_mask,
    candidates_indexed,
    candidates_rgb,
    edge_samples,
    is_shaped,
    ring_samples,
)
from daubed.core.colour_match import PERCENT_RANGE, tolerance_to_limit
from daubed.core.convert import with_transparent_entry
from daubed.core.geometry import Rect, bounding_rect_of_mask
from daubed.core.history import commands
from daubed.core.options import ChoiceOption, IntOption, OptionState
from daubed.core.palette import LUT_SIZE
from daubed.core.progress import NULL_PROGRESS, Progress, check_cancelled
from daubed.core.selection import Selection, pack_mask
from daubed.core.stamp import blend_through
from daubed.ops.base import (
    CATEGORY_ALPHA,
    MENU_ADJUSTMENTS,
    Availability,
    Operation,
    choice_value,
)
from daubed.ops.macro_commands import RegionEmpty, nothing_left

DESCRIPTION = "Remove Background"

OUTPUT_ERASE = "erase"
OUTPUT_SELECT_BACKGROUND = "select_background"
OUTPUT_SELECT_SUBJECT = "select_subject"
OUTPUT_CHOICES = (
    (OUTPUT_ERASE, "Erase background"),
    (OUTPUT_SELECT_BACKGROUND, "Select background"),
    (OUTPUT_SELECT_SUBJECT, "Select subject"),
)

EDGES_CHOICES = (
    ("all", "All edges"),
    ("top_sides", "Top and sides"),
    ("top", "Top only"),
    ("left_right", "Left and right"),
)
_SIDES = {
    "all": SIDES,
    "top_sides": ("top", "left", "right"),
    "top": ("top",),
    "left_right": ("left", "right"),
}

ENCLOSED_KEEP = "keep"
ENCLOSED_REMOVE = "remove"
ENCLOSED_CHOICES = ((ENCLOSED_KEEP, "Keep"), (ENCLOSED_REMOVE, "Remove"))

TOLERANCE_RANGE = PERCENT_RANGE
#: At 3 % the gradient backgrounds tried did not segment; at 8 % every one did,
#: and contiguity keeps a generous tolerance from reaching inside the subject.
DEFAULT_TOLERANCE = 8
ENCLOSED_MIN_RANGE = (1, 100_000)
DEFAULT_ENCLOSED_MIN = 16

FULL_PALETTE_REASON = (
    "This palette has 256 entries and none is transparent, so there is no entry "
    "to erase to. Make one transparent with Adjustments > Alpha > Colour to "
    "Transparency, or choose a Select output."
)
EDGES_SHAPED_REASON = (
    "The selection is not a rectangle, so its whole outline is sampled, "
    "whichever edges are chosen."
)
ENCLOSED_MIN_REASON = "Used only when Enclosed areas is Remove."

#: Phases of the one progress bar, in order.
_SAMPLING, _MATCHING, _JOINING, _MARKING, _ERASING = range(5)
_PHASES = 5
_SAMPLING_NOTE = "Sampling the edge"
_ERASING_NOTE = "Erasing"
#: Pixels erased between two progress reports.
_ERASE_RUN = 1 << 19


class _Phase:
    """Phase `index`'s share of one bar of `_PHASES`, from a reporter that
    counts its own `done` of `total` from 0."""

    def __init__(self, progress: Progress, index: int) -> None:
        self.progress = progress
        self.index = index

    def report(self, done: int, total: int, note: str = "") -> None:
        share = 1000 * max(0, min(done, total)) // max(1, total)
        self.progress.report(self.index * 1000 + share, _PHASES * 1000, note)


class _MaskPhases:
    """`background_mask`'s two sequences, labelling then marking, as two phases."""

    def __init__(self, progress: Progress) -> None:
        self.joining = _Phase(progress, _JOINING)
        self.marking = _Phase(progress, _MARKING)

    def report(self, done: int, total: int, note: str = "") -> None:
        phase = self.marking if note == MARKING_NOTE else self.joining
        phase.report(done, total, note)


def _output(values) -> str:
    return choice_value(values, "output", OUTPUT_CHOICES, OUTPUT_ERASE)


def _no_entry_to_erase_to(palette) -> bool:
    """A full palette with no transparent entry, which Erase cannot write."""
    return palette is not None and palette.transparent_index is None and len(palette) >= LUT_SIZE


def _region_window(document) -> Rect:
    selection = document.selection
    if selection is None:
        return document.rect
    return selection.bounds.intersect(document.rect)


def selection_is_shaped(document) -> bool:
    """Whether the selection over the canvas is anything but a filled
    rectangle, the case `edge_samples` samples whole and Edges cannot narrow.
    `edge_samples`' own test, on the same window, so the two cannot disagree."""
    selection = document.selection
    if selection is None:
        return False
    window = _region_window(document)
    if window.is_empty:
        return False
    if selection.coverage is not None:
        return is_shaped(selection.filled_coverage_window(window) > 0)
    return is_shaped(selection.window(window))


@dataclass(frozen=True)
class _Found:
    """The background over `window`: `removed` and `allowed` are window-sized
    bool masks (`allowed` None for all of it), `coverage` the feather's uint8
    coverage there or None, `sampled` whether the edge gave any colour."""

    window: Rect
    removed: np.ndarray
    allowed: np.ndarray | None
    coverage: np.ndarray | None
    sampled: bool


class BackgroundRender:
    """`render(rect)`: the active layer's pixels over `rect` with the
    background erased, `(h, w, 4)` on truecolour or `(h, w)` indices. Also
    `found()`, `selection(output)` and `erasable`.

    Nothing runs until the first question, so building one to decide whether
    to offer a preview costs no search, and the answer is kept for every
    later question. A new set of values builds a new render, so an old answer
    is never reused for new values.
    """

    def __init__(self, document, values, progress: Progress) -> None:
        self._pixels = document.layers[document.active_index].pixels
        self._palette = document.palette
        self._selection = document.selection
        self._window = _region_window(document)
        self._progress = progress
        low, high = TOLERANCE_RANGE
        tolerance = int(values.get("tolerance", DEFAULT_TOLERANCE))
        self._limit = tolerance_to_limit(max(low, min(high, tolerance)))
        self._sides = _SIDES[choice_value(values, "edges", EDGES_CHOICES, "all")]
        self._enclosed_min = None
        if choice_value(values, "enclosed", ENCLOSED_CHOICES, ENCLOSED_KEEP) == ENCLOSED_REMOVE:
            low, high = ENCLOSED_MIN_RANGE
            area = int(values.get("enclosed_min", DEFAULT_ENCLOSED_MIN))
            self._enclosed_min = max(low, min(high, area))
        palette = self._palette
        #: The index an indexed erase writes, None where there is none to write.
        self.transparent: int | None = None
        if palette is not None and not _no_entry_to_erase_to(palette):
            found = palette.transparent_index
            self.transparent = len(palette) if found is None else found
        self._found: _Found | None = None

    @property
    def erasable(self) -> bool:
        return self._palette is None or self.transparent is not None

    @property
    def appends_entry(self) -> bool:
        """Whether an indexed erase appends the transparent entry it writes."""
        palette = self._palette
        return palette is not None and self.transparent == len(palette)

    def found(self) -> _Found:
        if self._found is None:
            self._found = self._find()
        return self._found

    def _find(self) -> _Found:
        window = self._window
        shape = (window.h, window.w)
        selection = self._selection
        allowed = coverage = None
        if selection is not None and not window.is_empty:
            if selection.coverage is not None:
                coverage = selection.filled_coverage_window(window)
                allowed = coverage > 0
            else:
                allowed = selection.window(window)
        sampling = _Phase(self._progress, _SAMPLING)
        sampling.report(0, 1, _SAMPLING_NOTE)
        check_cancelled()
        region = self._pixels[window.slices()]
        ring = edge_samples(shape, allowed, self._sides)
        if self._palette is None:
            visible = region[..., 3] > 0
        else:
            visible = self._palette.opaque_lut[region]
        samples = ring_samples(region, ring, visible)
        sampling.report(1, 1, _SAMPLING_NOTE)
        if not len(samples):
            empty = np.zeros(shape, dtype=bool)
            return _Found(window, empty, allowed, coverage, sampled=False)
        matching = _Phase(self._progress, _MATCHING)
        if self._palette is None:
            candidate = candidates_rgb(
                region, samples, self._limit, visible=visible, progress=matching
            )
        else:
            candidate = candidates_indexed(
                region, samples, self._palette, self._limit, progress=matching
            )
        removed = background_mask(
            candidate, ring, allowed, self._enclosed_min, progress=_MaskPhases(self._progress)
        )
        return _Found(window, removed, allowed, coverage, sampled=True)

    def erased_at(self, pixels: np.ndarray, local: Rect) -> np.ndarray:
        """Which of `pixels`, the layer over `local` (window coordinates,
        inside the window), the erase changes: background and still visible.
        Already transparent pixels keep their value, a second transparent
        entry's index included."""
        found = self.found()
        hit = found.removed[local.slices()]
        if self._palette is None:
            return hit & (pixels[..., 3] > 0)
        return hit & self._palette.opaque_lut[pixels]

    def erase(self, before: np.ndarray, coverage: np.ndarray | None) -> np.ndarray:
        """`before`, a run of the pixels `erased_at` picks, as the erase leaves
        them; `coverage` is theirs under a feather, else None. The one rule
        the preview and `apply` share."""
        if self._palette is not None:
            return np.full_like(before, self.transparent)
        after = before.copy()
        after[:, 3] = 0
        if coverage is None:
            return after
        return blend_through(before[None], after[None], coverage[None])[0]

    def coverage_at(self, local: Rect, hit: np.ndarray) -> np.ndarray | None:
        """The feather's coverage at `hit` over `local`, or None unfeathered."""
        coverage = self.found().coverage
        return None if coverage is None else coverage[local.slices()][hit]

    def __call__(self, rect: Rect) -> np.ndarray:
        out = self._pixels[rect.slices()].copy()
        if not self.erasable:
            return out
        found = self.found()
        overlap = rect.intersect(found.window)
        if overlap.is_empty:
            return out
        local = overlap.translated(-found.window.x, -found.window.y)
        view = out[overlap.translated(-rect.x, -rect.y).slices()]
        hit = self.erased_at(view, local)
        if hit.any():
            view[hit] = self.erase(view[hit], self.coverage_at(local, hit))
        return out

    def selection(self, output: str) -> Selection | None:
        """The selection `output` sets, or None when it would select nothing."""
        found = self.found()
        if not found.sampled:
            return None
        if output == OUTPUT_SELECT_BACKGROUND:
            region = found.removed
        else:
            region = ~found.removed if found.allowed is None else found.allowed & ~found.removed
        if found.coverage is None:
            chosen = Selection.from_mask(found.window, region)
        else:
            chosen = Selection.from_coverage(
                found.window, np.where(region, found.coverage, 0).astype(np.uint8)
            )
        return None if chosen.is_empty else chosen


def remove_background_render(document, values, progress: Progress) -> BackgroundRender | None:
    """The render for `values` on `document`'s active layer, or None with no
    layer to read. `apply` and the preview both run it."""
    if not document.layers:
        return None
    return BackgroundRender(document, values, progress)


class RemoveBackgroundOperation(Operation):
    name = "remove_background"
    title = "Remove Background..."
    help_page = "09-changing-the-whole-image"
    menu = MENU_ADJUSTMENTS
    category = CATEGORY_ALPHA
    icon = "adjust-remove-background"
    presets = True
    long_running = True
    # The Select outputs write no layer, so `runs_per_layer` runs them once.
    per_layer = True
    status_tip = (
        "Erase the background found from the colours along the edge, or select "
        "it or the subject. On an indexed image with no transparent entry one is "
        "added, which can raise the saved bit depth."
    )

    def options_schema(self):
        tolerance_low, tolerance_high = TOLERANCE_RANGE
        enclosed_low, enclosed_high = ENCLOSED_MIN_RANGE
        return (
            ChoiceOption(
                name="output",
                label="Output",
                choices=OUTPUT_CHOICES,
                default=OUTPUT_ERASE,
                tip=(
                    "Erase background makes it transparent. Select background and "
                    "Select subject set the selection instead and change no pixels. "
                    "The preview always shows the erase: what it erases is the "
                    "background, and what remains is the subject."
                ),
            ),
            IntOption(
                name="tolerance",
                label="Tolerance",
                minimum=tolerance_low,
                maximum=tolerance_high,
                default=DEFAULT_TOLERANCE,
                suffix=" %",
                tip=(
                    "How far each of red, green and blue may be from a colour found "
                    "on the edge and still count as background. 0 % matches those "
                    "colours exactly, and on an indexed image those palette indices."
                ),
                slider=True,
            ),
            ChoiceOption(
                name="edges",
                label="Edges",
                choices=EDGES_CHOICES,
                default="all",
                tip=(
                    "Which edges of the image, or of a rectangular selection, the "
                    "background colours are taken from. Leave out a side the subject "
                    "touches."
                ),
            ),
            ChoiceOption(
                name="enclosed",
                label="Enclosed areas",
                choices=ENCLOSED_CHOICES,
                default=ENCLOSED_KEEP,
                tip=(
                    "Background-coloured areas the edge does not reach, such as a gap "
                    "between an arm and a body. Keep leaves them; Remove takes those "
                    "of at least Minimum area too."
                ),
            ),
            IntOption(
                name="enclosed_min",
                label="Minimum area",
                minimum=enclosed_low,
                maximum=enclosed_high,
                default=DEFAULT_ENCLOSED_MIN,
                suffix=" px",
                tip=(
                    "The smallest enclosed area Remove takes, in pixels. Smaller ones "
                    "are kept, so the subject's own specks of a background colour stay."
                ),
            ),
        )

    def option_state(self, name: str, document=None) -> OptionState:
        if name == "enclosed_min" and self.option("enclosed") != ENCLOSED_REMOVE:
            return OptionState(False, self.option(name), reason=ENCLOSED_MIN_REASON)
        if name == "edges" and document is not None and selection_is_shaped(document):
            return OptionState(False, self.option(name), reason=EDGES_SHAPED_REASON)
        return super().option_state(name, document)

    def selects_at(self, values) -> bool:
        return _output(values) != OUTPUT_ERASE

    def written_layers(self, document, values):
        if _output(values) != OUTPUT_ERASE:
            return ()
        return (document.active_layer,)

    def can_open(self, document) -> Availability:
        # The Select outputs write no layer and need no palette entry, so what
        # refuses them refuses every value.
        return super().can_run(document, {"output": OUTPUT_SELECT_BACKGROUND})

    def can_run(self, document, values=None) -> Availability:
        values = self.options if values is None else values
        ready = super().can_run(document, values)
        erase = _output(values) == OUTPUT_ERASE
        if ready.enabled and erase and _no_entry_to_erase_to(document.palette):
            return Availability(False, FULL_PALETTE_REASON)
        return ready

    def preview_window(self, values, document):
        render = remove_background_render(document, values, NULL_PROGRESS)
        if render is None or not render.erasable:
            return None
        return render

    def apply(self, document, values, progress: Progress) -> bool:
        render = remove_background_render(document, values, progress)
        if render is None:
            return False
        output = _output(values)
        if output != OUTPUT_ERASE:
            chosen = render.selection(output)
            if chosen is None:
                raise RegionEmpty(nothing_left(DESCRIPTION))
            return commands.set_selection(document, chosen, description=DESCRIPTION)
        if not render.erasable:
            return False
        found = render.found()
        if not found.removed.any():
            return False
        erasing = _Phase(progress, _ERASING)
        erasing.report(0, 1, _ERASING_NOTE)
        window = found.window
        index = document.active_index
        layer = document.layers[index]
        whole = Rect(0, 0, window.w, window.h)
        changed = render.erased_at(layer.pixels[window.slices()], whole)
        if not changed.any():
            return False
        local = bounding_rect_of_mask(changed)
        bounds = Rect(window.x + local.x, window.y + local.y, local.w, local.h)
        sub = changed[local.slices()]
        target = layer.pixels[bounds.slices()]
        original = target[sub]
        coverage = render.coverage_at(local, sub)
        # In runs, each reported: one blend of a 5000x5000 feather took 1.5 s and 2.8 GB.
        erased = np.empty_like(original)
        starts = range(0, len(original), _ERASE_RUN)
        for step, start in enumerate(starts, start=1):
            erasing.report(step, len(starts) + 1, _ERASING_NOTE)
            run = slice(start, start + _ERASE_RUN)
            erased[run] = render.erase(original[run], None if coverage is None else coverage[run])
        if found.coverage is not None:
            # A faint feather can round a pixel back to itself, which is no change.
            moved = (erased != original).any(axis=1)
            if not moved.all():
                sub.flat[np.flatnonzero(sub)[~moved]] = False
                original, erased = original[moved], erased[moved]
                if not len(original):
                    return False
        # The last cancel point: nothing below reports, so a cancel never leaves half an edit.
        erasing.report(1, 1, _ERASING_NOTE)
        history = document.history
        items = history.undo_items()
        mark = items[-1] if items else None
        appended = render.appends_entry
        if appended:
            commands.set_palette(
                document, with_transparent_entry(document.palette), description=DESCRIPTION
            )
        target[sub] = erased
        # touch() before recording, which does not touch: the compositor's ordering rule.
        layer.touch()
        packed = None if sub.all() else pack_mask(sub)
        commands.record_pixel_diff(
            document, bounds, packed, original, index, description=DESCRIPTION
        )
        if appended:
            history.group_since(mark, DESCRIPTION)
        return True


__all__ = [
    "BackgroundRender",
    "DESCRIPTION",
    "EDGES_CHOICES",
    "ENCLOSED_CHOICES",
    "OUTPUT_CHOICES",
    "OUTPUT_ERASE",
    "OUTPUT_SELECT_BACKGROUND",
    "OUTPUT_SELECT_SUBJECT",
    "RemoveBackgroundOperation",
    "remove_background_render",
    "selection_is_shaped",
]
