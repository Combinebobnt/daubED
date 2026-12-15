"""Smart Fill: fill the selection with patches copied from around it.

The algorithm is `core/inpaint.py`'s greedy exemplar fill; this module is the
document-shaped wrapper around it: which pixels are the hole, which are the
source, what the match is scored on, and how the result reaches history.

**The source is a band around the selection, transparent pixels included.**
Sample area sets the band's width; Sample from keeps all of it (All around),
only the part level with the selection's rows (Sides) or columns (Top and
bottom), or drops the band for the whole layer outside the selection (Whole
layer, the fill before these controls existed). A band is square-cornered, a
dilation in max-norm. A patch qualifies when it is wholly outside the hole and
overlaps the band, so a band thinner than a patch, or Sides on a hole a few
rows tall, still has candidates. Filling a detail on a sprite's edge has to be
able to reproduce the background around it, and a source that skipped
transparency could only ever paint the hole opaque. A source with nothing but
transparency is therefore not refused: it fills with transparency.

**Fill direction** is `core/inpaint.py`'s fill order. Inwards with Sides or Top
and bottom fills from the sampled edges toward the centre line; Outwards takes
the front nearest the centre first; Random shuffles the front from the seed.

**Opens on All around and Variation 10.** paint.net's Content Aware Fill opens
on Sides, but on real wall and grate textures Sides broke vertical bars that
All around rebuilt cleanly. Variation is a percentage of the best score, so a
patch matching exactly still wins outright; at 0 the Seed would do nothing.

**Scoring is on what the user sees, copying is of what the layer holds.** An
indexed layer is scored on `indexed_scoring`'s RGBA (alpha from the palette's
`opaque_lut`) and copies indices, so every index written already occurs outside
the hole and the palette is never touched. A truecolour layer is scored on its
RGBA with the RGB zeroed wherever alpha is 0, so two fully transparent pixels
match whatever colour each happens to hide, and copies its own RGBA.

**A feathered selection fills every pixel it covers at all.** The hole is
wherever coverage is above 0, faint tail included, and the fill is blended
back over the original by coverage, so the patch fades out where the selection
does. The source is then everything with no coverage. Only a truecolour
document can carry coverage, so the blend never meets an index.

**Runs in index space, and does not refuse under a selection.** Like Outline
and Morphology, this writes values that already exist in the layer rather than
inventing a colour between palette entries, so `refuse_indexed_selection`
would be wrong here, not merely unnecessary. The selection is the whole input.

**A band is searched whole, every step; Search radius applies to Whole layer
only.** A window centred on the fill front cannot reach a Sides band a
hole-width away on the far side, so the band replaces the window rather than
composing with it. Each step's cost follows the band's area, and the number of
steps the hole's; the band's patches are scored by `core/inpaint.py`'s matrix
scan, which keeps that product affordable up to its memory budget (about
340,000 candidates at the default patch size) and falls back to the pruned
scan past it.

**Under Whole layer the search radius is raised to fit the hole.** The search
window is centred on the fill front, so a hole deeper than about the radius
less one patch runs out of source partway through. `apply` therefore searches
at least half the hole's larger side plus one patch, whatever the option says;
a hole so large that even the radius cap cannot reach past it is refused by
`availability`, from the selection's bounds alone.

**When no patch fits, `apply` refuses rather than doing nothing.**
`availability` must stay O(1), so it refuses up front only what a plain
rectangle's bounds show. `source_refusal` answers exactly, from the same
`source_candidates` predicate the fill runs on, so a shaped selection, a band
too narrow or an image smaller than one patch is caught before the fill: the
dialog shows the reason and greys OK, and `apply` raises `OperationRefused`,
which a macro replay stops on instead of walking past as a no-op. A Whole
layer fill that runs out partway raises the same with `RAN_OUT_REASON`.

**The band is built over a window, never per offset across the canvas.** A
dilation by Sample area done offset by offset costs that many full-canvas
passes before the fill's first cancellation check; an integral-image count
over the selection's bounds grown by the area costs one pass of that window.

**History is a pixel diff, not a snapshot.** An inpaint knows exactly which
pixels it changed, so it records those and their original values only, which
never costs more than one layer's worth against a snapshot's two.

**Long running.** `apply` reports through `progress` and builds into a working
copy, so a `Cancelled` raised mid-fill unwinds past the assign-back and leaves
the layer untouched. Catching it is `run_operation`'s job, not this module's.

**Previewed through the same fill, and on by default.** The preview runs
`smart_fill_render` with a progress that never reports, once per spec, and
crops that result for each rect. Measured at a Sides band at about 0.02 s for
a 32x32 hole in a 256x256 image and 0.08 s for 64x64 in 512x512; the default
All around takes 0.05 s and 0.35 s, against Whole layer's 0.15 s and 0.7 s.
The widest band around a 32x32 hole in 2048x2048 is over the matrix budget
and takes about 9 s; a 300x300 hole in 5000x5000 at the defaults about 27 s.
It starts on all the same, as
other editors' content-aware fills do, because it builds off the GUI thread
and a newer value change supersedes the running fill, so the dialog never
waits on it.
"""

from __future__ import annotations

import math

import numpy as np

from daubed.core.components import label_runs
from daubed.core.geometry import Rect, bounding_rect_of_mask
from daubed.core.history import commands
from daubed.core.inpaint import (
    DEFAULT_PATCH_SIZE,
    DEFAULT_SEARCH_RADIUS,
    DEFAULT_SEED,
    PATCH_SIZE_RANGE,
    SEARCH_RADIUS_RANGE,
    SEED_RANGE,
    VARIATION_RANGE,
    NoSourcePatch,
    box_sum,
    indexed_scoring,
    inpaint,
    source_candidates,
)
from daubed.core.options import ChoiceOption, IntOption
from daubed.core.progress import NULL_PROGRESS, Progress, TimeLeft
from daubed.core.rasterise import dilate_mask_square
from daubed.core.selection import Selection, pack_mask
from daubed.core.stamp import blend_through
from daubed.ops.base import (
    CATEGORY_TEXTURE,
    MENU_EFFECTS,
    PREVIEW_REVEAL,
    Availability,
    Operation,
    OperationRefused,
    choice_value,
)

NO_SELECTION_REASON = "Select the area to fill first."
WHOLE_DOCUMENT_REASON = (
    "The selection covers the whole image, so there is nothing left to copy from."
)


SAMPLE_AREA_RANGE = (1, 512)
DEFAULT_SAMPLE_AREA = 50

SAMPLE_AROUND = "around"
SAMPLE_SIDES = "sides"
SAMPLE_TOP_BOTTOM = "top_bottom"
SAMPLE_LAYER = "layer"
SAMPLE_FROM_CHOICES = (
    (SAMPLE_AROUND, "All around"),
    (SAMPLE_SIDES, "Sides"),
    (SAMPLE_TOP_BOTTOM, "Top and bottom"),
    (SAMPLE_LAYER, "Whole layer"),
)
DEFAULT_SAMPLE_FROM = SAMPLE_AROUND

# Above the core's 0 so the dialog's Seed does something; exact matches stay exact.
DEFAULT_VARIATION = 10

FILL_DIRECTION_CHOICES = (
    ("inwards", "Inwards to centre"),
    ("outwards", "Outwards from centre"),
    ("random", "Random"),
)
DEFAULT_FILL_DIRECTION = "inwards"

#: The core's fill-order axis per Sample from: the band's own direction.
_AXIS = {SAMPLE_AROUND: None, SAMPLE_SIDES: "x", SAMPLE_TOP_BOTTOM: "y", SAMPLE_LAYER: None}


def _no_side_reason(sample_from: str) -> str:
    if sample_from == SAMPLE_SIDES:
        return (
            "Sample from Sides has nothing to copy: the selection leaves less than "
            "a patch's width of image on either side. Choose another Sample from."
        )
    return (
        "Sample from Top and bottom has nothing to copy: the selection leaves less "
        "than a patch's height of image above or below it. Choose another Sample from."
    )


def smaller_than_patch_reason(patch_size: int) -> str:
    return (
        f"The image is smaller than one {patch_size} px patch, so there is nothing "
        "to copy from. Try a smaller Patch size."
    )


def no_source_reason(
    sample_from: str, patch_size: int, elsewhere: bool, whole_layer: bool
) -> str:
    """Why no patch qualifies under `sample_from`, with only the changes that
    could help: a wider band or another Sample from when some patch fits
    `elsewhere` outside the selection, Whole layer when it can also reach
    across (`whole_layer`), a smaller patch unless it is already the smallest."""
    p = patch_size
    smaller = p > PATCH_SIZE_RANGE[0]
    if sample_from == SAMPLE_LAYER:
        opening = f"Nothing to copy from: no whole {p} px patch fits outside the selection."
        tries = ["a smaller Patch size"] if smaller else []
    else:
        if sample_from == SAMPLE_AROUND:
            opening = (
                f"Nothing to copy from: no whole {p} px patch fits outside the "
                "selection within Sample area."
            )
            other = "Whole layer" if whole_layer else ""
        else:
            where = "beside" if sample_from == SAMPLE_SIDES else "above or below"
            label = dict(SAMPLE_FROM_CHOICES)[sample_from]
            opening = (
                f"Sample from {label} has nothing to copy: no whole {p} px patch "
                f"fits {where} the selection."
            )
            other = "another Sample from" if elsewhere else ""
        tries = ["a larger Sample area"] if elsewhere else []
        tries += ["a smaller Patch size"] if smaller else []
        tries += [other] if other else []
    if not tries:
        return opening
    if len(tries) == 1:
        return f"{opening} Try {tries[0]}."
    return f"{opening} Try {', '.join(tries[:-1])}, or {tries[-1]}."


RAN_OUT_REASON = (
    "Smart Fill ran out of patches partway: part of the selection is further "
    "than Search radius from any whole patch outside it. Try a larger Search "
    "radius or a smaller Patch size."
)


def sample_band(hole: np.ndarray, rect: Rect, area: int, sample_from: str) -> np.ndarray:
    """The pixels within `area` of `hole` in max-norm, less the hole, cropped
    for Sides to `rect`'s rows and for Top and bottom to its columns.

    `rect` holds every hole pixel, so the count only ever reads the window
    `rect` grown by `area`, and is one integral image over it."""
    height, width = hole.shape
    band = np.zeros_like(hole)
    window = rect.expanded(area).intersect(Rect(0, 0, width, height))
    padded = np.zeros((window.h + 2 * area, window.w + 2 * area), dtype=bool)
    padded[area : area + window.h, area : area + window.w] = hole[window.slices()]
    band[window.slices()] = box_sum(padded, 2 * area + 1) > 0
    band &= ~hole
    if sample_from == SAMPLE_SIDES:
        band[: rect.y] = False
        band[rect.bottom :] = False
    elif sample_from == SAMPLE_TOP_BOTTOM:
        band[:, : rect.x] = False
        band[:, rect.right :] = False
    return band


def _force_odd(value: int) -> int:
    """Round a patch size up to the next odd number, so a patch has a centre."""
    return value if value % 2 == 1 else value + 1


def _patch_size(value) -> int:
    low, high = PATCH_SIZE_RANGE
    return min(high, _force_odd(max(low, int(value))))


def patch_size_of(values) -> int:
    """The patch size a fill with `values` uses: clamped, and rounded up to odd."""
    return _patch_size(values.get("patch_size", DEFAULT_PATCH_SIZE))


def needed_radius(rect: Rect, patch_size: int) -> int:
    """The smallest search radius that reaches past a hole spanning `rect`
    from anywhere on its fill front."""
    return math.ceil(max(rect.w, rect.h) / 2) + patch_size


def hole_needed_radius(hole, rect: Rect, patch_size: int) -> int:
    """`needed_radius` for the widest part of a hole lying within `rect`,
    parts closer than half a patch counting as one: a mirrored stroke's two
    copies each span the stroke, not the gap between them."""
    half = patch_size // 2
    height, width = hole.shape
    left, top = max(0, rect.x - half), max(0, rect.y - half)
    right = min(width, rect.x + rect.w + half)
    bottom = min(height, rect.y + rect.h + half)
    crop = hole[top:bottom, left:right]
    ids, roots, _areas = label_runs(dilate_mask_square(crop, half) if half else crop)
    ys, xs = np.nonzero(crop)
    if ys.size == 0:
        return patch_size
    part = roots[ids[ys, xs]]
    span = 0
    for low, high in ((ys.min(), ys), (xs.min(), xs)):
        lo = np.full(roots.size, high.max(), dtype=np.int64)
        hi = np.full(roots.size, low, dtype=np.int64)
        np.minimum.at(lo, part, high)
        np.maximum.at(hi, part, high)
        span = max(span, int((hi - lo).max()) + 1)
    return math.ceil(span / 2) + patch_size


def too_large_reason(patch_size: int, what: str = "selection") -> str:
    span = 2 * (SEARCH_RADIUS_RANGE[1] - patch_size)
    return (
        f"The {what} is too large to fill: at patch size {patch_size}, "
        f"Smart Fill reaches across at most {span} pixels."
    )


def _sample_area(values) -> int:
    low, high = SAMPLE_AREA_RANGE
    return max(low, min(high, int(values.get("sample_area", DEFAULT_SAMPLE_AREA))))


def _selection_hole(document):
    """`(rect, hole, coverage)` for the selection, or None with nothing to fill."""
    selection = document.selection
    if selection is None:
        return None
    rect = selection.bounds.intersect(document.rect)
    if rect.is_empty:
        return None
    coverage = None
    if selection.coverage is not None:
        coverage = selection.filled_coverage_window(document.rect)
        hole = coverage > 0
    else:
        hole = selection.to_mask(document.size)
    return rect, hole, coverage


#: One `(selection, key, answer)`: the dialog asks on every edit, and only
#: the selection, size, patch size, Sample from and Sample area decide it.
_refusal_cache: list = []


def source_refusal(document, values) -> str:
    """Why a fill at `values` would find no patch to copy, or "" when one exists.

    Exact against `inpaint`, which runs on the same `source_candidates`, but
    computed only over the selection's bounds grown by Sample area plus one
    patch: a qualifying patch overlaps the band, which lies within Sample area
    of the bounds, so the whole patch lies within that margin. Whole layer
    looks at the whole canvas. A fill can still run out partway under Whole
    layer (`RAN_OUT_REASON`); nothing short of the fill sees that.
    """
    patch_size = patch_size_of(values)
    sample_from = choice_value(values, "sample_from", SAMPLE_FROM_CHOICES, DEFAULT_SAMPLE_FROM)
    area = None if sample_from == SAMPLE_LAYER else _sample_area(values)
    selection = document.selection
    key = (document.size, patch_size, sample_from, area)
    if _refusal_cache and _refusal_cache[0] is selection and _refusal_cache[1] == key:
        return _refusal_cache[2]
    answer = _source_refusal(document, patch_size, sample_from, area)
    _refusal_cache[:] = [selection, key, answer]
    return answer


def _source_refusal(document, patch_size: int, sample_from: str, area: int | None) -> str:
    if document.size.w < patch_size or document.size.h < patch_size:
        return smaller_than_patch_reason(patch_size)
    found = _selection_hole(document)
    if found is None or not found[1].any():
        return ""
    rect, hole, _coverage = found

    reachable = needed_radius(rect, patch_size) <= SEARCH_RADIUS_RANGE[1]

    def elsewhere() -> bool:
        return bool(source_candidates(hole, ~hole, None, patch_size).any())

    if sample_from == SAMPLE_LAYER:
        if not reachable:
            return too_large_reason(patch_size)
        if elsewhere():
            return ""
        return no_source_reason(sample_from, patch_size, False, False)
    window = rect.expanded(area + patch_size).intersect(document.rect)
    local_hole = hole[window.slices()]
    local_rect = Rect(rect.x - window.x, rect.y - window.y, rect.w, rect.h)
    band = sample_band(local_hole, local_rect, area, sample_from)
    if source_candidates(local_hole, ~local_hole, band, patch_size).any():
        return ""
    found_elsewhere = elsewhere()
    return no_source_reason(sample_from, patch_size, found_elsewhere, found_elsewhere and reachable)


def smart_fill_render(document, values, progress: Progress, *, swallow: bool = True):
    """A `render(rect)`: the active layer's final pixels over `rect`, or None
    when there is nothing to fill, `(h, w, 4)` on truecolour or `(h, w)` indices.

    `apply` commits this over the selection's bounds and the preview asks it
    for whatever the canvas exposes. The fill cannot be windowed, since every
    step reads the steps before it, so the first call runs it over the whole
    layer and every later call crops that one result. The cache lives in the
    returned `SmartFillRender` and nowhere else: a new value makes a new spec, so a changed seed
    or patch size can never be answered from an old fill. Nothing runs until
    the first `render`, so building a spec to decide whether to offer a
    Preview checkbox costs no fill at all.

    A hard selection needs no masking of its own: the hole *is* the selection,
    and the fill writes nowhere else. A feathered one is blended by coverage
    inside the cached fill, so every rect answers already blended.

    When no patch fits outside the hole, every rect answers the layer's own
    pixels, so the preview shows the plain image; the dialog says why beside
    it (`source_refusal`). `apply` passes `swallow=False` and refuses instead.
    """
    found = _selection_hole(document)
    if found is None:
        return None
    rect, hole, coverage = found
    return _hole_render(document, rect, hole, coverage, values, progress, swallow=swallow)


def smart_fill_hole_render(document, rect: Rect, hole, coverage, values, progress: Progress):
    """`smart_fill_render` for a hole given directly rather than read from the
    selection: `hole` a document-sized bool mask lying within `rect`, and
    `coverage` None or the document-sized coverage to blend the fill back by.

    Unlike the selection's render, a fill with no patch outside the hole
    raises `NoSourcePatch` from `render`, so a caller can say so.
    """
    return _hole_render(
        document, rect, hole, coverage, values, progress, swallow=False, by_parts=True
    )


def _fill_parameters(rect, hole, values, *, by_parts: bool):
    """What the fill actually runs with at `values`, as one comparable tuple:
    `(patch, sample_from, order, area, radius, variation, seed)`, or None when
    Whole layer's search cannot reach across the hole."""
    patch_size = patch_size_of(values)
    sample_from = choice_value(values, "sample_from", SAMPLE_FROM_CHOICES, DEFAULT_SAMPLE_FROM)
    order = choice_value(
        values, "fill_direction", FILL_DIRECTION_CHOICES, DEFAULT_FILL_DIRECTION
    )
    area = _sample_area(values)
    radius = None
    if sample_from == SAMPLE_LAYER:
        radius_low, radius_high = SEARCH_RADIUS_RANGE
        radius = int(values.get("search_radius", DEFAULT_SEARCH_RADIUS))
        radius = max(radius_low, min(radius_high, radius))
        if by_parts:
            needed = hole_needed_radius(hole, rect, patch_size)
        else:
            needed = needed_radius(rect, patch_size)
        if needed > radius_high:
            return None
        radius = max(radius, needed)
    variation = int(values.get("variation", DEFAULT_VARIATION))
    seed = int(values.get("seed", DEFAULT_SEED))
    return patch_size, sample_from, order, area, radius, variation, seed


def _hole_render(
    document, rect, hole, coverage, values, progress, *, swallow: bool, by_parts: bool = False
):
    parameters = _fill_parameters(rect, hole, values, by_parts=by_parts)
    if parameters is None:
        # The dialog raised the patch size past what `availability` checked:
        # the preview shows the plain layer, `apply` refuses first.
        return None
    if not hole.any():
        return None
    return SmartFillRender(
        document, rect, hole, coverage, values, parameters, progress,
        swallow=swallow, by_parts=by_parts,
    )


class SmartFillRender:
    """`render(rect)` for one fill: runs it on the first call, crops it after.

    **It also says whether `apply` may commit it instead of filling again**
    (`reusable_for`). The dialog's preview runs the whole fill, which takes
    seconds at the defaults, and OK used to run it once more. A finished
    preview is reused only when nothing it was built from has moved: the same
    document, active layer and layer revision, the same selection and palette
    objects, and values that resolve to the same fill parameters. One
    cancelled partway, or one that found no patch to copy, never is. The
    window hands one back as `prepared=` only to an `apply` taking that
    keyword, so another operation previewing through this class is safe.
    """

    def __init__(
        self, document, rect, hole, coverage, values, parameters, progress, *,
        swallow: bool, by_parts: bool,
    ) -> None:
        index = document.active_index
        layer = document.layers[index]
        self._document = document
        self._rect = rect
        self._hole = hole
        self._coverage = coverage
        self._parameters = parameters
        self._progress = progress
        self._swallow = swallow
        self._by_parts = by_parts
        self._pixels = layer.pixels
        self._palette = document.palette
        self._context = (index, layer, layer.revision, document.selection, document.palette)
        self._revealed = PREVIEW_REVEAL in values
        self._filled: list = []

    @property
    def finished(self) -> bool:
        """Whether the fill ran to the end, whatever it found."""
        return bool(self._filled)

    @property
    def swallowed(self) -> bool:
        """Whether it found no patch and answers the layer's own pixels."""
        return bool(self._filled) and self._filled[0] is None

    def release(self) -> None:
        """Drop the finished fill, so it no longer holds a layer's worth of
        memory. A later call fills again; `finished` reads False."""
        self._filled.clear()

    def reusable_for(self, document, values) -> bool:
        """Whether `apply` at `values` on `document` would commit exactly
        what this render has already built."""
        if self._by_parts or self._revealed or not self.finished or self.swallowed:
            return False
        if document is not self._document:
            return False
        index = document.active_index
        layer = document.layers[index]
        context = (index, layer, layer.revision, document.selection, document.palette)
        if any(now is not then for now, then in zip(context[:2], self._context[:2])):
            return False
        if context[2] != self._context[2]:
            return False
        if any(now is not then for now, then in zip(context[3:], self._context[3:])):
            return False
        return (
            _fill_parameters(self._rect, self._hole, values, by_parts=False) == self._parameters
        )

    def _fill(self) -> np.ndarray:
        patch_size, sample_from, order, area, radius, variation, seed = self._parameters
        pixels, palette, hole, rect = self._pixels, self._palette, self._hole, self._rect
        if palette is not None:
            work = pixels[:, :, None].copy()
            scoring = indexed_scoring(pixels, palette)
        else:
            work = pixels.copy()
            scoring = work.copy()
            scoring[scoring[:, :, 3] == 0] = 0
        sample = None if sample_from == SAMPLE_LAYER else sample_band(hole, rect, area, sample_from)
        inpaint(
            work,
            hole,
            ~hole,
            scoring=scoring,
            patch_size=patch_size,
            search_radius=radius,
            progress=self._progress,
            variation=variation,
            seed=seed,
            sample=sample,
            order=order,
            axis=_AXIS[sample_from],
        )
        if palette is not None:
            return work[:, :, 0]
        return work if self._coverage is None else blend_through(pixels, work, self._coverage)

    def __call__(self, rect: Rect) -> np.ndarray:
        if not self._filled:
            try:
                self._filled.append(self._fill())
            except NoSourcePatch:
                if not self._swallow:
                    raise
                # Answered as "unchanged", so the preview shows the plain
                # image inside paint and `apply` finds nothing to record.
                self._filled.append(None)
        result = self._filled[0]
        source = self._pixels if result is None else result
        return source[rect.slices()].copy()


class SmartFillOperation(Operation):
    name = "smart_fill"
    title = "Smart Fill..."
    help_page = "09-changing-the-whole-image"
    menu = MENU_EFFECTS
    category = CATEGORY_TEXTURE
    icon = "effect-smart-fill"
    presets = True
    long_running = True
    status_tip = (
        "Fill the selection with patches copied from around it. "
        "With a hard selection only colours already in the layer are written; "
        "the palette is untouched."
    )

    def options_schema(self):
        patch_low, patch_high = PATCH_SIZE_RANGE
        radius_low, radius_high = SEARCH_RADIUS_RANGE
        variation_low, variation_high = VARIATION_RANGE
        seed_low, seed_high = SEED_RANGE
        area_low, area_high = SAMPLE_AREA_RANGE
        return (
            IntOption(
                name="sample_area",
                label="Sample area",
                minimum=area_low,
                maximum=area_high,
                default=DEFAULT_SAMPLE_AREA,
                suffix=" px",
                tip=(
                    "How wide a band around the selection patches are copied "
                    "from. Ignored when Sample from is Whole layer."
                ),
                slider=True,
            ),
            ChoiceOption(
                name="sample_from",
                label="Sample from",
                choices=SAMPLE_FROM_CHOICES,
                default=DEFAULT_SAMPLE_FROM,
                tip=(
                    "Which part of the band to copy from: all of it, only beside "
                    "the selection, only above and below it, or the whole layer "
                    "outside the selection."
                ),
            ),
            ChoiceOption(
                name="fill_direction",
                label="Fill direction",
                choices=FILL_DIRECTION_CHOICES,
                default=DEFAULT_FILL_DIRECTION,
                tip=(
                    "The order the selection fills in: from its edges toward the "
                    "centre, from the centre out, or at random from the seed."
                ),
            ),
            IntOption(
                name="patch_size",
                label="Patch size",
                minimum=patch_low,
                maximum=patch_high,
                default=DEFAULT_PATCH_SIZE,
                suffix=" px",
                tip=(
                    "The width of the square patches matched and copied. Larger "
                    "keeps bigger structures intact. An even size rounds up."
                ),
                slider=True,
            ),
            IntOption(
                name="search_radius",
                label="Search radius",
                minimum=radius_low,
                maximum=radius_high,
                default=DEFAULT_SEARCH_RADIUS,
                suffix=" px",
                tip=(
                    "How far from the hole to look for patches. Raised "
                    "automatically when the selection is too big for it. "
                    "Used only when Sample from is Whole layer."
                ),
                slider=True,
            ),
            IntOption(
                name="variation",
                label="Variation",
                minimum=variation_low,
                maximum=variation_high,
                default=DEFAULT_VARIATION,
                suffix=" %",
                tip=(
                    "0 always copies the best-matching patch. Higher picks at "
                    "random among patches matching within this much of the best."
                ),
                slider=True,
            ),
            IntOption(
                name="seed",
                label="Seed",
                minimum=seed_low,
                maximum=seed_high,
                default=DEFAULT_SEED,
                tip=(
                    "Which random pick to make. Has no effect at Variation 0 "
                    "unless Fill direction is Random."
                    " A new one is picked each time this dialog opens."
                ),
                slider=True,
                randomize_on_open=True,
            ),
        )

    def availability(self, document) -> Availability:
        # Must stay O(1): it re-runs for every operation after every stroke.
        # Does not call refuse_indexed_selection: see the module docstring.
        selection = document.selection
        if selection is None:
            return Availability(False, NO_SELECTION_REASON)
        rect = selection.bounds.intersect(document.rect)
        # The second form is a rectangle overhanging the canvas on every side.
        # A feathered `packed is None` is all >= 50%, so still no source outside.
        whole = selection.packed is None and rect == document.rect
        if whole or selection == Selection.all_of(document.size):
            return Availability(False, WHOLE_DOCUMENT_REASON)
        patch_size = _patch_size(self.option("patch_size"))
        sample_from = self.option("sample_from")
        if sample_from == SAMPLE_LAYER:
            if needed_radius(rect, patch_size) > SEARCH_RADIUS_RANGE[1]:
                return Availability(False, too_large_reason(patch_size))
            return Availability(True)
        # Exact only for a plain rectangle: a shaped hole has source in its bounds.
        if selection.packed is None and selection.coverage is None:
            if sample_from == SAMPLE_SIDES:
                after = document.size.w - rect.right
                if rect.x < patch_size and after < patch_size:
                    return Availability(False, _no_side_reason(sample_from))
            elif sample_from == SAMPLE_TOP_BOTTOM:
                after = document.size.h - rect.bottom
                if rect.y < patch_size and after < patch_size:
                    return Availability(False, _no_side_reason(sample_from))
        return Availability(True)

    def preview_window(self, values, document):
        return smart_fill_render(document, values, NULL_PROGRESS)

    def values_refusal(self, document, values) -> str:
        return source_refusal(document, values)

    def apply(self, document, values, progress: Progress, prepared=None) -> bool:
        """`prepared` is the dialog's finished preview render, committed in
        place of a second fill only while `reusable_for` still says yes."""
        reason = source_refusal(document, values)
        if reason:
            raise OperationRefused(reason)
        if prepared is not None and prepared.reusable_for(document, values):
            render = prepared
        else:
            if prepared is not None:
                # A whole-layer result, freed before a second one is built.
                prepared.release()
            # A large Whole layer fill, or a band over the matrix budget, can run minutes.
            render = smart_fill_render(document, values, TimeLeft(progress), swallow=False)
        if render is None:
            return False
        write_rect = document.selection.bounds.intersect(document.rect)
        try:
            return commit_fill(document, write_rect, render, "Smart Fill") is not None
        except NoSourcePatch:
            # The fill builds into a working copy, so nothing was written.
            raise OperationRefused(RAN_OUT_REASON) from None


def commit_fill(document, write_rect: Rect, render, description: str) -> Rect | None:
    """Write `render(write_rect)` into the active layer and record the pixels
    it changed as one history item named `description`.

    Answers the changed pixels' bounds, or None when nothing changed and
    nothing was recorded. The layer is touched; invalidating is the caller's.
    """
    index = document.active_index
    layer = document.layers[index]
    region = layer.pixels[write_rect.slices()]
    result = render(write_rect)

    changed = result != region
    if changed.ndim == 3:
        changed = changed.any(axis=2)
    if not changed.any():
        return None
    local = bounding_rect_of_mask(changed)
    bounds = Rect(write_rect.x + local.x, write_rect.y + local.y, local.w, local.h)
    sub = changed[local.slices()]
    target = layer.pixels[bounds.slices()]
    original = target[sub].copy()
    target[sub] = result[local.slices()][sub]
    # touch() before recording, which does not touch: the compositor's
    # ordering rule (touch, then let the window invalidate).
    layer.touch()
    packed = None if sub.all() else pack_mask(sub)
    commands.record_pixel_diff(document, bounds, packed, original, index, description=description)
    return bounds


__all__ = [
    "DEFAULT_FILL_DIRECTION",
    "DEFAULT_SAMPLE_AREA",
    "DEFAULT_SAMPLE_FROM",
    "DEFAULT_VARIATION",
    "NO_SELECTION_REASON",
    "FILL_DIRECTION_CHOICES",
    "RAN_OUT_REASON",
    "SAMPLE_AREA_RANGE",
    "SAMPLE_FROM_CHOICES",
    "WHOLE_DOCUMENT_REASON",
    "SmartFillOperation",
    "commit_fill",
    "needed_radius",
    "no_source_reason",
    "patch_size_of",
    "sample_band",
    "smaller_than_patch_reason",
    "source_refusal",
    "smart_fill_hole_render",
    "smart_fill_render",
    "too_large_reason",
]
